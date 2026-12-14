"""Stateless MCP query construction protocol."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from recall.embeddings import Embedder
from recall.query_construction import (
    MAX_QUERY_CANDIDATES,
    MAX_QUERY_CHARS as MAX_QUERY_CONSTRUCTION_QUERY_CHARS,
    MAX_QUERY_CONSTRUCTION_ROUNDS,
    QueryConstructionArm,
    QueryConstructionRequest,
    QueryFrame,
    QueryProposal,
    QueryValidation,
    RetrievalSignal,
    build_control_proposals,
    build_original_model_challenge,
    parse_query_frame,
    should_request_original_model_refinement,
    validate_query_proposals,
)
from recall.reasoning import (
    GenerationSelection,
    ReasoningPolicy,
    ReasoningProviderPorts,
    ReasoningRequest,
    SemanticGraphExpansionResult,
)
from recall.reasoning_expansion import merge_trusted_results, validate_expansion_binding
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.semantic_graph import RELATION_KINDS
from recall.trust import is_trusted
from recall.trust_policy import TrustPolicy
from recall.types import TrustedResult
from recall_mcp.reasoning_common import (
    _one_snapshot,
    _query_construction_anchors,
    _query_construction_evidence,
    _query_construction_generation,
    _query_construction_retrieval,
    _reasoning_generation,
    _same_generation,
)
from recall_mcp.retrieval import _Retrieval, _retrieve_trusted


def _expand_semantic_graph(
    store: PgVectorStore,
    request: ReasoningRequest,
    retrieval: TrustedResult,
    calibration: Calibration | None,
    embedder: Embedder,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    defer_trust_evaluation: bool = False,
    excluded_chunk_ids: frozenset[str] = frozenset(),
    source: str | None = None,
) -> SemanticGraphExpansionResult:
    """Resolve graph expansion through `semantic_graph_cache`, read when called rather than imported."""
    from recall_mcp import semantic_graph_cache

    return semantic_graph_cache._expand_semantic_graph(
        store,
        request,
        retrieval,
        calibration,
        embedder,
        security_policy=security_policy,
        access_context=access_context,
        defer_trust_evaluation=defer_trust_evaluation,
        excluded_chunk_ids=excluded_chunk_ids,
        source=source,
    )

if TYPE_CHECKING:
    from recall.calibration import Calibration
    from recall.store import PgVectorStore


# Keep these ceilings in the protocol owner. They bound both prompt size and the graph work that
# a client can cause across multiple stateless continuation calls.
MAX_QUERY_CONSTRUCTION_PROMPT_CHARS = 4_000
MAX_QUERY_CONSTRUCTION_GRAPH_NODES = 128


def _empty_graph_diagnostics(readiness: str) -> dict[str, object]:
    return {
        "readiness": readiness,
        "entities_inspected": 0,
        "relations_inspected": 0,
        "candidates_discovered": 0,
        "candidates_rejected": 0,
        "relation_seed_activations": {relation: 0 for relation in RELATION_KINDS},
        "relation_candidates_accepted": {relation: 0 for relation in RELATION_KINDS},
        "relation_new_trusted_evidence": {relation: 0 for relation in RELATION_KINDS},
        "diagnostics_encountered": 0,
        "latency_ms": 0.0,
    }


def _query_construction_graph(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    retrieval: TrustedResult,
    generation: GenerationSelection,
    calibration: Calibration | None,
    graph_expansion: str,
    max_graph_nodes: int,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    *,
    source: str | None = None,
    query_vector: list[float] | None = None,
    _expand_semantic_graph_fn: Callable[..., SemanticGraphExpansionResult] = _expand_semantic_graph,
) -> tuple[TrustedResult, dict[str, object]]:
    if graph_expansion == "off":
        return retrieval, _empty_graph_diagnostics("not_requested")
    graph_request = ReasoningRequest(
        query=query,
        tenant_id=store.tenant,
        generation=generation,
        providers=ReasoningProviderPorts(retriever=lambda _request: retrieval),
        policy=ReasoningPolicy(name="retrieval_only", graph_expansion="one_hop"),
        budget=ReasoningBudget(max_graph_nodes=max_graph_nodes, max_graph_hops=1),
    )
    graph_request._context.query_vector = query_vector
    try:
        expanded = _expand_semantic_graph_fn(
            store,
            graph_request,
            retrieval,
            calibration,
            embedder,
            security_policy=security_policy,
            access_context=access_context,
            source=source,
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        return retrieval, {
            **_empty_graph_diagnostics("GRAPH_PROVIDER_ERROR"),
            "error": type(exc).__name__,
        }
    return expanded.retrieval, {
        "readiness": expanded.readiness,
        "entities_inspected": expanded.entities_inspected,
        "relations_inspected": expanded.relations_inspected,
        "candidates_discovered": expanded.candidates_discovered,
        "candidates_rejected": expanded.candidates_rejected,
        "relation_seed_activations": dict(expanded.relation_seed_activations),
        "relation_candidates_accepted": dict(expanded.relation_candidates_accepted),
        "relation_new_trusted_evidence": dict(expanded.relation_new_trusted_evidence),
        "diagnostics_encountered": expanded.diagnostics_encountered,
        "latency_ms": expanded.latency_ms,
    }




def query_construction_challenge(
    store: PgVectorStore,
    embedder: Embedder,
    original_prompt: str,
    query: str,
    *,
    arm: QueryConstructionArm = "original_loop",
    source: str | None = None,
    k: int = 5,
    round_index: int = 0,
    frame: Mapping[str, object] | None = None,
    expected_generation_id: str | None = None,
    graph_expansion: str = "off",
    max_graph_nodes: int = 32,
    policy: TrustPolicy | None = None,
    calibration: Calibration | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    _retrieve_trusted_fn: Callable[..., _Retrieval] = _retrieve_trusted,
    _query_construction_graph_fn: Callable[..., tuple[TrustedResult, dict[str, object]]] = _query_construction_graph,
) -> dict[str, object]:
    """Run one stateless phase of original model query construction.

    With no frame, this retrieves the original query and returns a challenge prompt. With a frame,
    it validates the model output, executes the selected bounded controller, and returns either a
    final retrieval result or the next challenge. The original model is always outside this
    service, which keeps the MCP tool deterministic and makes the benchmark replayable.

    Two other statuses end the call early: `refused` with `refusal_reason`
    `generation_mismatch` when `expected_generation_id` is not the active generation (no
    retrieval runs), and `fallback` with `refusal_reason` `invalid_frame` when the frame does not
    parse (the baseline retrieval is returned and no candidate runs).
    """

    if arm not in {"original_loop", "pyramid"}:
        raise ValueError("arm must be 'original_loop' or 'pyramid'")
    if graph_expansion not in {"off", "one_hop"}:
        raise ValueError("graph_expansion must be 'off' or 'one_hop'")
    if not 0 <= round_index < MAX_QUERY_CONSTRUCTION_ROUNDS:
        raise ValueError(
            f"round_index must be between 0 and {MAX_QUERY_CONSTRUCTION_ROUNDS - 1}"
        )
    if not original_prompt.strip():
        raise ValueError("original_prompt must be non-empty")
    if len(original_prompt) > MAX_QUERY_CONSTRUCTION_PROMPT_CHARS:
        raise ValueError("original_prompt is too long")
    if not query.strip():
        raise ValueError("query must be non-empty")
    if len(query) > MAX_QUERY_CONSTRUCTION_QUERY_CHARS:
        raise ValueError("query is too long")
    if not 1 <= max_graph_nodes <= MAX_QUERY_CONSTRUCTION_GRAPH_NODES:
        raise ValueError(
            f"max_graph_nodes must be between 1 and {MAX_QUERY_CONSTRUCTION_GRAPH_NODES}"
        )

    with _one_snapshot(store):
        generation = _reasoning_generation(store)
        if expected_generation_id is not None and expected_generation_id != generation.generation_id:
            return _generation_mismatch_response(arm, round_index, generation)

        baseline, baseline_evidence, request = _baseline_request(
            store, embedder, original_prompt, query, round_index, generation, source, k,
            calibration, policy, security_policy, access_context, _retrieve_trusted_fn,
        )

        if frame is None:
            return _first_challenge_response(request, arm, round_index, generation, baseline)

        try:
            parsed_frame = parse_query_frame(frame)
        except (TypeError, ValueError) as exc:
            return _invalid_frame_response(exc, arm, round_index, generation, baseline)

        proposals = _frame_proposals(arm, parsed_frame, query, baseline_evidence)
        validation = validate_query_proposals(request, proposals)

        graph_query = parsed_frame.query
        expanded_results, failures, retrieval_calls, graph_query_vector = _retrieve_candidates(
            validation.accepted, graph_query, baseline, generation, store, embedder, source, k,
            calibration, policy, security_policy, access_context, _retrieve_trusted_fn,
        )

        merged, seed_ids = _merge_candidates(baseline, expanded_results, query, store, generation)
        if seed_ids:
            graph_result, graph_diagnostics = _query_construction_graph_fn(
                store, embedder, graph_query, merged, generation, calibration,
                graph_expansion, max_graph_nodes,
                security_policy=security_policy,
                access_context=access_context,
                source=source,
                query_vector=graph_query_vector,
            )
        else:
            graph_result = merged
            graph_diagnostics = _empty_graph_diagnostics("deferred_until_trusted_seed")
        return _finish_round(
            arm, round_index, original_prompt, parsed_frame, generation, graph_result, baseline,
            proposals, validation, retrieval_calls, failures, graph_diagnostics,
        )


def _baseline_request(
    store: PgVectorStore,
    embedder: Embedder,
    original_prompt: str,
    query: str,
    round_index: int,
    generation: GenerationSelection,
    source: str | None,
    k: int,
    calibration: Calibration | None,
    policy: TrustPolicy | None,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    _retrieve_trusted_fn: Callable[..., _Retrieval],
) -> tuple[TrustedResult, tuple[Mapping[str, object], ...], QueryConstructionRequest]:
    """Retrieve the original query in `generation`, and the request that challenges the model."""
    baseline = _retrieve_trusted_fn(
        store,
        embedder,
        query,
        source,
        k,
        calibration,
        policy,
        security_policy=security_policy,
        access_context=access_context,
    ).result
    baseline = replace(
        baseline,
        tenant_id=baseline.tenant_id or store.tenant,
        generation_id=baseline.generation_id or generation.generation_id,
    )
    _same_generation(generation, baseline)
    baseline_evidence = _query_construction_evidence(baseline)
    request = QueryConstructionRequest(
        original_prompt=original_prompt,
        original_query=query,
        trusted_evidence=baseline_evidence,
        graph_anchors=_query_construction_anchors(baseline),
        gap_reason=baseline.reason or "retrieval_gap",
        round_index=round_index,
    )
    return baseline, baseline_evidence, request


def _finish_round(
    arm: QueryConstructionArm,
    round_index: int,
    original_prompt: str,
    parsed_frame: QueryFrame,
    generation: GenerationSelection,
    graph_result: TrustedResult,
    baseline: TrustedResult,
    proposals: tuple[QueryProposal, ...],
    validation: QueryValidation,
    retrieval_calls: int,
    failures: list[str],
    graph_diagnostics: dict[str, object],
) -> dict[str, object]:
    """The round's reply, carrying the next challenge when the model should refine again."""
    new_ids = _new_trusted_ids(baseline, graph_result)
    needs_followup = _needs_followup(graph_result, new_ids, parsed_frame, round_index)
    response = _round_response(
        arm,
        round_index,
        parsed_frame,
        generation,
        graph_result,
        new_ids,
        proposals,
        validation,
        retrieval_calls,
        needs_followup,
        failures,
        graph_diagnostics,
    )
    if needs_followup:
        _attach_followup(response, original_prompt, parsed_frame, graph_result, round_index)
    return response


def _generation_mismatch_response(
    arm: QueryConstructionArm, round_index: int, generation: GenerationSelection
) -> dict[str, object]:
    return {
        "status": "refused",
        "arm": arm,
        "round_index": round_index,
        "refusal_reason": "generation_mismatch",
        "generation": _query_construction_generation(generation),
        "diagnostics": {"retrieval_calls": 0, "challenge_issued": False},
    }


def _first_challenge_response(
    request: QueryConstructionRequest,
    arm: QueryConstructionArm,
    round_index: int,
    generation: GenerationSelection,
    baseline: TrustedResult,
) -> dict[str, object]:
    challenge = build_original_model_challenge(request)
    return {
        "status": "challenge",
        "arm": arm,
        "round_index": round_index,
        "challenge_prompt": challenge.prompt,
        "frame_schema": [
            "task_object",
            "intended_action",
            "failure_or_risk",
            "memory_need",
            "artifacts",
            "query",
            "need_more",
        ],
        "generation": _query_construction_generation(generation),
        "retrieval": _query_construction_retrieval(baseline),
        "diagnostics": {
            "retrieval_calls": 1,
            "challenge_issued": True,
            "candidate_count": 0,
            "accepted_candidate_count": 0,
            "rejected_candidate_count": 0,
            "original_model_calls": 1,
            "graph": _empty_graph_diagnostics("deferred_until_trusted_seed"),
        },
    }


def _invalid_frame_response(
    exc: Exception,
    arm: QueryConstructionArm,
    round_index: int,
    generation: GenerationSelection,
    baseline: TrustedResult,
) -> dict[str, object]:
    return {
        "status": "fallback",
        "arm": arm,
        "round_index": round_index,
        "refusal_reason": "invalid_frame",
        "error": str(exc),
        "generation": _query_construction_generation(generation),
        "retrieval": _query_construction_retrieval(baseline),
        "diagnostics": {
            "retrieval_calls": 1,
            "challenge_issued": False,
            "original_model_calls": 1,
        },
    }


def _frame_proposals(
    arm: QueryConstructionArm,
    parsed_frame: QueryFrame,
    query: str,
    baseline_evidence: tuple[Mapping[str, object], ...],
) -> tuple[QueryProposal, ...]:
    if arm == "original_loop":
        return (
            QueryProposal(
                parsed_frame.query,
                "literal",
                "original model refinement",
                tuple(str(item["chunk_id"]) for item in baseline_evidence),
            ),
        )
    return build_control_proposals(
        parsed_frame,
        original_query=query,
        trusted_evidence=baseline_evidence,
    )


def _retrieve_candidates(
    accepted: tuple[QueryProposal, ...],
    graph_query: str,
    baseline: TrustedResult,
    generation: GenerationSelection,
    store: PgVectorStore,
    embedder: Embedder,
    source: str | None,
    k: int,
    calibration: Calibration | None,
    policy: TrustPolicy | None,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    _retrieve_trusted_fn: Callable[..., _Retrieval],
) -> tuple[list[TrustedResult], list[str], int, list[float] | None]:
    expanded_results: list[TrustedResult] = []
    failures: list[str] = []
    retrieval_calls = 1
    graph_query_vector: list[float] | None = None
    for proposal in accepted:
        retrieval_calls += 1
        try:
            executed = _retrieve_trusted_fn(
                store,
                embedder,
                proposal.query,
                source,
                k,
                calibration,
                policy,
                security_policy=security_policy,
                access_context=access_context,
            )
            candidate = executed.result
            candidate = replace(
                candidate,
                tenant_id=candidate.tenant_id or store.tenant,
                generation_id=candidate.generation_id or generation.generation_id,
            )
            _same_generation(generation, candidate)
            validate_expansion_binding(baseline, candidate)
            expanded_results.append(candidate)
            if proposal.query == graph_query:
                graph_query_vector = getattr(executed, "query_vector", None)
        except Exception as exc:  # BROAD-CATCH: fail-open
            failures.append(type(exc).__name__)
    return expanded_results, failures, retrieval_calls, graph_query_vector


def _merge_candidates(
    baseline: TrustedResult,
    expanded_results: list[TrustedResult],
    query: str,
    store: PgVectorStore,
    generation: GenerationSelection,
) -> tuple[TrustedResult, tuple[str, ...]]:
    merged = merge_trusted_results(baseline, expanded_results, original_query=query)
    merged = replace(
        merged,
        tenant_id=merged.tenant_id or store.tenant,
        generation_id=merged.generation_id or generation.generation_id,
    )
    return merged, _new_trusted_ids(baseline, merged)


def _new_trusted_ids(baseline: TrustedResult, result: TrustedResult) -> tuple[str, ...]:
    baseline_ids = {hit.chunk.id for hit in baseline.hits if is_trusted(hit)}
    result_ids = {hit.chunk.id for hit in result.hits if is_trusted(hit)}
    return tuple(sorted(result_ids - baseline_ids))


def _needs_followup(
    graph_result: TrustedResult,
    new_ids: tuple[str, ...],
    parsed_frame: QueryFrame,
    round_index: int,
) -> bool:
    signal = RetrievalSignal(
        trusted_items=len([hit for hit in graph_result.hits if is_trusted(hit)]),
        new_trusted_items=len(new_ids),
        gap_warning=graph_result.gap_warning or graph_result.abstained,
        agent_says_need_more=parsed_frame.need_more,
    )
    return should_request_original_model_refinement(signal, round_index=round_index)


def _round_response(
    arm: QueryConstructionArm,
    round_index: int,
    parsed_frame: QueryFrame,
    generation: GenerationSelection,
    graph_result: TrustedResult,
    new_ids: tuple[str, ...],
    proposals: tuple[QueryProposal, ...],
    validation: QueryValidation,
    retrieval_calls: int,
    needs_followup: bool,
    failures: list[str],
    graph_diagnostics: dict[str, object],
) -> dict[str, object]:
    return {
        "status": "challenge" if needs_followup else "complete",
        "arm": arm,
        "round_index": round_index,
        "frame": {
            "task_object": parsed_frame.task_object,
            "intended_action": parsed_frame.intended_action,
            "failure_or_risk": parsed_frame.failure_or_risk,
            "memory_need": parsed_frame.memory_need,
            "artifacts": list(parsed_frame.artifacts),
            "query": parsed_frame.query,
            "need_more": parsed_frame.need_more,
        },
        "generation": _query_construction_generation(generation),
        "retrieval": _query_construction_retrieval(graph_result),
        "new_trusted_chunk_ids": list(new_ids),
        "accepted_candidates": [
            {
                "query": proposal.query,
                "kind": proposal.kind,
                "rationale": proposal.rationale,
                "parent_chunk_ids": list(proposal.parent_chunk_ids),
            }
            for proposal in validation.accepted
        ],
        "rejected_candidates": [
            {"query": proposal.query, "kind": proposal.kind, "reason": reason}
            for proposal, reason in validation.rejected
        ],
        "diagnostics": {
            "retrieval_calls": retrieval_calls,
            "challenge_issued": needs_followup,
            "candidate_count": len(proposals),
            "accepted_candidate_count": len(validation.accepted),
            "rejected_candidate_count": len(validation.rejected),
            "new_trusted_items": len(new_ids),
            "original_model_calls": 1 + (1 if needs_followup else 0),
            "provider_failures": failures,
            "graph": graph_diagnostics,
        },
    }


def _attach_followup(
    response: dict[str, object],
    original_prompt: str,
    parsed_frame: QueryFrame,
    graph_result: TrustedResult,
    round_index: int,
) -> None:
    followup_request = QueryConstructionRequest(
        original_prompt=original_prompt,
        original_query=parsed_frame.query,
        trusted_evidence=_query_construction_evidence(graph_result),
        graph_anchors=_query_construction_anchors(graph_result),
        gap_reason=graph_result.reason or "retrieval_gap",
        round_index=round_index + 1,
    )
    response["next_challenge_prompt"] = build_original_model_challenge(
        followup_request
    ).prompt
    response["next_round_index"] = round_index + 1


__all__ = [
    "MAX_QUERY_CANDIDATES",
    "MAX_QUERY_CONSTRUCTION_GRAPH_NODES",
    "MAX_QUERY_CONSTRUCTION_PROMPT_CHARS",
    "MAX_QUERY_CONSTRUCTION_QUERY_CHARS",
    "MAX_QUERY_CONSTRUCTION_ROUNDS",
    "QueryConstructionArm",
    "QueryConstructionRequest",
    "QueryProposal",
    "RetrievalSignal",
    "build_control_proposals",
    "build_original_model_challenge",
    "parse_query_frame",
    "query_construction_challenge",
    "should_request_original_model_refinement",
    "validate_query_proposals",
]
