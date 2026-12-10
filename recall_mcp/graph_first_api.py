"""Graph-first retrieval orchestration for MCP."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from recall.calibration import Calibration
from recall.graph_first import (
    GraphFirstCandidate,
    GraphFirstMode,
    MAX_GRAPH_FIRST_CANDIDATES,
    build_graph_first_candidates,
)
from recall.reasoning_expansion import merge_trusted_results, validate_expansion_binding
from recall.semantic_graph import SemanticGraphProjection
from recall.trust import is_trusted
from recall.trust_policy import TrustPolicy
from recall.types import TrustedResult
from recall_mcp.graph_projection import (
    _combined_graph_policy_fingerprint,
    _store_graph,
    _validate_security_context,
)
from recall_mcp.reasoning_common import (
    _one_snapshot,
    _query_construction_generation,
    _query_construction_retrieval,
    _reasoning_generation,
    _same_generation,
)
from recall_mcp.retrieval import _Retrieval, _retrieve_trusted

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.reasoning_graph import ReasoningGraphProjection
    from recall.reasoning import GenerationSelection
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore


def _cached_semantic_graph(
    store: PgVectorStore,
    generation_id: str,
    readiness: Any,
    policy_fingerprint: str | None,
) -> SemanticGraphProjection | None:
    """Resolve the semantic graph cache lazily, keeping module loading acyclic."""
    from recall_mcp import semantic_graph_cache

    return semantic_graph_cache._cached_semantic_graph(store, generation_id, readiness, policy_fingerprint)


def _check_graph_first_arguments(mode: str, max_candidates: int, query: str) -> None:
    if mode not in {"entity", "relation", "hybrid"}:
        raise ValueError("mode must be 'entity', 'relation', or 'hybrid'")
    if not 1 <= max_candidates <= MAX_GRAPH_FIRST_CANDIDATES:
        raise ValueError(f"max_candidates must be between 1 and {MAX_GRAPH_FIRST_CANDIDATES}")
    if not query.strip():
        raise ValueError("query must be non-empty")


def _graph_mismatch(
    store: PgVectorStore,
    generation: GenerationSelection,
    readiness: Any,
    semantic: SemanticGraphProjection | None,
) -> str | None:
    """Why a loaded semantic graph cannot seed candidates for this generation, or None."""
    if readiness is not None and not readiness.ready:
        return "graph_not_ready"
    if semantic is None:
        return "graph_not_ready"
    if semantic.tenant_id != store.tenant:
        return "tenant_mismatch"
    if generation.generation_id and semantic.generation_id != generation.generation_id:
        return "generation_mismatch"
    if (
        generation.pipeline_fingerprint
        and semantic.pipeline_fingerprint != generation.pipeline_fingerprint
    ):
        return "pipeline_mismatch"
    if (
        generation.corpus_fingerprint
        and semantic.corpus_fingerprint != generation.corpus_fingerprint
    ):
        return "corpus_mismatch"
    return None


def _graph_first_semantic(
    store: PgVectorStore,
    generation: GenerationSelection,
    security_policy: SourceSecurityPolicy | None,
    store_graph_fn: Callable[..., ReasoningGraphProjection],
    cached_semantic_graph_fn: Callable[
        [PgVectorStore, str, Any, str | None], SemanticGraphProjection | None
    ],
    combined_graph_policy_fingerprint_fn: Callable[..., str | None],
) -> tuple[float, SemanticGraphProjection | None, str | None]:
    """Start the graph clock and load the semantic graph, or name why it cannot be used."""
    graph_started = time.perf_counter()
    semantic: SemanticGraphProjection | None = None
    graph_reason: str | None = None
    readiness_reader = getattr(store, "graph_readiness", None)
    loader = getattr(store, "load_semantic_graph", None)
    policy_fingerprint = combined_graph_policy_fingerprint_fn(security_policy=security_policy)
    if security_policy is not None:
        # The semantic graph has no per-mention source authorization material. Do not expose
        # graph-derived entity names or relation identifiers until a scoped graph projection exists.
        graph_reason = "security_policy_requires_scoped_graph"
    else:
        try:
            readiness = readiness_reader() if callable(readiness_reader) else None
            if callable(loader) and generation.generation_id is not None:
                semantic = cached_semantic_graph_fn(
                    store,
                    generation.generation_id,
                    readiness,
                    policy_fingerprint,
                )
            else:
                semantic = store_graph_fn(
                    store,
                    include_text=False,
                    policy_fingerprint=policy_fingerprint,
                ).semantic_graph
            graph_reason = _graph_mismatch(store, generation, readiness, semantic)
        except Exception as exc:  # BROAD-CATCH: fail-open
            graph_reason = type(exc).__name__
            semantic = None
    return graph_started, semantic, graph_reason


def _with_store_identity(
    result: TrustedResult, store: PgVectorStore, generation: GenerationSelection
) -> TrustedResult:
    return replace(
        result,
        tenant_id=result.tenant_id or store.tenant,
        generation_id=result.generation_id or generation.generation_id,
    )


def _graph_first_payload(
    mode: GraphFirstMode,
    generation: GenerationSelection,
    baseline: TrustedResult,
    graph_candidates: tuple[GraphFirstCandidate, ...],
    candidate_results: list[TrustedResult],
    merged: TrustedResult,
    semantic: SemanticGraphProjection | None,
    graph_reason: str | None,
    failures: list[str],
    graph_started: float,
) -> dict[str, object]:
    baseline_ids = {hit.chunk.id for hit in baseline.hits if is_trusted(hit)}
    merged_ids = {hit.chunk.id for hit in merged.hits if is_trusted(hit)}
    return {
        "status": "complete",
        "mode": mode,
        "generation": _query_construction_generation(generation),
        "baseline_retrieval": _query_construction_retrieval(baseline),
        "candidate_queries": [candidate.to_dict() for candidate in graph_candidates],
        "candidate_retrievals": [
            _query_construction_retrieval(result) for result in candidate_results
        ],
        "retrieval": _query_construction_retrieval(merged),
        "new_trusted_chunk_ids": sorted(merged_ids - baseline_ids),
        "diagnostics": {
            "retrieval_calls": 1 + len(graph_candidates),
            "model_calls": 0,
            "token_cost": 0,
            "graph": {
                "readiness": "ready"
                if semantic is not None and graph_reason is None
                else "not_ready",
                "reason": graph_reason,
                "entities_inspected": len(semantic.entities) if semantic is not None else 0,
                "mentions_inspected": len(semantic.mentions) if semantic is not None else 0,
                "relations_inspected": len(semantic.relations) if semantic is not None else 0,
                "diagnostics_encountered": len(semantic.diagnostics) if semantic is not None else 0,
                "candidates_discovered": len(graph_candidates),
                "candidates_accepted": len(graph_candidates),
                "candidates_rejected": 0,
                "candidate_retrieval_failures": len(failures),
                "latency_ms": round((time.perf_counter() - graph_started) * 1000.0, 3),
            },
            "new_trusted_items": len(merged_ids - baseline_ids),
            "provider_failures": failures,
        },
    }


def graph_first_retrieval(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    *,
    mode: GraphFirstMode = "hybrid",
    source: str | None = None,
    k: int = 5,
    max_candidates: int = MAX_GRAPH_FIRST_CANDIDATES,
    expected_generation_id: str | None = None,
    policy: TrustPolicy | None = None,
    calibration: Calibration | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    _retrieve_trusted_fn: Callable[..., _Retrieval] = _retrieve_trusted,
    _store_graph_fn: Callable[..., ReasoningGraphProjection] = _store_graph,
    _cached_semantic_graph_fn: Callable[
        [PgVectorStore, str, Any, str | None], SemanticGraphProjection | None
    ] = _cached_semantic_graph,
    _combined_graph_policy_fingerprint_fn: Callable[..., str | None] = _combined_graph_policy_fingerprint,
    _validate_security_context_fn: Callable[..., None] = _validate_security_context,
) -> dict[str, object]:
    """Prepare bounded graph queries, retrieve the baseline, and then probe those queries."""
    _check_graph_first_arguments(mode, max_candidates, query)

    with _one_snapshot(store):

        generation = _reasoning_generation(store)
        if expected_generation_id is not None and expected_generation_id != generation.generation_id:
            return {
                "status": "refused",
                "mode": mode,
                "refusal_reason": "generation_mismatch",
                "generation": _query_construction_generation(generation),
                "diagnostics": {"retrieval_calls": 0, "graph": {"readiness": "not_checked"}},
            }

        _validate_security_context_fn(store, security_policy, access_context)

        graph_started, semantic, graph_reason = _graph_first_semantic(
            store,
            generation,
            security_policy,
            _store_graph_fn,
            _cached_semantic_graph_fn,
            _combined_graph_policy_fingerprint_fn,
        )

        def retrieve(candidate_query: str) -> TrustedResult:
            if security_policy is None and access_context is None:
                return _retrieve_trusted_fn(
                    store, embedder, candidate_query, source, k, calibration, policy
                ).result
            return _retrieve_trusted_fn(
                store,
                embedder,
                candidate_query,
                source,
                k,
                calibration,
                policy,
                security_policy=security_policy,
                access_context=access_context,
            ).result

        graph_candidates: tuple[GraphFirstCandidate, ...] = ()
        if semantic is not None and graph_reason is None:
            graph_candidates = build_graph_first_candidates(
                semantic, query, mode=mode, max_candidates=max_candidates
            )

        baseline = _with_store_identity(retrieve(query), store, generation)
        _same_generation(generation, baseline)

        candidate_results: list[TrustedResult] = []
        failures: list[str] = []
        for candidate in graph_candidates:
            try:
                result = _with_store_identity(retrieve(candidate.query), store, generation)
                _same_generation(generation, result)
                validate_expansion_binding(baseline, result)
                candidate_results.append(result)
            except Exception as exc:  # BROAD-CATCH: fail-open
                failures.append(type(exc).__name__)

        merged = merge_trusted_results(baseline, candidate_results, original_query=query)
        merged = _with_store_identity(merged, store, generation)
        return _graph_first_payload(
            mode,
            generation,
            baseline,
            graph_candidates,
            candidate_results,
            merged,
            semantic,
            graph_reason,
            failures,
            graph_started,
        )


__all__ = ["graph_first_retrieval"]
