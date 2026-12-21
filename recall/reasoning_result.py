"""Build reasoning results and record diagnostics at the response boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import time
from typing import TYPE_CHECKING

from recall.errors import RecallError
from recall.evidence import EvidenceBundle
from recall.observability import METRICS
from recall.provider_metadata import ProviderMetadata
from recall.reasoning_contracts import SemanticGraphExpansionResult
from recall.reasoning_expansion import RetrievalExpansionTrace
from recall.reasoning_planner import ReasoningBudgetUsage, ReasoningPlan
from recall.reasoning_proposals import InferenceProposal, ProviderFailure
from recall.reasoning_response import (
    Citation,
    Contradiction,
    ReasoningDiagnostics,
    ReasoningOutcome,
    ReasoningResponse,
)
from recall.types import TrustedResult

if TYPE_CHECKING:
    from recall.reasoning_contracts import ReasoningRequest


REASONING_API_VERSION = 1


class ReasoningValidationError(ValueError, RecallError):
    """The reasoning request crossed a trust, tenant, generation, or provider boundary."""


def _budget_used(
    plan: "ReasoningPlan | None", generator_invoked: bool, expansion_model_calls: int = 0
) -> ReasoningBudgetUsage | None:
    """Budget counters for the response, INCLUDING the answer call.

    `plan.budget_used.model_calls` counts only what the PLANNER spent, which is retrieval
    expansion. The answer provider is invoked after planning, so a run that called a paid hosted
    model reported `model_calls: 0` — a spend that happened and was recorded nowhere. An
    unbounded spend that reports itself is recoverable; an unreported one is not.

    `generator_invoked` is exactly the fact needed, and every exit of `reason` already routes
    through `_response` carrying it, so this cannot drift out of step with the call.
    Retrieval expansion without a planner (`evidence_assembly` with `expand_retrieval`) is
    counted from `expansion_model_calls`; with a planner it is already in `plan.budget_used`.
    """
    existing = plan.budget_used if plan is not None else None
    if existing is None and expansion_model_calls:
        existing = ReasoningBudgetUsage(
            steps=0,
            graph_nodes=0,
            model_calls=expansion_model_calls,
            evidence_tokens=0,
            wall_time_ms=0,
        )
    if not generator_invoked:
        return existing
    if existing is None:
        # A policy that answers without planning (`evidence_assembly`) produces no usage record
        # at all, so there was nowhere for the spend to be reported. Synthesise one rather than
        # returning None: zeros are ACCURATE for a run with no planner, and "no record" is
        # indistinguishable from "no spend" precisely where a paid call just happened.
        return ReasoningBudgetUsage(
            steps=0, graph_nodes=0, model_calls=1, evidence_tokens=0, wall_time_ms=0
        )
    return replace(existing, model_calls=existing.model_calls + 1)


def _response(
    *,
    request: ReasoningRequest,
    retrieval: TrustedResult | None,
    bundle: EvidenceBundle,
    outcome: ReasoningOutcome,
    answer: str | None,
    proposals: Sequence[InferenceProposal],
    provider_failures: Sequence[ProviderFailure] = (),
    plan: ReasoningPlan | None,
    started: float,
    clarification_request: str | None = None,
    citations: Sequence[str] = (),
    refusal_reason: str | None = None,
    generator_invoked: bool,
    citations_normalized: bool,
    graph_expansion: SemanticGraphExpansionResult | None = None,
    expansion_trace: RetrievalExpansionTrace | None = None,
    premise_correction: str | None = None,
    premise_notice: Sequence[str] = (),
    premise_citations_from_notice: bool = False,
) -> ReasoningResponse:
    """Assemble the response and record its metrics.

    Every exit of :func:`reason` goes through here, so metrics recording is structural rather
    than a call each return site must remember.
    """
    cited = _citations(bundle, citations)
    performance = request._context.performance
    if performance is not None:
        total_server_ms = (time.perf_counter() - started) * 1000.0
        performance.set_span("total_server_ms", total_server_ms)
        performance.set("total_server_ms", total_server_ms)
        performance_snapshot = performance.snapshot()
    else:
        performance_snapshot = {}
    contradictions = tuple(
        Contradiction(
            proposal_id=proposal.id,
            subject_id=proposal.subject_id,
            object_id=proposal.object_id,
            evidence_ids=proposal.source_evidence_ids,
            explanation=proposal.explanation,
        )
        for proposal in proposals
        if proposal.proposed_relation == "contradicts"
    )
    response = ReasoningResponse(
        schema_version=REASONING_API_VERSION,
        outcome=outcome,
        answer=answer,
        clarification_request=clarification_request,
        trusted_evidence=bundle,
        inference_proposals=tuple(proposals),
        provider_failures=tuple(provider_failures),
        reasoning_trace=plan.trace if plan is not None else None,
        contradictions=contradictions,
        unsupported_gaps=plan.trace.unresolved_gaps if plan is not None else (),
        citations=cited,
        calibration_id=retrieval.calibration_id if retrieval is not None else None,
        calibration_status=retrieval.calibration_status if retrieval is not None else "missing",
        tenant_id=retrieval.tenant_id if retrieval is not None else request.tenant_id,
        generation_id=retrieval.generation_id if retrieval is not None else request.generation_id,
        pipeline_fingerprint=retrieval.pipeline_fingerprint if retrieval is not None else None,
        corpus_fingerprint=retrieval.corpus_fingerprint if retrieval is not None else None,
        query_set_digest=retrieval.query_set_digest if retrieval is not None else None,
        trust_state=bundle.trust_state,
        refusal_reason=refusal_reason,
        diagnostics=ReasoningDiagnostics(
            latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
            budget=request.budget,
            budget_used=_budget_used(
                plan, generator_invoked, request._context.expansion_model_calls
            ),
            retrieval_stage_ms=bundle_stage_ms(retrieval),
            generator_invoked=generator_invoked,
            citations_normalized=citations_normalized,
            retrieval_expansion=expansion_trace,
            provider_failures=tuple(provider_failures),
            provider_metadata=_provider_metadata(request),
            graph_expansion_mode=request.policy.graph_expansion,
            graph_readiness=(graph_expansion.readiness if graph_expansion else "not_requested"),
            graph_entities_inspected=(graph_expansion.entities_inspected if graph_expansion else 0),
            graph_relations_inspected=(graph_expansion.relations_inspected if graph_expansion else 0),
            graph_candidates_discovered=(graph_expansion.candidates_discovered if graph_expansion else 0),
            graph_candidates_rejected=(graph_expansion.candidates_rejected if graph_expansion else 0),
            graph_relation_seed_activations=(
                dict(graph_expansion.relation_seed_activations) if graph_expansion else {}
            ),
            graph_relation_candidates_accepted=(
                dict(graph_expansion.relation_candidates_accepted) if graph_expansion else {}
            ),
            graph_relation_new_trusted_evidence=(
                dict(graph_expansion.relation_new_trusted_evidence) if graph_expansion else {}
            ),
            graph_diagnostics_encountered=(graph_expansion.diagnostics_encountered if graph_expansion else 0),
            graph_expansion_latency_ms=(graph_expansion.latency_ms if graph_expansion else 0.0),
            graph_admission_rejections=(
                dict(graph_expansion.admission_rejections) if graph_expansion else {}
            ),
            graph_expansion_refusals=(
                dict(graph_expansion.expansion_refusals) if graph_expansion else {}
            ),
            graph_gate_reason=(graph_expansion.gate_reason if graph_expansion else None),
            graph_policy_fingerprint=(
                graph_expansion.policy_fingerprint if graph_expansion else None
            ),
            performance=performance_snapshot,
            answer_profile=request.answer_profile,
            premise_notice=tuple(premise_notice),
            premise_citations_from_notice=premise_citations_from_notice,
        ),
        premise_correction=premise_correction,
    )
    _record_reasoning_metrics(response)
    return response


def _provider_metadata(request: ReasoningRequest) -> tuple[ProviderMetadata, ...]:
    values: list[ProviderMetadata] = []
    for provider in (
        request.providers.expansion_provider,
        request.providers.proposal_provider,
        request.providers.answer_provider,
    ):
        if provider is None:
            continue
        metadata = getattr(provider, "provider_metadata", None)
        if callable(metadata):
            values.append(metadata())
    return tuple(values)


def _record_reasoning_metrics(response: ReasoningResponse) -> None:
    METRICS.increment(
        "recall_reasoning_outcome_total",
        outcome=response.outcome,
        trust_state=response.trust_state,
        refusal_reason=response.refusal_reason or "none",
    )
    METRICS.observe("recall_reasoning_latency_ms", float(response.diagnostics.latency_ms))
    if response.inference_proposals:
        METRICS.increment("recall_reasoning_proposals_total", len(response.inference_proposals))
    if response.outcome == "needs_review":
        METRICS.increment(
            "recall_reasoning_review_total", reason=response.refusal_reason or "unknown"
        )
    if response.refusal_reason == "budget_exhausted":
        METRICS.increment("recall_reasoning_budget_exhausted_total")
    for failure in response.provider_failures:
        METRICS.increment(
            "recall_reasoning_provider_failure_total",
            kind=failure.kind,
            provider_id=failure.provider_id,
            model_id=failure.model_id,
        )


def bundle_stage_ms(retrieval: TrustedResult | None) -> Mapping[str, float]:
    if retrieval is None:
        return {}
    return retrieval.diagnostics.stage_ms


def _citations(bundle: EvidenceBundle, citation_ids: Sequence[str]) -> tuple[Citation, ...]:
    items = {item.chunk_id: item for item in bundle.items}
    citations: list[Citation] = []
    for chunk_id in citation_ids:
        item = items.get(chunk_id)
        if item is None:
            raise ReasoningValidationError(f"citation {chunk_id} is not trusted retrieved evidence")
        citations.append(Citation(chunk_id=item.chunk_id, source=item.source, ordinal=item.ordinal))
    return tuple(citations)


def _empty_bundle(request: ReasoningRequest) -> EvidenceBundle:
    generation = request.generation
    return EvidenceBundle(
        query=request.query,
        decision="abstain",
        reason_code="needs_clarification",
        decision_state="no_supporting_evidence",
        calibrated=False,
        stale=False,
        embedding_profile="unknown",
        retrieval_profile="unknown",
        index_generation=generation.generation_id or "unknown",
        items=(),
        # No retrieval ran and no trust evaluation happened, so the dataclass default of
        # "trusted" would be a false claim: the gate refused this request before evaluating it.
        trust_state="refused",
    )
