"""Execution boundary for bounded model assisted retrieval expansion.

This module owns expansion provider calls and their fail open result shaping.  It deliberately
does not import the public reasoning module at runtime.  The request type is a protocol input to
the expansion ports, while request validation remains injected by the reasoning entry point.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from recall.evidence import EvidenceBundle, build_evidence_bundle
from recall.reasoning_expansion import (
    ExpansionProposal,
    ExpansionReport,
    ExpansionRequest,
    ReasoningExpansionProvider,
    ReasoningExpansionRetriever,
    RetrievalExpansionTrace,
    evidence_payload,
    merge_trusted_results,
    validate_expansion_binding,
)
from recall.reasoning_proposals import ProviderFailure, ProviderFailureKind
from recall.types import TrustedResult

if TYPE_CHECKING:
    from recall.reasoning import ReasoningRequest


def expansion_failure(
    message: str, kind: ProviderFailureKind = "provider_error"
) -> ProviderFailure:
    """Build the expansion phase's in band failure record."""
    return ProviderFailure(
        kind=kind,
        provider_id="recall.reasoning",
        model_id="unknown",
        provider_revision="unknown",
        message=message,
    )


def expansion_unavailable(
    retrieval: TrustedResult, bundle: EvidenceBundle, reason: str
) -> tuple[
    TrustedResult,
    EvidenceBundle,
    RetrievalExpansionTrace,
    tuple[ProviderFailure, ...],
    int,
]:
    """Return the untouched baseline when an expansion port is missing."""
    return (
        retrieval,
        bundle,
        RetrievalExpansionTrace(attempted=False, rounds=0, fallback_reason=reason),
        (expansion_failure(reason),),
        0,
    )


_ExpansionOutcome = tuple[
    TrustedResult,
    EvidenceBundle,
    RetrievalExpansionTrace,
    tuple[ProviderFailure, ...],
    int,
]


def run_model_expansion(
    request: ReasoningRequest,
    retrieval: TrustedResult,
    bundle: EvidenceBundle,
    *,
    retriever: ReasoningExpansionRetriever,
    provider: ReasoningExpansionProvider,
    initial_retrieval: TrustedResult,
    initial_bundle: EvidenceBundle,
    initial_ids: set[str],
    depth_result: TrustedResult | None,
    depth_proposal: ExpansionProposal | None,
    depth_accepted: tuple[str, ...],
    executed_queries: list[str],
    rounds_executed: int,
    validate_retrieval_binding: Callable[[ReasoningRequest, TrustedResult], None],
    validation_error: Callable[[str], Exception],
) -> _ExpansionOutcome:
    """Run model expansion after deterministic depth expansion.

    Returns ``(retrieval, evidence_bundle, trace, provider_failures, calls)``. On provider,
    cardinality, validation, or binding failure, the first two elements remain the initial baseline.
    ``calls`` includes a failed provider call.
    """
    report = _checked_report(
        provider,
        _expansion_request(request, retrieval),
        initial_retrieval=initial_retrieval,
        initial_bundle=initial_bundle,
        executed_queries=executed_queries,
        rounds_executed=rounds_executed,
    )
    if not isinstance(report, ExpansionReport):
        return report

    proposals = tuple(
        proposal
        for proposal in report.proposals
        if not (depth_result is not None and proposal.mode == "depth")
    )
    if proposals:
        rounds_executed += 1
    expanded_results, failure = _retrieve_proposals(
        request,
        retrieval,
        proposals,
        retriever=retriever,
        initial_retrieval=initial_retrieval,
        executed_queries=executed_queries,
        validate_retrieval_binding=validate_retrieval_binding,
        validation_error=validation_error,
    )
    if failure is not None:
        return (
            initial_retrieval,
            initial_bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                proposals=report.proposals,
                executed_queries=tuple(executed_queries),
                fallback_reason="expanded_retrieval_failure",
            ),
            (failure,),
            1,
        )
    return _expansion_outcome(
        request,
        retrieval,
        bundle,
        report=report,
        expanded_results=expanded_results,
        initial_retrieval=initial_retrieval,
        initial_bundle=initial_bundle,
        initial_ids=initial_ids,
        depth_result=depth_result,
        depth_proposal=depth_proposal,
        depth_accepted=depth_accepted,
        executed_queries=executed_queries,
        rounds_executed=rounds_executed,
    )


def _expansion_request(request: ReasoningRequest, retrieval: TrustedResult) -> ExpansionRequest:
    gap_reason = (
        (retrieval.reason or "retrieval_gap")
        if retrieval.gap_warning or retrieval.abstained
        else "assess_evidence_completeness"
    )
    return ExpansionRequest(
        query=request.query,
        tenant_id=request.tenant_id,
        generation_id=request.generation.generation_id,
        evidence=evidence_payload(retrieval),
        gap_reason=gap_reason,
    )


def _checked_report(
    provider: ReasoningExpansionProvider,
    expansion_request: ExpansionRequest,
    *,
    initial_retrieval: TrustedResult,
    initial_bundle: EvidenceBundle,
    executed_queries: list[str],
    rounds_executed: int,
) -> ExpansionReport | _ExpansionOutcome:
    """The provider's report, or the baseline outcome when the call or its report fails."""
    try:
        report = provider(expansion_request)
        if not isinstance(report, ExpansionReport):
            raise TypeError("expansion provider returned a non ExpansionReport value")
    except Exception as exc:  # BROAD-CATCH: fail-open
        return (
            initial_retrieval,
            initial_bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                executed_queries=tuple(executed_queries),
                fallback_reason="provider_failure",
            ),
            (expansion_failure(type(exc).__name__),),
            1,
        )

    failures = tuple(report.provider_failures)
    if failures:
        return (
            initial_retrieval,
            initial_bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                proposals=report.proposals,
                executed_queries=tuple(executed_queries),
                fallback_reason="provider_failure",
            ),
            failures,
            1,
        )
    if len(report.proposals) > expansion_request.max_queries:
        return (
            initial_retrieval,
            initial_bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                fallback_reason="wrong_cardinality",
            ),
            (
                expansion_failure(
                    "too_many_expansion_queries", kind="wrong_cardinality"
                ),
            ),
            1,
        )
    return report


def _retrieve_proposals(
    request: ReasoningRequest,
    retrieval: TrustedResult,
    proposals: tuple[ExpansionProposal, ...],
    *,
    retriever: ReasoningExpansionRetriever,
    initial_retrieval: TrustedResult,
    executed_queries: list[str],
    validate_retrieval_binding: Callable[[ReasoningRequest, TrustedResult], None],
    validation_error: Callable[[str], Exception],
) -> tuple[list[TrustedResult], ProviderFailure | None]:
    """Retrieve each proposal in order; the first that fails stops the round with its failure."""
    expanded_results: list[TrustedResult] = []
    for proposal in proposals:
        try:
            expanded = retriever(request, proposal, retrieval)
            validate_retrieval_binding(request, expanded)
            validate_expansion_binding(initial_retrieval, expanded)
            if request.policy.require_certified_evidence and expanded.trust_state != "trusted":
                raise validation_error("expanded retrieval is not certified")
        except Exception as exc:  # BROAD-CATCH: fail-open
            return expanded_results, expansion_failure(type(exc).__name__)
        expanded_results.append(expanded)
        executed_queries.append(proposal.query)
    return expanded_results, None


def _expansion_outcome(
    request: ReasoningRequest,
    retrieval: TrustedResult,
    bundle: EvidenceBundle,
    *,
    report: ExpansionReport,
    expanded_results: list[TrustedResult],
    initial_retrieval: TrustedResult,
    initial_bundle: EvidenceBundle,
    initial_ids: set[str],
    depth_result: TrustedResult | None,
    depth_proposal: ExpansionProposal | None,
    depth_accepted: tuple[str, ...],
    executed_queries: list[str],
    rounds_executed: int,
) -> _ExpansionOutcome:
    """Merge what the model round retrieved, or keep the depth or initial evidence."""
    if not expanded_results and depth_result is not None:
        return (
            retrieval,
            bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                proposals=(depth_proposal,) + report.proposals
                if depth_proposal is not None
                else report.proposals,
                executed_queries=tuple(executed_queries),
                accepted_chunk_ids=depth_accepted,
                fallback_reason="no_expansion_proposal",
            ),
            (),
            1,
        )
    if not expanded_results:
        return (
            initial_retrieval,
            initial_bundle,
            RetrievalExpansionTrace(
                attempted=True,
                rounds=rounds_executed,
                proposals=report.proposals,
                executed_queries=tuple(executed_queries),
                fallback_reason="no_expansion_proposal",
            ),
            (),
            1,
        )

    merged = merge_trusted_results(retrieval, expanded_results, original_query=request.query)
    merged_bundle = build_evidence_bundle(merged, request.evidence_policy)
    accepted = tuple(
        hit.chunk.id
        for result in expanded_results
        for hit in result.hits
        if hit.verdict == "ok" and hit.chunk.id not in initial_ids
    )
    return (
        merged,
        merged_bundle,
        RetrievalExpansionTrace(
            attempted=True,
            rounds=rounds_executed,
            proposals=(depth_proposal,) + report.proposals
            if depth_proposal is not None
            else report.proposals,
            executed_queries=tuple(executed_queries),
            accepted_chunk_ids=accepted,
        ),
        (),
        1,
    )


__all__ = ["expansion_failure", "expansion_unavailable", "run_model_expansion"]
