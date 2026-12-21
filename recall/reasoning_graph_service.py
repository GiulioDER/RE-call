"""Execution boundary for optional semantic graph expansion."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from recall.reasoning_contracts import SemanticGraphExpansionResult
from recall.reasoning_expansion import validate_expansion_binding
from recall.reasoning_proposals import ProviderFailure
from recall.types import TrustedResult

if TYPE_CHECKING:
    from recall.reasoning_contracts import ReasoningRequest


def run_graph_expansion(
    request: ReasoningRequest,
    retrieval: TrustedResult,
    *,
    provider: Callable[[ReasoningRequest, TrustedResult], SemanticGraphExpansionResult] | None,
    validate_retrieval_binding: Callable[[ReasoningRequest, TrustedResult], None],
) -> tuple[
    TrustedResult,
    SemanticGraphExpansionResult | None,
    ProviderFailure | None,
    str | None,
]:
    """Execute one optional graph expansion and preserve the validated seed on refusal.

    Returns ``(retrieval, expansion, provider_failure, refusal_reason)``. Provider exceptions,
    invalid return values, and binding failures become explicit provider failures instead of
    escaping the reasoning boundary.
    """
    if request.policy.graph_expansion != "one_hop":
        return retrieval, None, None, None
    if provider is None:
        return (
            retrieval,
            SemanticGraphExpansionResult(retrieval=retrieval, readiness="GRAPH_NOT_READY"),
            None,
            "GRAPH_NOT_READY",
        )

    graph_failure: ProviderFailure | None = None
    try:
        graph_expansion = provider(request, retrieval)
    except TimeoutError as exc:
        graph_expansion = SemanticGraphExpansionResult(
            retrieval=retrieval,
            readiness="GRAPH_PROVIDER_TIMEOUT",
        )
        graph_failure = ProviderFailure(
            kind="timeout",
            provider_id="semantic-graph",
            model_id="deterministic",
            provider_revision="v1",
            message=type(exc).__name__,
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        graph_expansion = SemanticGraphExpansionResult(
            retrieval=retrieval,
            readiness="GRAPH_PROVIDER_ERROR",
        )
        graph_failure = ProviderFailure(
            kind="provider_error",
            provider_id="semantic-graph",
            model_id="deterministic",
            provider_revision="v1",
            message=type(exc).__name__,
        )

    if not isinstance(graph_expansion, SemanticGraphExpansionResult):
        graph_expansion = SemanticGraphExpansionResult(
            retrieval=retrieval,
            readiness="GRAPH_PROVIDER_ERROR",
        )
        graph_failure = ProviderFailure(
            kind="provider_error",
            provider_id="semantic-graph",
            model_id="deterministic",
            provider_revision="v1",
            message="TypeError",
        )
    if graph_expansion.readiness == "ready":
        try:
            validate_retrieval_binding(request, graph_expansion.retrieval)
            # The request check skips every field the request leaves unset, which is the
            # default, so the expansion is also bound to the seed it expanded.
            validate_expansion_binding(retrieval, graph_expansion.retrieval)
        except ValueError as exc:
            # A provider returning evidence bound to another tenant, generation, or corpus is a
            # misbehaving provider, not a caller error. Keep the validated seed retrieval.
            graph_expansion = SemanticGraphExpansionResult(
                retrieval=retrieval,
                readiness="GRAPH_PROVIDER_ERROR",
            )
            graph_failure = ProviderFailure(
                kind="provider_error",
                provider_id="semantic-graph",
                model_id="deterministic",
                provider_revision="v1",
                message=type(exc).__name__,
            )
    if graph_expansion.readiness != "ready":
        return retrieval, graph_expansion, graph_failure, graph_expansion.readiness
    return graph_expansion.retrieval, graph_expansion, graph_failure, None


__all__ = ["SemanticGraphExpansionResult", "run_graph_expansion"]
