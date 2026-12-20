"""Public MCP reasoning response operations.

This module owns the response boundary for reasoning queries and audits: request validation,
budget construction, and the compatibility contract used by the server. The bounded execution
engine is :mod:`recall.application.reasoning_engine`.

``recall_mcp.service`` re-exports these functions at their historical import path. The imports
of :mod:`recall.application.reasoning_engine`, :mod:`recall.application.graph_projection` and
:mod:`recall.application.reasoning_admin` are deferred to the call, so loading this module does not load
them.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, get_args

from recall.answer_provider import OllamaAnswerProvider
from recall.calibration import Calibration
from recall.embeddings import Embedder
from recall.evidence import AnswerProfile
from recall.query_class import (
    GraphExpansionMode,
    GraphExpansionRequest,
    resolve_graph_expansion,
    route_query,
)
from recall.reasoning import ReasoningPolicy, ReasoningPolicyName, ReasoningResponse
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy
from recall.application.models import ReasoningAuditResult
from recall.application.reasoning_common import _in_one_snapshot, _one_snapshot

if TYPE_CHECKING:
    from recall.store import PgVectorStore


_REASONING_MODES: dict[str, ReasoningPolicyName] = {
    name: name for name in get_args(ReasoningPolicyName)
}
_GRAPH_EXPANSION_REQUESTS: dict[str, GraphExpansionRequest] = {
    name: name for name in get_args(GraphExpansionRequest)
}


def _reasoning_policy(mode: str, graph_expansion: GraphExpansionMode = "off") -> ReasoningPolicy:
    """Build the bounded policy for a public reasoning request."""
    name = _REASONING_MODES.get(mode)
    if name is None:
        raise ValueError(f"unknown reasoning mode: {mode!r}")
    return ReasoningPolicy(name=name, graph_expansion=graph_expansion)


def reasoning_query(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    *,
    source: str | None = None,
    k: int = 5,
    mode: str = "proposal_assisted",
    max_steps: int | None = None,
    max_graph_nodes: int | None = None,
    max_graph_entities: int | None = None,
    max_evidence_tokens: int = 2048,
    expand_retrieval: bool = False,
    graph_expansion: str = "auto",
    answer_provider: OllamaAnswerProvider | None = None,
    as_of: datetime | None = None,
    policy: TrustPolicy | None = None,
    calibration: Calibration | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    answer_profile: AnswerProfile = "dated",
) -> ReasoningResponse:
    """Run a bounded reasoning query with optional graph expansion.

    A trust policy that is not strict turns off the policy's requirement for certified evidence.

    Returns:
        The reasoning response. A `TrustRefusal` raised while the request is reasoned is not
        propagated: it is returned as an `abstained` response with `trust_state` `refused` and
        the refusal code as its `refusal_reason`.

    Raises:
        ValueError: if `graph_expansion` is not `auto`, `off` or `one_hop`, or if `mode` is not
            a known reasoning policy name; both are checked before the store is read.
    """
    requested = _GRAPH_EXPANSION_REQUESTS.get(graph_expansion)
    if requested is None:
        raise ValueError("graph_expansion must be auto, off, or one_hop")
    expansion = resolve_graph_expansion(query, requested)
    route = route_query(query)
    graph_budget = route.graph_budget
    budget = ReasoningBudget(
        max_steps=graph_budget.max_steps if max_steps is None else max_steps,
        max_graph_nodes=(
            graph_budget.max_graph_nodes if max_graph_nodes is None else max_graph_nodes
        ),
        max_evidence_tokens=max_evidence_tokens,
        max_graph_hops=1 if expansion == "one_hop" else 0,
        max_graph_entities=(
            graph_budget.max_graph_entities if max_graph_entities is None else max_graph_entities
        ),
    )
    reasoning_policy = _reasoning_policy(mode, expansion)
    reasoning_policy = replace(
        reasoning_policy,
        allow_retrieval_expansion=expand_retrieval,
    )
    if policy is not None and not policy.strict:
        reasoning_policy = replace(reasoning_policy, require_certified_evidence=False)

    # Kept lazy so the public boundary does not import the engine during module loading.
    from recall.application import reasoning_engine

    with _one_snapshot(store):
        return reasoning_engine._execute_reasoning_query(
            store,
            embedder,
            query,
            source=source,
            k=k,
            calibration=calibration,
            policy=policy,
            security_policy=security_policy,
            access_context=access_context,
            graph_expansion=expansion,
            expand_retrieval=expand_retrieval,
            answer_provider=answer_provider,
            reasoning_policy=reasoning_policy,
            budget=budget,
            as_of=as_of,
            answer_profile=answer_profile,
        )


@_in_one_snapshot
def reasoning_audit(
    store: PgVectorStore,
    embedder: Embedder,
    *,
    query: str = "reasoning audit sentinel",
    policy: TrustPolicy | None = None,
    calibration: Calibration | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> ReasoningAuditResult:
    """Run the bounded reasoning integration audit without exposing corpus content."""
    from recall.application import graph_projection, reasoning_admin

    projection = graph_projection.reasoning_projection(
        store,
        include_text=False,
        security_policy=security_policy,
        access_context=access_context,
    )
    proposals = reasoning_admin.reasoning_proposals(
        store,
        security_policy=security_policy,
        access_context=access_context,
    )
    response = reasoning_query(
        store,
        embedder,
        query,
        mode="proposal_assisted",
        max_steps=4,
        policy=policy,
        calibration=calibration,
        security_policy=security_policy,
        access_context=access_context,
    )
    refusal_reasons = sorted(
        {
            reason
            for reason in [
                response.refusal_reason,
                response.trusted_evidence.failure_code,
            ]
            if reason
        }
    )
    return ReasoningAuditResult(
        tenant_id=projection.tenant_id,
        generation_id=projection.generation_id,
        trust_state=response.trust_state,
        proposal_count=proposals.proposal_count,
        review_count=proposals.review_count,
        diagnostic_count=projection.diagnostic_count,
        refusal_reasons=refusal_reasons,
        checks={
            "tenant_scoped": response.tenant_id == store.tenant,
            "generation_identity_present": bool(response.generation_id),
            "trust_metadata_present": bool(response.trust_state and response.calibration_status),
            "trace_metadata_present": response.reasoning_trace is not None,
            "development_mode_explicit": (
                (policy is not None and not policy.strict) or response.trust_state == "trusted"
            ),
        },
    )


__all__ = ["reasoning_audit", "reasoning_query"]
