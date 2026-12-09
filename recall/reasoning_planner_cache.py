"""Cache reasoning planner graph indexes by serving identity."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import threading

from recall.reasoning_graph import ReasoningGraphProjection
from recall.reasoning_planner_indexes import _build_indexes, _PlannerIndexes
from recall.reasoning_proposals import InferenceProposal


_PLANNER_INDEX_CACHE_LOCK = threading.Lock()
_PLANNER_INDEX_CACHE: OrderedDict[
    tuple[str, str, str, str, str, frozenset[str], tuple[tuple[object, ...], ...]], _PlannerIndexes
] = OrderedDict()
_PLANNER_INDEX_CACHE_MAX = 16


def _reset_planner_index_cache() -> None:
    with _PLANNER_INDEX_CACHE_LOCK:
        _PLANNER_INDEX_CACHE.clear()


def _planner_indexes(
    graph: ReasoningGraphProjection,
    proposals: Sequence[InferenceProposal],
    policy_scope: str | None,
    blocking_diagnostic_kinds: frozenset[str],
) -> _PlannerIndexes:
    """Return immutable planner indexes partitioned by the serving identity.

    ``graph_id`` is the reasoning graph fingerprint. The proposal identity tuple is an extra
    guard for callers that supply a non deterministic proposal provider directly to the planner.
    The normal MCP path gets deterministic proposals, so that tuple is stable and cheap to hash.
    """
    proposal_identity = tuple(
        (
            proposal.id,
            proposal.proposed_relation,
            proposal.subject_id,
            proposal.object_id,
            proposal.status,
            proposal.source_evidence_ids,
        )
        for proposal in proposals
    )
    key = (
        graph.tenant_id,
        graph.generation_id,
        graph.fingerprint,
        graph.pipeline_fingerprint or "legacy",
        policy_scope or "default",
        blocking_diagnostic_kinds,
        proposal_identity,
    )
    with _PLANNER_INDEX_CACHE_LOCK:
        cached = _PLANNER_INDEX_CACHE.get(key)
        if cached is not None:
            _PLANNER_INDEX_CACHE.move_to_end(key)
            return cached
    # Build outside the lock. The graph is immutable, and the second check below preserves
    # single-writer cache correctness without holding a process-wide lock during a full scan.
    indexes = _build_indexes(graph, proposals, blocking_diagnostic_kinds)
    with _PLANNER_INDEX_CACHE_LOCK:
        cached = _PLANNER_INDEX_CACHE.get(key)
        if cached is not None:
            _PLANNER_INDEX_CACHE.move_to_end(key)
            return cached
        while len(_PLANNER_INDEX_CACHE) >= _PLANNER_INDEX_CACHE_MAX:
            _PLANNER_INDEX_CACHE.popitem(last=False)
        _PLANNER_INDEX_CACHE[key] = indexes
        return indexes
