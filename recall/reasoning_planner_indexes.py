"""Graph indexes, lineage, and the bounded index cache used by the reasoning planner."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from recall.frontmatter import supersedes_key
from recall.reasoning_graph import ReasoningGraphNode, ReasoningGraphProjection
from recall.reasoning_proposals import InferenceProposal
from recall.supersession import ReferenceIndex, SupersessionGraph

#: Diagnostic kinds that make a node too ambiguous to accept as evidence.
_BLOCKING_DIAGNOSTIC_KINDS = frozenset(
    {
        "unresolved_reference",
        "ambiguous_reference",
        "cycle",
        "duplicate_entity_candidate",
        "malformed_metadata",
    }
)


@dataclass(frozen=True)
class _PlannerIndexes:
    chunks_by_retrieval_identity: Mapping[tuple[str, str, str | None], tuple[ReasoningGraphNode, ...]]
    chunk_nodes_by_file: Mapping[str, tuple[ReasoningGraphNode, ...]]
    chunk_nodes_by_source: Mapping[str, tuple[ReasoningGraphNode, ...]]
    source_node_ids_by_file: Mapping[str, tuple[str, ...]]
    evidence_node_ids: frozenset[str]
    authored_pairs: frozenset[tuple[str, str]]
    authored_edges_by_file: Mapping[str, tuple[int, ...]]
    cycle_files_by_diagnostic_id: Mapping[str, frozenset[str]]
    proposals_by_file: Mapping[str, tuple[InferenceProposal, ...]]
    contradiction_proposals_by_evidence: Mapping[str, tuple[InferenceProposal, ...]]
    blocking_diagnostic_node_ids: frozenset[str]
    blocking_diagnostic_references: frozenset[str]
    blocking_cycle_files: frozenset[str]
    #: The authored supersession edges as the shared resolver reads them, with each successor's
    #: window, so the planner follows a node to what hides it exactly as the trust gate does.
    lineage: SupersessionGraph = field(default_factory=SupersessionGraph)


def _lineage(graph: ReasoningGraphProjection) -> SupersessionGraph:
    """The graph's authored `supersedes` edges as a `SupersessionGraph`, windows included."""
    candidates: dict[str, list[tuple[str, datetime | None]]] = {}
    windows: dict[str, tuple[datetime | None, datetime | None]] = {}
    for edge in graph.authored_edges:
        if edge.kind != "authored_supersedes" or edge.to_file is None:
            continue
        candidates.setdefault(edge.from_file, []).append((edge.to_file, edge.asserted_at))
        start, end = edge.valid_from, edge.valid_until
        # A reversed pair without a known-empty marker is a malformed window (CODE-006).
        if (start is not None or end is not None) and not (
            start is not None and end is not None and start > end
            and edge.metadata.get("empty_validity_window") is not True
        ):
            windows[edge.to_file] = (start, end)
    edges = {target: max(f for f, _when in claims) for target, claims in candidates.items()}
    references = ReferenceIndex(
        (node.file, node.source) for node in graph.nodes if node.file is not None
    )
    return SupersessionGraph(edges=edges, candidates=candidates, windows=windows, collided=references.collided)


_PLANNER_INDEX_CACHE_LOCK = threading.Lock()


_PLANNER_INDEX_CACHE: OrderedDict[
    tuple[str, str, str, str, str, tuple[tuple[object, ...], ...]], _PlannerIndexes
] = OrderedDict()


_PLANNER_INDEX_CACHE_MAX = 16


def _reset_planner_index_cache() -> None:
    with _PLANNER_INDEX_CACHE_LOCK:
        _PLANNER_INDEX_CACHE.clear()


def _planner_indexes(
    graph: ReasoningGraphProjection,
    proposals: Sequence[InferenceProposal],
    policy_scope: str | None,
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
        proposal_identity,
    )
    with _PLANNER_INDEX_CACHE_LOCK:
        cached = _PLANNER_INDEX_CACHE.get(key)
        if cached is not None:
            _PLANNER_INDEX_CACHE.move_to_end(key)
            return cached
    # Build outside the lock. The graph is immutable, and the second check below preserves
    # single-writer cache correctness without holding a process-wide lock during a full scan.
    indexes = _build_indexes(graph, proposals)
    with _PLANNER_INDEX_CACHE_LOCK:
        cached = _PLANNER_INDEX_CACHE.get(key)
        if cached is not None:
            _PLANNER_INDEX_CACHE.move_to_end(key)
            return cached
        while len(_PLANNER_INDEX_CACHE) >= _PLANNER_INDEX_CACHE_MAX:
            _PLANNER_INDEX_CACHE.popitem(last=False)
        _PLANNER_INDEX_CACHE[key] = indexes
        return indexes


def _build_indexes(
    graph: ReasoningGraphProjection, proposals: Sequence[InferenceProposal]
) -> _PlannerIndexes:
    lineage = _lineage(graph)
    mutable_chunks_by_file: dict[str, list[ReasoningGraphNode]] = {}
    mutable_chunks_by_source: dict[str, list[ReasoningGraphNode]] = {}
    mutable_source_node_ids_by_file: dict[str, list[str]] = {}
    for node in graph.nodes:
        if node.kind == "chunk":
            if node.file is not None:
                mutable_chunks_by_file.setdefault(lineage.key(node.file, node.source), []).append(node)
            mutable_chunks_by_source.setdefault(node.source, []).append(node)
        elif node.kind == "source" and node.file is not None:
            mutable_source_node_ids_by_file.setdefault(lineage.key(node.file, node.source), []).append(node.id)

    authored_edges_by_file: dict[str, list[int]] = {}
    authored_pairs: set[tuple[str, str]] = set()
    for index, edge in enumerate(graph.authored_edges):
        if edge.from_file is not None:
            authored_edges_by_file.setdefault(edge.from_file, []).append(index)
        if edge.to_file is not None:
            authored_edges_by_file.setdefault(edge.to_file, []).append(index)
        if edge.from_file is not None and edge.to_file is not None:
            authored_pairs.add((edge.from_file, edge.to_file))
    cycle_files_by_diagnostic_id: dict[str, frozenset[str]] = {}
    edge_by_id = {edge.id: edge for edge in graph.authored_edges}
    for diagnostic in graph.diagnostics:
        if diagnostic.kind != "cycle":
            continue
        files: set[str] = set()
        for edge_id in diagnostic.edge_ids:
            cycle_edge = edge_by_id.get(edge_id)
            if cycle_edge is None:
                continue
            if cycle_edge.from_file is not None:
                files.add(cycle_edge.from_file)
            if cycle_edge.to_file is not None:
                files.add(cycle_edge.to_file)
        cycle_files_by_diagnostic_id[diagnostic.id] = frozenset(files)

    blocking_node_ids: set[str] = set()
    blocking_references: set[str] = set()
    blocking_cycle_files: set[str] = set()
    for diagnostic in graph.diagnostics:
        if diagnostic.kind not in _BLOCKING_DIAGNOSTIC_KINDS:
            continue
        blocking_node_ids.update(diagnostic.node_ids)
        if diagnostic.reference is not None:
            blocking_references.add(diagnostic.reference)
        if diagnostic.kind == "cycle":
            blocking_cycle_files.update(
                cycle_files_by_diagnostic_id.get(diagnostic.id, frozenset())
            )

    proposals_by_file: dict[str, list[InferenceProposal]] = {}
    contradiction_by_evidence: dict[str, list[InferenceProposal]] = {}
    for proposal in proposals:
        if proposal.status == "rejected":
            continue
        proposals_by_file.setdefault(proposal.subject_id, []).append(proposal)
        proposals_by_file.setdefault(proposal.object_id, []).append(proposal)
        if proposal.proposed_relation == "contradicts":
            for evidence_id in proposal.source_evidence_ids:
                contradiction_by_evidence.setdefault(evidence_id, []).append(proposal)

    return _PlannerIndexes(
        chunks_by_retrieval_identity={
            key: tuple(nodes)
            for key, nodes in _nodes_by_retrieval_identity(graph).items()
        },
        chunk_nodes_by_file={
            file: tuple(sorted(nodes, key=lambda item: item.id))
            for file, nodes in mutable_chunks_by_file.items()
        },
        chunk_nodes_by_source={
            source: tuple(sorted(nodes, key=lambda item: item.id))
            for source, nodes in mutable_chunks_by_source.items()
        },
        source_node_ids_by_file={
            file: tuple(sorted(node_ids))
            for file, node_ids in mutable_source_node_ids_by_file.items()
        },
        evidence_node_ids=frozenset(node.id for node in graph.nodes),
        authored_pairs=frozenset(authored_pairs),
        authored_edges_by_file={
            file: tuple(indices) for file, indices in authored_edges_by_file.items()
        },
        cycle_files_by_diagnostic_id=cycle_files_by_diagnostic_id,
        proposals_by_file={
            file: tuple(proposals_for_file)
            for file, proposals_for_file in proposals_by_file.items()
        },
        contradiction_proposals_by_evidence={
            evidence_id: tuple(proposals_for_evidence)
            for evidence_id, proposals_for_evidence in contradiction_by_evidence.items()
        },
        blocking_diagnostic_node_ids=frozenset(blocking_node_ids),
        blocking_diagnostic_references=frozenset(blocking_references),
        blocking_cycle_files=frozenset(blocking_cycle_files),
        lineage=lineage,
    )


def _nodes_by_retrieval_identity(
    graph: ReasoningGraphProjection,
) -> dict[tuple[str, str, str | None], list[ReasoningGraphNode]]:
    nodes: dict[tuple[str, str, str | None], list[ReasoningGraphNode]] = {}
    for node in graph.nodes:
        if node.kind == "chunk" and node.chunk_id is not None:
            nodes.setdefault((node.chunk_id, node.source, node.file), []).append(node)
    return nodes


def _adjacent_proposals(
    indexes: _PlannerIndexes, files: Sequence[str]
) -> tuple[InferenceProposal, ...]:
    proposals: dict[str, InferenceProposal] = {}
    for file in files:
        for proposal in indexes.proposals_by_file.get(file, ()):
            proposals.setdefault(proposal.id, proposal)
    return tuple(proposals.values())


def _adjacent_contradictions(
    indexes: _PlannerIndexes, evidence_ids: Sequence[str]
) -> tuple[InferenceProposal, ...]:
    proposals: dict[str, InferenceProposal] = {}
    for evidence_id in evidence_ids:
        for proposal in indexes.contradiction_proposals_by_evidence.get(evidence_id, ()):
            proposals.setdefault(proposal.id, proposal)
    return tuple(proposals.values())


def _diagnostic_blocks_node(node: ReasoningGraphNode, indexes: _PlannerIndexes) -> bool:
    # Pure set lookups against unions precomputed in _build_indexes: scanning every diagnostic
    # per candidate, and recomputing supersedes_key inside that scan, was the planner hot path.
    if node.id in indexes.blocking_diagnostic_node_ids:
        return True
    if node.file is None:
        return False
    key = indexes.lineage.key(node.file, node.source)
    return (
        key in indexes.blocking_diagnostic_references
        or supersedes_key(node.file) in indexes.blocking_diagnostic_references
        or key in indexes.blocking_cycle_files
    )
