"""Immutable reasoning graph records and their content fingerprint."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from typing import Any, Literal

from recall._frozen import freeze_value as _freeze_projection_value
from recall.identity_json import canonical_sha256
from recall.index_graph import SemanticGraphProjection
from recall.types import AtomicFact

GRAPH_SCHEMA_VERSION = 2

GraphNodeKind = Literal["chunk", "source"]
GraphEdgeKind = Literal[
    "authored_supersedes",
    "authored_depends_on",
    "inferred_candidate_supersedes",
]
GraphDiagnosticKind = Literal[
    "unresolved_reference",
    "ambiguous_reference",
    "cycle",
    "conflicting_authored_claim",
    "orphaned_node",
    "duplicate_entity_candidate",
    "malformed_metadata",
    "dependency_unresolved",
    "dependency_cycle",
    "dependency_malformed",
]


@dataclass(frozen=True)
class ReasoningGraphNode:
    id: str
    kind: GraphNodeKind
    tenant_id: str
    generation_id: str
    source: str
    chunk_id: str | None = None
    file: str | None = None
    ord: int | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    validity: Mapping[str, datetime | None] = field(default_factory=dict)
    calibration: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    authority: str = "unknown"
    dependencies: tuple[str, ...] = ()
    structured_facts: tuple[AtomicFact, ...] = ()
    authored_support_refs: tuple[str, ...] = ()
    authored_contradiction_refs: tuple[str, ...] = ()
    authored_supersession_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", _freeze_projection_value(self.provenance))
        object.__setattr__(self, "validity", _freeze_projection_value(self.validity))
        object.__setattr__(self, "calibration", _freeze_projection_value(self.calibration))
        object.__setattr__(self, "metadata", _freeze_projection_value(self.metadata))
        object.__setattr__(self, "dependencies", tuple(sorted(set(self.dependencies))))
        object.__setattr__(self, "structured_facts", tuple(self.structured_facts))
        object.__setattr__(self, "authored_support_refs", tuple(self.authored_support_refs))
        object.__setattr__(self, "authored_contradiction_refs", tuple(self.authored_contradiction_refs))
        object.__setattr__(self, "authored_supersession_refs", tuple(self.authored_supersession_refs))


@dataclass(frozen=True)
class ReasoningGraphEdge:
    id: str
    kind: GraphEdgeKind
    tenant_id: str
    generation_id: str
    from_node_id: str
    to_node_id: str | None
    from_file: str
    to_file: str | None
    authored_reference: str | None = None
    asserted_at: datetime | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    effective_at: datetime | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", _freeze_projection_value(self.provenance))
        object.__setattr__(self, "metadata", _freeze_projection_value(self.metadata))
        for name in ("effective_at", "valid_from", "valid_until"):
            value = getattr(self, name)
            if value is not None and value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            elif value is not None:
                value = value.astimezone(UTC)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ReasoningGraphDiagnostic:
    id: str
    kind: GraphDiagnosticKind
    tenant_id: str
    generation_id: str
    node_ids: tuple[str, ...] = ()
    edge_ids: tuple[str, ...] = ()
    reference: str | None = None
    message: str = ""


@dataclass(frozen=True)
class ReasoningGraphProjection:
    schema_version: int
    graph_id: str
    tenant_id: str
    generation_id: str
    pipeline_fingerprint: str | None
    corpus_fingerprint: str | None
    nodes: tuple[ReasoningGraphNode, ...]
    authored_edges: tuple[ReasoningGraphEdge, ...]
    inferred_candidate_edges: tuple[ReasoningGraphEdge, ...]
    diagnostics: tuple[ReasoningGraphDiagnostic, ...]
    authored_dependency_edges: tuple[ReasoningGraphEdge, ...] = ()
    semantic_graph: SemanticGraphProjection | None = None

    @cached_property
    def fingerprint(self) -> str:
        """Return the stable content identity used by derived query caches."""
        return canonical_sha256(
            {
                "schema_version": self.schema_version,
                "graph_id": self.graph_id,
                "tenant_id": self.tenant_id,
                "generation_id": self.generation_id,
                "pipeline_fingerprint": self.pipeline_fingerprint,
                "corpus_fingerprint": self.corpus_fingerprint,
                "nodes": [
                    {
                        "id": node.id,
                        "kind": node.kind,
                        "tenant_id": node.tenant_id,
                        "generation_id": node.generation_id,
                        "source": node.source,
                        "chunk_id": node.chunk_id,
                        "file": node.file,
                        "ord": node.ord,
                        "provenance": _fingerprint_value(node.provenance),
                        "validity": _fingerprint_value(node.validity),
                        "calibration": _fingerprint_value(node.calibration),
                        "metadata": _fingerprint_value(node.metadata),
                        "authority": node.authority,
                        "dependencies": node.dependencies,
                        "structured_facts": [fact.to_payload() for fact in node.structured_facts],
                        "authored_support_refs": node.authored_support_refs,
                        "authored_contradiction_refs": node.authored_contradiction_refs,
                        "authored_supersession_refs": node.authored_supersession_refs,
                    }
                    for node in self.nodes
                ],
                "authored_edges": [_fingerprint_edge(edge) for edge in self.authored_edges],
                "inferred_candidate_edges": [
                    _fingerprint_edge(edge) for edge in self.inferred_candidate_edges
                ],
                "authored_dependency_edges": [
                    _fingerprint_edge(edge) for edge in self.authored_dependency_edges
                ],
                "diagnostics": [
                    {
                        "id": diagnostic.id,
                        "kind": diagnostic.kind,
                        "tenant_id": diagnostic.tenant_id,
                        "generation_id": diagnostic.generation_id,
                        "node_ids": diagnostic.node_ids,
                        "edge_ids": diagnostic.edge_ids,
                        "reference": diagnostic.reference,
                        "message": diagnostic.message,
                    }
                    for diagnostic in self.diagnostics
                ],
                "semantic_graph_id": self.semantic_graph.graph_id
                if self.semantic_graph is not None
                else None,
            }
        )

    def authored_supersession_map(self) -> dict[str, str]:
        """Superseded file -> superseding file, one winner per target by the stores' rule.

        Of several claimants of one target, the store's `supersession()` keeps the last scan row,
        and its scan is ordered by claimant file, so the winner is the greatest claimant. Taking
        the last EDGE instead depended on how the edges happened to be sorted (by date), so the
        two answered fan-in differently.
        """
        winners: dict[str, str] = {}
        for edge in self.authored_edges:
            if edge.kind != "authored_supersedes" or edge.to_file is None:
                continue
            current = winners.get(edge.from_file)
            if current is None or edge.to_file > current:
                winners[edge.from_file] = edge.to_file
        return winners


def _fingerprint_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _fingerprint_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_fingerprint_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_fingerprint_value(item) for item in value), key=repr)
    return value


def _fingerprint_edge(edge: ReasoningGraphEdge) -> dict[str, Any]:
    return {
        "id": edge.id,
        "kind": edge.kind,
        "tenant_id": edge.tenant_id,
        "generation_id": edge.generation_id,
        "from_node_id": edge.from_node_id,
        "to_node_id": edge.to_node_id,
        "from_file": edge.from_file,
        "to_file": edge.to_file,
        "authored_reference": edge.authored_reference,
        "asserted_at": _fingerprint_value(edge.asserted_at),
        "effective_at": _fingerprint_value(edge.effective_at),
        "valid_from": _fingerprint_value(edge.valid_from),
        "valid_until": _fingerprint_value(edge.valid_until),
        "provenance": _fingerprint_value(edge.provenance),
        "metadata": _fingerprint_value(edge.metadata),
    }
