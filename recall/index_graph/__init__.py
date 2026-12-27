"""Deterministic, evidence backed semantic graph projection.

The semantic graph is deliberately conservative.  It is derived from chunk metadata and
explicit relation declarations, and every relation points back to one or more source chunks.
It never changes retrieval verdicts or corpus metadata.
"""

from __future__ import annotations

from recall._frozen import freeze_value as _freeze  # noqa: F401  # imported from here by tests
from recall.index_graph._build import (
    build_semantic_graph,
)
from recall.index_graph._model import (
    ENTITY_KINDS,
    LEGACY_GRAPH_SCHEMA_VERSION as LEGACY_GRAPH_SCHEMA_VERSION,
    RELATION_KINDS,
    RELATION_STATUSES,
    SEMANTIC_GRAPH_SCHEMA_VERSION as SEMANTIC_GRAPH_SCHEMA_VERSION,
    DiagnosticKind as DiagnosticKind,
    EntityKind as EntityKind,
    ExtractionMethod as ExtractionMethod,
    GraphReadiness,
    RelationKind as RelationKind,
    RelationStatus as RelationStatus,
    SemanticEntity,
    SemanticGraphDiagnostic,
    SemanticGraphProjection,
    SemanticGraphStore as SemanticGraphStore,
    SemanticMention,
    SemanticRelation,
    marker_schema_version as marker_schema_version,
    normalize_entity_name,
    relation_coverage,
    semantic_graph_marker as semantic_graph_marker,
    without_hidden_sources as without_hidden_sources,
)
from recall.index_graph._store import (
    delete_semantic_graph,
    load_semantic_graph,
    marker_diagnostics as marker_diagnostics,
    marker_is_whole as marker_is_whole,
    read_graph_readiness as read_graph_readiness,
    write_semantic_graph,
)

__all__ = [
    "ENTITY_KINDS",
    "RELATION_KINDS",
    "RELATION_STATUSES",
    "GraphReadiness",
    "SemanticEntity",
    "SemanticGraphDiagnostic",
    "SemanticGraphProjection",
    "SemanticMention",
    "SemanticRelation",
    "build_semantic_graph",
    "delete_semantic_graph",
    "load_semantic_graph",
    "normalize_entity_name",
    "relation_coverage",
    "write_semantic_graph",
]
