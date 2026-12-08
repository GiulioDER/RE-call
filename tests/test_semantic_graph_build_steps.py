"""The complete output of `build_semantic_graph` for one fixed corpus that reaches every step.

The corpus is small and offline: the build reads chunk metadata and text only, with no embedder
and no store. `_readable` names every entity, mention, relation and diagnostic in output order so a
failure says what moved; `_rendered_sha256` pins every remaining field, ids included.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from recall.semantic_graph import SEMANTIC_GRAPH_SCHEMA_VERSION, build_semantic_graph
from recall.semantic_graph._model import SemanticGraphProjection
from recall.types import Chunk

_DEP_FRONTMATTER = {
    "file": "docs/dep.md",
    "service": "Platform",
    "recall_graph": {
        "depends_on": ["base.md", "missing.md", "dup.md"],
        "relations": [
            {"relation": "supports", "subject": "Platform", "object": "Alpha", "confidence": 0.5},
            {"relation": "likes", "subject": "Platform", "object": "Alpha"},
            {"relation": "supports", "subject": "Platform", "object": "Alpha", "confidence": 1.5},
            {"relation": "caused", "subject": "Platform", "object": "Nobody"},
        ],
    },
}


def _corpus() -> list[Chunk]:
    return [
        Chunk(
            "a1",
            "docs/old.md",
            "# Rollout\nThe old plan.",
            {"file": "docs/old.md", "project": "Alpha", "entity_aliases": {"Rollout": ["Launch"]}},
        ),
        Chunk(
            "a2",
            "docs/new.md",
            "See [old](old.md), [[base]], [[dup]] and [site](https://example.com/x.md).",
            {
                "file": "docs/new.md",
                "supersedes": ["docs/old.md", "dup.md"],
                "valid_from": "2026-01-01",
            },
        ),
        Chunk("a3", "docs/dep.md", "# Alpha\nDepends on the base.", _DEP_FRONTMATTER),
        Chunk("a4", "docs/dep.md", "The second chunk of dep.", _DEP_FRONTMATTER),
        Chunk(
            "a5",
            "docs/base.md",
            "Base facts.",
            {"file": "docs/base.md", "service": "Beta", "entities": ["Beta"]},
        ),
        Chunk("a6", "one/dup.md", "First duplicate.", {"file": "one/dup.md"}),
        Chunk("a7", "two/dup.md", "Second duplicate.", {"file": "two/dup.md"}),
        Chunk(
            "a8",
            "notes/loose.txt",
            "A note with no file metadata, linking [[base]].",
            {"service": "Gamma", "entity_aliases": {"Gamma": ["G1"]}},
        ),
    ]


def _graph(chunks: Sequence[Chunk]) -> SemanticGraphProjection:
    return build_semantic_graph(
        chunks,
        tenant_id="tenant-golden",
        generation_id="generation-golden",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
    )


def _plain(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: _plain(getattr(value, name)) for name in value.__dataclass_fields__}
    return value


def _rendered_sha256(graph: SemanticGraphProjection) -> str:
    rendered = json.dumps(_plain(graph), sort_keys=False, separators=(",", ":"))
    return hashlib.sha256(rendered.encode()).hexdigest()


def _readable(graph: SemanticGraphProjection) -> dict[str, list[tuple[Any, ...]]]:
    name = {entity.id: entity.canonical_name for entity in graph.entities}
    return {
        "entities": [
            (entity.canonical_name, entity.kind, entity.aliases, entity.extraction_method)
            for entity in graph.entities
        ],
        "mentions": [
            (name[mention.entity_id], mention.chunk_id, mention.mention_text, mention.extraction_method)
            for mention in graph.mentions
        ],
        "relations": [
            (
                name[relation.subject_id],
                relation.relation,
                name[relation.object_id],
                relation.evidence_chunk_ids,
                relation.extraction_method,
                relation.confidence,
                dict(relation.metadata),
            )
            for relation in graph.relations
        ],
        "diagnostics": [
            (diagnostic.kind, diagnostic.reference, diagnostic.message)
            for diagnostic in graph.diagnostics
        ],
    }


_GOLDEN_SHA256 = "d7f2ff4644b0128d69e75400936e64734ff643f369f9d60597370489c8cfd18e"

_GOLDEN = {
    "entities": [
        ("Platform", "service", ("Platform",), "metadata"),
        ("Rollout", "concept", ("Launch", "Rollout"), "heading"),
        ("Beta", "unknown", ("Beta",), "metadata"),
        ("one/dup.md", "file", ("one/dup.md",), "filename"),
        ("Alpha", "project", ("Alpha",), "metadata"),
        ("docs/base.md", "file", ("docs/base.md",), "filename"),
        ("docs/old.md", "file", ("docs/old.md",), "filename"),
        ("Alpha", "concept", ("Alpha",), "heading"),
        ("docs/new.md", "file", ("docs/new.md",), "filename"),
        ("Beta", "service", ("Beta",), "metadata"),
        ("docs/dep.md", "file", ("docs/dep.md",), "filename"),
        ("Gamma", "service", ("G1", "Gamma"), "metadata"),
        ("two/dup.md", "file", ("two/dup.md",), "filename"),
    ],
    "mentions": [
        ("docs/old.md", "a1", "docs/old.md", "filename"),
        ("docs/base.md", "a2", "base", "explicit_reference"),
        ("docs/dep.md", "a4", "docs/dep.md", "filename"),
        ("two/dup.md", "a7", "two/dup.md", "filename"),
        ("Rollout", "a1", "Rollout", "heading"),
        ("docs/dep.md", "a3", "docs/dep.md", "filename"),
        ("Alpha", "a1", "Alpha", "metadata"),
        ("one/dup.md", "a6", "one/dup.md", "filename"),
        ("Rollout", "a1", "Launch", "metadata"),
        ("Beta", "a5", "Beta", "metadata"),
        ("Gamma", "a8", "Gamma", "metadata"),
        ("Alpha", "a3", "Alpha", "heading"),
        ("docs/base.md", "a5", "docs/base.md", "filename"),
        ("docs/new.md", "a2", "docs/new.md", "filename"),
        ("Platform", "a3", "Platform", "metadata"),
        ("Platform", "a4", "Platform", "metadata"),
        ("docs/old.md", "a2", "old.md", "explicit_reference"),
    ],
    "relations": [
        (
            "docs/new.md", "references", "docs/old.md", ("a2",), "explicit_reference", 1.0,
            {"source": "docs/new.md", "target": "old.md"},
        ),
        (
            "docs/dep.md", "depends_on", "docs/base.md", ("a3",), "metadata", 1.0,
            {"edge_kind": "dependency", "source": "docs/dep.md", "target": "base.md"},
        ),
        (
            "docs/new.md", "references", "docs/base.md", ("a2",), "explicit_reference", 1.0,
            {"source": "docs/new.md", "target": "base"},
        ),
        ("Platform", "supports", "Alpha", ("a3",), "explicit_relation", 0.5, {"source": "docs/dep.md"}),
        (
            "docs/old.md", "supersedes", "docs/new.md", ("a2",), "metadata", 1.0,
            {
                "edge_kind": "supersession",
                "effective_at": "2026-01-01T00:00:00+00:00",
                "source": "docs/new.md",
                "target": "docs/old.md",
                "valid_from": "2026-01-01T00:00:00+00:00",
            },
        ),
    ],
    "diagnostics": [
        ("invalid_relation", "a3", "relation metadata must name a supported relation and two strings"),
        ("invalid_relation", "a3", "relation confidence must be a finite number between 0.0 and 1.0"),
        ("ambiguous_entity", "a3", "dependency target resolves to multiple files"),
        (
            "missing_evidence", "a4",
            "relation endpoints must be mentioned by the supporting chunk or resolve to a unique file",
        ),
        ("invalid_relation", "a4", "relation confidence must be a finite number between 0.0 and 1.0"),
        ("ambiguous_entity", "dup", "explicit file reference resolves to multiple files"),
        ("invalid_relation", "a4", "relation metadata must name a supported relation and two strings"),
        (
            "missing_evidence", "a4",
            "relation endpoints must be mentioned by the supporting chunk or resolve to a unique file",
        ),
        ("ambiguous_entity", "alpha", "entity label 'alpha' has multiple explicit kinds"),
        (
            "missing_evidence", "a3",
            "relation endpoints must be mentioned by the supporting chunk or resolve to a unique file",
        ),
        ("missing_evidence", "a3", "dependency target does not resolve to a unique file"),
        ("ambiguous_entity", "dup.md", "supersession target resolves to multiple files"),
    ],
}


def test_the_build_writes_the_recorded_graph_for_a_corpus_that_reaches_every_step():
    """Every entity, mention, relation and diagnostic, in output order, then every byte.

    Red proofs: `red_proofs.toml#semantic-graph-build-alias-mentions-on-unfiled-chunks`,
    `red_proofs.toml#semantic-graph-build-alias-mentions-skipped`,
    `red_proofs.toml#semantic-graph-build-dependencies-read-every-chunk`,
    `red_proofs.toml#semantic-graph-build-kind-conflict-counts-unknown`,
    `red_proofs.toml#semantic-graph-build-relation-diagnostics-dropped`,
    `red_proofs.toml#semantic-graph-build-supersession-edge-kind-dropped`.
    """
    graph = _graph(_corpus())

    assert graph.schema_version == SEMANTIC_GRAPH_SCHEMA_VERSION == 6
    assert _readable(graph) == _GOLDEN
    assert _rendered_sha256(graph) == _GOLDEN_SHA256


def test_the_build_does_not_depend_on_the_order_chunks_arrive_in():
    """Red proof: `red_proofs.toml#semantic-graph-build-chunks-not-ordered`."""
    graph = _graph(list(reversed(_corpus())))

    assert _readable(graph) == _GOLDEN
    assert _rendered_sha256(graph) == _GOLDEN_SHA256
