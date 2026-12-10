"""Building a semantic graph projection from chunk metadata and declared relations.
"""

from __future__ import annotations

import math
import posixpath
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from recall.frontmatter import MARKDOWN_SUFFIXES, dependencies_from_metadata
from recall.semantic_graph._model import (
    ENTITY_KINDS,
    RELATION_KINDS,
    SEMANTIC_GRAPH_SCHEMA_VERSION,
    DiagnosticKind,
    EntityKind,
    ExtractionMethod,
    SemanticEntity,
    SemanticGraphDiagnostic,
    SemanticGraphProjection,
    SemanticMention,
    SemanticRelation,
    _EntityBuildResult,
    _diagnostic,
    _graph_identity,
    _identity,
    _parse_temporal_value,
    _relation_temporal_fields,
    normalize_entity_name,
)
from recall.supersession import ReferenceIndex, chunk_supersedes_targets
from recall.types import Chunk


def _as_labels(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return []


def _graph_metadata(chunk: Chunk) -> Mapping[str, Any]:
    value = chunk.metadata.get("recall_graph")
    return value if isinstance(value, Mapping) else {}


def _is_markdown(chunk: Chunk) -> bool:
    """Whether the chunk's file is Markdown, by the suffixes every reader treats as Markdown.

    `#` opens a heading only in Markdown; in Python, shell or YAML it opens a comment.
    """
    name = chunk.metadata.get("file")
    if not isinstance(name, str):
        name = chunk.source
    return posixpath.splitext(name)[1].lower() in MARKDOWN_SUFFIXES


def _entity_specs(chunk: Chunk) -> list[tuple[str, EntityKind, ExtractionMethod]]:
    specs: list[tuple[str, EntityKind, ExtractionMethod]] = []
    file_name = chunk.metadata.get("file")
    if isinstance(file_name, str) and file_name.strip():
        specs.append((file_name.strip(), "file", "filename"))
    for key in ENTITY_KINDS:
        for label in _as_labels(chunk.metadata.get(key)):
            specs.append((label, key, "metadata"))
    for label in _as_labels(chunk.metadata.get("entities")):
        specs.append((label, "unknown", "metadata"))
    graph_entities = _graph_metadata(chunk).get("entities")
    if isinstance(graph_entities, Sequence) and not isinstance(
        graph_entities, (str, bytes, bytearray)
    ):
        for item in graph_entities:
            if not isinstance(item, Mapping):
                continue
            graph_label = item.get("name")
            kind_value = item.get("kind", "unknown")
            if (
                isinstance(graph_label, str)
                and isinstance(kind_value, str)
                and kind_value in ENTITY_KINDS
            ):
                specs.append((graph_label, kind_value, "metadata"))
    if not _is_markdown(chunk):
        return specs
    for line in chunk.text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if heading:
            specs.append((heading.group(1).strip(), "concept", "heading"))
    return specs


def _alias_specs(value: Any) -> list[tuple[str, str]]:
    """Read the canonical-name -> aliases form of explicit alias metadata."""
    if not isinstance(value, Mapping):
        return []
    pairs: list[tuple[str, str]] = []
    for canonical, aliases in value.items():
        if not isinstance(canonical, str) or not canonical.strip():
            continue
        for alias in _as_labels(aliases):
            pairs.append((canonical.strip(), alias))
    return pairs


def _chunk_alias_specs(chunk: Chunk) -> list[tuple[str, str]]:
    pairs = _alias_specs(chunk.metadata.get("entity_aliases"))
    graph = _graph_metadata(chunk)
    pairs.extend(_alias_specs(graph.get("aliases")))
    return pairs


def _relation_specs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _chunk_relation_specs(chunk: Chunk) -> list[dict[str, Any]]:
    relations = _relation_specs(chunk.metadata.get("relations"))
    graph = _graph_metadata(chunk)
    if "__parse_error__" in graph:
        relations.append({"relation": "__invalid_graph_annotation__"})
    relations.extend(_relation_specs(graph.get("relations")))
    return relations


def _relation_metadata(raw: Mapping[str, Any], source: str, target: str | None = None) -> dict[str, Any]:
    """Preserve the bounded provenance labels used by deterministic benchmark relations."""
    metadata: dict[str, Any] = {"source": source}
    for key in ("structural_type", "structural_key"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip() and len(value) <= 512:
            metadata[key] = value.strip()
    raw_metadata = raw.get("metadata")
    if isinstance(raw_metadata, Mapping):
        for key in ("structural_type", "structural_key"):
            value = raw_metadata.get(key)
            if isinstance(value, str) and value.strip() and len(value) <= 512:
                metadata[key] = value.strip()
    if target is not None:
        metadata["target"] = target
    return metadata


def _temporal_metadata(
    effective_at: datetime | None,
    valid_from: datetime | None,
    valid_until: datetime | None,
) -> dict[str, str]:
    return {
        key: value.isoformat()
        for key, value in (
            ("effective_at", effective_at),
            ("valid_from", valid_from),
            ("valid_until", valid_until),
        )
        if value is not None
    }


def _chunk_temporal_metadata(chunk: Chunk) -> dict[str, str]:
    try:
        valid_from = _parse_temporal_value(chunk.metadata.get("valid_from"), "valid_from")
        valid_until = _parse_temporal_value(
            chunk.metadata.get("valid_until"), "valid_until", end_of_day=True
        )
    except ValueError:
        return {}
    return _temporal_metadata(None, valid_from, valid_until)


_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]+)?\]\]")


_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)(?:\s+['\"][^'\"]*['\"])?\)")


def _reference_target(value: str) -> str:
    parsed = urlsplit(value.strip())
    if parsed.scheme or parsed.netloc:
        return ""
    target = value.strip().split("#", 1)[0].split("?", 1)[0]
    target = target.replace("\\", "/")
    return posixpath.basename(target).strip()


def _explicit_reference_targets(text: str) -> tuple[str, ...]:
    targets = [match.group(1) for match in _WIKILINK_RE.finditer(text)]
    targets.extend(match.group(1) for match in _MARKDOWN_LINK_RE.finditer(text))
    return tuple(target for target in (_reference_target(item) for item in targets) if target)


def _finalize_graph(
    *,
    entity_by_key: Mapping[tuple[str, EntityKind], SemanticEntity],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
    mentions: Sequence[SemanticMention],
    relations: Mapping[str, SemanticRelation],
    diagnostics: Sequence[SemanticGraphDiagnostic],
) -> SemanticGraphProjection:
    """Sort graph members and derive the stable graph identity."""
    entities = tuple(sorted(entity_by_key.values(), key=lambda entity: entity.id))
    ordered_mentions = tuple(sorted(mentions, key=lambda mention: mention.id))
    ordered_relations = tuple(sorted(relations.values(), key=lambda relation: relation.id))
    # One diagnostic per id: frontmatter is copied to every chunk of a file, so a diagnostic
    # whose id names no chunk is raised once per chunk, and each copy inflated the counts.
    unique_diagnostics = {diagnostic.id: diagnostic for diagnostic in diagnostics}
    ordered_diagnostics = tuple(
        sorted(unique_diagnostics.values(), key=lambda diagnostic: diagnostic.id)
    )
    graph_id = _graph_identity(
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        entity_ids=[entity.id for entity in entities],
        mention_ids=[mention.id for mention in ordered_mentions],
        relation_ids=[relation.id for relation in ordered_relations],
        diagnostic_ids=[diagnostic.id for diagnostic in ordered_diagnostics],
    )
    return SemanticGraphProjection(
        schema_version=SEMANTIC_GRAPH_SCHEMA_VERSION,
        graph_id=graph_id,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        entities=entities,
        mentions=ordered_mentions,
        relations=ordered_relations,
        diagnostics=ordered_diagnostics,
    )


def _file_target_indexes(
    *,
    file_entities_by_source: Mapping[str, set[str]],
    entity_by_key: Mapping[tuple[str, EntityKind], SemanticEntity],
    entity_key_by_id: Mapping[str, tuple[str, EntityKind]],
) -> tuple[dict[str, set[tuple[str, str]]], dict[str, SemanticEntity], set[str]]:
    """Resolve source, basename, and stem aliases to unique file entities."""
    file_targets: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for source, entity_ids in file_entities_by_source.items():
        file_labels = {source}
        file_labels.update(
            entity_by_key[entity_key_by_id[entity_id]].canonical_name
            for entity_id in entity_ids
        )
        for file_label in file_labels:
            basename = posixpath.basename(file_label)
            stem = basename[:-3] if basename.casefold().endswith(".md") else basename
            for candidate in (file_label, basename, stem):
                file_targets[normalize_entity_name(candidate)].update(
                    (source, entity_id) for entity_id in entity_ids
                )
    file_entity_by_name: dict[str, SemanticEntity] = {}
    ambiguous_file_names: set[str] = set()
    for normalized, targets in file_targets.items():
        if len(targets) == 1:
            _source, entity_id = next(iter(targets))
            file_entity_by_name[normalized] = entity_by_key[entity_key_by_id[entity_id]]
        elif targets:
            ambiguous_file_names.add(normalized)
    return file_targets, file_entity_by_name, ambiguous_file_names


@dataclass
class _EntityRegistry:
    """The entities discovered so far, keyed by normalized name and kind, with their indexes."""

    tenant_id: str
    generation_id: str
    entity_by_key: dict[tuple[str, EntityKind], SemanticEntity] = field(default_factory=dict)
    entity_keys_by_name: dict[str, list[tuple[str, EntityKind]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    entity_key_by_id: dict[str, tuple[str, EntityKind]] = field(default_factory=dict)
    labels_by_key: dict[str, set[EntityKind]] = field(default_factory=lambda: defaultdict(set))

    def get_entity(self, label: str, kind: EntityKind, method: ExtractionMethod) -> SemanticEntity:
        """The entity for `label` and `kind`, created on first sight, with `label` as an alias."""
        normalized = normalize_entity_name(label)
        key = (normalized, kind)
        self.labels_by_key[normalized].add(kind)
        entity = self.entity_by_key.get(key)
        if entity is None:
            entity = SemanticEntity(
                id=_identity(
                    "entity",
                    {
                        "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                        "tenant_id": self.tenant_id,
                        "generation_id": self.generation_id,
                        "normalized_name": normalized,
                        "kind": kind,
                    },
                ),
                tenant_id=self.tenant_id,
                generation_id=self.generation_id,
                canonical_name=label,
                normalized_name=normalized,
                kind=kind,
                aliases=(label,),
                extraction_method=method,
            )
            self.entity_by_key[key] = entity
            self.entity_keys_by_name[normalized].append(key)
            self.entity_key_by_id[entity.id] = key
        elif label not in entity.aliases:
            entity = replace(entity, aliases=(*entity.aliases, label))
            self.entity_by_key[key] = entity
        return entity


def _discover_entities(
    ordered_chunks: Sequence[Chunk],
    *,
    tenant_id: str,
    generation_id: str,
) -> _EntityBuildResult:
    """Discover entities, aliases, and mentions before relation projection."""
    registry = _EntityRegistry(tenant_id=tenant_id, generation_id=generation_id)
    diagnostics: list[SemanticGraphDiagnostic] = []
    declared_aliases = {
        normalize_entity_name(alias)
        for chunk in ordered_chunks
        for _canonical, alias in _chunk_alias_specs(chunk)
    }

    # Compute entity specs once because the same values feed entity discovery and mentions.
    specs_per_chunk = [_entity_specs(chunk) for chunk in ordered_chunks]
    entity_ids_by_chunk, file_entities_by_source = _register_chunk_entities(
        ordered_chunks, specs_per_chunk, declared_aliases, registry
    )
    alias_candidates, alias_text_by_chunk = _resolve_declared_aliases(
        ordered_chunks, registry, diagnostics
    )
    ambiguous_names = _diagnose_ambiguous_aliases(alias_candidates, registry, diagnostics)
    mentions, mention_ids = _collect_mentions(
        ordered_chunks,
        specs_per_chunk,
        registry,
        entity_ids_by_chunk,
        alias_candidates,
        ambiguous_names,
    )
    return _EntityBuildResult(
        entity_by_key=registry.entity_by_key,
        entity_key_by_id=registry.entity_key_by_id,
        labels_by_key=registry.labels_by_key,
        mentions=mentions,
        diagnostics=diagnostics,
        entity_ids_by_chunk=entity_ids_by_chunk,
        file_entities_by_source=file_entities_by_source,
        mention_ids=mention_ids,
        alias_text_by_chunk=alias_text_by_chunk,
        ambiguous_names=ambiguous_names,
    )


def _register_chunk_entities(
    ordered_chunks: Sequence[Chunk],
    specs_per_chunk: list[list[tuple[str, EntityKind, ExtractionMethod]]],
    declared_aliases: set[str],
    registry: _EntityRegistry,
) -> tuple[dict[str, dict[str, SemanticEntity]], dict[str, set[str]]]:
    """Each chunk's own entities by normalized name, and the file entities of each source."""
    entity_ids_by_chunk: dict[str, dict[str, SemanticEntity]] = {}
    file_entities_by_source: dict[str, set[str]] = defaultdict(set)
    for chunk, chunk_specs in zip(ordered_chunks, specs_per_chunk, strict=True):
        by_normalized: dict[str, SemanticEntity] = {}
        for label, kind, method in chunk_specs:
            normalized = normalize_entity_name(label)
            if not normalized or normalized in declared_aliases:
                continue
            entity = registry.get_entity(label, kind, method)
            # Only the chunk's own `file` metadata names its file. An authored `file` entity
            # names another document; counting it here gave the source two file identities,
            # which silently dropped every per-document edge it declares.
            if kind == "file" and method == "filename":
                file_entities_by_source[chunk.source].add(entity.id)
            by_normalized.setdefault(normalized, entity)
        entity_ids_by_chunk[chunk.id] = by_normalized
    return entity_ids_by_chunk, file_entities_by_source


def _resolve_declared_aliases(
    ordered_chunks: Sequence[Chunk],
    registry: _EntityRegistry,
    diagnostics: list[SemanticGraphDiagnostic],
) -> tuple[dict[str, set[str]], dict[str, list[tuple[str, SemanticEntity]]]]:
    """Attach each declared alias to its one canonical entity, or diagnose the ambiguity."""
    alias_candidates: dict[str, set[str]] = defaultdict(set)
    alias_text_by_chunk: dict[str, list[tuple[str, SemanticEntity]]] = defaultdict(list)
    for chunk in ordered_chunks:
        for canonical, alias in _chunk_alias_specs(chunk):
            canonical_key = normalize_entity_name(canonical)
            candidates = [
                registry.entity_by_key[key]
                for key in registry.entity_keys_by_name.get(canonical_key, [])
            ]
            if not candidates:
                candidates = [registry.get_entity(canonical, "unknown", "metadata")]
            if len(candidates) != 1:
                diagnostics.append(
                    _diagnostic(
                        tenant_id=registry.tenant_id,
                        generation_id=registry.generation_id,
                        kind="ambiguous_entity",
                        reference=normalize_entity_name(alias),
                        message="entity alias resolves to multiple canonical entities",
                        identity={"canonical": canonical_key},
                        entity_ids=tuple(sorted(entity.id for entity in candidates)),
                    )
                )
                continue
            entity = candidates[0]
            alias_key = normalize_entity_name(alias)
            alias_candidates[alias_key].add(entity.id)
            alias_text_by_chunk[chunk.id].append((alias, entity))
            entity = replace(entity, aliases=tuple(sorted(set((*entity.aliases, alias)))) )
            registry.entity_by_key[(normalize_entity_name(entity.canonical_name), entity.kind)] = entity
    return alias_candidates, alias_text_by_chunk


def _diagnose_ambiguous_aliases(
    alias_candidates: dict[str, set[str]],
    registry: _EntityRegistry,
    diagnostics: list[SemanticGraphDiagnostic],
) -> set[str]:
    """The alias names claimed by more than one entity, each diagnosed once in sorted order."""
    ambiguous_names = {
        normalized for normalized, entity_ids in alias_candidates.items() if len(entity_ids) > 1
    }
    for normalized in sorted(ambiguous_names):
        diagnostics.append(
            _diagnostic(
                tenant_id=registry.tenant_id,
                generation_id=registry.generation_id,
                kind="ambiguous_entity",
                reference=normalized,
                message="entity alias resolves to multiple canonical entities",
                entity_ids=tuple(sorted(alias_candidates[normalized])),
            )
        )
    return ambiguous_names


def _collect_mentions(
    ordered_chunks: Sequence[Chunk],
    specs_per_chunk: list[list[tuple[str, EntityKind, ExtractionMethod]]],
    registry: _EntityRegistry,
    entity_ids_by_chunk: dict[str, dict[str, SemanticEntity]],
    alias_candidates: dict[str, set[str]],
    ambiguous_names: set[str],
) -> tuple[list[SemanticMention], set[str]]:
    """One mention per entity, chunk and text, resolving unambiguous aliases to their entity."""
    mentions: list[SemanticMention] = []
    mention_ids: set[str] = set()
    for chunk, chunk_specs in zip(ordered_chunks, specs_per_chunk, strict=True):
        by_normalized = entity_ids_by_chunk[chunk.id]
        for label, _kind, method in chunk_specs:
            normalized = normalize_entity_name(label)
            resolved_entity: SemanticEntity | None
            if normalized in alias_candidates and normalized not in ambiguous_names:
                resolved_entity = registry.entity_by_key[
                    registry.entity_key_by_id[next(iter(alias_candidates[normalized]))]
                ]
                by_normalized[normalized] = resolved_entity
            else:
                resolved_entity = by_normalized.get(normalized)
            if resolved_entity is None:
                continue
            mention_id = _identity(
                "mention",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": registry.tenant_id,
                    "generation_id": registry.generation_id,
                    "entity_id": resolved_entity.id,
                    "chunk_id": chunk.id,
                    "mention_text": label,
                },
            )
            if mention_id in mention_ids:
                continue
            mention_ids.add(mention_id)
            mentions.append(
                SemanticMention(
                    id=mention_id,
                    tenant_id=registry.tenant_id,
                    generation_id=registry.generation_id,
                    entity_id=resolved_entity.id,
                    chunk_id=chunk.id,
                    mention_text=label,
                    extraction_method=method,
                    metadata=_chunk_temporal_metadata(chunk),
                )
            )
    return mentions, mention_ids


def _confidence_diagnostic(
    confidence_value: object, chunk: Chunk, *, tenant_id: str, generation_id: str
) -> SemanticGraphDiagnostic | None:
    """The diagnostic for a declared confidence that is not a finite number in [0, 1]."""
    if (
        isinstance(confidence_value, bool)
        or not isinstance(confidence_value, (int, float))
        or not math.isfinite(confidence_value)
        or not 0.0 <= confidence_value <= 1.0
    ):
        return _diagnostic(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="invalid_relation",
            reference=chunk.id,
            message="relation confidence must be a finite number between 0.0 and 1.0",
            identity={"field": "confidence", "value": repr(confidence_value)},
        )
    return None


def _uncertainty_diagnostic(
    uncertainty: object, chunk: Chunk, *, tenant_id: str, generation_id: str
) -> SemanticGraphDiagnostic | None:
    """The diagnostic for a declared uncertainty that is not a sequence of strings."""
    if (
        not isinstance(uncertainty, Sequence)
        or isinstance(uncertainty, (str, bytes, bytearray))
        or not all(isinstance(item, str) for item in uncertainty)
    ):
        return _diagnostic(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="invalid_relation",
            reference=chunk.id,
            message="relation uncertainty must be a sequence of strings",
            identity={"field": "uncertainty", "value": repr(uncertainty)},
        )
    return None


def _relation_endpoints(
    subject: str,
    object_value: str,
    *,
    local_entities: Mapping[str, SemanticEntity],
    file_entity_by_name: Mapping[str, SemanticEntity],
    ambiguous: tuple[set[str], set[str]],
) -> tuple[SemanticEntity | None, SemanticEntity | None]:
    """The entities a declaration's endpoints name, or None for both when either is ambiguous."""
    subject_key = normalize_entity_name(subject)
    object_key = normalize_entity_name(object_value)
    subject_entity = local_entities.get(subject_key) or file_entity_by_name.get(subject_key)
    object_entity = local_entities.get(object_key) or file_entity_by_name.get(object_key)
    if any(subject_key in names or object_key in names for names in ambiguous):
        return None, None
    return subject_entity, object_entity


def _decode_explicit_relation(
    raw: Mapping[str, Any],
    chunk: Chunk,
    *,
    local_entities: Mapping[str, SemanticEntity],
    file_entity_by_name: Mapping[str, SemanticEntity],
    ambiguous_names: set[str],
    ambiguous_file_names: set[str],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> SemanticRelation | SemanticGraphDiagnostic:
    """Decode one explicit relation declaration or return its diagnostic."""
    relation = raw.get("relation")
    subject = raw.get("subject")
    object_value = raw.get("object")
    if (
        relation not in RELATION_KINDS
        or not isinstance(subject, str)
        or not isinstance(object_value, str)
    ):
        return _diagnostic(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="invalid_relation",
            reference=chunk.id,
            message="relation metadata must name a supported relation and two strings",
            identity={"value": raw},
        )
    confidence_value = raw.get("confidence", 1.0)
    invalid = _confidence_diagnostic(
        confidence_value, chunk, tenant_id=tenant_id, generation_id=generation_id
    )
    if invalid is not None:
        return invalid
    subject_entity, object_entity = _relation_endpoints(
        subject,
        object_value,
        local_entities=local_entities,
        file_entity_by_name=file_entity_by_name,
        ambiguous=(ambiguous_names, ambiguous_file_names),
    )
    if subject_entity is None or object_entity is None:
        return _diagnostic(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="missing_evidence",
            reference=chunk.id,
            message=(
                "relation endpoints must be mentioned by the supporting chunk or "
                "resolve to a unique file"
            ),
            identity={"subject": subject, "object": object_value},
        )
    try:
        effective_at, valid_from, valid_until = _relation_temporal_fields(raw)
    except ValueError as exc:
        return _diagnostic(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="invalid_relation",
            reference=chunk.id,
            message=str(exc),
            identity={"field": "temporal", "value": repr(raw)},
        )
    uncertainty = raw.get("uncertainty", ())
    invalid = _uncertainty_diagnostic(
        uncertainty, chunk, tenant_id=tenant_id, generation_id=generation_id
    )
    if invalid is not None:
        return invalid
    structural_type = raw.get("structural_type")
    relation_id = _identity(
        "relation",
        {
            "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "subject_id": subject_entity.id,
            "object_id": object_entity.id,
            "relation": relation,
            "evidence_chunk_ids": [chunk.id],
            "structural_type": structural_type if isinstance(structural_type, str) else None,
            "effective_at": effective_at.isoformat() if effective_at else None,
            "valid_from": valid_from.isoformat() if valid_from else None,
            "valid_until": valid_until.isoformat() if valid_until else None,
        },
    )
    return SemanticRelation(
        id=relation_id,
        tenant_id=tenant_id,
        generation_id=generation_id,
        subject_id=subject_entity.id,
        object_id=object_entity.id,
        relation=relation,
        evidence_chunk_ids=(chunk.id,),
        extraction_method="explicit_relation",
        confidence=float(confidence_value),
        status="authored",
        uncertainty=tuple(uncertainty),
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        metadata={
            **_relation_metadata(raw, chunk.source),
            **_temporal_metadata(effective_at, valid_from, valid_until),
        },
        effective_at=effective_at,
        valid_from=valid_from,
        valid_until=valid_until,
    )


def _project_supersessions(
    ordered_chunks: Sequence[Chunk],
    *,
    file_entities_by_source: Mapping[str, set[str]],
    relations: dict[str, SemanticRelation],
    diagnostics: list[SemanticGraphDiagnostic],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> None:
    """Add a `supersedes` edge, old document to replacement, for each claim that resolves."""
    # A supersession claim is an authored semantic edge as well as a trust-layer verdict.  Its
    # direction is old document to replacement, so a traversal can move from a stale hit to the
    # document that replaced it.  The trust layer still decides which of the two may be evidence.
    # The target is found by the resolver every reader shares (`recall.supersession`), so this
    # graph has an edge exactly where the trust layer does: exact path first, then the folded
    # stem, roots kept apart, a self-claim dropped. Over the population the stores' scan reads,
    # the chunks that name their file (`supersession_rows_sql`): a chunk without one, matched
    # here by its source, made this graph ambiguous where the trust layer resolved (2026-10-21
    # audit, CODE-002).
    filed = [
        (chunk, file)
        for chunk in ordered_chunks
        if isinstance(file := chunk.metadata.get("file"), str) and file
    ]
    references = ReferenceIndex((file, chunk.source) for chunk, file in filed)
    for chunk, file in filed:
        subject_ids = file_entities_by_source.get(chunk.source, set())
        if len(subject_ids) != 1:
            continue
        replacement_id = next(iter(subject_ids))
        claimant = references.key(file, chunk.source)
        for target in chunk_supersedes_targets(chunk.metadata):
            kind, keys = references.match(target, claimant)
            target_sources = {
                (source, entity_id)
                for key in (keys if kind in {"resolved", "ambiguous"} else ())
                if (source := references.nodes[key][2]) is not None
                for entity_id in file_entities_by_source.get(source, set())
            }
            if kind != "resolved" or len(target_sources) != 1:
                if kind == "ambiguous" or len(target_sources) > 1:
                    diagnostics.append(
                        _diagnostic(
                            tenant_id=tenant_id,
                            generation_id=generation_id,
                            kind="ambiguous_entity",
                            reference=target,
                            message="supersession target resolves to multiple files",
                            identity={"source": chunk.source},
                        )
                    )
                continue
            _target_source, superseded_id = next(iter(target_sources))
            raw_temporal = {
                "effective_at": chunk.metadata.get("effective_at")
                or chunk.metadata.get("effective_date")
                or chunk.metadata.get("valid_from"),
                "valid_from": chunk.metadata.get("valid_from"),
                "valid_until": chunk.metadata.get("valid_until"),
            }
            try:
                effective_at, valid_from, valid_until = _relation_temporal_fields(raw_temporal, inclusive=True)
            except ValueError as exc:
                diagnostics.append(
                    _diagnostic(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind="invalid_relation",
                        reference=chunk.id,
                        message=str(exc),
                        identity={"value": target},
                    )
                )
                continue
            relation_id = _identity(
                "relation",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": tenant_id,
                    "generation_id": generation_id,
                    "subject_id": superseded_id,
                    "object_id": replacement_id,
                    "relation": "supersedes",
                    "evidence_chunk_ids": [chunk.id],
                    "effective_at": effective_at.isoformat() if effective_at else None,
                    "valid_from": valid_from.isoformat() if valid_from else None,
                    "valid_until": valid_until.isoformat() if valid_until else None,
                },
            )
            relations[relation_id] = SemanticRelation(
                id=relation_id,
                tenant_id=tenant_id,
                generation_id=generation_id,
                subject_id=superseded_id,
                object_id=replacement_id,
                relation="supersedes",
                evidence_chunk_ids=(chunk.id,),
                extraction_method="metadata",
                confidence=1.0,
                status="authored",
                pipeline_fingerprint=pipeline_fingerprint,
                corpus_fingerprint=corpus_fingerprint,
                metadata={
                    "source": chunk.source,
                    "target": target,
                    "edge_kind": "supersession",
                    **_temporal_metadata(effective_at, valid_from, valid_until),
                },
                effective_at=effective_at,
                valid_from=valid_from,
                valid_until=valid_until,
            )


def _project_dependencies(
    ordered_chunks: Sequence[Chunk],
    *,
    file_entities_by_source: Mapping[str, set[str]],
    file_targets: Mapping[str, set[tuple[str, str]]],
    relations: dict[str, SemanticRelation],
    diagnostics: list[SemanticGraphDiagnostic],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> None:
    """Add a `depends_on` edge for each `recall_graph.depends_on` target naming one file."""
    # `recall_graph.depends_on` is an existing authored dependency contract used by the
    # invalidation and lint layers. Project it into the typed graph as a provenance backed edge,
    # but inspect only the first chunk for each source because frontmatter is copied to every
    # chunk produced from one file.
    first_chunk_by_source: dict[str, Chunk] = {}
    for chunk in ordered_chunks:
        first_chunk_by_source.setdefault(chunk.source, chunk)
    for chunk in ordered_chunks:
        if first_chunk_by_source.get(chunk.source) is not chunk:
            continue
        subject_ids = file_entities_by_source.get(chunk.source, set())
        if len(subject_ids) != 1:
            continue
        subject_id = next(iter(subject_ids))
        try:
            dependencies = dependencies_from_metadata(chunk.metadata)
        except ValueError as exc:
            diagnostics.append(
                _diagnostic(
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    kind="invalid_relation",
                    reference=chunk.id,
                    message=str(exc),
                    identity={"field": "depends_on"},
                )
            )
            continue
        for target in dependencies:
            target_sources = file_targets.get(normalize_entity_name(target), set())
            if len(target_sources) != 1:
                if len(target_sources) > 1:
                    diagnostic_kind: DiagnosticKind = "ambiguous_entity"
                    message = "dependency target resolves to multiple files"
                else:
                    diagnostic_kind = "missing_evidence"
                    message = "dependency target does not resolve to a unique file"
                diagnostics.append(
                    _diagnostic(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind=diagnostic_kind,
                        reference=chunk.id,
                        message=message,
                        identity={"target": target},
                    )
                )
                continue
            _target_source, object_id = next(iter(target_sources))
            relation_id = _identity(
                "relation",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": tenant_id,
                    "generation_id": generation_id,
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "relation": "depends_on",
                    "evidence_chunk_ids": [chunk.id],
                },
            )
            relations[relation_id] = SemanticRelation(
                id=relation_id,
                tenant_id=tenant_id,
                generation_id=generation_id,
                subject_id=subject_id,
                object_id=object_id,
                relation="depends_on",
                evidence_chunk_ids=(chunk.id,),
                extraction_method="metadata",
                confidence=1.0,
                status="authored",
                pipeline_fingerprint=pipeline_fingerprint,
                corpus_fingerprint=corpus_fingerprint,
                metadata={
                    "source": chunk.source,
                    "target": target,
                    "edge_kind": "dependency",
                },
            )


def _project_references(
    ordered_chunks: Sequence[Chunk],
    *,
    file_entities_by_source: Mapping[str, set[str]],
    file_targets: Mapping[str, set[tuple[str, str]]],
    relations: dict[str, SemanticRelation],
    mentions: list[SemanticMention],
    mention_ids: set[str],
    diagnostics: list[SemanticGraphDiagnostic],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> None:
    """Add a mention and a `references` edge for each link in a chunk's text naming one file."""
    # Markdown and wikilinks are authored source references. They are safe to project as
    # `references` only when the target resolves to exactly one file entity. External URLs,
    # missing files, and duplicate basenames are deliberately skipped and diagnosed.
    for chunk in ordered_chunks:
        subject_ids = file_entities_by_source.get(chunk.source, set())
        if len(subject_ids) != 1:
            continue
        subject_id = next(iter(subject_ids))
        for target in _explicit_reference_targets(chunk.text):
            target_sources = file_targets.get(normalize_entity_name(target), set())
            if len(target_sources) != 1:
                if len(target_sources) > 1:
                    diagnostics.append(
                        _diagnostic(
                            tenant_id=tenant_id,
                            generation_id=generation_id,
                            kind="ambiguous_entity",
                            reference=target,
                            message="explicit file reference resolves to multiple files",
                            identity={"source": chunk.source},
                        )
                    )
                continue
            _target_source, object_id = next(iter(target_sources))
            mention_id = _identity(
                "mention",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": tenant_id,
                    "generation_id": generation_id,
                    "entity_id": object_id,
                    "chunk_id": chunk.id,
                    "mention_text": target,
                },
            )
            if mention_id not in mention_ids:
                mention_ids.add(mention_id)
                mentions.append(
                    SemanticMention(
                        id=mention_id,
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        entity_id=object_id,
                        chunk_id=chunk.id,
                        mention_text=target,
                        extraction_method="explicit_reference",
                        metadata=_chunk_temporal_metadata(chunk),
                    )
                )
            relation_id = _identity(
                "relation",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": tenant_id,
                    "generation_id": generation_id,
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "relation": "references",
                    "evidence_chunk_ids": [chunk.id],
                },
            )
            relations[relation_id] = SemanticRelation(
                id=relation_id,
                tenant_id=tenant_id,
                generation_id=generation_id,
                subject_id=subject_id,
                object_id=object_id,
                relation="references",
                evidence_chunk_ids=(chunk.id,),
                extraction_method="explicit_reference",
                confidence=1.0,
                status="authored",
                pipeline_fingerprint=pipeline_fingerprint,
                corpus_fingerprint=corpus_fingerprint,
                metadata={"source": chunk.source, "target": target},
            )


def _project_alias_mentions(
    ordered_chunks: Sequence[Chunk],
    *,
    file_entities_by_source: Mapping[str, set[str]],
    alias_text_by_chunk: Mapping[str, list[tuple[str, SemanticEntity]]],
    mentions: list[SemanticMention],
    mention_ids: set[str],
    tenant_id: str,
    generation_id: str,
) -> None:
    """Add a mention for each declared alias, on the chunk that declares it.

    Only a chunk whose source names exactly one file, as for link references: the two were one
    loop until 2026-12-08 and this keeps the output that loop wrote.
    """
    for chunk in ordered_chunks:
        if len(file_entities_by_source.get(chunk.source, set())) != 1:
            continue
        for alias, entity in alias_text_by_chunk.get(chunk.id, ()):
            mention_id = _identity(
                "mention",
                {
                    "schema_version": SEMANTIC_GRAPH_SCHEMA_VERSION,
                    "tenant_id": tenant_id,
                    "generation_id": generation_id,
                    "entity_id": entity.id,
                    "chunk_id": chunk.id,
                    "mention_text": alias,
                },
            )
            if mention_id in mention_ids:
                continue
            mention_ids.add(mention_id)
            mentions.append(
                SemanticMention(
                    id=mention_id,
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    entity_id=entity.id,
                    chunk_id=chunk.id,
                    mention_text=alias,
                    extraction_method="metadata",
                    metadata=_chunk_temporal_metadata(chunk),
                )
            )


def _diagnose_kind_conflicts(
    *,
    labels_by_key: Mapping[str, set[EntityKind]],
    entity_by_key: Mapping[tuple[str, EntityKind], SemanticEntity],
    diagnostics: list[SemanticGraphDiagnostic],
    tenant_id: str,
    generation_id: str,
) -> None:
    """Diagnose a label given two or more explicit kinds; an `unknown` kind is no conflict."""
    for normalized, kinds in sorted(labels_by_key.items()):
        if len(kinds) > 1 and "unknown" not in kinds:
            kind_entity_ids = tuple(
                entity_by_key[(normalized, kind)].id for kind in sorted(kinds)
            )
            diagnostics.append(
                _diagnostic(
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    kind="ambiguous_entity",
                    reference=normalized,
                    message=f"entity label {normalized!r} has multiple explicit kinds",
                    entity_ids=kind_entity_ids,
                )
            )


def _project_explicit_relations(
    ordered_chunks: Sequence[Chunk],
    *,
    entity_ids_by_chunk: Mapping[str, dict[str, SemanticEntity]],
    file_entity_by_name: Mapping[str, SemanticEntity],
    ambiguous_names: set[str],
    ambiguous_file_names: set[str],
    relations: dict[str, SemanticRelation],
    diagnostics: list[SemanticGraphDiagnostic],
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> None:
    """Add each declared relation that decodes, and a diagnostic for each that does not."""
    for chunk in ordered_chunks:
        local_entities = entity_ids_by_chunk.get(chunk.id, {})
        for raw in _chunk_relation_specs(chunk):
            decoded = _decode_explicit_relation(
                raw,
                chunk,
                local_entities=local_entities,
                file_entity_by_name=file_entity_by_name,
                ambiguous_names=ambiguous_names,
                ambiguous_file_names=ambiguous_file_names,
                tenant_id=tenant_id,
                generation_id=generation_id,
                pipeline_fingerprint=pipeline_fingerprint,
                corpus_fingerprint=corpus_fingerprint,
            )
            if isinstance(decoded, SemanticGraphDiagnostic):
                diagnostics.append(decoded)
            else:
                relations[decoded.id] = decoded


def build_semantic_graph(
    chunks: Sequence[Chunk],
    *,
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None = None,
    corpus_fingerprint: str | None = None,
) -> SemanticGraphProjection:
    """Build a deterministic graph from explicit metadata and conservative headings.

    The steps run in this order and each adds to the shared relations, mentions and
    diagnostics; `_finalize_graph` sorts them, so only a step's first-wins mention dedup and the
    first chunk per source depend on the chunk order fixed here.
    """
    ordered_chunks = tuple(sorted(chunks, key=lambda chunk: chunk.id))
    state = _discover_entities(ordered_chunks, tenant_id=tenant_id, generation_id=generation_id)
    file_targets, file_entity_by_name, ambiguous_file_names = _file_target_indexes(
        file_entities_by_source=state.file_entities_by_source,
        entity_by_key=state.entity_by_key,
        entity_key_by_id=state.entity_key_by_id,
    )
    relations: dict[str, SemanticRelation] = {}
    _project_supersessions(
        ordered_chunks,
        file_entities_by_source=state.file_entities_by_source,
        relations=relations,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
    _project_dependencies(
        ordered_chunks,
        file_entities_by_source=state.file_entities_by_source,
        file_targets=file_targets,
        relations=relations,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
    _project_references(
        ordered_chunks,
        file_entities_by_source=state.file_entities_by_source,
        file_targets=file_targets,
        relations=relations,
        mentions=state.mentions,
        mention_ids=state.mention_ids,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
    _project_alias_mentions(
        ordered_chunks,
        file_entities_by_source=state.file_entities_by_source,
        alias_text_by_chunk=state.alias_text_by_chunk,
        mentions=state.mentions,
        mention_ids=state.mention_ids,
        tenant_id=tenant_id,
        generation_id=generation_id,
    )
    _diagnose_kind_conflicts(
        labels_by_key=state.labels_by_key,
        entity_by_key=state.entity_by_key,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
    )
    _project_explicit_relations(
        ordered_chunks,
        entity_ids_by_chunk=state.entity_ids_by_chunk,
        file_entity_by_name=file_entity_by_name,
        ambiguous_names=state.ambiguous_names,
        ambiguous_file_names=ambiguous_file_names,
        relations=relations,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
    return _finalize_graph(
        entity_by_key=state.entity_by_key,
        mentions=state.mentions,
        relations=relations,
        diagnostics=state.diagnostics,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
