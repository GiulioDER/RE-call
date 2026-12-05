"""Immutable blue green index generations and their lifecycle."""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast, get_args
from urllib.parse import unquote, urlsplit

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from recall.context import ContextMode, ContextPolicy, StructuredChunk, contextual_passages
from recall.build_progress import BuildCounters, BuildPlan, BuildProgressSink
from recall.cache import (
    EMBEDDING_TEXT_DIGEST_KEY,
    embed_with_cache,
    open_default_cache,
    text_digest,
)
from recall.document import parse_document
from recall.derived_block import has_legacy_derived_block
from recall.dependency_invalidation import build_dependency_projection, write_dependency_projection, dependency_key
from recall.records import admit_record
from recall.embedding_registry import CONTEXT_POLICY_VERSION, context_version_for
from recall.embeddings import (
    Embedder,
    EmbeddingProfile,
    embed_document_groups,
    embedding_profile,
    embedding_profile_id,
)
from recall.generation_lifecycle import (
    ABANDON,
    BUILD,
    DEFAULT_RETAIN_PREVIOUS,
    DEFAULT_RETENTION_DAYS,
    FAIL,
    MARK_VALIDATING,
    PROMOTE,
    READABLE_GENERATION_STATES,
    REBUILD_GRAPH,
    ROLLBACK,
    VALIDATE,
    GenerationState,
    collectable,
)
from recall.generation_store import FTS_STEMMER_PROBE, FTS_STEMMER_PROBE_SQL
from recall.images import IMAGE_MEDIA_TYPES, generation_image
from recall.multimodal import MultimodalError, MultimodalTenantConfig
from recall.generation_types import (  # noqa: F401  # re-exported: public names of this module
    BuildStats,
    ConcurrentIngest,
    ErasureResult,
    GenerationError,
    GenerationNotFound,
    GenerationRecord,
    InvalidGenerationTransition,
    NoActiveGeneration,
    UnsafePromotion,
    ValidationResult,
)
from recall.extraction import (
    ExtractedBlock,
    ExtractedDocument,
    _decode_text,
    chunk_extracted_document,
    strip_nul_from_blocks,
)
from recall.frontmatter import (  # noqa: F401  # with_provenance re-exported
    RECORD_KEY,
    SUPERSEDES,
    legacy_pairing_differs,
    validity_bounds,
    with_provenance,
)
from recall.lineage import (
    IndexManifestV1,
    PipelineIdentity,
    canonical_json,
    canonical_sha256,
)
from recall.manifest import ManifestObjectV1, ObjectReader, VerifiedObject
from recall.observability import METRICS, get_logger
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.semantic_graph import (
    GraphReadiness,
    SemanticGraphProjection,
    build_semantic_graph,
    marker_schema_version,
    semantic_graph_marker as _semantic_graph_marker,
    write_semantic_graph,
)
from recall.supersession_records import pg_delete_removals, pg_record_removals, pg_records
from recall.supersession import resolve_supersession_graph, supersession_rows_sql
from recall.types import Chunk, EvidenceCard

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationArtifactV2

Chunker = Callable[[str], list[str]]

_log = get_logger("generations")
#: The audit event a rescue build records its root under, read back by `rescue_roots` (CCA CODE-016).
RESCUE_BUILT_EVENT = "atomic_rescue_built"
#: The same for a compiled graph build (`recall.compiled_graph.service`), read by `compiled_graph_roots`.
COMPILED_GRAPH_BUILT_EVENT = "compiled_graph_built"
#: An operator's hold on one generation, and its release; the latest of the two per generation
#: decides, so `gc` and `holds` read the same audit rows (`_holds`).
GENERATION_HOLD_EVENT = "generation_hold"
GENERATION_HOLD_RELEASED_EVENT = "generation_hold_released"

TEMPORARY_STORAGE_MULTIPLIER = 2.2
DEFAULT_TABLE_MAX_CHARS = 800
DEFAULT_TABLE_OVERLAP = 80
#: The statistics refresh a finished build issues. Column-limited on purpose: a new generation
#: changes the distribution of exactly the two columns every generation-scoped predicate filters
#: on, and sampling `embedding` or `text` would read tens of thousands of TOASTed values to refresh
#: statistics that one more generation of the same corpus barely moves. See
#: `GenerationManager._refresh_chunk_statistics`.
CHUNK_STATISTICS_SQL = "ANALYZE recall_chunks_v1 (tenant_id, generation_id)"
#: The same refresh for the graph tables `_build_semantic_graph` writes. `entity_kind` too, since
#: the dashboard's corpus graph filters entities on it.
GRAPH_STATISTICS_SQL = (
    "ANALYZE recall_graph_entities_v1 (tenant_id, generation_id, entity_kind)",
    "ANALYZE recall_graph_mentions_v1 (tenant_id, generation_id)",
    "ANALYZE recall_graph_relations_v1 (tenant_id, generation_id)",
    "ANALYZE recall_graph_relation_evidence_v1 (tenant_id, generation_id)",
)


def _context_policy_for_pipeline(pipeline: PipelineIdentity) -> ContextPolicy:
    """Resolve and validate the contextual passage policy recorded in a pipeline."""
    mode = pipeline.embedder.context_mode
    # The registry's own vocabulary and derivation, not a copy: this was the last inline copy of
    # `context_version_for` (the Indexer's was removed for the same reason), so a bump of
    # `CONTEXT_POLICY_VERSION` would have refused every context-profile build here (CCA CODE-001).
    if mode not in get_args(ContextMode):
        raise GenerationError(f"pipeline context mode is unsupported: {mode!r}")
    expected = context_version_for(cast(ContextMode, mode))
    if pipeline.embedder.context_version != expected:
        raise GenerationError(
            f"pipeline context version {pipeline.embedder.context_version!r} does not match "
            f"context mode {mode!r}"
        )
    return ContextPolicy(mode=cast(ContextMode, mode), version=CONTEXT_POLICY_VERSION)


def _context_source(uri: str) -> str:
    """Turn an immutable object URI into the safe root relative label used in passages."""
    parsed = urlsplit(uri)
    if parsed.scheme == "s3":
        return parsed.path.lstrip("/")
    if parsed.scheme == "file":
        return PurePosixPath(parsed.path).name
    return uri


def _secure_generation_text(
    source: str,
    text: str,
    blocks: tuple[ExtractedBlock, ...],
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
) -> tuple[str, tuple[ExtractedBlock, ...]]:
    """Apply the generation write boundary before parsing, chunking, or embedding."""

    if policy is None:
        return text, blocks
    if context is None:
        raise GenerationError("source security policy requires an access context")
    decision = policy.decide(source, context)
    secured_text, _ = policy.redact_with_decision(text, decision)
    secured_blocks = tuple(
        replace(block, text=policy.redact_with_decision(block.text, decision)[0]) for block in blocks
    )
    return secured_text, secured_blocks


def _decoded_secure_text(
    entry: ManifestObjectV1,
    relative_source: str,
    verified: VerifiedObject,
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
    *,
    preserve_bom: bool = False,
) -> tuple[str, tuple[ExtractedBlock, ...]]:
    """A fetched object's text as generation build reads it: UTF 8, NUL free, then secured."""
    try:
        text = verified.data.decode("utf-8" if preserve_bom else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GenerationError(f"{entry.uri} is not valid UTF-8 text") from exc
    # The blocks too: a document with table blocks is chunked from them rather than from `text`,
    # so an unstripped NUL there failed the build at the database.
    blocks, removed = strip_nul_from_blocks(verified.blocks)
    if removed:
        _log.warning(
            "stripped %d NUL byte(s) from the extracted blocks of %s: PostgreSQL text columns "
            "cannot store them",
            removed, entry.uri,
        )
    return _secure_generation_text(
        relative_source, text.replace("\x00", ""), blocks, policy, context
    )


@dataclass(frozen=True)
class _PreparedSource:
    entry: Any
    chunks: list[Chunk]
    embedding_texts: list[str]
    group_key: str


@dataclass(frozen=True)
class _BuildInputs:
    """What every source of one build shares, resolved and checked once before the first."""

    pipeline: PipelineIdentity
    chunker: Chunker
    context_policy: ContextPolicy
    provenance: dict | None
    relative_paths: dict[str, str]
    security_policy_digest: str | None
    grouped_passages: bool
    group_keys: dict[str, str]
    group_fingerprints: dict[str, str]


def _context_groups(
    manifest: "IndexManifestV1", runtime_profile: EmbeddingProfile, grouped_passages: bool,
    excluded_sources: set[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Each object's context group, and each group's fingerprint when the embedder groups passages."""
    group_keys = {
        entry.uri: (entry.context_group_id or entry.uri) for entry in manifest.objects
    }
    group_fingerprints: dict[str, str] = {}
    if grouped_passages:
        grouping_policy = str(
            dict(runtime_profile.dependencies).get(
                "grouping_policy", "manifest-context-group-v1"
            )
        )
        members: dict[str, list[Any]] = {}
        for entry in manifest.objects:
            values = members.setdefault(group_keys[entry.uri], [])
            if excluded_sources is None or entry.uri not in excluded_sources:
                values.append(entry)
        group_fingerprints = {
            key: canonical_sha256(
                {
                    "grouping_policy": grouping_policy,
                    "group_id": key,
                    "members": [
                        {"uri": item.uri, "version_id": item.version_id, "sha256": item.sha256}
                        for item in values
                    ],
                }
            )
            for key, values in members.items()
        }
    return group_keys, group_fingerprints


#: The media types whose body is derived by `parse_frontmatter`. Anything else is chunked as it
#: arrived, so the frontmatter pairing rule cannot have moved its body.
_MARKDOWN_MEDIA_TYPES = frozenset({"text/markdown", "text/x-markdown"})
_BODY_RULE_VERSION_KEY = "body_rule_version"
_BODY_RULE_VERSION = "body-evidence-2026-11-01"
_METADATA_RULE_VERSION_KEY = "metadata_rule_version"
#: Bump whenever the code that derives chunk metadata from a document changes, so sources whose
#: bytes are unchanged are re-derived instead of reused. "recall-record-2026-10-21": the parser
#: learned `recall_record` (`recall.records`), the previous value being
#: "relative-file-paths-2026-08-29".
_METADATA_RULE_VERSION = "recall-record-2026-10-21"
#: The rule before `recall_record`. Two changes since it move derived metadata without moving
#: any reuse term (pipeline fingerprint, body rule, policy digest, context group, sha256): the
#: record parser (#977) and the reading of `supersedes` (#864, 2026-10-02, which bumped nothing:
#: a block sequence, a repeated key or a flow list stored under this rule reads differently now).
#: Both act only on a markdown document whose front matter declares the key, so every other
#: source's chunks stamped with this version are still what this code derives: `_reuse_source`
#: accepts them and restamps them. The global bump re-derived, and re-embedded through any cache
#: miss, every source of every tenant. A later bump narrows the same way only after checking,
#: as here, every un-fingerprinted derivation change since the rule it accepts.
_PRE_RECORD_METADATA_RULE_VERSION = "relative-file-paths-2026-08-29"


def manifest_relative_paths(
    manifest: "IndexManifestV1", *, local_root: Path | None = None,
) -> dict[str, str]:
    """Name manifest sources relative to a fixed local root or the manifest's common directory."""
    if local_root is not None:
        from recall.confinement import within
        from recall.manifest import local_path_for

        root = local_root.resolve()
        paths: dict[str, str] = {}
        for entry in manifest.objects:
            local_path = within(root, local_path_for(entry.uri))
            if local_path is None:
                raise ValueError("manifest source is outside the configured upload root")
            paths[entry.uri] = local_path.relative_to(root).as_posix()
        return paths
    parts = [urlsplit(entry.uri) for entry in manifest.objects]
    if not parts:
        return {}
    origins = {(part.scheme, part.netloc) for part in parts}
    names = {entry.uri: PurePosixPath(urlsplit(entry.uri).path).name for entry in manifest.objects}
    if len(origins) != 1:
        return names
    directories = [PurePosixPath(part.path).parent.parts for part in parts]
    shared: list[str] = []
    for segments in zip(*directories):
        if len(set(segments)) != 1:
            break
        shared.append(segments[0])
    prefix = PurePosixPath(*shared) if shared else None
    if prefix is None:
        return names
    relative: dict[str, str] = {}
    for entry, part in zip(manifest.objects, parts):
        path = PurePosixPath(part.path)
        try:
            relative[entry.uri] = path.relative_to(prefix).as_posix()
        except ValueError:
            relative[entry.uri] = path.name
    return relative


def _metadata_rules_accepted(media_type: str, text: str | None) -> tuple[str, ...]:
    """The metadata rule versions a source's earlier chunks may carry and still be reused.

    Only the current rule for a markdown document whose front matter declares `recall_record` or
    `supersedes`, the two keys whose reading changed without a reuse term (see
    `_PRE_RECORD_METADATA_RULE_VERSION`); `text` None, a markdown text not read yet, counts as
    declaring, so an unknown is never reused on a guess. Also the rule before them for anything
    else, which neither change can have reached. A substring test first: this runs per source of
    every build, and most documents declare neither key.
    """
    if media_type not in _MARKDOWN_MEDIA_TYPES:
        return (_METADATA_RULE_VERSION, _PRE_RECORD_METADATA_RULE_VERSION)
    if text is None or (
        (RECORD_KEY in text or SUPERSEDES in text)
        and not {RECORD_KEY, SUPERSEDES}.isdisjoint(parse_document(text).meta)
    ):
        return (_METADATA_RULE_VERSION,)
    return (_METADATA_RULE_VERSION, _PRE_RECORD_METADATA_RULE_VERSION)


def _body_rule_changed(media_type: str, text: str) -> bool:
    """True when this object's body moved because the frontmatter pairing rule changed.

    A second freshness guard lives in this module and `recall.index`'s trigger does not reach
    it. `_reuse_source` copies an earlier generation's chunks whenever tenant, URI, object
    sha256 and pipeline fingerprint all match, and it returns BEFORE `parse_frontmatter` runs.
    None of those four terms moved when the pairing rule changed, and `PipelineIdentity` covers
    only the schema version, embedder, chunker and FTS configuration, so an object indexed
    before the fix would carry its truncated chunk set into every generation built after it:
    exactly the "stale forever" outcome the index side trigger exists to prevent.

    Narrow, but NOT symmetric with `recall.index._body_derivation_hash`, and the difference is
    worth stating rather than discovering. That one stores its perturbed fingerprint, so an
    affected file rebuilds once and is skipped afterwards. This is a pure function of the
    object's text with nowhere to record that the rebuild already happened, because reuse is
    keyed on tenant, URI, sha256 and pipeline fingerprint and none of those can carry a body
    rule term. The generation path therefore persists a marker in chunk metadata and requires it
    only for this affected subset, so the first post-fix rebuild runs once and later generations
    can reuse that repaired source.

    Fixed by that marker rather than by a new term in `PipelineIdentity`, which would re-embed
    every corpus, or by a body rule column on the reuse path, which would be a schema change; only
    objects that actually contain the defect pay one rebuild.
    """
    return media_type in _MARKDOWN_MEDIA_TYPES and (
        legacy_pairing_differs(text) or has_legacy_derived_block(text)
    )


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


class _StepPrecondition(InvalidGenerationTransition):
    """A build or validate called on a generation in the wrong state.

    It says nothing about the generation, only about the call, so it must not fail the
    generation. It used to: `validate` on a generation another process was still building moved
    that build to `failed`, and the build then died at `_mark_validating` with its embedding spend
    lost; `build` on a VALIDATING generation discarded the finished build (CCA STAKES-001).
    """


def _failure(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2000]


def _effective_corpus_fingerprint(
    manifest: IndexManifestV1, tombstoned_sources: set[str]
) -> str:
    excluded = sorted({entry.uri for entry in manifest.objects} & tombstoned_sources)
    if not excluded:
        return manifest.corpus_fingerprint
    return canonical_sha256(
        {
            "manifest_corpus_fingerprint": manifest.corpus_fingerprint,
            "excluded_sources": excluded,
        }
    )


def _record(row: tuple[Any, ...]) -> GenerationRecord:
    return GenerationRecord(
        tenant_id=str(row[0]),
        generation_id=str(row[1]),
        state=GenerationState(str(row[2])),
        pipeline_fingerprint=str(row[3]),
        corpus_fingerprint=str(row[4]),
        manifest_digest=str(row[5]),
        corpus_version=str(row[6]),
        parent_generation_id=str(row[7]) if row[7] else None,
        failure_reason=str(row[8]) if row[8] else None,
        created_at=row[9],
        activated_at=row[10],
        retired_at=row[11],
    )


_GENERATION_COLUMNS = (
    "tenant_id, generation_id, state, pipeline_fingerprint, corpus_fingerprint, "
    "manifest_digest, corpus_version, parent_generation_id, failure_reason, created_at, "
    "activated_at, retired_at"
)


class GenerationManager:
    """Tenant-scoped generation administration over the versioned v1 tables."""

    def __init__(
        self,
        dsn: str,
        tenant_id: str,
        *,
        actor: str = "recall-cli",
        environment: str | None = None,
        serving_environment: str | None = None,
        fact_write_env: Mapping[str, str] | None = None,
        rescue_env: Mapping[str, str] | None = None,
    ) -> None:
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        self._dsn = dsn
        self.tenant_id = tenant_id
        self.actor = actor
        # Where promotion reads the atomic rescue settings: an MCP caller passes its runtime
        # environment, the server's own configuration; None is the process environment.
        self._rescue_env = rescue_env
        # Where a promote or rollback reads RECALL_FACT_WRITE_DSN when it records stated facts: an
        # MCP caller passes its runtime environment, which holds secrets os.environ does not (CCA
        # ENV-001); None is the process environment.
        self._fact_write_env = fact_write_env
        #: Facts the last `gc` retracted for good; -1 when its retraction failed (the next gc retries).
        self.last_gc_facts_retracted = 0
        #: Facts the last promote or rollback recorded from what the activated generation's memos
        #: state (`recall.stated_facts`); 0 when stating is off; -1 when recording failed (the next
        #: activation retries, since nothing was appended for the facts it missed).
        self.last_stated_facts = 0
        #: Records the last successful promotion committed for memos the outgoing generation held
        #: and the promoted one leaves out (`_record_omitted_supersession`).
        self.last_omitted_records = 0
        # Stripped, as `recall.runtime_route` strips it: a padded "production " was production to
        # the serving route and an unnamed error here (CCA ENV-006). An empty value stays refused,
        # as the route refuses it: reading it as development would switch off certification on
        # promote.
        raw_environment = environment or os.environ.get("RECALL_ENV", "development")
        self.environment = raw_environment.strip().lower()
        if self.environment not in {"development", "test", "production"}:
            raise ValueError(
                f"environment (RECALL_ENV) must be development, test, or production, "
                f"got {raw_environment!r}"
            )
        self.serving_environment = (serving_environment or self.environment).strip().lower()
        if self.serving_environment not in {"development", "test", "production"}:
            raise ValueError(
                f"serving_environment must be development, test, or production, "
                f"got {serving_environment!r}"
            )

    @property
    def certification_required(self) -> bool:
        return self.serving_environment == "production"

    @property
    def dsn(self) -> str:
        return self._dsn

    @property
    def rescue_env(self) -> Mapping[str, str]:
        """The environment the atomic rescue mode, root and missing-artifact policy are read from."""
        return os.environ if self._rescue_env is None else self._rescue_env

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self._dsn, autocommit=True, connect_timeout=10) as conn:
            register_vector(conn)
            conn.execute(
                "SELECT set_config('recall.tenant_id', %s, false)", (self.tenant_id,)
            )
            yield conn

    def _audit(
        self,
        conn: psycopg.Connection,
        event_type: str,
        *,
        generation_id: str | None = None,
        source_uri: str | None = None,
        payload: Mapping[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        event_id = event_id or _new_id("evt")
        conn.execute(
            "INSERT INTO recall_audit_events "
            "(tenant_id, event_id, event_type, actor, generation_id, source_uri, payload) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                self.tenant_id,
                event_id,
                event_type,
                self.actor,
                generation_id,
                source_uri,
                Jsonb(dict(payload or {})),
            ),
        )
        return event_id

    def _lock_tenant_state(self, conn: psycopg.Connection) -> tuple[Any, ...] | None:
        """Lock and read this tenant's (active, previous) generation pointers.

        One statement for abandon, promote, rollback, forget and gc, because the row lock is what
        keeps the active and previous generations from being abandoned or collected while a
        promotion or rollback moves them; a copy that lost FOR UPDATE would reopen that race
        (CCA CODE-020).
        """
        return conn.execute(
            "SELECT active_generation_id, previous_generation_id "
            "FROM recall_tenant_state WHERE tenant_id = %s FOR UPDATE",
            (self.tenant_id,),
        ).fetchone()

    def _generation_chunks(self, conn: psycopg.Connection, generation_id: str) -> list[Chunk]:
        """Every chunk of one generation, in chunk-id order, as the graph builders read them.

        One read for the build's graph step, validation and a graph rebuild: validation compares
        its graph's fingerprint with the build's, so two copies of this read that decoded rows
        differently would fail validation for nothing (CCA CODE-016).
        """
        rows = conn.execute(
            "SELECT chunk_id, source_uri, text, metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s ORDER BY chunk_id",
            (self.tenant_id, generation_id),
        ).fetchall()
        return [
            Chunk(str(row[0]), str(row[1]), str(row[2]), row[3] if isinstance(row[3], dict) else {})
            for row in rows
        ]

    def _require_generation(
        self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
    ) -> GenerationRecord:
        suffix = " FOR UPDATE" if lock else ""
        row = conn.execute(
            f"SELECT {_GENERATION_COLUMNS} FROM recall_generations "
            f"WHERE tenant_id = %s AND generation_id = %s{suffix}",
            (self.tenant_id, generation_id),
        ).fetchone()
        if row is None:
            raise GenerationNotFound(
                f"generation {generation_id!r} does not exist for tenant {self.tenant_id!r}"
            )
        return _record(row)

    def create(
        self,
        manifest: IndexManifestV1,
        pipeline: PipelineIdentity,
        *,
        allow_unverified: bool = False,
        generation_id: str | None = None,
    ) -> GenerationRecord:
        if manifest.tenant_id != self.tenant_id:
            raise GenerationError(
                f"manifest tenant {manifest.tenant_id!r} does not match authenticated tenant "
                f"{self.tenant_id!r}"
            )
        if self.environment == "production":
            pipeline.require_production_identity()
            if allow_unverified and not pipeline.embedder.hosted:
                raise GenerationError("allow_unverified is unavailable in production")
        elif not pipeline.verified and not allow_unverified:
            raise GenerationError(
                "unverified development pipeline requires allow_unverified=True explicitly"
            )
        generation_id = generation_id or _new_id("gen")
        with self._connect() as conn, conn.transaction():
            dimension = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'recall_chunks_v1'::regclass AND attname = 'embedding'"
            ).fetchone()
            actual_dimension = dimension[0] if dimension else None
            if actual_dimension != pipeline.embedder.dimension:
                raise GenerationError(
                    f"pipeline dimension {pipeline.embedder.dimension} does not match "
                    f"recall_chunks_v1 vector({actual_dimension})"
                )
            fts_language = pipeline.fts_configuration.get("language")
            fts_schema = pipeline.fts_configuration.get("schema_version")
            if not isinstance(fts_language, str) or fts_schema != 1:
                raise GenerationError(
                    "FTS configuration requires a language string and schema_version=1"
                )
            try:
                stemmer_probe = conn.execute(
                    f"SELECT {FTS_STEMMER_PROBE_SQL.format('%s::regconfig')}",
                    (fts_language, FTS_STEMMER_PROBE),
                ).fetchone()
            except psycopg.errors.UndefinedObject as exc:
                raise GenerationError(
                    f"PostgreSQL text search configuration {fts_language!r} is absent"
                ) from exc
            assert stemmer_probe is not None  # a SELECT of one expression returns one row
            stored_identity = pipeline.to_dict(for_storage=True)
            # Stored beside the identity, not in it: the fingerprint names the configured
            # pipeline, and this names the server's stemmer that the build will run under.
            stored_identity["fts_stemmer_probe"] = str(stemmer_probe[0])
            state = conn.execute(
                "SELECT active_generation_id FROM recall_tenant_state "
                "WHERE tenant_id = %s FOR UPDATE",
                (self.tenant_id,),
            ).fetchone()
            parent = str(state[0]) if state and state[0] else None
            manifest_sources = [entry.uri for entry in manifest.objects]
            tombstones = (
                {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT source_uri FROM recall_source_tombstones "
                        "WHERE tenant_id = %s AND source_uri = ANY(%s)",
                        (self.tenant_id, manifest_sources),
                    ).fetchall()
                }
                if manifest_sources
                else set()
            )
            corpus_fingerprint = _effective_corpus_fingerprint(manifest, tombstones)
            conn.execute(
                "INSERT INTO recall_generations "
                "(tenant_id, generation_id, state, pipeline_identity, pipeline_fingerprint, "
                "corpus_fingerprint, manifest, manifest_digest, corpus_version, "
                "parent_generation_id, created_by) "
                "VALUES (%s, %s, 'building', %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    self.tenant_id,
                    generation_id,
                    Jsonb(stored_identity),
                    pipeline.fingerprint,
                    corpus_fingerprint,
                    Jsonb(manifest.to_dict()),
                    manifest.digest,
                    manifest.corpus_version,
                    parent,
                    self.actor,
                ),
            )
            conn.execute(
                "INSERT INTO recall_tenant_state (tenant_id) VALUES (%s) "
                "ON CONFLICT (tenant_id) DO NOTHING",
                (self.tenant_id,),
            )
            self._audit(
                conn,
                "generation_created",
                generation_id=generation_id,
                payload={
                    "pipeline_fingerprint": pipeline.fingerprint,
                    "manifest_digest": manifest.digest,
                    "verified_pipeline": pipeline.verified,
                },
            )
            return self._require_generation(conn, generation_id)

    def get(self, generation_id: str) -> GenerationRecord:
        with self._connect() as conn:
            return self._require_generation(conn, generation_id)

    def list_generations(self) -> tuple[GenerationRecord, ...]:
        with self._connect() as conn:
            return self._list_generations(conn)

    def _list_generations(self, conn: psycopg.Connection) -> tuple[GenerationRecord, ...]:
        rows = conn.execute(
            f"SELECT {_GENERATION_COLUMNS} FROM recall_generations "
            "WHERE tenant_id = %s ORDER BY created_at DESC, generation_id",
            (self.tenant_id,),
        ).fetchall()
        return tuple(_record(row) for row in rows)

    def rescue_prune_snapshot(self) -> tuple[tuple[GenerationRecord, ...], set[str], set[str]]:
        """Read the generation records, protected pointers and collected IDs from one snapshot."""
        with self._connect() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            state = conn.execute(
                "SELECT active_generation_id, previous_generation_id "
                "FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
            protected = {str(generation_id) for generation_id in (state or ()) if generation_id}
            return self._list_generations(conn), protected, self._collected_ids(conn)

    def _load_identity(
        self, conn: psycopg.Connection, generation_id: str
    ) -> tuple[IndexManifestV1, PipelineIdentity]:
        row = conn.execute(
            "SELECT manifest, pipeline_identity FROM recall_generations "
            "WHERE tenant_id = %s AND generation_id = %s",
            (self.tenant_id, generation_id),
        ).fetchone()
        if row is None:
            raise GenerationNotFound(generation_id)
        manifest_raw = row[0]
        pipeline_raw = row[1]
        if not isinstance(manifest_raw, Mapping) or not isinstance(pipeline_raw, Mapping):
            raise GenerationError("stored generation identity is malformed")
        return IndexManifestV1.from_dict(manifest_raw), PipelineIdentity.from_dict(pipeline_raw)

    @contextmanager
    def tenant_ingest_lock(self, *, wait_seconds: float = 20.0) -> Iterator[None]:
        """Serialize manifest read through promotion for one tenant."""
        key = f"ingest\x1f{self.tenant_id}"
        with self._connect() as conn:
            deadline = time.monotonic() + wait_seconds
            while True:
                row = conn.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)
                ).fetchone()
                if row is not None and row[0]:
                    break
                if time.monotonic() >= deadline:
                    raise ConcurrentIngest(
                        f"another upload into tenant {self.tenant_id!r} is still running; "
                        "try again shortly"
                    )
                time.sleep(0.25)
            try:
                yield
            finally:
                with suppress(Exception):
                    conn.execute(
                        "SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,)
                    )

    @staticmethod
    def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None:
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (f"{tenant_id}\x1f{source_uri}",),
        )

    def _is_tombstoned(self, conn: psycopg.Connection, source_uri: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (self.tenant_id, source_uri),
        ).fetchone()
        return row is not None

    def tombstoned_sources(self, sources: Collection[str]) -> set[str]:
        """Which of these source URIs have a committed erasure for this tenant."""
        if not sources:
            return set()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s AND source_uri = ANY(%s)",
                (self.tenant_id, sorted(sources)),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def _scrub_sparse_rows(self, conn: psycopg.Connection, chunk_ids: list[str]) -> None:
        """Remove learned sparse sidecars for generation chunks in this transaction."""
        if not chunk_ids:
            return
        sidecar = conn.execute("SELECT to_regclass(%s)", ("recall_sparse_v1",)).fetchone()
        if not (sidecar and sidecar[0]):
            return
        conn.execute(
            "DELETE FROM recall_sparse_v1 "
            "WHERE tenant_id = %s AND chunk_table = %s AND id = ANY(%s)",
            (self.tenant_id, "recall_chunks_v1", chunk_ids),
        )

    def _reuse_source(
        self,
        conn: psycopg.Connection,
        generation_id: str,
        pipeline_fingerprint: str,
        source_uri: str,
        source_sha256: str,
        object_version_id: str,
        *,
        expected_file: str,
        require_body_rule_version: str | None = None,
        accepted_metadata_rules: Sequence[str] = (_METADATA_RULE_VERSION,),
        security_policy_digest: str | None = None,
        context_group_fingerprint: str | None = None,
        require_code_anchor_repo: bool = False,
        code_anchor_repo: str | None = None,
        provenance: dict | None = None,
    ) -> int:
        source = conn.execute(
            "SELECT c.generation_id FROM recall_chunks_v1 c "
            "JOIN recall_generations g "
            "ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
            "WHERE c.tenant_id = %s AND c.source_uri = %s AND c.source_sha256 = %s "
            # A manifest's common root can change while this source's bytes and pipeline do
            # not. Every copied chunk must carry the current derived identity, including when
            # an older generation contains inconsistent file metadata within one source.
            "AND NOT EXISTS (SELECT 1 FROM recall_chunks_v1 prior "
            "WHERE prior.tenant_id = c.tenant_id AND prior.generation_id = c.generation_id "
            "AND prior.source_uri = c.source_uri "
            "AND prior.metadata ->> 'file' IS DISTINCT FROM %s) "
            "AND ((%s::text IS NULL AND c.metadata ->> %s IS NULL) "
            "OR (%s::text IS NOT NULL AND c.metadata ->> %s = %s)) "
            "AND c.metadata ->> %s = ANY(%s) "
            "AND ((%s::text IS NULL AND c.metadata ->> %s IS NULL) "
            "OR (%s::text IS NOT NULL AND c.metadata ->> %s = %s)) "
            "AND (%s::text IS NULL OR c.metadata ->> %s = %s) "
            "AND (NOT %s OR c.metadata -> 'code_anchor' ->> 'repo' "
            "IS NOT DISTINCT FROM %s::text) "
            "AND g.pipeline_fingerprint = %s AND g.state = ANY(%s) "
            "ORDER BY g.activated_at DESC NULLS LAST, g.created_at DESC LIMIT 1",
            (
                self.tenant_id,
                source_uri,
                source_sha256,
                expected_file,
                require_body_rule_version,
                _BODY_RULE_VERSION_KEY,
                require_body_rule_version,
                _BODY_RULE_VERSION_KEY,
                require_body_rule_version,
                _METADATA_RULE_VERSION_KEY,
                list(accepted_metadata_rules),
                security_policy_digest,
                "security_policy_digest",
                security_policy_digest,
                "security_policy_digest",
                security_policy_digest,
                context_group_fingerprint,
                "context_group_fingerprint",
                context_group_fingerprint,
                require_code_anchor_repo,
                code_anchor_repo,
                pipeline_fingerprint,
                list(READABLE_GENERATION_STATES),
            ),
        ).fetchone()
        if source is None:
            return 0
        copied = conn.execute(
            "INSERT INTO recall_chunks_v1 "
            "(tenant_id, generation_id, chunk_id, source_uri, object_version_id, "
            "source_sha256, chunk_ordinal, text, metadata, embedding, indexed_at, "
            "first_indexed_at, tsv) "
            "SELECT tenant_id, %s, chunk_id, source_uri, %s, source_sha256, chunk_ordinal, "
            # Restamped with the current rule: a chunk set reused under an earlier rule that the
            # change could not reach is what this rule derives, and a later narrowed bump must
            # see it as such.
            "text, metadata || %s::jsonb || jsonb_build_object('reused_from_generation', generation_id, "
            "%s::text, %s::text), "
            # `tsv` is derived again, never copied: it is this server's stemming of the text, and
            # PostgreSQL 19 stems some words differently from 18 (19 release notes, E.1.3.5).
            "embedding, clock_timestamp(), COALESCE(first_indexed_at, indexed_at), "
            "to_tsvector((SELECT (g.pipeline_identity #>> '{fts_configuration,language}')::regconfig "
            "FROM recall_generations g WHERE g.tenant_id = recall_chunks_v1.tenant_id "
            "AND g.generation_id = recall_chunks_v1.generation_id), text) "
            "FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (
                generation_id,
                object_version_id,
                Jsonb(provenance or {}),
                _METADATA_RULE_VERSION_KEY,
                _METADATA_RULE_VERSION,
                self.tenant_id,
                str(source[0]),
                source_uri,
            ),
        )
        return copied.rowcount

    def _build_plan(
        self,
        manifest: IndexManifestV1,
        pipeline_fingerprint: str,
        *,
        security_policy_digest: str | None,
        group_fingerprints: Mapping[str, str] | None,
        cache_enabled: bool,
    ) -> BuildPlan:
        """Estimate, before anything is embedded, how much of this build `_reuse_source` can save.

        Read-only, one connection, and bounded by the generation index: it reads only the
        generations that already carry this pipeline fingerprint, which is the first thing
        `_reuse_source` requires. It then applies the other reuse conditions per object, except
        the current manifest file identity and the markdown body and narrowed metadata rules.
        Those rules need each document's text: a memo declaring `recall_record` or `supersedes`
        is counted reusable under the rule
        before them, which `_reuse_source` refuses), so the count is an upper bound.

        Best-effort by design: a failure is reported in the plan and never fails the build,
        because the plan only describes the work.
        """
        total = len(manifest.objects)
        active_id: str | None = None
        active_fingerprint: str | None = None
        generations: list[str] = []
        try:
            with self._connect() as conn:
                active = conn.execute(
                    "SELECT s.active_generation_id, g.pipeline_fingerprint "
                    "FROM recall_tenant_state s LEFT JOIN recall_generations g "
                    "ON g.tenant_id = s.tenant_id AND g.generation_id = s.active_generation_id "
                    "WHERE s.tenant_id = %s",
                    (self.tenant_id,),
                ).fetchone()
                if active is not None and active[0] is not None:
                    active_id = str(active[0])
                    active_fingerprint = None if active[1] is None else str(active[1])
                generations = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT generation_id FROM recall_generations "
                        "WHERE tenant_id = %s AND pipeline_fingerprint = %s "
                        "AND state = ANY(%s)",
                        (self.tenant_id, pipeline_fingerprint, list(READABLE_GENERATION_STATES)),
                    ).fetchall()
                ]
                rows = (
                    conn.execute(
                        "SELECT DISTINCT source_uri, source_sha256, metadata ->> %s, "
                        "metadata ->> 'security_policy_digest', "
                        "metadata ->> 'context_group_fingerprint' "
                        "FROM recall_chunks_v1 "
                        "WHERE tenant_id = %s AND generation_id = ANY(%s)",
                        (_METADATA_RULE_VERSION_KEY, self.tenant_id, generations),
                    ).fetchall()
                    if generations
                    else []
                )
        except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: fail-open (the plan describes the build and must never gate it)
            return BuildPlan(
                total=total,
                reusable=None,
                pipeline_fingerprint=pipeline_fingerprint,
                generations_with_fingerprint=len(generations),
                active_generation_id=active_id,
                active_pipeline_fingerprint=active_fingerprint,
                cache_enabled=cache_enabled,
                estimate_error=f"{type(exc).__name__}: {exc}",
            )
        available: dict[tuple[str, str], list[tuple[Any, Any, Any]]] = {}
        for uri, sha, rule, digest, group in rows:
            available.setdefault((str(uri), str(sha)), []).append((rule, digest, group))
        reusable = 0
        for entry in manifest.objects:
            wanted_group = group_fingerprints.get(entry.uri) if group_fingerprints else None
            if any(
                rule in (_METADATA_RULE_VERSION, _PRE_RECORD_METADATA_RULE_VERSION)
                and digest == security_policy_digest
                and (wanted_group is None or group == wanted_group)
                for rule, digest, group in available.get((entry.uri, entry.sha256), [])
            ):
                reusable += 1
        return BuildPlan(
            total=total,
            reusable=reusable,
            pipeline_fingerprint=pipeline_fingerprint,
            generations_with_fingerprint=len(generations),
            active_generation_id=active_id,
            active_pipeline_fingerprint=active_fingerprint,
            cache_enabled=cache_enabled,
        )

    def _first_indexed_by_ordinal(
        self, conn: psycopg.Connection, source_uri: str, source_sha256: str
    ) -> tuple[dict[int, datetime], datetime | None]:
        """The earliest `first_indexed_at` any live generation holds for each chunk of a source,
        and the earliest any of them holds for the source at these exact bytes.

        `first_indexed_at` is the FIRST write, preserved across re-indexing (`recall.trust`,
        `PgVectorStore.replace_sources`), and `_reuse_source` keeps it. A source written here
        instead, because it changed or because the pipeline fingerprint moved, used to take the
        column default, so a rebuild that reused nothing re-stamped the whole tenant with the build
        time: on 2026-09-23 one such build dated 1,663 memory sources to that afternoon.

        Keyed on `(source_uri, chunk_ordinal)`, not `chunk_id`, because a generation chunk id
        hashes the source digest and the pipeline fingerprint and so never survives an edit or a
        pipeline change. That is the identity the legacy indexer's `md5(path:ordinal)` ids carry,
        so an edited source keeps its dates and an ordinal it never had before is new. An erased
        source has no rows left in any generation, so nothing is carried back into it.

        An ordinal is new only when the TEXT is: a source whose bytes never changed but which a
        changed chunker now splits into more chunks had all of that text at its first write, so its
        new ordinals take the earliest date held for those same bytes, the second value returned
        (owner decision 2026-10-28, CCA BUG-001 of #835). Any edit leaves it None, so appended
        text is still dated by the build that first saw it. One query either way.
        """
        by_ordinal: dict[int, datetime] = {}
        unchanged: datetime | None = None
        for ordinal, first, same_bytes in conn.execute(
            "SELECT chunk_ordinal, min(COALESCE(first_indexed_at, indexed_at)), "
            "min(COALESCE(first_indexed_at, indexed_at)) FILTER (WHERE source_sha256 = %s) "
            "FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND source_uri = %s AND generation_id = ANY(ARRAY("
            "SELECT generation_id FROM recall_generations WHERE tenant_id = %s "
            "AND state = ANY(%s))) "
            "GROUP BY chunk_ordinal",
            (
                source_sha256, self.tenant_id, source_uri, self.tenant_id,
                list(READABLE_GENERATION_STATES),
            ),
        ).fetchall():
            if first is not None:
                by_ordinal[int(ordinal)] = first
            if same_bytes is not None and (unchanged is None or same_bytes < unchanged):
                unchanged = same_bytes
        return by_ordinal, unchanged

    def _write_source(
        self,
        conn: psycopg.Connection,
        generation_id: str,
        source_uri: str,
        object_version_id: str,
        source_sha256: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        fts_language: str,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise GenerationError("chunk and embedding counts do not match")
        first_seen, unchanged_first = self._first_indexed_by_ordinal(conn, source_uri, source_sha256)
        # One `executemany` rather than one round trip per chunk: psycopg pipelines it, and the
        # statement and rows are exactly those the per-chunk loop sent.
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO recall_chunks_v1 "
                "(tenant_id, generation_id, chunk_id, source_uri, object_version_id, "
                "source_sha256, chunk_ordinal, text, metadata, embedding, first_indexed_at, tsv) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                "LEAST(%s::timestamptz, clock_timestamp()), to_tsvector(%s::regconfig, %s))",
                [
                    (
                        self.tenant_id,
                        generation_id,
                        chunk.id,
                        source_uri,
                        object_version_id,
                        source_sha256,
                        int(chunk.metadata["ord"]),
                        chunk.text,
                        Jsonb(chunk.metadata),
                        embedding,
                        first_seen.get(int(chunk.metadata["ord"]), unchanged_first),
                        fts_language,
                        chunk.text,
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
        return len(chunks)

    def _check_build_identity(
        self,
        pipeline: PipelineIdentity,
        embedder: Embedder,
        security_policy: SourceSecurityPolicy | None,
        security_context: AccessContext | None,
    ) -> tuple[EmbeddingProfile, ContextPolicy, str, str | None]:
        """Refuse a build whose embedder, context or security inputs do not match the pipeline."""
        if embedder.dim != pipeline.embedder.dimension:
            raise GenerationError(
                f"embedder dimension {embedder.dim} does not match pipeline identity "
                f"{pipeline.embedder.dimension}"
            )
        if embedder.name != pipeline.embedder.model:
            raise GenerationError(
                f"embedder implementation {embedder.name!r} does not match pipeline model "
                f"{pipeline.embedder.model!r}"
            )
        runtime_profile = embedding_profile(embedder)
        if pipeline.embedder.profile_id is not None:
            if embedding_profile_id(embedder) != pipeline.embedder.profile_id:
                raise GenerationError(
                    f"embedder profile {embedding_profile_id(embedder)!r} does not match "
                    f"pipeline profile {pipeline.embedder.profile_id!r}"
                )
            if runtime_profile.context_version != pipeline.embedder.context_version:
                raise GenerationError(
                    f"embedder context {runtime_profile.context_version!r} does not match "
                    f"pipeline context {pipeline.embedder.context_version!r}"
                )
            if (
                pipeline.embedder.profile_fingerprint is not None
                and runtime_profile.fingerprint() != pipeline.embedder.profile_fingerprint
            ):
                raise GenerationError(
                    "embedder profile fingerprint does not match the pipeline identity"
                )
        context_policy = _context_policy_for_pipeline(pipeline)
        fts_language = pipeline.fts_configuration.get("language")
        if not isinstance(fts_language, str):
            raise GenerationError("pipeline FTS language is malformed")
        if security_policy is not None:
            if security_context is None:
                raise GenerationError(
                    "source security policy requires an access context for generation builds"
                )
            if security_context.tenant != self.tenant_id:
                raise GenerationError("source security context tenant does not match generation")
        security_policy_digest = security_policy.digest if security_policy is not None else None
        return runtime_profile, context_policy, fts_language, security_policy_digest


    def _chunks_for_source(
        self,
        inputs: _BuildInputs,
        entry: ManifestObjectV1,
        verified: VerifiedObject,
        text: str,
        redacted_blocks: Any,
        body_rule_changed: bool,
    ) -> tuple[list[Chunk], list[str]] | None:
        """The chunks of one fetched source and the texts to embed for them; None when empty."""
        pipeline = inputs.pipeline
        chunker = inputs.chunker
        context_policy = inputs.context_policy
        provenance = inputs.provenance
        relative_paths = inputs.relative_paths
        security_policy_digest = inputs.security_policy_digest
        grouped_passages = inputs.grouped_passages
        group_keys = inputs.group_keys
        group_fingerprints = inputs.group_fingerprints
        metadata: dict[str, Any] = dict(verified.metadata)
        body = text
        if entry.media_type in _MARKDOWN_MEDIA_TYPES:
            # Not optional. `recall index` is refused under RECALL_ENV=production
            # (`resolve_runtime_route` forces the generation route there, which `_cmd_index` in
            # `recall.cli_commands.index_search` refuses), so hooking only the index path would
            # leave the one build path that runs in production reading derived blocks as evidence.
            document = parse_document(text)
            metadata = {**metadata, **admit_record(document.meta, entry.uri)}
            body = document.human_body
            try:
                validity_bounds(metadata)
            except ValueError as exc:
                raise GenerationError(f"{entry.uri}: {exc}") from exc
        # Stamped here, after frontmatter has been read and before any chunk is built,
        # so every chunk of every document carries it and no document can override it.
        metadata = with_provenance(metadata, provenance or {})
        metadata[_METADATA_RULE_VERSION_KEY] = _METADATA_RULE_VERSION
        piece_metadata: list[dict[str, Any]] = []
        has_structured_tables = (
            entry.media_type not in _MARKDOWN_MEDIA_TYPES
            and bool(verified.blocks)
            and any(block.kind == "table" for block in verified.blocks)
        )
        if has_structured_tables:
            configuration = pipeline.chunker.configuration
            max_chars = configuration.get("max_chars", DEFAULT_TABLE_MAX_CHARS)
            overlap = configuration.get("overlap", DEFAULT_TABLE_OVERLAP)
            if type(max_chars) is not int or type(overlap) is not int:
                raise GenerationError("chunker configuration has non integer table bounds")
            extracted_document = ExtractedDocument(
                text,
                str(metadata.get("media_type", entry.media_type)),
                metadata,
                redacted_blocks,
            )
            typed_chunks = chunk_extracted_document(
                extracted_document,
                max_chars=max_chars,
                overlap=overlap,
            )
            pieces = [piece for piece, _ in typed_chunks]
            piece_metadata = [chunk_meta for _, chunk_meta in typed_chunks]
        elif callable(getattr(chunker, "pieces", None)):
            # The anchored code chunker needs the file and the repository, which the text does
            # not carry. The path is the one stored as `file` below, decoded, since a manifest URI
            # is percent-encoded and an anchor names the path as the repository spells it.
            typed_pieces = chunker.pieces(  # type: ignore[attr-defined]
                body,
                file=unquote(relative_paths[entry.uri]),
                repo=(provenance or {}).get("project"),
            )
            pieces = [piece for piece, _ in typed_pieces]
            piece_metadata = [piece_meta for _, piece_meta in typed_pieces]
        else:
            pieces = chunker(body)
            piece_metadata = [{} for _ in pieces]
        if not pieces:
            return None
        structured: list[StructuredChunk] = []
        embedding_texts = list(pieces)
        if entry.media_type in _MARKDOWN_MEDIA_TYPES:
            structured, embedding_texts = contextual_passages(
                text,
                body,
                pieces,
                _context_source(entry.uri),
                context_policy,
            )
        chunks: list[Chunk] = []
        for ordinal, piece in enumerate(pieces):
            structured_chunk = structured[ordinal] if structured else None
            chunk_id = hashlib.sha256(
                canonical_json(
                    {
                        "source_uri": entry.uri,
                        "source_sha256": entry.sha256,
                        "pipeline_fingerprint": pipeline.fingerprint,
                        "ordinal": ordinal,
                        "text": piece,
                    }
                )
            ).hexdigest()
            chunks.append(
                Chunk(
                    id=chunk_id,
                    source=entry.uri,
                    text=piece,
                    metadata={
                        **metadata,
                        **piece_metadata[ordinal],
                        **(
                            {_BODY_RULE_VERSION_KEY: _BODY_RULE_VERSION}
                            if body_rule_changed
                            else {}
                        ),
                        "file": relative_paths[entry.uri],
                        "ord": ordinal,
                        "content_hash": entry.sha256,
                        **(
                            {"security_policy_digest": security_policy_digest}
                            if security_policy_digest is not None
                            else {}
                        ),
                        "object_version_id": entry.version_id,
                        "context_mode": context_policy.mode,
                        "context_version": pipeline.embedder.context_version,
                        "text_start": (
                            structured_chunk.start if structured_chunk is not None else None
                        ),
                        "text_end": (
                            structured_chunk.end if structured_chunk is not None else None
                        ),
                        "heading_hierarchy": (
                            list(structured_chunk.headings)
                            if structured_chunk is not None
                            else []
                        ),
                        # What a forget erases the cache entry by, when the vector was not
                        # embedded from the chunk text (`recall.cache.EMBEDDING_TEXT_DIGEST_KEY`).
                        **(
                            {EMBEDDING_TEXT_DIGEST_KEY: text_digest(embedding_texts[ordinal])}
                            if embedding_texts[ordinal] != piece
                            else {}
                        ),
                        **(
                            {"embedding_profile": pipeline.embedder.profile_id}
                            if pipeline.embedder.profile_id is not None
                            else {}
                        ),
                        **(
                            {
                                "context_group_id": group_keys[entry.uri],
                                "context_group_fingerprint": group_fingerprints[
                                    group_keys[entry.uri]
                                ],
                            }
                            if grouped_passages
                            else {}
                        ),
                    },
                )
            )
        return chunks, embedding_texts


    def _persist_dependency_projection(
        self, conn: psycopg.Connection, generation_id: str,
        corpus_fingerprint: str, chunks: Sequence[Chunk],
    ) -> dict[str, Any]:
        """Persist dependency rows and return their marker in the caller's transaction."""
        rows = conn.execute(
            supersession_rows_sql(
                "recall_chunks_v1", source_column="source_uri",
                scope="c.tenant_id = %s AND c.generation_id = %s",
            ), (self.tenant_id, generation_id),
        ).fetchall()
        supersession = resolve_supersession_graph(
            rows, pg_records(conn, self.tenant_id, "recall_chunks_v1"), self.tenant_id,
        )
        timed_rows = conn.execute(
            "SELECT chunk_id, COALESCE(first_indexed_at, indexed_at) FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s", (self.tenant_id, generation_id),
        ).fetchall()
        times = {str(row[0]): row[1] for row in timed_rows}
        asserted_at: dict[str, datetime | None] = {}
        for chunk in chunks:
            key = dependency_key(chunk, supersession.collided)
            moment = times.get(chunk.id)
            previous = asserted_at.get(key)
            if key not in asserted_at or (moment is not None and (previous is None or moment < previous)):
                asserted_at[key] = moment
        projection = build_dependency_projection(
            chunks, tenant_id=self.tenant_id, generation_id=generation_id,
            asserted_at_by_source=asserted_at, corpus_fingerprint=corpus_fingerprint,
            collided=supersession.collided,
        )
        write_dependency_projection(conn, projection)
        return {
            "projection_id": projection.projection_id, "edge_count": len(projection.edges),
            "diagnostic_count": len(projection.diagnostics), "ready": True,
        }

    def _build_semantic_graph(
        self, generation_id: str, pipeline: PipelineIdentity
    ) -> tuple[SemanticGraphProjection, dict[str, Any]]:
        """Build and store both graphs over the chunks this build wrote."""
        with self._connect() as conn, conn.transaction():
            graph_started = time.perf_counter()
            current = self._require_generation(conn, generation_id)
            graph_chunks = self._generation_chunks(conn, generation_id)
            try:
                semantic_graph = build_semantic_graph(
                    graph_chunks,
                    tenant_id=self.tenant_id,
                    generation_id=generation_id,
                    pipeline_fingerprint=pipeline.fingerprint,
                    corpus_fingerprint=current.corpus_fingerprint,
                )
                write_semantic_graph(conn, semantic_graph)
                dependency_marker = self._persist_dependency_projection(
                    conn, generation_id, current.corpus_fingerprint, graph_chunks,
                )
            except BaseException:
                METRICS.increment("recall_graph_build_failure_total")
                METRICS.observe(
                    "recall_graph_latency_ms",
                    (time.perf_counter() - graph_started) * 1000.0,
                )
                raise
            METRICS.increment("recall_graph_build_total")
            METRICS.observe(
                "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
            )
        return semantic_graph, dependency_marker


    def _mark_validating(
        self, generation_id: str, summary: dict[str, Any], *,
        expected_corpus_fingerprint: str | None = None,
    ) -> None:
        """Move the generation from building to validating, recording what the build wrote."""
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := MARK_VALIDATING.refused(current.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            if (
                expected_corpus_fingerprint is not None
                and current.corpus_fingerprint != expected_corpus_fingerprint
            ):
                raise GenerationError("corpus changed during grouped build; retry the generation")
            conn.execute(
                "UPDATE recall_generations SET state = 'validating', "
                "validating_at = clock_timestamp(), validation_summary = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn, "generation_built", generation_id=generation_id, payload=summary
            )


    def build(
        self,
        generation_id: str,
        reader: ObjectReader,
        embedder: Embedder,
        chunker: Chunker,
        provenance: dict | None = None,
        security_policy: SourceSecurityPolicy | None = None,
        security_context: AccessContext | None = None,
        progress: BuildProgressSink | None = None,
        *,
        policy_source_root: Path | None = None,
        multimodal_config: MultimodalTenantConfig | None = None,
    ) -> BuildStats:
        """Build a BUILDING generation from its manifest.

        With `policy_source_root`, all objects must be local and confined to that root.
        Their paths relative to it are the stored file keys and source policy inputs.
        Otherwise the build derives those keys from the manifest's common directory.

        `multimodal_config` supplies the image settings for this build. When omitted, the
        process settings are resolved once, when an image is first embedded.

        `progress`, when given, receives a plan before any embedding, an update at every stage of
        every object, and a final count (see `recall.build_progress`). It observes the build and
        never steers it: without one, nothing below is computed or printed.
        """
        chunks_written = reused_objects = reused_chunks = tombstoned = empty = 0
        embedded_objects = 0
        indexed_sources: list[str] = []
        cache = None
        pending_cache_digests: set[str] = set()
        total_objects = 0

        def _counters(done: int) -> BuildCounters:
            return BuildCounters(
                total=total_objects,
                done=done,
                reused=reused_objects,
                embedded=embedded_objects,
                empty=empty,
                tombstoned=tombstoned,
                chunks_written=chunks_written,
                cache_hits=cache.hits if cache is not None else None,
                cache_misses=cache.misses if cache is not None else None,
            )

        try:
            cache = open_default_cache()
            with self._connect() as conn:
                record = self._require_generation(conn, generation_id)
                if (refusal := BUILD.refused(record.state)) is not None:
                    raise _StepPrecondition(refusal)
                manifest, pipeline = self._load_identity(conn, generation_id)
                grouped_passages = callable(getattr(embedder, "embed_document_groups", None))
                tombstones = (
                    {
                        str(row[0]) for row in conn.execute(
                            "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s",
                            (self.tenant_id,),
                        ).fetchall()
                    }
                    if grouped_passages else set()
                )
            runtime_profile, context_policy, fts_language, security_policy_digest = (
                self._check_build_identity(pipeline, embedder, security_policy, security_context)
            )

            relative_paths = manifest_relative_paths(manifest, local_root=policy_source_root)
            group_keys, group_fingerprints = _context_groups(
                manifest, runtime_profile, grouped_passages, tombstones
            )
            pending_grouped: dict[str, list[_PreparedSource]] = {}
            total_objects = len(manifest.objects)
            if progress is not None:
                progress.planned(
                    self._build_plan(
                        manifest,
                        pipeline.fingerprint,
                        security_policy_digest=security_policy_digest,
                        group_fingerprints=(
                            {
                                entry.uri: group_fingerprints[group_keys[entry.uri]]
                                for entry in manifest.objects
                            }
                            if grouped_passages
                            else None
                        ),
                        cache_enabled=cache is not None,
                    )
                )
            inputs = _BuildInputs(
                pipeline=pipeline,
                chunker=chunker,
                context_policy=context_policy,
                provenance=provenance,
                relative_paths=relative_paths,
                security_policy_digest=security_policy_digest,
                grouped_passages=grouped_passages,
                group_keys=group_keys,
                group_fingerprints=group_fingerprints,
            )
            # A context group is reused or encoded WHOLE. Reuse is decided per source, but a
            # grouped vector depends on every member encoded beside it, so a group whose members
            # split (one copied from an older generation, another re-encoded alone) stored
            # vectors stamped with the full group's fingerprint that no full-group encoding
            # produced, and later builds reused them as such (CCA BUG-001). Once one member
            # cannot be reused, the members already copied are taken back out and queued again,
            # and no later member of the group is reused: one more embedding call rather than a
            # mixed group, as the Indexer already decides (`recall.index`, "complete_context_groups").
            manifest_order = {entry.uri: position for position, entry in enumerate(manifest.objects)}
            work = list(enumerate(manifest.objects))
            unreused_groups: set[str] = set()
            reused_members: dict[str, list[tuple[int, Any, int]]] = {}
            for done, entry in work:
                if progress is not None:
                    progress.update(_counters(done), stage="reading", current=entry.uri)
                relative_source = relative_paths.get(entry.uri, entry.uri)
                decision = None
                if security_policy is not None:
                    assert security_context is not None
                    decision = security_policy.decide(relative_source, security_context)
                    if not decision.allowed:
                        raise GenerationError(
                            f"source {relative_source!r} denied by source security policy: "
                            f"{decision.reason}"
                        )
                fetch_original = getattr(reader, "_fetch_original", None)
                if entry.media_type in IMAGE_MEDIA_TYPES:
                    with self._connect() as conn, ExitStack() as source_transaction:
                        source_transaction.enter_context(conn.transaction())
                        self._source_lock(conn, self.tenant_id, entry.uri)
                        if self._is_tombstoned(conn, entry.uri):
                            tombstoned += 1
                            continue
                        try:
                            if decision is not None and decision.redactions:
                                raise GenerationError(
                                    f"image source {relative_source!r} requires redaction"
                                )
                            fetch_image = fetch_original if callable(fetch_original) else reader.fetch
                            payload = fetch_image(entry).data
                            if multimodal_config is None:
                                multimodal_config = MultimodalTenantConfig.from_env()
                            if progress is not None:
                                source_transaction.close()
                                progress.update(_counters(done), stage="embedding", current=entry.uri)
                                source_transaction.enter_context(conn.transaction())
                                self._source_lock(conn, self.tenant_id, entry.uri)
                                if self._is_tombstoned(conn, entry.uri):
                                    tombstoned += 1
                                    continue
                            image_row, image_vector = generation_image(
                                payload, entry.media_type, entry.uri, embedder, self.tenant_id,
                                config=multimodal_config,
                            )
                        except MultimodalError as exc:
                            raise GenerationError(str(exc)) from exc
                        image_row.metadata.update(
                            file=relative_source,
                            ord=0,
                            content_hash=entry.sha256,
                            object_version_id=entry.version_id,
                        )
                        if security_policy_digest is not None:
                            image_row.metadata["security_policy_digest"] = security_policy_digest
                        chunks_written += self._write_source(
                            conn,
                            generation_id,
                            entry.uri,
                            entry.version_id,
                            entry.sha256,
                            [image_row],
                            [image_vector],
                            fts_language,
                        )
                        embedded_objects += 1
                        indexed_sources.append(entry.uri)
                    continue
                # Reuse is decided from the verified manifest bytes; only markdown also needs
                # its text first (`_body_rule_changed`). So for any other type, on a reader that
                # can separate the two, extraction (pdfplumber, for a PDF) waits until the source
                # is known NOT to be reused. The bytes are verified before reuse either way.
                extract = getattr(reader, "_extract", None)
                anchored_python = (
                    callable(getattr(chunker, "pieces", None))
                    and PurePosixPath(unquote(relative_source)).suffix == ".py"
                )
                extract_after_reuse = (
                    entry.media_type not in _MARKDOWN_MEDIA_TYPES
                    and callable(fetch_original)
                    and callable(extract)
                )
                if extract_after_reuse:
                    assert callable(fetch_original)
                    original = fetch_original(entry)
                else:
                    verified = reader.fetch(entry)
                    text, redacted_blocks = _decoded_secure_text(
                        entry, relative_source, verified, security_policy, security_context,
                        preserve_bom=anchored_python,
                    )

                with self._connect() as conn, conn.transaction():
                    self._source_lock(conn, self.tenant_id, entry.uri)
                    if self._is_tombstoned(conn, entry.uri):
                        tombstoned += 1
                        continue
                    body_rule_changed = not extract_after_reuse and _body_rule_changed(
                        entry.media_type, text
                    )
                    reused = 0
                    if not (grouped_passages and group_keys[entry.uri] in unreused_groups):
                        reused = self._reuse_source(
                            conn,
                            generation_id,
                            pipeline.fingerprint,
                            entry.uri,
                            entry.sha256,
                            entry.version_id,
                            expected_file=relative_source,
                            require_body_rule_version=(
                                _BODY_RULE_VERSION if body_rule_changed else None
                            ),
                            accepted_metadata_rules=_metadata_rules_accepted(
                                entry.media_type, None if extract_after_reuse else text
                            ),
                            security_policy_digest=security_policy_digest,
                            context_group_fingerprint=(
                                group_fingerprints[group_keys[entry.uri]]
                                if grouped_passages
                                else None
                            ),
                            require_code_anchor_repo=anchored_python,
                            code_anchor_repo=(provenance or {}).get("project"),
                            provenance=provenance,
                        )
                    if reused:
                        reused_objects += 1
                        reused_chunks += reused
                        chunks_written += reused
                        indexed_sources.append(entry.uri)
                        if grouped_passages:
                            reused_members.setdefault(group_keys[entry.uri], []).append(
                                (done, entry, reused)
                            )
                        continue

                if extract_after_reuse:
                    assert callable(extract)
                    # Code anchors describe the verified source, whose outer whitespace and BOM
                    # extraction would discard. Authorization and redaction still run below.
                    verified = extract(entry, original)
                    if anchored_python:
                        # Keep extraction's validation, bounds and metadata, but hash the source.
                        try:
                            source_text = original.data.decode("utf-8")
                        except UnicodeDecodeError:
                            # The extracting reader also accepts legacy text encodings. Decode
                            # as it does, without the document-level whitespace trimming.
                            source_text = _decode_text(original.data)
                        verified = replace(verified, data=source_text.encode("utf-8"))
                    text, redacted_blocks = _decoded_secure_text(
                        entry, relative_source, verified, security_policy, security_context,
                        preserve_bom=anchored_python,
                    )
                source_chunks = self._chunks_for_source(
                    inputs, entry, verified, text, redacted_blocks, body_rule_changed
                )
                if source_chunks is None:
                    empty += 1
                    continue
                chunks, embedding_texts = source_chunks
                # PASSAGE encoding: these vectors are what a query is matched against. With an
                # asymmetric model the query encoder produces a different vector for the same
                # text, and a generation built with the wrong one is the right width, scores in
                # range, and silently retrieves worse. Falls back to `embed` for an embedder
                # that only implements the symmetric interface.
                if grouped_passages:
                    # Only a member that contributes text breaks its group's reuse: one that
                    # chunks to nothing has no rows to copy on any build, and the group encoding
                    # never saw it either, so it must not send its siblings back every time.
                    member_group = group_keys[entry.uri]
                    unreused_groups.add(member_group)
                    taken_back = reused_members.pop(member_group, [])
                    if taken_back:
                        with self._connect() as conn, conn.transaction():
                            for position, sibling, copied in taken_back:
                                self._source_lock(conn, self.tenant_id, sibling.uri)
                                conn.execute(
                                    "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s "
                                    "AND generation_id = %s AND source_uri = %s",
                                    (self.tenant_id, generation_id, sibling.uri),
                                )
                                reused_objects -= 1
                                reused_chunks -= copied
                                chunks_written -= copied
                                indexed_sources.remove(sibling.uri)
                                work.append((position, sibling))
                    pending_grouped.setdefault(group_keys[entry.uri], []).append(
                        _PreparedSource(entry, chunks, embedding_texts, group_keys[entry.uri])
                    )
                    # The prepared group owns these buffers until it is encoded. Leaving the
                    # preparation-loop locals alive would retain the final source afterward.
                    del source_chunks, chunks, embedding_texts
                    continue
                if progress is not None:
                    progress.update(_counters(done), stage="embedding", current=entry.uri)
                with self._connect() as conn, conn.transaction():
                    self._source_lock(conn, self.tenant_id, entry.uri)
                    if self._is_tombstoned(conn, entry.uri):
                        tombstoned += 1
                        continue
                    # A forget must wait for cache publication before erasing these vectors.
                    pending_cache_digests = {text_digest(text) for text in embedding_texts} if cache is not None else set()
                    embeddings = embed_with_cache(embedder, embedding_texts, cache, purpose="passage")
                    chunks_written += self._write_source(
                        conn,
                        generation_id,
                        entry.uri,
                        entry.version_id,
                        entry.sha256,
                        chunks,
                        embeddings,
                        fts_language,
                    )
                    embedded_objects += 1
                    indexed_sources.append(entry.uri)
                pending_cache_digests.clear()

            group_count = len(pending_grouped)
            for group_number, group_key in enumerate(tuple(pending_grouped), start=1):
                # Members queued again by the whole-group rule arrive late; encode in manifest
                # order, which is the order a group with no reused member is encoded in.
                prepared_sources = sorted(
                    pending_grouped.pop(group_key),
                    key=lambda prepared: manifest_order[prepared.entry.uri],
                )
                if progress is not None:
                    progress.update(
                        _counters(total_objects),
                        stage=f"embedding context group {group_number}/{group_count}",
                        current=group_key,
                    )
                # A source can be erased after it was prepared. Do not send a group known
                # to have changed to the provider; the final locked transition also catches
                # erasure during encoding or graph construction, including all-reused builds.
                with self._connect() as conn:
                    current = self._require_generation(conn, generation_id)
                    if current.corpus_fingerprint != record.corpus_fingerprint:
                        raise GenerationError(
                            "corpus changed during grouped build; retry the generation"
                        )
                group_texts = [
                    text
                    for prepared in prepared_sources
                    for text in prepared.embedding_texts
                ]
                group_vectors = embed_document_groups(embedder, [group_texts])[0]
                offset = 0
                for prepared in prepared_sources:
                    count = len(prepared.chunks)
                    vectors = group_vectors[offset : offset + count]
                    offset += count
                    with self._connect() as conn, conn.transaction():
                        self._source_lock(conn, self.tenant_id, prepared.entry.uri)
                        if self._is_tombstoned(conn, prepared.entry.uri):
                            tombstoned += 1
                            continue
                        chunks_written += self._write_source(
                            conn,
                            generation_id,
                            prepared.entry.uri,
                            prepared.entry.version_id,
                            prepared.entry.sha256,
                            prepared.chunks,
                            vectors,
                            fts_language,
                        )
                        embedded_objects += 1
                        indexed_sources.append(prepared.entry.uri)
                if offset != len(group_vectors):
                    raise GenerationError(
                        f"context group {group_key!r} returned unconsumed embeddings"
                    )
                # Consume completed groups in their original order and release both the
                # prepared data and encoding scratch before the next group or graph build.
                # Preparation still buffers every changed group before this loop begins.
                del prepared_sources, prepared, group_texts, group_vectors, vectors

            if progress is not None:
                progress.update(_counters(total_objects), stage="building semantic graph")
            semantic_graph, dependency_marker = self._build_semantic_graph(generation_id, pipeline)
            summary = {
                "objects": len(manifest.objects),
                "chunks": chunks_written,
                "reused_objects": reused_objects,
                "reused_chunks": reused_chunks,
                "tombstoned_objects": tombstoned,
                "empty_objects": empty,
                "indexed_sources": sorted(indexed_sources),
                "semantic_graph": _semantic_graph_marker(semantic_graph),
                "dependency_projection": dependency_marker,
            }
            if grouped_passages:
                self._mark_validating(
                    generation_id, summary,
                    expected_corpus_fingerprint=record.corpus_fingerprint,
                )
            else:
                self._mark_validating(generation_id, summary)
            self._refresh_chunk_statistics()
            if progress is not None:
                progress.finished(_counters(total_objects))
            return BuildStats(
                generation_id,
                len(manifest.objects),
                chunks_written,
                reused_objects,
                reused_chunks,
                tombstoned,
                empty,
            )
        except _StepPrecondition:
            raise
        except BaseException as exc:
            try:
                # A failed source transaction leaves no committed rows for forget to discover.
                if cache is not None and pending_cache_digests:
                    try:
                        cache.erase_digests(pending_cache_digests)
                    except Exception:  # BROAD-CATCH: fail-open  # the build's own failure is what is raised
                        # A cache that cannot erase (read only, no digest column, a reader blocking
                        # its checkpoint) would otherwise replace the failure that stopped the build
                        # (CCA DAT-001).
                        _log.exception("erasing the failed build's cached embeddings failed for tenant %r", self.tenant_id)
            finally:
                try:
                    self.fail(generation_id, _failure(exc))
                except InvalidGenerationTransition:
                    pass
            raise
        finally:
            if cache is not None:
                cache.close()

    def _refresh_chunk_statistics(self) -> bool:
        """Refresh the planner's view of the generation just written. Best-effort; never raises.

        A finished build has just added a whole generation to `recall_chunks_v1`, a table every
        tenant and every retained generation share. Autovacuum re-analyzes only once about 10% of
        that table has changed, and one generation is usually far less: measured read-only on
        the serving host on 2026-09-23, the active memory generation held 11,825 rows of about 410,000
        (57 generations), `n_mod_since_analyze` was exactly 11,825, and the planner estimated 41
        rows for it. Until unrelated churn crosses the threshold, every query scoped to the new
        generation (validation, calibration, and then every search after promotion) is planned
        against statistics that do not know it exists.

        `PgVectorStore.analyze_if_stale` is deliberately not reused: it mirrors autovacuum's own
        threshold, so it would decline here for the same reason autovacuum does. A fresh
        generation is unanalyzed by construction, so the refresh is unconditional.

        Best-effort for the same reasons as `PgVectorStore.analyze`: every row is already written
        and validated state is recorded, so a statistics refresh that did not land must not turn a
        correct build into a failed one, and autovacuum still refreshes in the background. A role
        that does not own the table gets `WARNING: permission denied` and a normal return, which
        is the pre-existing behaviour and leaves nothing broken. The ordinary statement timeout
        stays in force, since ANALYZE samples a bounded number of rows whatever the table's size.

        The graph tables have the same problem and get the same refresh, each statement on its
        own so one failure does not skip the rest. Measured on the serving host on 2026-11-27: the code and
        docs generations went live after the last autoanalyze of `recall_graph_entities_v1`,
        the planner estimated 1 entity row for each (they held 4,538 and 3,144), and the
        dashboard's corpus graph statement ran past 300 s on code; after this ANALYZE, 1.5 s.
        """
        refreshed = True
        for statement in (CHUNK_STATISTICS_SQL, *GRAPH_STATISTICS_SQL):
            try:
                with self._connect() as conn:
                    conn.execute(statement)
            except psycopg.Error as exc:
                _log.warning("could not refresh planner statistics (%s): %s", statement, exc)
                refreshed = False
        return refreshed

    def fail(self, generation_id: str, reason: str) -> None:
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := FAIL.refused(current.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            conn.execute(
                "UPDATE recall_generations SET state = 'failed', failure_reason = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (reason[:2000], self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_failed",
                generation_id=generation_id,
                payload={"reason": reason[:2000]},
            )

    def abandon(self, generation_id: str, reason: str) -> None:
        """Move an unprotected READY generation to failed so GC can reclaim it."""
        with self._connect() as conn, conn.transaction():
            state = self._lock_tenant_state(conn)
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := ABANDON.refused(current.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            if generation_id in {str(item) for item in (state or ()) if item}:
                raise InvalidGenerationTransition(
                    f"cannot abandon protected generation {generation_id!r}"
                )
            conn.execute(
                "UPDATE recall_generations SET state = 'failed', failure_reason = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (reason[:2000], self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_abandoned",
                generation_id=generation_id,
                payload={"reason": reason[:2000]},
            )

    def calibration_status_for(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> str:
        status, _ = self._advisory_calibration_for(generation_id, conn=conn)
        return status

    def _advisory_calibration_for(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> tuple[str, CalibrationArtifactV2 | None]:
        from recall.calibration_v2 import CalibrationRepository

        repository = CalibrationRepository(self._dsn, self.tenant_id, actor=self.actor)
        try:
            if conn is None:
                resolution = repository.resolve(generation_id)
            else:
                # A failed SELECT aborts PostgreSQL's whole transaction. The status is
                # advisory during rollback, so isolate the read in a savepoint and keep the
                # recovery update usable when a partially migrated install makes it fail.
                with conn.transaction():
                    resolution = repository.resolve_within(conn, generation_id)
            return str(resolution.status.value), resolution.artifact
        except Exception:  # noqa: BLE001  # BROAD-CATCH: fail-open
            return "unknown", None

    def require_certified_for_production(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> None:
        self._require_certified_calibration(generation_id, conn=conn)

    def _require_certified_calibration(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> CalibrationArtifactV2 | None:
        from recall.calibration_v2 import CalibrationBindingError, CalibrationRepository, CalibrationStatus

        repository = CalibrationRepository(self._dsn, self.tenant_id, actor=self.actor)
        try:
            resolution = (
                repository.resolve_within(conn, generation_id)
                if conn is not None
                else repository.resolve(generation_id)
            )
        except CalibrationBindingError as exc:
            raise UnsafePromotion(
                f"generation {generation_id} cannot go live in production: {exc}"
            ) from exc
        if resolution.status is not CalibrationStatus.CERTIFIED:
            raise UnsafePromotion(
                f"generation {generation_id} cannot go live in production: calibration is "
                f"{resolution.status.value}; run `recall calibration calibrate`"
            )
        return resolution.artifact

    def _require_rescue_artifact(
        self, conn: psycopg.Connection, generation_id: str, calibration: CalibrationArtifactV2 | None
    ) -> None:
        """Check the manifest binding for a certified generation that needs rescue to serve."""
        from recall.atomic_rescue import (
            RESCUE_PROTECTED_TOP,
            AtomicRescueArtifactError,
            atomic_rescue_when_missing,
            read_atomic_rescue_manifest,
        )
        from recall.generation_rescue import active_rescue_root, artifact_manifest
        from recall.rescue_build import rescue_active

        env = self.rescue_env
        if not rescue_active(self.tenant_id, env) or atomic_rescue_when_missing(env) == "skip":
            return
        inventory = conn.execute(
            "SELECT count(*) FROM (SELECT 1 FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s LIMIT %s) AS bounded",
            (self.tenant_id, generation_id, RESCUE_PROTECTED_TOP + 1),
        ).fetchone()
        if inventory is not None and inventory[0] <= RESCUE_PROTECTED_TOP:
            return

        refused = f"generation {generation_id} cannot serve tenant {self.tenant_id!r} under its active atomic rescue"
        if calibration is None:
            raise UnsafePromotion(f"{refused}: its certified calibration has no artifact binding")
        retry = (
            f"Build it with `recall --tenant {self.tenant_id} generation rescue {generation_id}`, "
            "or promote through `recall.generation_promotion`, which builds it first"
        )
        try:
            root = active_rescue_root(self.tenant_id, env)
            if root is None:
                raise AtomicRescueArtifactError("atomic rescue artifact root is unavailable")
            manifest = artifact_manifest(root, generation_id, calibration.calibration_id)
            if manifest.is_file():
                header = read_atomic_rescue_manifest(manifest)
                binding = {
                    "generation_id": generation_id,
                    "calibration_id": calibration.calibration_id,
                    "pipeline_fingerprint": calibration.pipeline_fingerprint,
                    "corpus_fingerprint": calibration.corpus_fingerprint,
                }
                if all(header.get(key) == value for key, value in binding.items()):
                    return
        except AtomicRescueArtifactError as exc:
            raise UnsafePromotion(f"{refused}: {exc}. {retry}") from exc
        raise UnsafePromotion(
            f"{refused}: its artifact is missing or does not match the current calibration. {retry}"
        )

    def _validate(self, generation_id: str) -> ValidationResult:
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := VALIDATE.refused(current.state)) is not None:
                raise _StepPrecondition(refusal)
            row = conn.execute(
                "SELECT manifest, validation_summary FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            ).fetchone()
            if row is None or not isinstance(row[0], Mapping) or not isinstance(row[1], Mapping):
                raise GenerationError("generation has no build summary")
            manifest = IndexManifestV1.from_dict(row[0])
            expected = set(str(item) for item in row[1].get("indexed_sources", []))
            actual_rows = conn.execute(
                "SELECT source_uri, min(source_sha256), min(object_version_id), count(*) "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "GROUP BY source_uri",
                (self.tenant_id, generation_id),
            ).fetchall()
            actual = {str(item[0]) for item in actual_rows}
            if actual != expected:
                # A forget that landed after the build wrote a source erases its rows here too,
                # so the build's own record no longer matches. Still a failure, but one that a
                # re-run fixes, and the operator should be told so rather than handed a diff.
                forgotten = sorted(
                    str(item[0]) for item in conn.execute(
                        "SELECT source_uri FROM recall_source_tombstones "
                        "WHERE tenant_id = %s AND source_uri = ANY(%s)",
                        (self.tenant_id, sorted(expected - actual)),
                    ).fetchall()
                )
                # Only when the forget explains the WHOLE mismatch: an extra row or another
                # missing source is a different fault, and the plain diff below names it.
                if forgotten and actual <= expected and set(forgotten) == expected - actual:
                    raise GenerationError(
                        f"source(s) {forgotten} were forgotten while this generation was being "
                        "built, so its build record no longer matches its rows; re-run the build "
                        "(a new generation from the same manifest) to produce one without them"
                    )
                raise GenerationError(
                    f"generation source mismatch: expected={sorted(expected)}, "
                    f"actual={sorted(actual)}"
                )
            by_uri = {item.uri: item for item in manifest.objects}
            for source_uri, source_hash, version_id, _count in actual_rows:
                entry = by_uri.get(str(source_uri))
                if entry is None or str(source_hash) != entry.sha256 or str(version_id) != entry.version_id:
                    raise GenerationError(f"generation lineage mismatch for {source_uri}")
            chunks = sum(int(item[3]) for item in actual_rows)
            summary = dict(row[1])
            graph_marker = summary.get("semantic_graph")
            if not isinstance(graph_marker, Mapping) or graph_marker.get("ready") is not True:
                raise GenerationError("generation semantic graph is not ready")
            graph_chunks = self._generation_chunks(conn, generation_id)
            graph = build_semantic_graph(
                graph_chunks,
                tenant_id=self.tenant_id,
                generation_id=generation_id,
                pipeline_fingerprint=current.pipeline_fingerprint,
                corpus_fingerprint=current.corpus_fingerprint,
            )
            built_version = marker_schema_version(graph_marker)
            if built_version > graph.schema_version:
                raise GenerationError(
                    "generation semantic graph was built by a newer builder "
                    f"(schema {built_version}, this code {graph.schema_version})"
                )
            if built_version < graph.schema_version:
                # Built by an older builder (a deploy between build and validate): its rows
                # cannot match the current build, and the generation is not corrupt. Replace
                # the graph and its marker in this transaction instead of failing the build.
                write_semantic_graph(conn, graph)
                summary["semantic_graph"] = _semantic_graph_marker(graph)
                self._audit(
                    conn,
                    "generation_graph_upgraded",
                    generation_id=generation_id,
                    payload={
                        "from_schema_version": built_version,
                        "to_schema_version": graph.schema_version,
                    },
                )
            elif (
                graph_marker.get("graph_id") != graph.graph_id
                or graph_marker.get("graph_fingerprint") != graph.fingerprint
            ):
                raise GenerationError("generation semantic graph fingerprint mismatch")
            # Not a repeat of the build's write. A forget between build and validate can change
            # this generation's corpus fingerprint (a manifest source with no rows passes the
            # source check) and the tenant's supersession records, and both feed the projection.
            summary["dependency_projection"] = self._persist_dependency_projection(
                conn, generation_id, current.corpus_fingerprint, graph_chunks,
            )
            summary.update({"validated_sources": len(actual), "validated_chunks": chunks})
            conn.execute(
                "UPDATE recall_generations SET state = 'ready', ready_at = clock_timestamp(), "
                "validation_summary = %s WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_validated",
                generation_id=generation_id,
                payload={"sources": len(actual), "chunks": chunks},
            )
            return ValidationResult(generation_id, len(actual), chunks, GenerationState.READY)

    def validate(self, generation_id: str) -> ValidationResult:
        try:
            return self._validate(generation_id)
        except _StepPrecondition:
            raise
        except BaseException as exc:
            try:
                self.fail(generation_id, _failure(exc))
            except InvalidGenerationTransition:
                pass
            raise

    def rebuild_graph(self, generation_id: str) -> GraphReadiness:
        """Build only the deterministic semantic graph for an existing v1 generation."""
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if current.state == GenerationState.LEGACY_UNVERIFIED:
                raise GenerationError(
                    "legacy_unverified generations have no v1 chunk projection; rebuild the "
                    "generation before building its semantic graph"
                )
            if (refusal := REBUILD_GRAPH.refused(current.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            graph_chunks = self._generation_chunks(conn, generation_id)
            graph_started = time.perf_counter()
            try:
                graph = build_semantic_graph(
                    graph_chunks,
                    tenant_id=self.tenant_id,
                    generation_id=generation_id,
                    pipeline_fingerprint=current.pipeline_fingerprint,
                    corpus_fingerprint=current.corpus_fingerprint,
                )
                write_semantic_graph(conn, graph)
            except BaseException:
                METRICS.increment("recall_graph_build_failure_total")
                METRICS.observe(
                    "recall_graph_latency_ms",
                    (time.perf_counter() - graph_started) * 1000.0,
                )
                raise
            METRICS.increment("recall_graph_build_total")
            METRICS.observe(
                "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
            )
            summary_row = conn.execute(
                "SELECT validation_summary FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            ).fetchone()
            summary = dict(summary_row[0]) if summary_row and isinstance(summary_row[0], Mapping) else {}
            summary["semantic_graph"] = _semantic_graph_marker(graph)
            summary["dependency_projection"] = self._persist_dependency_projection(
                conn, generation_id, current.corpus_fingerprint, graph_chunks,
            )
            conn.execute(
                "UPDATE recall_generations SET validation_summary = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_graph_rebuilt",
                generation_id=generation_id,
                payload=summary["semantic_graph"],
            )
            return graph.readiness()

    def promote(self, generation_id: str, *, unsafe_development: bool = False) -> None:
        if self.certification_required:
            if unsafe_development:
                raise UnsafePromotion(
                    "unsafe_development is unavailable for a tenant served under production"
                )
        elif not unsafe_development:
            raise UnsafePromotion("development promotion requires unsafe_development=True")
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO recall_tenant_state (tenant_id) VALUES (%s) "
                "ON CONFLICT (tenant_id) DO NOTHING",
                (self.tenant_id,),
            )
            state = self._lock_tenant_state(conn)
            target = self._require_generation(conn, generation_id, lock=True)
            if (refusal := PROMOTE.refused(target.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            if self.certification_required:
                calibration = self._require_certified_calibration(generation_id, conn=conn)
                self._require_rescue_artifact(conn, generation_id, calibration)
            active = str(state[0]) if state and state[0] else None
            # The incoming generation must never serve without the claims its omitted memos
            # keep retired. An append failure rolls back the publication with these records.
            omitted_records = self._record_omitted_supersession(conn, active, generation_id)
            if active:
                conn.execute(
                    "UPDATE recall_generations SET state = 'retired', "
                    "retired_at = clock_timestamp() "
                    "WHERE tenant_id = %s AND generation_id = %s AND state = 'active'",
                    (self.tenant_id, active),
                )
            conn.execute(
                "UPDATE recall_generations SET state = 'active', "
                "activated_at = clock_timestamp(), retired_at = NULL "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            )
            conn.execute(
                "UPDATE recall_tenant_state SET active_generation_id = %s, "
                "previous_generation_id = %s, updated_at = clock_timestamp() "
                "WHERE tenant_id = %s",
                (generation_id, active, self.tenant_id),
            )
            self._audit(
                conn,
                "generation_promoted_certified" if self.certification_required else "generation_promoted_unsafe_development",
                generation_id=generation_id,
                payload={"previous_generation_id": active},
            )
        self.last_omitted_records = omitted_records
        # After the commit, best effort, as `gc` retracts: the activation is what serves the memos,
        # and recording what they state must never undo or fail it.
        self.last_stated_facts = self._record_stated_facts_after_activation(generation_id)

    def _record_omitted_supersession(
        self, conn: psycopg.Connection, outgoing: str | None, incoming: str
    ) -> int:
        """Keep retired what a memo left out of the promoted generation retired.

        A memo deleted from disk is pruned by the indexer on a lite or legacy store, which writes a
        forget record (`recall.supersession.SupersessionRecord`); on a generation store the same
        deletion is a source the next promoted generation simply lacks. So the forward promotion
        writes the same records, from the outgoing generation's rows, which a retired generation
        keeps until gc. A rollback writes none: it restores the previous generation, whose memos
        are then indexed again and decide with their own claims. The caller's publication
        transaction owns this connection: a recording failure must abort that transaction.
        """
        if not outgoing or outgoing == incoming:
            return 0
        omitted = [
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT c.source_uri FROM recall_chunks_v1 AS c "
                "WHERE c.tenant_id = %s AND c.generation_id = %s AND NOT EXISTS ("
                "SELECT 1 FROM recall_chunks_v1 AS n WHERE n.tenant_id = c.tenant_id "
                "AND n.generation_id = %s AND n.source_uri = c.source_uri)",
                (self.tenant_id, outgoing, incoming),
            ).fetchall()
        ]
        if not omitted:
            return 0
        return pg_record_removals(
            conn,
            tenant=self.tenant_id,
            table="recall_chunks_v1",
            source_column="source_uri",
            scope="c.tenant_id = %s AND c.generation_id = %s AND c.source_uri = ANY(%s)",
            params=(self.tenant_id, outgoing, omitted),
            sources=omitted,
            withdraw=False,
        )

    def rollback(
        self, *, provisional_reason: str | None = None, expected_target: str | None = None
    ) -> str:
        """Restore the previous generation; with `expected_target`, only if it is still that one.

        `recall.generation_promotion.rollback` builds the target's atomic rescue artifact before it calls this,
        outside the lock, and a promote landing meanwhile moves the previous pointer to a generation
        nothing built for; `expected_target` turns that into a refusal.
        """
        with self._connect() as conn, conn.transaction():
            state = self._lock_tenant_state(conn)
            if not state or not state[1]:
                raise NoActiveGeneration("no previous generation is available for rollback")
            active = str(state[0]) if state[0] else None
            previous = str(state[1])
            if expected_target is not None and previous != expected_target:
                raise InvalidGenerationTransition(
                    f"the rollback target changed from {expected_target} to {previous} while it was "
                    "being prepared (a promote landed); nothing was rolled back, run it again"
                )
            target = self._require_generation(conn, previous, lock=True)
            if (refusal := ROLLBACK.refused(target.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            status, calibration = self._advisory_calibration_for(previous, conn=conn)
            if self.certification_required and status == "certified":
                self._require_rescue_artifact(conn, previous, calibration)
            if active:
                conn.execute(
                    "UPDATE recall_generations SET state = 'ready', retired_at = NULL "
                    "WHERE tenant_id = %s AND generation_id = %s AND state = 'active'",
                    (self.tenant_id, active),
                )
            conn.execute(
                "UPDATE recall_generations SET state = 'active', "
                "activated_at = clock_timestamp(), retired_at = NULL "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, previous),
            )
            conn.execute(
                "UPDATE recall_tenant_state SET active_generation_id = %s, "
                "previous_generation_id = %s, updated_at = clock_timestamp() "
                "WHERE tenant_id = %s",
                (previous, active, self.tenant_id),
            )
            self._audit(
                conn,
                "generation_rolled_back",
                generation_id=previous,
                payload={
                    "replaced_generation_id": active,
                    "calibration_status": status,
                    "provisional_reason": (
                        provisional_reason or "rollback: incident recovery"
                        if status != "certified"
                        else None
                    ),
                },
            )
        # After the commit, as promote does: the rolled back generation's memos may state facts no
        # event records yet (it was built before stating was on, or under another rule).
        self.last_stated_facts = self._record_stated_facts_after_activation(previous)
        return previous

    def record_stated_facts(
        self,
        generation_id: str,
        *,
        env: Mapping[str, str] | None = None,
        write_env: Mapping[str, str] | None = None,
    ) -> int:
        """Record the facts the memos of `generation_id` state (`recall.stated_facts`).

        Reads that generation's chunks through a `GenerationStore` fixed to it, opened with the
        metadata-only sentinel dimension `recall scopes` uses: no vector is read. Returns the facts
        newly recorded; 0 when stating is off for this tenant; -1 when recording failed.
        """
        from recall.generation_store import GenerationStore
        from recall.stated_facts import reconcile_stated_facts

        # Kept in its own name rather than `with ... as`: the inherited `__enter__` answers a plain
        # PgVectorStore, which has no `set_fixed_generation`.
        store = GenerationStore(self._dsn, 1, tenant=self.tenant_id)
        with store:
            store.set_fixed_generation(generation_id)
            report = reconcile_stated_facts(store, env=env, write_env=write_env)
        return report.facts_stated if report.enabled else 0

    def _record_stated_facts_after_activation(self, generation_id: str) -> int:
        try:
            return self.record_stated_facts(generation_id, write_env=self._fact_write_env)
        except Exception:  # BROAD-CATCH: error-translation  # counted, retried by the next activation
            _log.exception("recording the stated facts of %r failed for %r", generation_id, self.tenant_id)
            return -1

    def active_generation_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_generation_id FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        if not row or not row[0]:
            raise NoActiveGeneration(f"tenant {self.tenant_id!r} has no active generation")
        return str(row[0])

    def previous_generation_id(self) -> str | None:
        """The generation `rollback` would restore, or None when there is none."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT previous_generation_id FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        return str(row[0]) if row and row[0] else None

    def servable_manifest(self) -> IndexManifestV1:
        """Continue a pending build or the active corpus, never a rolled-back generation.

        Rollback leaves its outgoing generation READY for recovery. Its activation
        timestamp distinguishes it from a pending build that has never served.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT manifest FROM recall_generations "
                "WHERE tenant_id = %s AND (state = 'active' "
                "OR (state = 'ready' AND activated_at IS NULL)) "
                "ORDER BY created_at DESC, generation_id DESC LIMIT 1",
                (self.tenant_id,),
            ).fetchone()
        if row and isinstance(row[0], Mapping):
            return IndexManifestV1.from_dict(row[0])
        return self.active_manifest()

    def superseded_ready_generations(
        self, keep: str, *, corpus_version_prefix: str | None = None
    ) -> tuple[str, ...]:
        return tuple(
            record.generation_id
            for record in self.list_generations()
            if record.state is GenerationState.READY
            and record.generation_id != keep
            and (
                corpus_version_prefix is None
                or record.corpus_version.startswith(corpus_version_prefix)
            )
        )

    def active_manifest(self) -> IndexManifestV1:
        """Return the manifest for the active generation.

        Desktop uploads are staged in immutable, per-job directories. A new build must carry
        forward only the files that belong to the active corpus, plus the current job. Reading the
        whole tenant upload tree would also pick up files from failed or abandoned jobs.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT g.manifest "
                "FROM recall_tenant_state AS t "
                "JOIN recall_generations AS g "
                "  ON g.tenant_id = t.tenant_id AND g.generation_id = t.active_generation_id "
                "WHERE t.tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        if not row or not isinstance(row[0], Mapping):
            raise NoActiveGeneration(f"tenant {self.tenant_id!r} has no active generation")
        return IndexManifestV1.from_dict(row[0])

    def forget(
        self, source_uri: str, *, legacy_table: str | None = None, withdraw: bool = False,
        erased_texts: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> ErasureResult:
        """Erase a source from every generation, and tombstone it against future builds.

        `legacy_table` additionally erases the adopted v0.8 rows, which migration 0008 leaves
        in place and which remain readable through the legacy API. Pass it whenever the caller
        knows the migration target, or the erasure is only partial.

        A memo that declared `supersedes:` leaves a `SupersessionRecord` in the same transaction
        (`recall.supersession_records`), read from the active generation's copy of it, else the
        newest generation's: a forget keeps retired what it retired, `withdraw` gives that back
        and splices its chain, and also covers a source a record already stands in for.
        `erased_texts` collects exact deleted text and metadata after commit, for the caller's
        cache and rescue cleanup when a build committed while the source lock was awaited.
        """
        if not source_uri:
            raise ValueError("source_uri must be non-empty")
        deleted_texts: list[tuple[str, dict[str, Any]]] = []
        event_id = _new_id("evt")
        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, source_uri)
            state = self._lock_tenant_state(conn)
            selected = {str(item) for item in (state or ()) if item}
            mutable = conn.execute(
                "SELECT generation_id, manifest, corpus_fingerprint FROM recall_generations "
                "WHERE tenant_id = %s AND state != 'legacy_unverified' "
                "FOR UPDATE",
                (self.tenant_id,),
            ).fetchall()
            selected.update(str(row[0]) for row in mutable)
            manifests = {
                str(row[0]): (IndexManifestV1.from_dict(row[1]), str(row[2]))
                for row in mutable
                if isinstance(row[1], Mapping)
            }
            self._audit(
                conn,
                "source_forgotten",
                source_uri=source_uri,
                payload={"generation_ids": sorted(selected)},
                event_id=event_id,
            )
            conn.execute(
                # DO NOTHING, not DO UPDATE: `erased_at` records WHEN an irreversible erasure
                # happened, and re-issuing the request does not move that moment. Updating it
                # let the recorded time of a right-to-erasure action drift forward every time
                # anyone repeated the call. The repeat is still recorded, as its own
                # `source_forgotten` audit event above, so nothing is lost by keeping the first.
                "INSERT INTO recall_source_tombstones "
                "(tenant_id, source_uri, event_id, erased_at) "
                "VALUES (%s, %s, %s, clock_timestamp()) "
                "ON CONFLICT (tenant_id, source_uri) DO NOTHING",
                (self.tenant_id, source_uri, event_id),
            )
            tombstones = {
                str(row[0])
                for row in conn.execute(
                    "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s",
                    (self.tenant_id,),
                ).fetchall()
            }
            for generation_id, (manifest, previous_fingerprint) in manifests.items():
                effective_fingerprint = _effective_corpus_fingerprint(manifest, tombstones)
                conn.execute(
                    "UPDATE recall_generations SET corpus_fingerprint = %s "
                    "WHERE tenant_id = %s AND generation_id = %s",
                    (
                        effective_fingerprint,
                        self.tenant_id,
                        generation_id,
                    ),
                )
                if effective_fingerprint == previous_fingerprint:
                    continue
                invalidated = conn.execute(
                    "UPDATE recall_calibrations SET lifecycle_state = 'superseded', "
                    "superseded_at = clock_timestamp() WHERE tenant_id = %s "
                    "AND generation_id = %s AND lifecycle_state = 'published' "
                    "RETURNING calibration_id",
                    (self.tenant_id, generation_id),
                ).fetchall()
                for row in invalidated:
                    self._audit(
                        conn,
                        "calibration_invalidated",
                        generation_id=generation_id,
                        payload={
                            "calibration_id": str(row[0]),
                            "reason": "source forgotten; corpus fingerprint changed",
                            "previous_corpus_fingerprint": previous_fingerprint,
                            "corpus_fingerprint": effective_fingerprint,
                        },
                    )
            holder = conn.execute(
                "SELECT c.generation_id FROM recall_chunks_v1 AS c "
                "JOIN recall_generations AS g "
                "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
                "WHERE c.tenant_id = %s AND c.source_uri = %s AND c.generation_id = ANY(%s) "
                "ORDER BY (c.generation_id = %s) DESC, g.created_at DESC LIMIT 1",
                (self.tenant_id, source_uri, list(selected), state[0] if state else None),
            ).fetchone()
            pg_record_removals(
                conn,
                tenant=self.tenant_id,
                table="recall_chunks_v1",
                source_column="source_uri",
                scope="c.tenant_id = %s AND c.generation_id = %s AND c.source_uri = ANY(%s)",
                params=(self.tenant_id, holder[0] if holder else None, [source_uri]),
                sources=[source_uri],
                withdraw=withdraw,
            )
            removed = 0
            if selected:
                returning = "chunk_id, text, metadata" if erased_texts is not None else "chunk_id"
                rows = conn.execute(
                    "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s "
                    f"AND generation_id = ANY(%s) AND source_uri = %s RETURNING {returning}",  # noqa: S608  # fixed columns
                    (self.tenant_id, list(selected), source_uri),
                ).fetchall()
                removed = len(rows)
                if erased_texts is not None:
                    deleted_texts.extend((str(row[1]), row[2] or {}) for row in rows)
                self._scrub_sparse_rows(conn, [str(row[0]) for row in rows])
                # Chunk foreign keys remove mentions and relation evidence. Relations and
                # entities are derived rows, so remove any that no longer have surviving support
                # and leave the generation marker mismatched until an explicit graph rebuild.
                # Deleting EVERY evidence-less relation in these generations, not only those that
                # cited the rows just removed, is safe (DEF-11): `SemanticRelation` refuses a
                # relation with no evidence (`recall/semantic_graph/_model.py`), and
                # `write_semantic_graph` writes each relation's evidence in the same transaction,
                # so the only orphans are ones a deleted chunk left behind.
                conn.execute(
                    "DELETE FROM recall_graph_relations_v1 r "
                    "WHERE r.tenant_id = %s AND r.generation_id = ANY(%s) "
                    "AND NOT EXISTS (SELECT 1 FROM recall_graph_relation_evidence_v1 e "
                    "WHERE e.tenant_id = r.tenant_id AND e.generation_id = r.generation_id "
                    "AND e.relation_id = r.relation_id)",
                    (self.tenant_id, list(selected)),
                )
                conn.execute(
                    "DELETE FROM recall_graph_entities_v1 e "
                    "WHERE e.tenant_id = %s AND e.generation_id = ANY(%s) "
                    "AND NOT EXISTS (SELECT 1 FROM recall_graph_mentions_v1 m "
                    "WHERE m.tenant_id = e.tenant_id AND m.generation_id = e.generation_id "
                    "AND m.entity_id = e.entity_id) "
                    "AND NOT EXISTS (SELECT 1 FROM recall_graph_relations_v1 r "
                    "WHERE r.tenant_id = e.tenant_id AND r.generation_id = e.generation_id "
                    "AND (r.subject_id = e.entity_id OR r.object_id = e.entity_id))",
                    (self.tenant_id, list(selected)),
                )
            if legacy_table is not None:
                # Migration 0008 adopts a v0.8 install's rows in place: they stay in the legacy
                # table and remain readable through the legacy API. Erasing only
                # recall_chunks_v1 would write the tombstone and leave the actual data on disk,
                # which on a right-to-erasure path is worse than refusing outright. Same
                # transaction, so the tombstone and the deletion cannot diverge.
                if not legacy_table.isidentifier():
                    raise ValueError("legacy_table must be a valid SQL identifier")
                exists = conn.execute(
                    "SELECT to_regclass(%s) IS NOT NULL", (legacy_table,)
                ).fetchone()
                if exists and exists[0]:
                    legacy_ids = pg_delete_removals(
                        conn,
                        tenant=self.tenant_id,
                        table=legacy_table,
                        sources=[source_uri],
                        withdraw=withdraw,
                        quote_table=True,
                        erased_texts=deleted_texts if erased_texts is not None else None,
                    )
                    removed += len(legacy_ids)
            result = ErasureResult(source_uri, tuple(sorted(selected)), removed, event_id)
        if erased_texts is not None:
            erased_texts.extend(deleted_texts)
        return result

    def gc(
        self,
        *,
        now: datetime | None = None,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        retain_previous: int = DEFAULT_RETAIN_PREVIOUS,
    ) -> tuple[str, ...]:
        """Delete, irreversibly, this tenant's retired and failed generations past retention.

        The active and previous generations are never deleted, nor is one under an operator's
        hold (`hold`), and a held one takes no `retain_previous` place. Retired generations are
        kept, newest first, until `retain_previous` are held, and the previous generation counts
        toward that number; failed generations get no such protection. Age is `retired_at`, else
        `created_at`, against `retention_days`. After the commit it retracts, for good, the facts
        whose memos no remaining generation holds (`retract_collected_facts`); a failed retraction
        sets `last_gc_facts_retracted` to -1 and the next gc completes it. Returns the deleted
        generation ids.
        """
        if retention_days < 0 or retain_previous < 0:
            raise ValueError("retention_days and retain_previous cannot be negative")
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=retention_days)
        with self._connect() as conn, conn.transaction():
            state = self._lock_tenant_state(conn)
            protected = {str(item) for item in (state or ()) if item} | set(self._holds(conn))
            rows = conn.execute(
                "SELECT generation_id, state, COALESCE(retired_at, created_at) AS age "
                "FROM recall_generations WHERE tenant_id = %s "
                "AND state IN ('retired', 'failed') "
                "ORDER BY COALESCE(retired_at, created_at) DESC",
                (self.tenant_id,),
            ).fetchall()
            delete = collectable(
                ((str(row[0]), GenerationState(row[1]), row[2]) for row in rows),
                protected=protected,
                previous=str(state[1]) if state and state[1] else None,
                retain_previous=retain_previous,
                cutoff=cutoff,
            )
            if delete:
                chunk_rows = conn.execute(
                    "SELECT chunk_id FROM recall_chunks_v1 "
                    "WHERE tenant_id = %s AND generation_id = ANY(%s)",
                    (self.tenant_id, delete),
                ).fetchall()
                conn.execute(
                    "DELETE FROM recall_generations WHERE tenant_id = %s "
                    "AND generation_id = ANY(%s)",
                    (self.tenant_id, delete),
                )
                self._scrub_sparse_rows(conn, [str(row[0]) for row in chunk_rows])
                self._audit(conn, "generation_gc", payload={"generation_ids": delete})
        # After the commit: the deletion is what makes a memo unrecoverable, and the retraction is
        # best effort. Every gc runs it, deleting or not, so one that failed is completed by the
        # next (it reads the collected generations from the audit trail, not from this call).
        try:
            self.last_gc_facts_retracted = self.retract_collected_facts()
        except Exception:  # BROAD-CATCH: error-translation  # counted, retried by the next gc
            _log.exception("retracting the facts of collected generations failed for %r", self.tenant_id)
            self.last_gc_facts_retracted = -1
        return tuple(delete)

    def hold(self, generation_id: str, reason: str) -> None:
        """Keep `generation_id` from every `gc`, whatever its age or rank, until `release_hold`.

        Recorded in the audit trail under the tenant lock `gc` takes, so a hold outlives the
        process, names its actor and reason, and cannot land between a gc's read and its delete.
        Holding a held generation replaces its reason.
        """
        if not reason.strip():
            raise ValueError("a hold must name its reason")
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            self._require_generation(conn, generation_id)
            self._audit(
                conn, GENERATION_HOLD_EVENT, generation_id=generation_id, payload={"reason": reason}
            )

    def release_hold(self, generation_id: str) -> None:
        """End the hold on `generation_id`; the next `gc` may collect it."""
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            if generation_id not in self._holds(conn):
                raise InvalidGenerationTransition(f"generation {generation_id!r} is not held")
            self._audit(conn, GENERATION_HOLD_RELEASED_EVENT, generation_id=generation_id)

    def holds(self) -> dict[str, str]:
        """Every generation of this tenant under a hold, with the reason it was placed for."""
        with self._connect() as conn:
            return self._holds(conn)

    def _holds(self, conn: psycopg.Connection) -> dict[str, str]:
        rows = conn.execute(
            "SELECT DISTINCT ON (generation_id) generation_id, event_type, payload->>'reason' "
            "FROM recall_audit_events WHERE tenant_id = %s AND event_type IN (%s, %s) "
            "ORDER BY generation_id, created_at DESC",
            (self.tenant_id, GENERATION_HOLD_EVENT, GENERATION_HOLD_RELEASED_EVENT),
        ).fetchall()
        return {
            str(generation_id): str(reason)
            for generation_id, event_type, reason in rows
            if event_type == GENERATION_HOLD_EVENT
        }

    def collected_generation_ids(self) -> set[str]:
        """Every generation any gc of this tenant deleted, read from the audit trail.

        What a gc cannot finish (a fact retraction, an atomic rescue artifact Windows would not
        delete) is retried from this, since the generation rows are gone by then.
        """
        with self._connect() as conn:
            return self._collected_ids(conn)

    def record_rescue_root(self, generation_id: str, root: str) -> None:
        """Record that an atomic rescue artifact of `generation_id` is built under `root`.

        So a forget run where RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is not set still finds what the
        rescue keeps (`recall.generation_rescue.forget_roots`).
        """
        with self._connect() as conn:
            self._audit(conn, RESCUE_BUILT_EVENT, generation_id=generation_id, payload={"root": root})

    def rescue_roots(self) -> set[str]:
        """Every root an atomic rescue of this tenant was built under, read from the audit trail."""
        return self._recorded_roots(RESCUE_BUILT_EVENT)

    def record_compiled_graph_root(self, root: str) -> None:
        """`record_rescue_root` for the compiled graph, whose artifacts are not per generation."""
        with self._connect() as conn:
            self._audit(conn, COMPILED_GRAPH_BUILT_EVENT, payload={"root": root})

    def compiled_graph_roots(self) -> set[str]:
        """Every root a compiled graph of this tenant was built under, read from the audit trail."""
        return self._recorded_roots(COMPILED_GRAPH_BUILT_EVENT)

    def _recorded_roots(self, event_type: str) -> set[str]:
        with self._connect() as conn:
            return {
                str(root)
                for (root,) in conn.execute(
                    "SELECT DISTINCT payload->>'root' FROM recall_audit_events "
                    "WHERE tenant_id = %s AND event_type = %s",
                    (self.tenant_id, event_type),
                ).fetchall()
                if root
            }

    def _collected_ids(self, conn: psycopg.Connection) -> set[str]:
        return {
            str(generation_id)
            for (payload,) in conn.execute(
                "SELECT payload FROM recall_audit_events "
                "WHERE tenant_id = %s AND event_type = 'generation_gc'",
                (self.tenant_id,),
            ).fetchall()
            for generation_id in (payload or {}).get("generation_ids", ())
        }

    def retract_collected_facts(
        self, *, env: Mapping[str, str] | None = None, collected: Collection[str] | None = None
    ) -> int:
        """Retract, for good, the facts whose memos gc has removed from every generation.

        A memo a promoted generation left out stays recoverable while any generation holds it (a
        rollback re-activates it), so until then its facts are only hidden at read time
        (`recall.provenance_controller.absent_fact_ids`). Once gc deletes the last generation
        holding it, nothing can bring it back, and this appends a permanent `retracted` event
        (SOURCE_REMOVED, writer `recall_generation_gc`) for every live application of each fact
        that has a card from a collected generation and whose every card names a memo no
        remaining generation holds. A card whose name was not known when this started (applied
        meanwhile) counts as held. Returns the number of facts retracted.

        `collected` defaults to every generation any gc of this tenant deleted, read from the
        audit trail, which is what lets a later gc finish a retraction an earlier one failed.
        """
        from recall.fact_ledger import GC_RETRACTION_WRITER, PostgresFactLedger
        from recall.fact_retraction import FACT_WRITE_DSN_ENV
        from recall.provenance_controller import DecisionCode, erasure_lock_for

        environment = os.environ if env is None else env
        dsn = environment.get(FACT_WRITE_DSN_ENV, "").strip() or self._dsn
        ledger = PostgresFactLedger(dsn, tenant_id=self.tenant_id)
        names = sorted({
            card.source
            for event in ledger.events
            if event.event_type == "asserted"
            for card in event.evidence_cards
        })
        if not names:
            return 0
        with self._connect() as conn:
            if collected is None:
                collected = self._collected_ids(conn)
            if not collected:
                return 0
            # Every memo the remaining generations hold, by each of its names and its bytes. A
            # card names its memo by `file`, which is relative to ITS generation's manifest
            # common directory, so the same memo carries another name in a generation whose
            # manifest spans more or fewer directories. Matching the name exactly read that memo
            # as gone and retracted its facts for good while it was still served (CCA STAKES-002).
            rows = conn.execute(
                "SELECT DISTINCT source_uri, metadata->>'file', metadata->>'content_hash' "
                "FROM recall_chunks_v1 WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchall()
        held = {str(value) for row in rows for value in row[:2] if value is not None}
        held_digests = {str(row[2]) for row in rows if row[2] is not None}
        held_paths = tuple(sorted(held))
        known = set(names)
        removed = set(collected)

        def still_held(card: EvidenceCard) -> bool:
            # Conservative on purpose, because a retraction cannot be undone: the same bytes
            # anywhere, or a remaining name that is the card's name under a longer or a shorter
            # common directory (one path a suffix of the other), counts as held.
            if card.source in held or card.source_digest in held_digests:
                return True
            suffix = "/" + card.source
            return any(
                path.endswith(suffix) or card.source.endswith("/" + path) for path in held_paths
            )

        def gone(card: EvidenceCard) -> bool:
            # GC cannot establish the absence of evidence outside the generations it collected
            # (legacy tables can still hold it), so that evidence conservatively survives.
            return card.generation_id in removed and card.source in known and not still_held(card)

        def touched(card: EvidenceCard) -> bool:
            return card.generation_id in removed

        # Exclusive, as a forget holds it: `retract_forgotten` locks only the keys of its first
        # plan, so an application landing between its two reads was retracted without its key's
        # lock (CCA DAT-004, owner decision 2026-11-18). gc's own transaction has committed by
        # now, so this waits holding no other lock, and it takes the key locks after this one, in
        # the order applications and forgets take them.
        with erasure_lock_for(ledger, shared=False):
            written = ledger.retract_forgotten(
                tenant_id=self.tenant_id, touched=touched, gone=gone,
                writer=GC_RETRACTION_WRITER, decision_code=DecisionCode.SOURCE_REMOVED,
            )
        return len({fact_id for event in written for fact_id in event.supersedes_fact_ids})
