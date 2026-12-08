"""Immutable blue green index generations and their lifecycle."""

from __future__ import annotations

import os
import time
from collections.abc import Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from recall.build_progress import BuildCounters, BuildProgressSink
from recall.cache import (
    embed_with_cache,
    open_default_cache,
    text_digest,
)
from recall.embeddings import (
    Embedder,
    embed_document_groups,
)
from recall.generation_lifecycle import (
    ABANDON,
    BUILD,
    FAIL,
    MARK_VALIDATING,
    PROMOTE,
    ROLLBACK,
    GenerationState,
)
from recall.generation_source_build import (
    DEFAULT_TABLE_MAX_CHARS as DEFAULT_TABLE_MAX_CHARS,
    DEFAULT_TABLE_OVERLAP as DEFAULT_TABLE_OVERLAP,
    Chunker,
    GenerationSourceBuildMixin,
    _BuildInputs,
    _METADATA_RULE_VERSION as _METADATA_RULE_VERSION,
    _PreparedSource,
    _body_rule_changed as _body_rule_changed,
    _context_groups,
    _context_policy_for_pipeline as _context_policy_for_pipeline,
    _decoded_secure_text as _decoded_secure_text,
    _secure_generation_text as _secure_generation_text,
    manifest_relative_paths,
)
from recall.generation_validation import GenerationValidationMixin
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
    _StepPrecondition,
    _effective_corpus_fingerprint,
    _failure,
    _new_id,
)
from recall.generation_retention import (  # noqa: F401  # re-exported: public names of this module
    COMPILED_GRAPH_BUILT_EVENT,
    GENERATION_HOLD_EVENT,
    GENERATION_HOLD_RELEASED_EVENT,
    RESCUE_BUILT_EVENT,
    GenerationRetentionMixin,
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
)
from recall.manifest import ObjectReader
from recall.observability import get_logger
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.semantic_graph import (
    semantic_graph_marker as _semantic_graph_marker,
)
from recall.supersession_records import pg_record_removals
from recall.types import Chunk

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationArtifactV2

_log = get_logger("generations")

TEMPORARY_STORAGE_MULTIPLIER = 2.2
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


class GenerationManager(
    GenerationRetentionMixin,
    GenerationSourceBuildMixin,
    GenerationValidationMixin,
):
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
                security_policy=security_policy,
                security_context=security_context,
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
                preparation = self._prepare_or_reuse_source(
                    generation_id, reader, entry, relative_source, fetch_original, inputs, unreused_groups,
                )
                if preparation.tombstoned:
                    tombstoned += 1
                    continue
                reused = preparation.reused_chunks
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
                source_chunks = preparation.source_chunks
                del preparation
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
