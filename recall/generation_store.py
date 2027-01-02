"""Store view pinned to one tenant's active immutable generation.

Chunk rows are never written through it: every chunk mutation raises `ImmutableGenerationError`.
It is not read-only, though. `delete_sources` is erasure (`GenerationManager.forget`, one
transaction per source: irreversible, and tombstoned against every future build), and the graph
projection is written and deleted here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

import psycopg

from recall.generation_queries import (
    GENERATION_DENSE_SEARCH_ENV as GENERATION_DENSE_SEARCH_ENV,
)
from recall.generation_queries import (
    _generation_dense_search as _generation_dense_search,
)
from recall.generation_reader import (
    FTS_STEMMER_PROBE as FTS_STEMMER_PROBE,
    FTS_STEMMER_PROBE_SQL as FTS_STEMMER_PROBE_SQL,
    GenerationReader,
    ImmutableGenerationError as ImmutableGenerationError,
    stemmer_probes as stemmer_probes,
)
from recall.observability import METRICS, get_logger
from recall.index_graph import (
    GraphReadiness,
    SemanticGraphProjection,
    delete_semantic_graph,
    load_semantic_graph,
    read_graph_readiness,
    write_semantic_graph,
)
from recall.store import (
    EdgeCandidates,
    SupersessionGraph,
)
from recall.store_supersession import read_pg_supersession_graph
from recall.supersession_hold import HeldSupersession
from recall.supersession_records import pg_pruned_hold_subjects, pg_record_revision
from recall.support import COVERAGE_EVENT, latest_calibration_event
from recall.types import Chunk

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationResolution
    from recall.rescue_build import RescueRoots

_log = get_logger(__name__)


#: How long a resolved calibration verdict may be served without re-reading the database, in
#: seconds. The cache key already retires an entry when the active generation changes, so this
#: bound only covers the rarer event of the SAME generation being recalibrated in place by an
#: administrative action. Thirty seconds keeps that window shorter than any human loop while
#: removing the per query round trips from `trusted_search`.
CALIBRATION_RESOLUTION_TTL_S = 30.0


#: How long a search reuses a calibration's near-miss coverage report before reading it again.
_COVERAGE_TTL_S = 300.0


class GenerationStore(GenerationReader):
    """The retrieval surface for v1, scoped to a request-consistent active generation."""

    _calibration_resolution: tuple[tuple[str, str, str], CalibrationResolution, float] | None = None
    _newest_indexed_at_cache: tuple[tuple[str, str], datetime | None] | None = None

    def _init_generation_state(self) -> None:
        super()._init_generation_state()
        # The cached calibration resolution is tenant derived too; the key would catch a stale
        # entry anyway, but a view should never start life holding another tenant's verdict.
        self._calibration_resolution = None
        self._newest_indexed_at_cache = None
        self._coverage_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}

    def atomic_rescue_manifest(self, root: str | Path, generation_id: str, calibration_id: str | None) -> Path:
        """The atomic rescue manifest the trust gate loads for this generation and calibration
        (`recall.generation_rescue.artifact_manifest`: keyed by both, with the old key as fallback)."""
        from recall.generation_rescue_store import artifact_manifest

        return artifact_manifest(root, generation_id, calibration_id)

    def atomic_rescue_roots(self, env: Mapping[str, str] | None) -> RescueRoots:
        """The roots a forget erases this tenant's atomic rescue under (`recall.generation_rescue.forget_roots`)."""
        from recall.generation_rescue_store import forget_roots
        from recall.rescue_build import RescueRoots

        return RescueRoots(*forget_roots(self._dsn, self.tenant, env=env))

    def erase_atomic_rescue(
        self, roots: Sequence[Path], texts: Sequence[str], sources: Sequence[str]
    ) -> tuple[int, int, list[str]]:
        """Erase what the atomic rescue keeps of forgotten chunks under each of `roots`: ``(views
        erased, artifacts removed, roots that failed)``. A root that fails is logged and named, and
        the others are still erased (`recall.generation_rescue.erase_forgotten`). Every generation of
        the tenant is searched, collected ones too, since an earlier cleanup of theirs can have failed."""
        from recall import generation_rescue_store as generation_rescue
        from recall.generation_repository import GenerationRepository
        from recall.rescue_build import ROOT_ENV

        if not roots:
            return 0, 0, []
        manager = GenerationRepository(self._dsn, self.tenant)
        generations = sorted(
            {record.generation_id for record in manager.list_generations()} | manager.collected_generation_ids()
        )
        views_erased = artifacts_removed = 0
        failed_roots: list[str] = []
        for root in roots:
            try:
                erased, removed = generation_rescue.erase_forgotten(
                    generations, texts, sources, env={ROOT_ENV: str(root)}
                )
            except Exception:  # BROAD-CATCH: error-translation  # the other roots are still erased; this one is named
                _log.exception("atomic rescue erasure under %s failed for tenant %r", root, self.tenant)
                failed_roots.append(str(root))
                continue
            views_erased += erased
            artifacts_removed += removed
        return views_erased, artifacts_removed, failed_roots

    def load_semantic_graph(self, generation_id: str | None = None) -> SemanticGraphProjection | None:
        """Load the semantic graph for the pinned or active generation."""
        target = generation_id or self._generation_id()
        return self._with_retry(lambda conn: load_semantic_graph(conn, self._tenant, target))

    def load_generation_graph(
        self, tenant_id: str, generation_id: str
    ) -> SemanticGraphProjection | None:
        """Graph-store contract adapter with explicit tenant and generation binding."""
        if tenant_id != self._tenant:
            raise ValueError("graph store tenant does not match this GenerationStore")
        return self.load_semantic_graph(generation_id)

    def write_generation_graph(self, graph: SemanticGraphProjection) -> None:
        """Persist one complete graph atomically without changing generation metadata."""
        if graph.tenant_id != self._tenant:
            raise ValueError("graph tenant does not match this GenerationStore")

        def _op(conn: psycopg.Connection) -> None:
            with conn.transaction():
                write_semantic_graph(conn, graph)

        self._with_retry(_op)

    def graph_readiness(self, generation_id: str | None = None) -> GraphReadiness:
        """Read the graph marker, reusing a positive result only within the current pin.

        An in-place graph rebuild preserves the generation and corpus fingerprint.
        """
        target = generation_id or self._generation_id()
        key = self._pinned_identity(target)
        revision = self._graph_readiness_revision
        cached = self._graph_readiness_cache.get()
        if key is not None and cached is not None and cached[0] == key and cached[1] is revision:
            return cached[2]
        readiness = self._with_retry(
            lambda conn: read_graph_readiness(conn, self._tenant, target)
        )
        if readiness.ready and key is not None:
            self._graph_readiness_cache.set((key, revision, readiness))
        return readiness

    def invalidate_graph_readiness(self) -> None:
        """Make active pins reread readiness on their next lookup."""
        self._graph_readiness_revision = object()

    def delete_generation_graph(self, generation_id: str | None = None) -> int:
        """Delete all derived graph rows, and the readiness marker, for one generation."""
        target = generation_id or self._generation_id()

        def _op(conn: psycopg.Connection) -> int:
            with conn.transaction():
                return delete_semantic_graph(conn, self._tenant, target)

        removed = self._with_retry(_op)
        self.invalidate_graph_readiness()
        return removed

    def resolve_calibration(self) -> CalibrationResolution:
        """Resolve the serving calibration on this store's own borrowed connection.

        Two costs were paid per query before this: `CalibrationRepository.resolve` opened a
        fresh psycopg connection every call, and re-canonicalised the stored query set every
        call, both on the serve-time `trusted_search` path. The repository already exposes
        `resolve_within` for a caller-held connection, so the store lends one of its own; and
        the verdict is cached per `(tenant, generation, corpus fingerprint)` with a short TTL,
        because a published calibration for an immutable generation only changes through an
        administrative action. The generation key retires the entry the moment a promotion moves
        the active pointer, and the fingerprint retires it the moment an erasure invalidates the
        calibration; the TTL bounds how long an administrative recalibration of the SAME
        generation can go unnoticed.
        """
        from recall.calibration_v2 import CalibrationRepository

        generation_id, fingerprint = self._serving_identity()
        key = (self._tenant, generation_id, fingerprint)
        cached = self._calibration_resolution
        if cached is not None:
            cached_key, resolution, cached_at = cached
            if cached_key == key and monotonic() - cached_at < CALIBRATION_RESOLUTION_TTL_S:
                return resolution
        repository = CalibrationRepository(self._dsn, self._tenant, actor="generation-search")

        def _op(conn: psycopg.Connection) -> CalibrationResolution:
            # `resolve_within` issues several statements, so the snapshot is load bearing: the
            # repository's own `resolve` wraps them in REPEATABLE READ READ ONLY, and losing
            # that here would let a concurrent promotion be observed part way through a
            # resolution. When this connection is idle the transaction is ours to open, so the
            # isolation level is ours to set, and it must be the first statement inside it.
            # When the connection is already in a transaction (shared-pool mode) this nests as
            # a savepoint and inherits the outer snapshot, where setting the level is neither
            # permitted nor wanted: that caller-owned isolation is what `resolve_within` is for.
            idle = conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
            with conn.transaction():
                if idle:
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                return repository.resolve_within(conn, generation_id)

        resolution = self._with_retry(_op)
        self._calibration_resolution = (key, resolution, monotonic())
        return resolution

    def near_miss_coverage(self, calibration_id: str) -> dict[str, Any] | None:
        """The near-miss coverage measured with `calibration_id` (`recall.near_miss`), or None.

        The PostgreSQL side of `LiteStore.near_miss_coverage`: `CalibrationRepository.calibrate`
        appends the report as one audit event, and `recall.support.calibration_coverage` reads it
        here for every search, so it is kept for `_COVERAGE_TTL_S` per calibration id rather than
        queried each time. A report never changes a verdict; a stale read only delays a report.
        """
        cached = self._coverage_cache.get(calibration_id)
        now = monotonic()
        if cached is not None and cached[0] > now:
            return cached[1]

        report = self._with_retry(
            lambda conn: latest_calibration_event(conn, self._tenant, COVERAGE_EVENT, calibration_id)
        )
        self._coverage_cache[calibration_id] = (now + _COVERAGE_TTL_S, report)
        return report

    def _newest_indexed_at(self) -> datetime | None:
        """Generation-scoped freshness. PRIVATE so the timed public wrapper is inherited —
        see `store.TIMED_PUBLIC_METHODS`.

        `max(indexed_at)` has no index to use, so uncached it read every row of the generation on
        every search. A generation's rows change only under erasure, which also changes its
        corpus fingerprint, so the answer is cached per `(generation, corpus fingerprint)`.
        """
        identity = self._serving_identity()
        cached = self._newest_indexed_at_cache
        if cached is not None and cached[0] == identity:
            return cached[1]
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT max(indexed_at) FROM {self._table} "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self._tenant, identity[0]),
            ).fetchone()
        )
        newest: datetime | None = row[0] if row else None
        self._newest_indexed_at_cache = (identity, newest)
        return newest


    def record_compiled_graph_root(self, root: Path) -> None:
        """Keep a root a compiled graph build writes under, so a forget in any process finds it."""
        from recall.generation_repository import GenerationRepository

        GenerationRepository(self._dsn, self._tenant, actor="recall-compiled-graph").record_compiled_graph_root(str(root))

    def compiled_graph_roots(self) -> list[str]:
        """Every root `record_compiled_graph_root` kept, sorted."""
        from recall.generation_repository import GenerationRepository

        return sorted(GenerationRepository(self._dsn, self._tenant, actor="recall-compiled-graph").compiled_graph_roots())


    def supersession(self) -> tuple[dict[str, str], frozenset[str]]:
        edges, unresolved, _candidates = self.supersession_all()
        return edges, unresolved

    def supersession_all(
        self,
    ) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]:
        """Return the supersession closure once for one immutable generation.

        ``GenerationStore`` serves generation rows that change only under erasure, and an erasure
        rewrites the generation's corpus fingerprint in the same transaction. So the cache key is
        ``(generation id, corpus fingerprint)`` from ``_serving_identity``: free inside a
        snapshot, one primary-key lookup outside one, and never the full metadata scan the legacy
        store's table fingerprint costs.

        Callers receive copies because the result is public and graph expansion adds its own
        candidate structures to the returned values.
        """
        return self.supersession_graph().parts()

    def supersession_graph(self) -> SupersessionGraph:
        """The resolved graph behind `supersession_all()`, with each claimant's validity window.

        One cache entry per serving identity, as `supersession_all` describes; the three-part
        accessors are projections of it. Callers receive a copy.
        """
        # The tenant's record revision is part of the key: a withdrawal of a memo every generation
        # has already lost writes a record and erases nothing, so the corpus fingerprint stays.
        # One primary-key lookup; the records themselves are read only when the key moves.
        records_seen = self._with_retry(lambda conn: pg_record_revision(conn, self._tenant))
        identity = (*self._serving_identity(), records_seen)
        generation_id = identity[0]
        cached = self._supersession_cache
        if cached is not None and cached[0] == identity:
            graph: SupersessionGraph = cached[1]
            return graph.copy()

        def _scan(conn: psycopg.Connection) -> SupersessionGraph:
            return read_pg_supersession_graph(
                conn, tenant=self._tenant, table=self._table, record_scope=self.record_scope,
                source_column=self._SOURCE_COL, scope="c.tenant_id = %s AND c.generation_id = %s",
                params=(self._tenant, generation_id),
            )

        graph = self._with_retry(_scan)
        self._supersession_scans += 1
        METRICS.increment("recall_supersession_scans_total")
        self._supersession_cache = (identity, graph)
        return graph.copy()

    @property
    def record_scope(self) -> str:
        """Every generation of the tenant shares one set of `SupersessionRecord`s."""
        return self._table

    def sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """Resolve erasure identifiers to source URIs, across everything the tenant holds.

        The contract: every generation, the adopted v0.8 table and the manifest, never only the
        served generation. Erasure and the checks that follow it rely on that width:
        `recall.memory_lifecycle` resolves `recall forget`, `forget_memory` and `withdraw_memory`
        with it, `recall.fact_retraction` resolves names before deletion and looks again after,
        and `recall.stated_facts` asks whether a source is held anywhere at all.
        `GenerationManager.forget` sweeps every generation, so a narrower answer only loses
        erasures; scoped to the ACTIVE generation, this once disagreed with the CLI and raised
        `NoActiveGeneration` on a tenant adopted in place by migration 0008, so the MCP
        `recall_forget` left data on disk that `recall forget` erased.

        A question about what is SERVED uses `served_sources_for_identifiers` instead, because a
        retired generation's namesake must not decide it.
        """
        if not identifiers:
            return {}
        rows = list(
            self._with_retry(
                lambda conn: conn.execute(
                    f"SELECT DISTINCT {self._SOURCE_COL}, metadata->>'file' FROM {self._table} "
                    "WHERE tenant_id = %s "
                    f"AND (metadata->>'file' = ANY(%s) OR {self._SOURCE_COL} = ANY(%s))",
                    (self._tenant, identifiers, identifiers),
                ).fetchall()
            )
        )
        rows += self._legacy_rows_for_identifiers(identifiers)
        requested = set(identifiers)
        resolved = _bucket_sources(rows, requested)
        missing_exact = {
            identifier for identifier in requested if identifier not in resolved.get(identifier, [])
        }
        if missing_exact:
            # Chunk rows are not the corpus. An object that chunks to nothing has no rows, and
            # during a build NOTHING has rows yet for any object not already committed --
            # `build()` opens a transaction per manifest entry. Resolving on rows alone meant
            # an erasure issued through MCP mid-build was answered "not found", wrote no
            # tombstone, and the build then indexed the content the user asked to erase, while
            # the CLI (which consults the manifest) erased it. The two surfaces must agree.
            for identifier in self.manifest_uris_matching(sorted(missing_exact)):
                resolved.setdefault(identifier, []).append(identifier)
        return resolved

    def pruned_sources_for_erasure(self, identifiers: list[str]) -> dict[str, list[str]]:
        return self._pruned_sources_for_erasure(identifiers, self._migration_target, quote_table=True)

    def _erasure_subject_rows(self, sources: list[str]) -> list[tuple[Any, ...]]:
        """`(source, file, policy_digest)` for `sources` across everything the tenant holds, as
        `sources_for_identifiers` resolves: every generation and the adopted v0.8 table."""
        rows: list[tuple[Any, ...]] = list(
            self._with_retry(
                lambda conn: conn.execute(
                    f"SELECT DISTINCT {self._SOURCE_COL}, metadata->>'file', metadata->>'security_policy_digest' "
                    f"FROM {self._table} WHERE tenant_id = %s AND {self._SOURCE_COL} = ANY(%s)",
                    (self._tenant, sources),
                ).fetchall()
            )
        )
        archived = self._with_retry(
            lambda conn: pg_pruned_hold_subjects(
                conn, self._tenant, self._migration_target, sources, quote_table=True,
            )
        )
        return rows + self._legacy_rows_for_identifiers(sources, include_policy_digest=True) + archived

    def record_chunks(self, code_files: Sequence[str] | None = None) -> list[Chunk]:
        """Every chunk of the served generation carrying an audit record or a code anchor (with
        `code_files`, only the code anchors in those files), without passage text: the read behind
        `recall.records.lookup_records`."""
        from recall.records import record_rows_condition

        generation_id = self._generation_id()
        condition, params = record_rows_condition("postgres", code_files)
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT {self._ID_COL}, {self._SOURCE_COL}, metadata FROM {self._table} "  # noqa: S608  # a fixed condition, values bound
                f"WHERE tenant_id = %s AND generation_id = %s AND {condition} ORDER BY {self._ID_COL}",
                (self._tenant, generation_id, *params),
            ).fetchall()
        )
        return [
            Chunk(
                str(chunk_id),
                str(source),
                "",
                metadata if isinstance(metadata, dict) else json.loads(metadata),
            )
            for chunk_id, source, metadata in rows
        ]

    def served_identifiers(self, identifiers: list[str]) -> set[str]:
        """The identifiers (`file` or `source_uri`) the pinned generation serves.

        Not `sources_for_identifiers`, which spans every generation on purpose (erasure must reach
        them all): a memo the promoted generation left out is not served even while a retired
        generation still holds its rows, and is served again after a rollback to one that does.
        The keys of `served_sources_for_identifiers`, so the two can never disagree.
        """
        return set(self.served_sources_for_identifiers(identifiers))


    def served_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """Resolve identifiers (`file` or `source_uri`) to source URIs in the pinned generation only.

        `sources_for_identifiers` spans every generation, the adopted legacy table and the manifest
        on purpose, because erasure must reach them all. A question about what is SERVED must not:
        a generation names its memos relative to its manifest's common directory, so one name can
        mean different files in different generations, and a retired generation's namesake then
        decided whether a served memo could state or supersede facts (review of PR 935). This is
        the resolver the read-time fact checks use (`recall.fact_retraction.served_sources`).
        """
        wanted = list(dict.fromkeys(identifiers))
        if not wanted:
            return {}
        generation_id = self._generation_id()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT {self._SOURCE_COL}, metadata->>'file' FROM {self._table} "
                "WHERE tenant_id = %s AND generation_id = %s "
                f"AND (metadata->>'file' = ANY(%s) OR {self._SOURCE_COL} = ANY(%s))",
                (self._tenant, generation_id, wanted, wanted),
            ).fetchall()
        )
        return _bucket_sources(rows, set(wanted))

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """Compatibility wrapper over the generation scoped batch accessor."""
        return self.chunks_by_ids((chunk_id,)).get(chunk_id)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        raise ImmutableGenerationError("active generations are read only")

    def replace_sources(
        self, sources: list[str], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int:
        raise ImmutableGenerationError("active generations are read only")

    def held_supersessions(self) -> list[HeldSupersession]:
        """The declarations held in the active and READY generations."""
        from recall.generation_validation import GenerationApprovals

        return GenerationApprovals(self._dsn, self._tenant).held_supersessions()

    def approve_supersession(self, claim: HeldSupersession, *, approved_by: str) -> None:
        """Approve `claim` in every generation that holds it."""
        from recall.generation_validation import GenerationApprovals

        GenerationApprovals(self._dsn, self._tenant, actor=approved_by).approve_supersession(claim)

    def delete_sources(
        self, sources: list[str], *, withdraw: bool = False, erase: bool = True,
        erased_texts: list[tuple[str, dict[str, Any]]] | None = None,
        committed_sources: set[str] | None = None,
    ) -> int:
        """Erase `sources` through `GenerationManager.forget`, which tombstones each one and
        writes its `SupersessionRecord` (`withdraw`: a withdrawal rather than a forget).

        `erased_texts` receives the committed deleted rows for operation-local cleanup.
        `committed_sources` receives addresses whose transactions removed at least one row.
        """
        from recall.generation_repository import GenerationRepository

        manager = GenerationRepository(
            self._dsn,
            self._tenant,
            actor="generation-store-forget",
        )
        chunks_removed = 0
        for source in sources:
            removed = manager.forget(
                source, legacy_table=self._migration_target, withdraw=withdraw, erased_texts=erased_texts,
            ).chunks_removed
            chunks_removed += removed
            if committed_sources is not None and removed:
                committed_sources.add(source)
        return chunks_removed

    def touch_files(self, files: list[str]) -> int:
        raise ImmutableGenerationError("immutable generations cannot be touched")

    # The base methods below address the legacy chunk table by its `id` and `source` columns,
    # which `recall_chunks_v1` does not have, or write to it. Inherited unchanged they failed with
    # `UndefinedColumn` or, for `migrate_schema`, ran DDL against the shared generation table.
    # Each is refused here by name so the failure says which surface to use instead.

    def migrate_schema(self, migration_dsn: str | None = None) -> None:
        raise ImmutableGenerationError(
            "GenerationStore never migrates; run `recall schema apply` with the migration role"
        )

    def delete_tenant_data(self) -> int:
        raise ImmutableGenerationError(
            "a generation store has no tenant-wide delete: erase sources with `recall forget` "
            "(the `recall_forget` tool), and collect retired generations with `recall generation gc`"
        )

    def delete_sources_across(
        self, tables: list[str], sources: list[str], *, withdraw: bool = False, erase: bool = False
    ) -> int:
        raise ImmutableGenerationError(
            "erase generation sources through `delete_sources`, which runs GenerationManager.forget"
        )

    def upsert_sparse(
        self, profile_id: str, vectors: dict[str, tuple[str, dict[int, float]]]
    ) -> int:
        raise ImmutableGenerationError("active generations are read only")

    def chunks_for_source(self, source: str) -> list[Chunk]:
        raise NotImplementedError("chunks_for_source reads the legacy chunk table only")

    def texts_for_sources(self, sources: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
        """`(text, metadata)` of these sources' chunks in EVERY generation, and in the adopted
        v0.8 rows: everything `GenerationManager.forget` erases, for the embedding cache."""
        if not sources:
            return []
        rows = list(
            self._with_retry(
                lambda conn: conn.execute(
                    f"SELECT text, metadata FROM {self._table} "
                    f"WHERE tenant_id = %s AND {self._SOURCE_COL} = ANY(%s)",
                    (self._tenant, list(sources)),
                ).fetchall()
            )
        )
        exists = self._with_retry(
            lambda conn: conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (self._migration_target,)
            ).fetchone()
        )
        if exists and exists[0]:
            rows += self._with_retry(
                lambda conn: conn.execute(
                    f"SELECT text, metadata FROM {self._migration_target} "
                    "WHERE tenant_id = %s AND source = ANY(%s)",
                    (self._tenant, list(sources)),
                ).fetchall()
            )
        return [(str(row[0]), row[1] or {}) for row in rows]

    def chunk_ids_for_sources(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """`{source: [chunk id, ...]}` across everything the tenant holds, as `sources_for_identifiers`
        resolves: a forget reaches every generation, so a chunk any of them holds is still stored."""
        found: dict[str, list[str]] = {}
        for source, chunk_id in self._held_chunks("source", sources):
            found.setdefault(source, []).append(chunk_id)
        return found

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """Which of these chunk ids any generation or the adopted v0.8 table holds."""
        return {chunk_id for _source, chunk_id in self._held_chunks("id", chunk_ids)}

    def _chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """The chunks of `present_chunk_ids` with the source each belongs to, without passage text.
        `chunks_by_ids` answers for the pinned generation only."""
        return {chunk_id: Chunk(chunk_id, source, "") for source, chunk_id in self._held_chunks("id", chunk_ids)}

    def _held_chunks(self, by: Literal["source", "id"], values: Sequence[str]) -> list[tuple[str, str]]:
        """`(source, chunk id)`, each once and in order, of the chunks whose `by` is one of `values`, in
        every generation and the adopted v0.8 table."""
        if not values:
            return []
        column = self._SOURCE_COL if by == "source" else self._ID_COL

        def _op(conn: psycopg.Connection) -> list[tuple[Any, ...]]:
            # Every index of the chunk table leads with the generation, so the generations are named.
            rows = conn.execute(
                f"SELECT DISTINCT {self._SOURCE_COL}, {self._ID_COL} FROM {self._table} "  # noqa: S608  # fixed columns, values bound
                "WHERE tenant_id = %s AND generation_id IN "
                "(SELECT generation_id FROM recall_generations WHERE tenant_id = %s) "
                f"AND {column} = ANY(%s)",
                (self._tenant, self._tenant, list(values)),
            ).fetchall()
            exists = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (self._migration_target,)).fetchone()
            if exists and exists[0]:
                rows += conn.execute(
                    f"SELECT source, id FROM {self._migration_target} WHERE tenant_id = %s AND {by} = ANY(%s)",  # noqa: S608  # a checked identifier and fixed columns, values bound
                    (self._tenant, list(values)),
                ).fetchall()
            return rows

        return sorted({(str(source), str(chunk_id)) for source, chunk_id in self._with_retry(_op)})

    def source_chunk_texts(self, source: str) -> list[str]:
        """The text of one served source, chunk by chunk in ordinal order, from the pinned generation.

        Read-only and bounded to one exact source, so a caller can check a quote against what
        search actually served (`recall_report_stale` does) without reading the whole tenant.
        """
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        generation_id = self._generation_id()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT text FROM {self._table} "
                f"WHERE tenant_id = %s AND generation_id = %s AND {self._SOURCE_COL} = %s ORDER BY chunk_ordinal, {self._ID_COL}",
                (self._tenant, generation_id, source),
            ).fetchall()
        )
        return [str(row[0]) for row in rows]

    def compiled_chunks_for_source_newest_first(
        self,
        source: str,
        *,
        limit: int,
        before: tuple[datetime, str] | None = None,
    ) -> list[tuple[datetime, Chunk]]:
        raise NotImplementedError(
            "compiled_chunks_for_source_newest_first reads the legacy chunk table only"
        )

    def sparse_covered_sources(self, profile_id: str) -> set[str]:
        raise NotImplementedError("learned sparse sidecars exist for the legacy chunk table only")

    def project_file_hashes(self, project: str) -> dict[str, str]:
        raise NotImplementedError("project_file_hashes reads the legacy chunk table only")


def _bucket_sources(rows: Iterable[Sequence[Any]], requested: set[str]) -> dict[str, list[str]]:
    """`{identifier: [source, ...]}` from `(source, file)` rows, for the requested identifiers.

    Each source once per identifier: across generations and the adopted v0.8 table one source
    legitimately appears more than once, under different `metadata->>'file'` values.
    """
    resolved: dict[str, list[str]] = {}
    for source, file in rows:
        for identifier in {file, source} & requested:
            bucket = resolved.setdefault(str(identifier), [])
            if str(source) not in bucket:
                bucket.append(str(source))
    return resolved


if TYPE_CHECKING:
    from recall.index_graph import SemanticGraphStore

    def _graph_store_contract(store: GenerationStore) -> SemanticGraphStore:
        """mypy holds the exported graph store Protocol to its one implementation."""
        return store
