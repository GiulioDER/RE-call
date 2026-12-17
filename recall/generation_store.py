"""Store view pinned to one tenant's active immutable generation.

Chunk rows are never written through it: every chunk mutation raises `ImmutableGenerationError`.
It is not read-only, though. `delete_sources` is erasure (`GenerationManager.forget`, one
transaction per source: irreversible, and tombstoned against every future build), and the graph
projection is written and deleted here.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

import psycopg

from recall.errors import RecallError
from recall.generation_lifecycle import READABLE_GENERATION_STATES
from recall.generation_queries import (
    GENERATION_DENSE_SEARCH_ENV as GENERATION_DENSE_SEARCH_ENV,
)
from recall.generation_queries import (
    _generation_dense_search as _generation_dense_search,
)
from recall.generation_queries import (
    _GenerationQueries,
)
from recall.generation_types import NoActiveGeneration
from recall.observability import METRICS, get_logger
from recall.semantic_graph import (
    GraphReadiness,
    SemanticGraphProjection,
    delete_semantic_graph,
    load_semantic_graph,
    read_graph_readiness,
    write_semantic_graph,
)
from recall.store import (
    DEFAULT_TABLE,
    EdgeCandidates,
    SupersessionGraph,
    _first_write_sql,
    resolve_supersession_graph,
    supersession_rows_sql,
)
from recall.supersession import SupersessionRecord
from recall.supersession_records import pg_record_revision, pg_records
from recall.support import COVERAGE_EVENT, latest_calibration_event
from recall.types import Chunk

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationResolution
    from recall.pool import SharedPool
    from recall.rescue_build import RescueRoots

_log = get_logger(__name__)


class ImmutableGenerationError(RuntimeError, RecallError):
    pass


#: Words whose English stems differ between PostgreSQL 18 and 19: 13 of the 9,553 distinct words
#: in this repository's documentation, measured 2026-11-24 (19's notes: eight Snowball stemmers
#: "produce different stems for some words"). A generation records the hash of their lexemes under
#: its FTS configuration as `fts_stemmer_probe`, outside the fingerprint; a server that hashes them
#: differently parses queries into lexemes the stored `tsv` may not hold, and the trust gate
#: refuses with LINEAGE_MISMATCH until the generation is rebuilt there.
FTS_STEMMER_PROBE = "emergency evening internal interval organization organizer paste universal"
#: The probe hash for a regconfig SQL expression; `%s` takes `FTS_STEMMER_PROBE`.
FTS_STEMMER_PROBE_SQL = "md5(to_tsvector({}, %s)::text)"
_STORED_LANGUAGE_SQL = "(pipeline_identity #>> '{fts_configuration,language}')::regconfig"


def stemmer_probes(conn: psycopg.Connection, tenant: str, generation_id: str) -> tuple[Any, Any] | None:
    """(recorded, this server's) probe hash for a generation; recorded is None before the probe."""
    return conn.execute(
        f"SELECT pipeline_identity ->> 'fts_stemmer_probe', "
        f"{FTS_STEMMER_PROBE_SQL.format(_STORED_LANGUAGE_SQL)} FROM recall_generations "
        "WHERE tenant_id = %s AND generation_id = %s",
        (FTS_STEMMER_PROBE, tenant, generation_id),
    ).fetchone()


#: How long a resolved calibration verdict may be served without re-reading the database, in
#: seconds. The cache key already retires an entry when the active generation changes, so this
#: bound only covers the rarer event of the SAME generation being recalibrated in place by an
#: administrative action. Thirty seconds keeps that window shorter than any human loop while
#: removing the per query round trips from `trusted_search`.
CALIBRATION_RESOLUTION_TTL_S = 30.0


#: How long a search reuses a calibration's near-miss coverage report before reading it again.
_COVERAGE_TTL_S = 300.0


class GenerationStore(_GenerationQueries):
    """The retrieval surface for v1, scoped to a request-consistent active generation."""

    #: Fixed for this class, so it is also the class-level default: the inherited reads name
    #: `self._table`, and a store built without `__init__` (the tests' recording doubles) must
    #: still read this table rather than raise. `PgVectorStore._pool` has the same default for
    #: the same reason.
    _table = "recall_chunks_v1"

    #: The per-generation caches whose empty value is None, defaulted here for the same doubles,
    #: so every read is a plain attribute access. `_init_generation_state` still resets each one
    #: per instance; `_coverage_cache` is a dict and must not be shared, so it has no default.
    _calibration_resolution: tuple[tuple[str, str, str], "CalibrationResolution", float] | None = None
    _graph_readiness_cache: tuple[tuple[str, str], GraphReadiness] | None = None
    _binding_cache: tuple[tuple[str, str], dict[str, str]] | None = None
    _newest_indexed_at_cache: tuple[tuple[str, str], datetime | None] | None = None

    def __init__(
        self,
        dsn: str,
        dim: int,
        *,
        tenant: str,
        migration_target: str = DEFAULT_TABLE,
        pool_size: int | None = None,
        statement_timeout_ms: int | None = None,
        dependency_mode: str | None = None,
        shared_pool: "SharedPool | None" = None,
    ) -> None:
        super().__init__(
            dsn,
            dim,
            table=GenerationStore._table,
            tenant=tenant,
            pool_size=pool_size,
            statement_timeout_ms=statement_timeout_ms,
            dependency_mode=dependency_mode,
            shared_pool=shared_pool,
        )
        if not migration_target.isidentifier():
            raise ValueError("migration_target must be a valid SQL identifier")
        self._migration_target = migration_target
        self._init_generation_state()

    def _init_generation_state(self) -> None:
        """Every tenant-derived pin and cache, fresh: the one list both construction and
        `_reset_tenant_state` use. It was written out twice, so a cache added to `__init__` alone
        would have let a `for_tenant` view inherit the source tenant's entry (CCA CODE-006).
        """
        self._pinned_generation: ContextVar[str | None] = ContextVar(
            f"recall_generation_{uuid.uuid4().hex}", default=None
        )
        self._pinned_corpus: ContextVar[tuple[str, str] | None] = ContextVar(
            f"recall_generation_corpus_{uuid.uuid4().hex}", default=None
        )
        self._fixed_generation: str | None = None
        # The cached calibration resolution is tenant derived too; the key would catch a stale
        # entry anyway, but a view should never start life holding another tenant's verdict.
        self._calibration_resolution = None
        self._graph_readiness_cache = None
        self._binding_cache = None
        self._newest_indexed_at_cache = None
        self._coverage_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}

    #: `recall_chunks_v1` names its identifier and source columns differently from the legacy
    #: table. Every read this class shares with `PgVectorStore` names them through these.
    _ID_COL = "chunk_id"
    _SOURCE_COL = "source_uri"

    def _row_scope(self, alias: str = "") -> tuple[str, dict[str, Any]]:
        """Confine a shared read to the pinned generation; `_row_scope_args` is its positional twin.

        The inherited reads that name the chunk table go through one of the two, and that is the
        whole reason they exist: a tenant holds every generation it has ever built in this one
        table, so a tenant-only read would mix them. Two inherited reads do NOT yet:
        `explicit_superseded_chunk_ids` and `readiness_facts` still read the whole tenant, listed as
        undecided in `tests/test_generation_store_row_scope.py::EXEMPT`. A folder inventory would list values only a retired generation holds, a
        centroid would average two generations of one folder into a vector describing neither,
        and `top_cosine` would read the parent's vectors during carry-forward and report that the
        corpus had not moved. The generation is resolved once per statement, before it runs.
        """
        return f" AND {alias}generation_id = %(generation)s", {"generation": self._generation_id()}

    def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]:
        return f" AND {alias}generation_id = %s", (self._generation_id(),)

    def _hit_first_write(self, alias: str = "") -> str:
        """A generation row's `indexed_at` is the build that wrote or copied it (`_first_write_sql`)."""
        return _first_write_sql(alias)

    def _reset_tenant_state(self) -> None:
        """Also rebuild the pinned-generation ContextVar, which is tenant-derived.

        `for_tenant` copies `__dict__` by reference, so without this a view shares the SOURCE
        store's ContextVar object: a generation pinned while serving tenant A silently governs
        queries issued through a view bound to tenant B. RLS and the explicit `tenant_id`
        predicate still hold, so it is not disclosure — it is worse-shaped than that, an empty or
        wrong-generation result that reads like an honest answer.
        """
        super()._reset_tenant_state()
        self._init_generation_state()

    def check_schema(self) -> None:
        from recall.schema import check_schema

        self._with_retry(
            lambda conn: check_schema(conn, table=self._migration_target, dim=self._dim)
        )

    def ensure_schema(self) -> None:
        raise ImmutableGenerationError(
            "GenerationStore never migrates; run `recall schema apply` with the migration role"
        )

    def drop_table(self) -> None:
        raise ImmutableGenerationError("the shared generation table cannot be dropped by a store")

    def active_generation_id(self) -> str:
        return self._active_generation_state()[0]

    def _active_generation_state(self) -> tuple[str, str]:
        """The active generation and its current corpus fingerprint, in one statement."""
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT s.active_generation_id, g.corpus_fingerprint FROM recall_tenant_state s "
                "JOIN recall_generations g ON g.tenant_id = s.tenant_id "
                "AND g.generation_id = s.active_generation_id "
                "WHERE s.tenant_id = %s AND g.state = 'active'",
                (self._tenant,),
            ).fetchone()
        )
        if not row or not row[0]:
            raise NoActiveGeneration(f"tenant {self._tenant!r} has no active generation")
        return str(row[0]), str(row[1])

    def _read_corpus_fingerprint(self, generation_id: str, *, readable_only: bool = False) -> str:
        """The generation's corpus fingerprint; with `readable_only`, only while it is readable.

        The fixed-generation path asks with `readable_only`, because `set_fixed_generation`
        checked the state once: a READY generation abandoned to `failed` afterwards kept being
        served by every later snapshot until gc deleted it (CCA DAT-005).
        """
        states = list(READABLE_GENERATION_STATES)
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT corpus_fingerprint FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s "
                "AND (NOT %s OR state = ANY(%s))",
                (self._tenant, generation_id, readable_only, states),
            ).fetchone()
        )
        if row is None and readable_only:
            raise NoActiveGeneration(
                f"tenant {self._tenant!r} has no readable generation {generation_id!r}"
            )
        if row is None:
            raise NoActiveGeneration(generation_id)
        return str(row[0])

    def _serving_identity(self, generation_id: str | None = None) -> tuple[str, str]:
        """The generation this store reads (or ``generation_id``), and its corpus fingerprint.

        Every per-generation cache is keyed on this pair, never on the generation id alone.
        A generation's rows are immutable EXCEPT under erasure: `GenerationManager.forget`
        deletes the source's chunks from every live generation in place and rewrites
        `corpus_fingerprint` in the same transaction, while the generation id stays the same.
        A cache keyed on the id alone kept serving the erased source (its supersession edges,
        its graph projection text, and a calibration verdict the erasure had invalidated)
        until the process restarted. Seeing the new fingerprint implies seeing the deletion,
        because both commit together, so an entry keyed on the new fingerprint can never hold
        erased data.

        Inside `snapshot()` or `pin_generation()` the fingerprint was read with the generation
        pointer and costs nothing; outside one it is a primary-key lookup.
        """
        target = generation_id or self._generation_id()
        return self._pinned_identity(target) or (target, self._read_corpus_fingerprint(target))

    def _pinned_identity(self, generation_id: str) -> tuple[str, str] | None:
        """The identity `snapshot()` or `pin_generation()` pinned for this generation, if any."""
        pinned = self._pinned_corpus.get()
        return pinned if pinned is not None and pinned[0] == generation_id else None

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        """Pin all reads in this context to one atomically observed active pointer."""
        existing = self._pinned_generation.get()
        if existing is not None:
            yield existing
            return
        # A benchmark server may deliberately read a retired, immutable snapshot.  The fixed
        # process pin must win here as well as in `_generation_id`; otherwise `trusted_search`
        # enters this context manager and silently replaces the pin with the active generation.
        if self._fixed_generation:
            generation_id = self._fixed_generation
            fingerprint = self._read_corpus_fingerprint(generation_id, readable_only=True)
        else:
            generation_id, fingerprint = self._active_generation_state()
        token = self._pinned_generation.set(generation_id)
        corpus_token = self._pinned_corpus.set((generation_id, fingerprint))
        try:
            yield generation_id
        finally:
            self._pinned_corpus.reset(corpus_token)
            self._pinned_generation.reset(token)

    def _generation_id(self) -> str:
        return self._pinned_generation.get() or self._fixed_generation or self.active_generation_id()

    @property
    def generation_id(self) -> str:
        """The generation this store reads: pinned, else fixed, else the active one.

        The base property returns the constructor's `generation_id`, which `GenerationStore` never
        passes, so it answered the default `"legacy"` on every production store. Fact application
        built its provenance controller from it, and every evidence card (bound to the real
        generation) was then refused as `GENERATION_MISMATCH`.
        """
        return self._generation_id()

    def set_fixed_generation(self, generation_id: str) -> None:
        """Pin this store's reads to one immutable generation for its whole process.

        This is intentionally separate from ``pin_generation``: that context manager pins one
        read (a calibration, or one read-time fact check), while a benchmark server needs every
        request task to see the same retired snapshot. Callers must opt into this explicitly and the generation
        is validated before it becomes process state.
        """

        generation_id = generation_id.strip()
        if not generation_id:
            raise ValueError("generation_id must be non-empty")
        self._read_corpus_fingerprint(generation_id, readable_only=True)
        self._fixed_generation = generation_id

    @contextmanager
    def pin_generation(self, generation_id: str) -> Iterator[str]:
        """Pin the reads in this context to one explicit, readable generation.

        Calibration pins the generation it measures, and every lookup of one read-time fact check
        (`recall.fact_retraction.served_sources`) is pinned to the generation that check began on.
        A context already pinned to `generation_id` (a `snapshot()`, or an outer pin) validated it
        on entry, so it is reused without asking the database again.
        """
        held = self._pinned_corpus.get()
        if held is not None and held[0] == generation_id and self._pinned_generation.get() == generation_id:
            yield generation_id
            return
        fingerprint = self._read_corpus_fingerprint(generation_id, readable_only=True)
        token = self._pinned_generation.set(generation_id)
        corpus_token = self._pinned_corpus.set((generation_id, fingerprint))
        try:
            yield generation_id
        finally:
            self._pinned_corpus.reset(corpus_token)
            self._pinned_generation.reset(token)

    def atomic_rescue_manifest(self, root: str | Path, generation_id: str, calibration_id: str | None) -> Path:
        """The atomic rescue manifest the trust gate loads for this generation and calibration
        (`recall.generation_rescue.artifact_manifest`: keyed by both, with the old key as fallback)."""
        from recall.generation_rescue import artifact_manifest

        return artifact_manifest(root, generation_id, calibration_id)

    def atomic_rescue_roots(self, env: Mapping[str, str] | None) -> RescueRoots:
        """The roots a forget erases this tenant's atomic rescue under (`recall.generation_rescue.forget_roots`)."""
        from recall.generation_rescue import forget_roots
        from recall.rescue_build import RescueRoots

        return RescueRoots(*forget_roots(self._dsn, self.tenant, env=env))

    def erase_atomic_rescue(
        self, roots: Sequence[Path], texts: Sequence[str], sources: Sequence[str]
    ) -> tuple[int, int, list[str]]:
        """Erase what the atomic rescue keeps of forgotten chunks under each of `roots`: ``(views
        erased, artifacts removed, roots that failed)``. A root that fails is logged and named, and
        the others are still erased (`recall.generation_rescue.erase_forgotten`). Every generation of
        the tenant is searched, collected ones too, since an earlier cleanup of theirs can have failed."""
        from recall import generation_rescue
        from recall.generations import GenerationManager
        from recall.rescue_build import ROOT_ENV

        if not roots:
            return 0, 0, []
        manager = GenerationManager(self._dsn, self.tenant)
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

    def generation_binding(self) -> dict[str, str]:
        """Identity of the generation this store reads, including WHICH MODEL wrote its vectors.

        `embedder_model` and `embedder_dimension` are read here rather than left to a readiness
        check, because this is the only place the serving path looks the generation up.
        `check_enterprise_readiness` does
        compare the runtime embedder against the generation's, but only `if control_plane is not
        None`, and a stdio server has no control plane; its sibling check on the calibration's
        identity is documented at `recall_mcp/server_lifespan.py` as unreachable from startup. So on the
        stdio path nothing compared them at all, and a mismatch is invisible rather than loud.

        Served from a cache inside `snapshot()`, where the corpus fingerprint is already pinned:
        the pipeline columns are written once at creation and the fingerprint changes only under
        erasure, so `(generation, corpus fingerprint)` identifies the row's content exactly. Every
        search called this once, and it was the search path's only other read of this row.
        Outside a snapshot the row is read as before.
        """
        generation_id = self._generation_id()
        pinned = self._pinned_identity(generation_id)
        cached = self._binding_cache
        if pinned is not None and cached is not None and cached[0] == pinned:
            return dict(cached[1])
        server_probe = FTS_STEMMER_PROBE_SQL.format(_STORED_LANGUAGE_SQL)
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT pipeline_fingerprint, corpus_fingerprint, pipeline_identity, "
                f"{server_probe} FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (FTS_STEMMER_PROBE, self._tenant, generation_id),
            ).fetchone()
        )
        if row is None:
            raise NoActiveGeneration(generation_id)
        binding = {
            "tenant_id": self._tenant,
            "generation_id": generation_id,
            "pipeline_fingerprint": str(row[0]),
            "corpus_fingerprint": str(row[1]),
        }
        identity = row[2] if isinstance(row[2], Mapping) else {}
        embedder = identity.get("embedder")
        if isinstance(embedder, Mapping):
            # `model` and `dimension`, NOT a `provider:model` string compared against
            # `embedding_profile_id`. That function returns a registered `profile_id` when there
            # is one and the bare `embedder.name` otherwise, so it does not spell
            # `provider:model`, and comparing the two would have refused the CORRECT embedder.
            # This pair is the comparison `CalibrationRepository.calibrate` already makes, and it
            # is known to accept the matching case: the 2026-08-20 carry-forward passed it.
            model = str(embedder.get("model", "")).strip()
            if model:
                binding["embedder_model"] = model
            dimension = embedder.get("dimension")
            if isinstance(dimension, int):
                binding["embedder_dimension"] = str(dimension)
            # The profile separates what `model` cannot: two profiles of one model (Voyage with
            # and without `input_type`) share it. Absent on every generation a legacy embedder
            # built, and the gate then compares model and dimension exactly as before.
            profile_id = str(embedder.get("profile_id") or "").strip()
            if profile_id:
                binding["embedder_profile_id"] = profile_id
            profile_fingerprint = str(embedder.get("profile_fingerprint") or "").strip()
            if profile_fingerprint:
                binding["embedder_profile_fingerprint"] = profile_fingerprint
        # Absent on generations built before the probe existed: those are compared as before.
        recorded_probe = identity.get("fts_stemmer_probe")
        if isinstance(recorded_probe, str):
            binding["fts_stemmer_probe"] = recorded_probe
            binding["fts_server_stemmer_probe"] = str(row[3])
        # Keyed on the fingerprint the ROW carries, not the pinned one: an erasure landing
        # between the snapshot and this read must not file the newer row under the older key.
        self._binding_cache = ((generation_id, binding["corpus_fingerprint"]), dict(binding))
        return binding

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
        """Return graph readiness without changing retrieval behavior."""
        # Keyed on the corpus fingerprint as well as the generation: an erasure removes graph
        # rows while leaving the marker in place (see `_serving_identity`). Outside a snapshot
        # the fingerprint would cost the same one statement as the marker itself, so the marker
        # is read directly and nothing is cached.
        target = generation_id or self._generation_id()
        key = self._pinned_identity(target)
        cached = self._graph_readiness_cache
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        readiness = self._with_retry(
            lambda conn: read_graph_readiness(conn, self._tenant, target)
        )
        # Do not cache a negative result: a generation can be observed before its graph marker is
        # written during an administrative build. A ready verdict is cached per (generation,
        # corpus fingerprint), and `recall graph rebuild` rewrites the marker without moving the
        # fingerprint, so the graph cache calls `invalidate_graph_readiness` to drop it.
        if readiness.ready and key is not None:
            self._graph_readiness_cache = (key, readiness)
        return readiness

    def invalidate_graph_readiness(self) -> None:
        """Drop the cached readiness marker, so the next read asks the database again.

        `recall graph rebuild` rewrites the marker of a ready generation without changing its
        corpus fingerprint, so the cache key alone cannot see a rebuild. The graph cache calls
        this while the loaded graph disagrees with the marker it holds.
        """
        self._graph_readiness_cache = None

    def delete_generation_graph(self, generation_id: str | None = None) -> int:
        """Delete all derived graph rows, and the readiness marker, for one generation."""
        target = generation_id or self._generation_id()

        def _op(conn: psycopg.Connection) -> int:
            with conn.transaction():
                return delete_semantic_graph(conn, self._tenant, target)

        removed = self._with_retry(_op)
        # A ready verdict is cached per serving identity, and a delete leaves that identity as it
        # was, so the cached verdict would outlive the marker it was read from.
        self._graph_readiness_cache = None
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
        from recall.generations import GenerationManager

        GenerationManager(self._dsn, self._tenant, actor="recall-compiled-graph").record_compiled_graph_root(str(root))

    def compiled_graph_roots(self) -> list[str]:
        """Every root `record_compiled_graph_root` kept, sorted."""
        from recall.generations import GenerationManager

        return sorted(GenerationManager(self._dsn, self._tenant, actor="recall-compiled-graph").compiled_graph_roots())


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

        def _scan(conn: psycopg.Connection) -> tuple[list[Any], list[SupersessionRecord]]:
            rows = conn.execute(
                supersession_rows_sql(
                    self._table,
                    source_column=self._SOURCE_COL,
                    scope="c.tenant_id = %s AND c.generation_id = %s",
                ),
                (self._tenant, generation_id),
            ).fetchall()
            return rows, pg_records(conn, self._tenant, self.record_scope)

        rows, records = self._with_retry(_scan)
        self._supersession_scans += 1
        METRICS.increment("recall_supersession_scans_total")
        graph = resolve_supersession_graph(rows, records, self._tenant)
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
        `recall_mcp.lifecycle` resolves `recall forget`, `forget_memory` and `withdraw_memory`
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
        unresolved = requested - set(resolved)
        if unresolved:
            # Chunk rows are not the corpus. An object that chunks to nothing has no rows, and
            # during a build NOTHING has rows yet for any object not already committed --
            # `build()` opens a transaction per manifest entry. Resolving on rows alone meant
            # an erasure issued through MCP mid-build was answered "not found", wrote no
            # tombstone, and the build then indexed the content the user asked to erase, while
            # the CLI (which consults the manifest) erased it. The two surfaces must agree.
            for identifier in self.manifest_uris_matching(sorted(unresolved)):
                resolved[identifier] = [identifier]
        return resolved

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
        return rows + self._legacy_rows_for_identifiers(sources, include_policy_digest=True)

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

    def delete_sources(
        self, sources: list[str], *, withdraw: bool = False,
        erased_texts: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> int:
        """Erase `sources` through `GenerationManager.forget`, which tombstones each one and
        writes its `SupersessionRecord` (`withdraw`: a withdrawal rather than a forget).

        `erased_texts` receives the committed deleted rows for operation-local cleanup.
        """
        from recall.generations import GenerationManager

        manager = GenerationManager(
            self._dsn,
            self._tenant,
            actor="generation-store-forget",
        )
        return sum(
            manager.forget(
                source, legacy_table=self._migration_target, withdraw=withdraw, erased_texts=erased_texts,
            ).chunks_removed
            for source in sources
        )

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
        self, tables: list[str], sources: list[str], *, withdraw: bool = False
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
        # The prune records chunk ids of the legacy table only; a generation store keeps the name
        # rule (`recall.fact_retraction.chunk_targets` never passes one).
        raise NotImplementedError("chunk_ids_for_sources reads the legacy chunk table only")

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        # A forget asks it of the legacy table only (`recall.fact_retraction.chunk_targets`).
        raise NotImplementedError("present_chunk_ids reads the legacy chunk table only")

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
    from recall.semantic_graph import SemanticGraphStore

    def _graph_store_contract(store: GenerationStore) -> SemanticGraphStore:
        """mypy holds the exported graph store Protocol to its one implementation."""
        return store
