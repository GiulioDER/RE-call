"""Pinned generation reads shared by serving, calibration and artifact builders."""

# ruff: noqa: S608 (generation table identifiers and SQL expressions are fixed in the reader)
from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import psycopg

from recall.errors import RecallError
from recall.generation_lifecycle import READABLE_GENERATION_STATES
from recall.generation_queries import _GenerationQueries
from recall.generation_types import NoActiveGeneration
from recall.store import DEFAULT_TABLE, _first_write_sql

if TYPE_CHECKING:
    from recall.index_graph import GraphReadiness
    from recall.pool import SharedPool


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


class GenerationReader(_GenerationQueries):
    """Read the selected generation under the same pins as the serving store."""

    #: Fixed for this class, so it is also the class-level default: the inherited reads name
    #: `self._table`, and a store built without `__init__` (the tests' recording doubles) must
    #: still read this table rather than raise. `PgVectorStore._pool` has the same default for
    #: the same reason.
    _table = "recall_chunks_v1"

    _binding_cache: tuple[tuple[str, str], dict[str, str]] | None = None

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
            table=GenerationReader._table,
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
        self._graph_readiness_cache: ContextVar[
            tuple[tuple[str, str], object, GraphReadiness] | None
        ] = ContextVar(f"recall_graph_readiness_{uuid.uuid4().hex}", default=None)
        self._graph_readiness_revision = object()
        self._binding_cache = None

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

    def _served_memo_scope(self, alias: str) -> tuple[str, tuple[Any, ...]]:
        """With no readable generation this store serves no memo, so the scope matches no row."""
        try:
            return super()._served_memo_scope(alias)
        except NoActiveGeneration:
            return " AND false", ()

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

    def team_decisions_enabled(self) -> bool:
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT team_withdrawal_version IS NOT NULL FROM recall_tenant_state WHERE tenant_id = %s",
                (self._tenant,),
            ).fetchone()
        )
        return bool(row and row[0])

    def active_generation_id(self) -> str:
        return self._active_generation_state()[0]

    def has_active_generation(self) -> bool:
        try:
            self.active_generation_id()
        except NoActiveGeneration:
            return False
        return True

    def _active_generation_state(self) -> tuple[str, str]:
        """The active generation and its current corpus fingerprint, in one statement."""
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT s.active_generation_id, g.corpus_fingerprint FROM recall_tenant_state s "
                "JOIN recall_generations g ON g.tenant_id = s.tenant_id "
                "AND g.generation_id = s.active_generation_id "
                "WHERE s.tenant_id = %s AND g.state = 'active' "
                "AND (s.team_withdrawal_version IS NULL "
                "OR s.team_withdrawal_version = s.active_team_withdrawal_version)",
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
        with self._activate_generation_pin(generation_id, fingerprint):
            yield generation_id

    @contextmanager
    def _activate_generation_pin(self, generation_id: str, fingerprint: str) -> Iterator[None]:
        token = self._pinned_generation.set(generation_id)
        corpus_token = self._pinned_corpus.set((generation_id, fingerprint))
        readiness_token = self._graph_readiness_cache.set(None)
        try:
            yield
        finally:
            self._graph_readiness_cache.reset(readiness_token)
            self._pinned_corpus.reset(corpus_token)
            self._pinned_generation.reset(token)

    def _generation_id(self) -> str:
        pinned = self._pinned_generation.get()
        if pinned:
            return pinned
        fixed = self._fixed_generation
        if fixed:
            self._read_corpus_fingerprint(fixed, readable_only=True)
            return fixed
        return self.active_generation_id()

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
        with self._activate_generation_pin(generation_id, fingerprint):
            yield generation_id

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
