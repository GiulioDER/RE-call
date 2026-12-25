from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypedDict

import psycopg
from pgvector import Vector

from recall.supersession import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    EdgeCandidates,
    SupersessionGraph,
    resolve_supersession_graph,
    supersession_rows_sql,
    resolve_supersession,
    resolve_supersession_candidates,
)
from recall.db_constants import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    DEFAULT_SCHEMA_LOCK_TIMEOUT_MS,
    DEFAULT_TABLE,
    DEFAULT_TENANT,
    SPARSE_TABLE,
    TENANT_GUC,
    _schema_lock_timeout_ms,
    libpq_connect_timeout,
)
from recall.observability import METRICS, get_logger
from recall.schema import _table_identifier
from recall.source_scope import Scope, coerce_scope
from recall.types import Chunk, ScoredChunk
from recall.dsn_security import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    scrub_dsn_secrets,
    redacted_dsn,
    warn_if_insecure_dsn,
    _env_opt_out,
    require_secure_dsn,
)
from recall.store_chunks import ChunkReadMixin
from recall.store_connection import (  # noqa: F401  # re-exported for callers of recall.store
    StoreConnectionMixin,
    _observed_db_call,
    _prepare_connection,
    register_vector,
)
from recall.store_dense import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    DEFAULT_HNSW_EF_SEARCH_FILTERED,
    DEFAULT_HNSW_EF_SEARCH_MULTIPLIER,
    DEFAULT_HNSW_ITERATIVE_SCAN_FILTERED,
    DenseSearchMixin,
    _EXACT_SCAN_GUARDS,
    _HNSW_FILTERED_TUNING_SQL,
    _bounded_ef_search,
    _ef_search_multiplier,
)
from recall.store_mutation import SourceMutationMixin, _chunk_identity  # noqa: F401  # re-exported: _chunk_identity is read from recall.store by tests/test_lite_store.py
from recall.supersession_records import pg_clear_pruned_holds, pg_pruned_hold_scope_sql
from recall.store_receipts import ReceiptsAuditMixin
from recall.store_scope import ScopeAnalyticsMixin
from recall.store_sources import SourceCatalogMixin
from recall.store_sparse import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    _NUMERIC_TOKEN_RE,
    SparseSearchMixin,
    _normalize_numeric,
    _numeric_query_terms,
    sparse_ef_search,
)
from recall.store_sparse import _lock_sparse_writes, _sparse_scrub_statement, _sparse_sidecar_exists
from recall.store_sql import (  # noqa: F401  # re-exported: imported from recall.store by callers and tests
    _HNSW_EF_SEARCH_MAX,
    LEG_DENSE,
    LEG_LEARNED_SPARSE,
    LEG_RESCORE,
    LEG_SPARSE,
    STORE_QUERY_METRIC,
    _first_write_sql,
    _integer_ord_sql,
    _lexical_tie_order,
    _ord_rank_sql,
)
from recall.store_supersession import SupersessionMixin

if TYPE_CHECKING:  # the pool extra is optional; the annotation must not require it at runtime
    from recall.pool import SharedPool

#: The THIRD store round trip on the search path, and the one an attribution silently misses.
#: `HybridRetriever.search` calls `newest_indexed_at()` once per query for its staleness report,
#: and that is an uncached `SELECT max(indexed_at)`. It is store work, and it is inside end-to-end
#: search latency, so leaving it untimed books a Postgres round trip as Python glue and UNDERSTATES
#: the store's share — in the same direction as the "the store is cheap" hypothesis this metric
#: exists to test. Same standard as the HNSW `set_config` widening, which is deliberately inside
#: the dense timer because it is part of what a dense retrieval costs.
#:
#: `count()` is deliberately NOT timed: it is not on the query path, so its samples would not
#: correspond one-to-one with queries and would break the per-query denominator that lets a
#: caller assert "one sample per leg per query".
LEG_META = "meta"

#: EVERY leg label `STORE_QUERY_METRIC` is emitted under, for callers that must drain all of them.
#:
#: `METRICS` is process-wide, so a caller measuring one configuration after another has to clear
#: the ring between them or the previous configuration's samples are averaged into the next one's.
#: Two callers did that against their own hand-written tuple of legs (`recall/eval/harness.py`
#: between ablation configurations, `benchmarks/store_latency_share.py` between its probes and the
#: measured run), and BOTH drifted when the learned sparse leg was added.
#:
#: Neither could fail loudly, which is why this is a constant rather than a convention: an
#: undrained series does not raise, it silently accumulates and contaminates a published mean. A
#: missing leg is invisible in exactly the direction that looks like a healthy run.
#:
#: Hand-maintained like `TIMED_PUBLIC_METHODS` and checked the same way —
#: `test_store_query_legs_matches_the_actual_timer_labels` parses this module and requires this
#: tuple to EQUAL the set of `leg=` labels the timers actually emit.
STORE_QUERY_LEGS = (LEG_DENSE, LEG_SPARSE, LEG_LEARNED_SPARSE, LEG_META, LEG_RESCORE)

#: Public methods that carry a `METRICS.timer` and delegate to a private twin. A subclass MUST
#: override the `_`-prefixed twin, NEVER the name listed here — overriding the public method
#: silently drops the timing, and an absent series reads exactly like a store that costs nothing.
#:
#: This is a tuple rather than a docstring because `GenerationStore` made that mistake TWICE: once
#: on the query legs, then again on `newest_indexed_at` immediately after the query legs were
#: fixed. The guard could not catch the second one because it enumerated two method names inline
#: instead of reading a list. `tests/test_store_query_latency.py` iterates this tuple.
#:
#: The tuple is HAND-MAINTAINED, so it bounds the guard only while it stays in step with the real
#: timer call sites — a declaration nothing checks is the same failure one level up, which is how
#: this recurred twice already. `test_timed_public_methods_matches_the_actual_timer_call_sites`
#: parses this module and requires this tuple to EQUAL the set of methods that actually open a
#: `METRICS.timer` on `STORE_QUERY_METRIC`.
TIMED_PUBLIC_METHODS = (
    "query_dense",
    "query_dense_exact",
    "query_sparse",
    "query_learned_sparse",
    "newest_indexed_at",
    "cosines_for",
)

_log = get_logger("store")


#: PostgreSQL's OWN default trigger for an automatic analyze — `autovacuum_analyze_threshold` and
#: `autovacuum_analyze_scale_factor`. Mirrored (not invented) so that `analyze_if_stale` can only
#: ever issue an ANALYZE that autovacuum was already going to issue: the total amount of analyze
#: work is unchanged, and all that moves is WHEN it happens — at the end of the run that made the
#: rows stale, rather than up to an `autovacuum_naptime` (60s by default) afterwards.
#:
#: That equivalence is the whole justification for doing this in the foreground. An unconditional
#: ANALYZE would not have it: a server indexing one small file at a time into a large table would
#: pay for a statistics refresh on every call that autovacuum would have declined to make.
#:
#: Not env-tunable, and deliberately not read from the server's own settings. Both would be
#: precision this does not have — the values are per-table overridable, so any single reading can
#: be wrong, and being wrong here only means analyzing slightly more or less eagerly than
#: autovacuum would.
AUTOANALYZE_THRESHOLD = 50
AUTOANALYZE_SCALE_FACTOR = 0.1


class CatalogFacts(TypedDict):
    """The catalog facts `readiness_facts` reads, spelled as keys a checker verifies.

    An untyped `dict[str, object]` let a truthy non-bool satisfy the host-fact gate in
    `recall.migration.generation_host_failures`, and a renamed key failed only at cutover time,
    in front of the operator the gate exists to protect.
    """

    rls_enabled: bool
    indexes_valid: bool
    dimension: int | None


class ReadinessFacts(CatalogFacts):
    """The full readiness answer: the catalog facts plus this tenant's counts."""

    rows: int
    rows_without_profile: int


class PgVectorStore(
    SourceMutationMixin,
    SupersessionMixin,
    ReceiptsAuditMixin,
    SparseSearchMixin,
    DenseSearchMixin,
    ChunkReadMixin,
    SourceCatalogMixin,
    StoreConnectionMixin,
    ScopeAnalyticsMixin,
):
    """The single, production-grade vector store: PostgreSQL + pgvector."""

    #: Class-level default so `_pool` always exists, including on an instance built without
    #: __init__ (the store tests do this to exercise the retry logic against a fake connection).
    #: Single-connection mode is the default, so None is also the honest value.
    _pool = None
    #: Same reasoning for the shared-pool mode, and the same trap: `_with_retry` now reads
    #: `_shared` before `_pool`, so an instance built without `__init__` would raise
    #: AttributeError on the very first branch and mask whatever the test was actually asserting.
    _shared = None
    _owns_shared = False
    #: The chunk table's identifier and source columns. `GenerationStore`'s table names them
    #: `chunk_id` and `source_uri`; every read the two classes share names its columns through
    #: these and confines its rows through `_row_scope`, so one statement serves both tables.
    _ID_COL = "id"
    _SOURCE_COL = "source"

    def __init__(
        self,
        dsn: str,
        dim: int,
        table: str = DEFAULT_TABLE,
        *,
        tenant: str = DEFAULT_TENANT,
        pool_size: int | None = None,
        statement_timeout_ms: int | None = None,
        connect_timeout_s: float | None = 10,
        generation_id: str = "legacy",
        dependency_mode: str | None = None,
        shared_pool: "SharedPool | None" = None,
        owns_pool: bool = False,
    ) -> None:
        """Open a store against `dsn`.

        `pool_size` selects the CONNECTION MODE, and the default (None) is deliberate:

        - **None — one long-lived connection.** Correct for a CLI or any single-threaded caller,
          and the mode whose reconnect semantics the rest of this class is built around. Sharing
          it across threads serialises them, and a reconnect swaps `self._conn` underneath a
          thread that is using it.
        - **an int — a connection pool.** What a server needs: each operation borrows its own
          connection, so concurrent callers actually proceed concurrently. Opt-in rather than
          default because a pool starts a background maintenance thread, which a one-shot CLI
          invocation should not pay for or have to shut down.

        `statement_timeout_ms` bounds every statement server-side. Without it a single runaway
        query occupies a connection until the process dies, with nothing to cancel it; that is
        the difference between a slow request and an exhausted pool.

        Normal serving code calls the read-only ``check_schema()`` compatibility gate. The
        deprecated ``ensure_schema()`` method is an explicit v0.8 compatibility wrapper around
        the versioned migrator; operators should use ``recall schema apply`` with a separate DSN.
        """
        # `dim` and `table` are interpolated directly into SQL — as a type modifier and an
        # identifier respectively — because Postgres cannot bind those as parameters. They
        # are therefore strictly validated here: this is the SQL-injection guard. Every
        # other value in this class is passed via psycopg bound parameters, never formatted.
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive int")
        if not table.isidentifier():
            raise ValueError("table must be a valid SQL identifier")
        if pool_size is not None and (not isinstance(pool_size, int) or pool_size < 1):
            raise ValueError("pool_size must be a positive int or None")
        if not isinstance(tenant, str) or not tenant.strip():
            raise ValueError("tenant must be a non-empty str")
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("generation_id must be a non-empty str")
        if dependency_mode is not None and dependency_mode not in {"off", "enforce"}:
            raise ValueError("dependency_mode must be 'off', 'enforce', or None")
        self._dsn = dsn
        self._dim = dim
        self._table = table
        self._tenant = tenant
        self._index_generation_id = generation_id
        self._dependency_mode = dependency_mode
        self._statement_timeout_ms = statement_timeout_ms
        self._connect_timeout_s = (
            None if connect_timeout_s is None else libpq_connect_timeout(connect_timeout_s)
        )
        #: (fingerprint, SupersessionGraph): see `supersession_graph()`. The fingerprint is what
        #: makes the cache safe to reuse across processes.
        self._supersession_cache: tuple | None = None
        #: Count of full supersession scans actually performed (cache misses). Surfaced so a
        #: test can prove the cache still works, and so a rescan storm is visible as a metric.
        self._supersession_scans = 0
        self._closed = False
        #: Third connection mode, and the one a multi-tenant server should use. When set, this
        #: store owns no connections at all: every operation borrows from a process-wide pool and
        #: runs in a transaction that carries the tenant as a `SET LOCAL`. See `recall.pool`.
        self._shared = shared_pool
        #: Whether THIS store closes the shared pool. False by default because the common owner
        #: is whoever constructed the pool (the registry), and a view made by `for_tenant` must
        #: never close it out from under its siblings. Without an explicit flag this was
        #: unreachable: nothing set it True, so the ownership branch in `close()` was dead code
        #: and a library caller who built their own pool could not release it at all.
        self._owns_shared = bool(owns_pool) and shared_pool is not None
        if shared_pool is not None:
            if pool_size:
                raise ValueError("pass either pool_size or shared_pool, not both")
            self._pool = None
            self._conn = None
        else:
            self._pool = self._open_pool(pool_size) if pool_size else None
            self._conn = None if self._pool is not None else self._connect()

    def for_tenant(self, tenant: str) -> "PgVectorStore":
        """A view of this store bound to another tenant, sharing the same pool.

        A VIEW, never a new pool — that is the whole point, and it is what makes 1,000 tenants a
        configuration rather than 1,000 pools. The returned store shares `_shared`, so the process
        holds one set of connections no matter how many tenants it serves.

        Only available in shared-pool mode. In the other two modes the tenant is baked into the
        connection's session state, so a "view" would silently read as the wrong tenant; refusing
        is the honest answer rather than returning something that looks like a view and is not.

        The view does not own the pool, so closing it is a no-op on the connections. Closing the
        store that owns the pool closes it for every view, which is the correct coupling: they are
        one process's connections.
        """
        if self._shared is None:
            raise RuntimeError(
                "for_tenant() requires shared-pool mode: in single-connection and per-store "
                "pool modes the tenant is session state on the connection, so a view would "
                "read as the wrong tenant. Construct the store with shared_pool=..."
            )
        if not isinstance(tenant, str) or not tenant.strip():
            raise ValueError("tenant must be a non-empty str")
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view._tenant = tenant
        view._owns_shared = False
        view._reset_tenant_state()
        return view

    def _reset_tenant_state(self) -> None:
        """Drop every piece of state derived from the PREVIOUS tenant. Subclasses must extend.

        `for_tenant` copies `__dict__` wholesale, which is what makes a view cheap and is also
        what makes this hook necessary: anything tenant-derived is inherited by reference unless
        it is named here. Enumerating by hand at the call site is how the supersession cache got
        cleared and `GenerationStore._pinned_generation` did not — one tenant's pinned generation
        then governed another tenant's reads. A hook a subclass can override turns that from a
        list someone must remember to extend into one the subclass owns.
        """
        self._supersession_cache = None
        self._supersession_scans = 0

    @property
    def table(self) -> str:
        return self._table

    @property
    def tenant(self) -> str:
        """The tenant this store reads and writes as.

        Exposed so a caller can NAME it in an error. A guard that reports "this tenant already
        holds data" without saying which tenant sends the reader hunting through config for a
        value the store already knows.
        """
        return self._tenant

    @property
    def generation_id(self) -> str:
        return self._index_generation_id

    @property
    def dsn(self) -> str:
        """Connection string used by tenant-bound ledger adapters."""
        return self._dsn

    def delete_tenant_data(self) -> int:
        """Delete this tenant's hosted chunks and idempotency receipts atomically.

        The method intentionally leaves other tenants untouched and does not drop shared schema.
        It also scrubs learned sparse sidecars when present, even though the hosted-quality
        profile does not create them.
        """
        self._supersession_cache = None

        def _op(conn: "psycopg.Connection") -> int:
            with conn.transaction():
                _lock_sparse_writes(conn, self._table, self._tenant, exclusive=True)
                if _sparse_sidecar_exists(conn):
                    statement = psycopg.sql.SQL(
                        "WITH gone AS (DELETE FROM {} WHERE tenant_id = %s RETURNING id),"
                        " scrubbed AS ({}) SELECT count(*) FROM gone"
                    ).format(
                        psycopg.sql.SQL(self._table),
                        _sparse_scrub_statement(psycopg.sql.SQL("IN (SELECT id FROM gone)")),
                    )
                    params = (self._tenant, self._tenant, self._table)
                    row = conn.execute(statement, params).fetchone()
                    deleted = row[0] if row else 0
                else:
                    deleted = conn.execute(
                        f"DELETE FROM {self._table} WHERE tenant_id = %s",
                        (self._tenant,),
                    ).rowcount
                conn.execute(
                    "DELETE FROM recall_idempotency_receipts WHERE tenant_id = %s",
                    (self._tenant,),
                )
                conn.execute(
                    "DELETE FROM recall_pruned_supersession_holds "
                    f"WHERE tenant_id = %s AND scope = {pg_pruned_hold_scope_sql()}",
                    (self._tenant, self._table),
                )
                return int(deleted)

        return self._with_read_committed_transaction(_op)

    def explicit_superseded_chunk_ids(self) -> frozenset[str]:
        """Return hosted record ids explicitly superseded anywhere in this tenant.

        This is intentionally independent of the retrieval candidate pool. Otherwise an obsolete
        record can be served whenever its successor ranks at candidate 101, even though the
        corpus has an explicit edge saying not to use it.
        """
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT jsonb_array_elements_text(metadata->'supersedes') "
                f"FROM {self._table} WHERE tenant_id = %s "
                "AND jsonb_typeof(metadata->'supersedes') = 'array'",
                (self._tenant,),
            ).fetchall()
        )
        return frozenset(str(row[0]) for row in rows if row and row[0])

    def dependency_invalidation_mode(self) -> str | None:
        """Return the optional mode bound to this store or generation view.

        ``None`` deliberately means that the trust layer may use its process configuration. An
        explicit constructor value binds the mode to this tenant and generation store, which is
        the safe deployment shape for serving more than one tenant in one process.
        """
        return self._dependency_mode

    def close(self) -> None:
        """Close the connection (or pool) for good.

        Sticky by design: without the flag, any later call would hit `_with_retry`'s reconnect
        and silently resurrect a connection nobody owns — a leak on first accidental reuse.
        """
        self._closed = True
        if self._shared is not None:
            # A view owns nothing; closing it must not take the process's connections with it.
            # The owner closes the pool, and every view sharing it becomes unusable, which is the
            # correct coupling: they are one process's connections, not one store's.
            if self._owns_shared:
                self._shared.close()
        elif self._pool is not None:
            self._pool.close()  # also stops the pool's background maintenance thread
        else:
            self._direct.close()

    def drop_table(self) -> None:
        """Drop this store's table if it exists.

        Exists so callers stop reaching into `store._conn` to do it (the eval harness, the
        calibration runner, the semantic linter and the test fixtures all did). That reach-through
        is not merely untidy: in pooled mode there IS no `_conn`, so every one of those call
        sites would raise `AttributeError` on a store configured for a server.
        """
        self._supersession_cache = None

        def _drop(conn: "psycopg.Connection") -> None:
            # Disposable eval/test tables may be recreated with the same name. Remove their
            # migration target atomically with the table; otherwise the ledger says every phase
            # is applied and the next explicit ensure_schema() correctly skips all SQL, leaving
            # the requested table absent.
            with conn.transaction():
                # Take the chunk table lock before clearing its sidecars. A prune already
                # writing one must finish before the DROP, and cannot publish after it.
                table = _table_identifier(self._table)
                conn.execute(f"DROP TABLE IF EXISTS {table}")
                # The learned sparse sidecar cannot cascade: its parent is a column VALUE
                # (`chunk_table`), not a relation, so there is no foreign key to fire. Without
                # this DELETE every throwaway store leaves a uuid-named row set addressable by a
                # name that no longer resolves, and nothing ever looks for them again.
                #
                # The absent tenant filter is deliberate, and it works: `DROP TABLE` above is
                # DDL and removes the table for every tenant, so a cleanup scoped to one would
                # strand the rest. MEASURED rather than reasoned, because the sidecar does carry
                # FORCE ROW LEVEL SECURITY with a tenant isolation policy (migration 0012) and
                # that looks like it should narrow this statement: two tenants were given a
                # sidecar row on one chunk table, one tenant's store dropped it, and both rows
                # were gone. The roles this code runs under (local dev, CI, the test container)
                # are superuser and BYPASSRLS, and RLS does not apply to them, FORCE or not.
                # ⚠️ That is the CONDITION to watch. Under a role that is neither superuser nor
                # BYPASSRLS the policy would engage, this DELETE would silently narrow to one
                # tenant, and the drop would strand every other tenant's rows. Nothing here
                # detects that; it is a property of the connecting role.
                if _sparse_sidecar_exists(conn):
                    conn.execute(
                        f"DELETE FROM {SPARSE_TABLE} WHERE chunk_table = %s", (self._table,)
                    )
                ledger = conn.execute("SELECT to_regclass('recall_schema_migrations')").fetchone()
                if ledger and ledger[0]:
                    conn.execute(
                        "DELETE FROM recall_schema_migrations "
                        "WHERE translate(target_table, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
                        "'abcdefghijklmnopqrstuvwxyz') = %s",
                        (table,),
                    )
                holds = conn.execute(
                    "SELECT row_security_active(archive) "
                    "FROM (SELECT to_regclass('recall_pruned_supersession_holds') AS archive) AS lookup "
                    "WHERE archive IS NOT NULL"
                ).fetchone()
                if holds is not None:
                    restore_force = holds[0]
                    if restore_force:
                        # The owner can clean all tenants under the archive's DDL lock.
                        # That lock lasts through restoration or rollback of this transaction.
                        conn.execute("ALTER TABLE recall_pruned_supersession_holds NO FORCE ROW LEVEL SECURITY")
                    conn.execute("SET LOCAL row_security = off")
                    conn.execute(
                        f"DELETE FROM recall_pruned_supersession_holds WHERE scope = {pg_pruned_hold_scope_sql()}",
                        (self._table,),
                    )
                    if restore_force:
                        conn.execute("ALTER TABLE recall_pruned_supersession_holds FORCE ROW LEVEL SECURITY")

        self._with_retry(_drop)

    def __enter__(self) -> "PgVectorStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ensure_schema(self) -> None:
        """Explicitly apply versioned migrations using this store's DSN.

        Deprecated for production provisioning: use ``recall schema apply`` with a dedicated
        migration DSN. The compatibility wrapper remains for v0.8 callers and disposable
        benchmark/test stores; importantly, it no longer contains an independent runtime DDL
        implementation — every change goes through the checksum-verified migration ledger.
        """
        from recall.schema import apply_migrations

        apply_migrations(self._dsn, table=self._table, dim=self._dim)

    def check_schema(self) -> None:
        """Verify schema compatibility using SELECT statements only."""
        from recall.schema import check_schema

        self._with_retry(lambda conn: check_schema(conn, table=self._table, dim=self._dim))

    def migrate_schema(self, migration_dsn: str | None = None) -> None:
        """Explicitly apply versioned migrations for this store's table.

        Kept as a convenience for disposable benchmark/test tables. Production provisioning
        should use ``recall schema apply`` so the migration and serving credentials stay visibly
        separate.
        """
        from recall.schema import apply_migrations

        apply_migrations(migration_dsn or self._dsn, table=self._table, dim=self._dim)

    def check_rls_effective(self) -> bool:
        """True when row-level security actually constrains THIS connection's role.

        Returns False for a superuser or a `BYPASSRLS` role — for whom the RLS policy the schema
        migrations create is inert. Exposed rather than merely documented because "we enabled RLS" is the kind of
        claim that gets believed without being true, and the difference is invisible until a
        tenant reads another tenant's memory.
        """
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"
            ).fetchone()
        )
        return not (row and row[0])

    def _catalog_facts_in(self, conn: "psycopg.Connection", table: str) -> CatalogFacts:
        """The two catalog statements, on the caller's connection.

        Split out of `catalog_facts` so `readiness_facts` can run them and its counts aggregate
        on ONE connection: in pooled mode each `_with_retry` is a separate checkout, and in
        shared-pool mode a separate `tenant_transaction` with its `SET LOCAL`.
        """
        expected = {f"{table}_tsv_idx", f"{table}_emb_idx"}
        table_row = conn.execute(
            "SELECT c.relrowsecurity, c.relforcerowsecurity, a.atttypmod "
            "FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid "
            "AND a.attname = 'embedding' AND NOT a.attisdropped "
            "WHERE c.oid = %s::regclass",
            (table,),
        ).fetchone()
        indexes = conn.execute(
            "SELECT c.relname, i.indisvalid FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = %s::regclass",
            (table,),
        ).fetchall()
        valid = {str(name) for name, is_valid in indexes if is_valid}
        return {
            "rls_enabled": bool(table_row and table_row[0] and table_row[1]),
            "indexes_valid": expected.issubset(valid),
            "dimension": int(table_row[2]) if table_row and table_row[2] > 0 else None,
        }

    def catalog_facts(self) -> CatalogFacts:
        """The table's catalog facts, read without scanning a single corpus row.

        `readiness_facts` reports these three keys beside its counts, and the cutover host gate
        (`recall.migration.generation_host_failures`) needs ONLY them: whether RLS is both
        enabled and forced, whether the expected index set is valid, and the declared embedding
        dimension are facts about the generation that no row count can change. Reading them
        through `readiness_facts` made a parity run also issue a tenant-scoped `count(*)` and
        `count(*) FILTER (WHERE NOT metadata ? 'embedding_profile')` that nothing on that path
        reads, while `validate_generation_parity` runs `count()` for the same tenant scope. For
        a base `PgVectorStore` `_row_scope_args()` is empty, so those are the same aggregate:
        every generation table was scanned twice per parity run.
        """
        return self._with_retry(lambda conn: self._catalog_facts_in(conn, self._table))

    def readiness_facts(self) -> ReadinessFacts:
        """Catalog facts used by enterprise readiness without exposing corpus content.

        All three statements run inside ONE `_with_retry` op, which is one connection for a
        pooled store and one `tenant_transaction` for a shared-pool store.
        """

        def _op(conn: "psycopg.Connection") -> ReadinessFacts:
            facts = self._catalog_facts_in(conn, self._table)
            counts = conn.execute(
                f"SELECT count(*), count(*) FILTER (WHERE NOT metadata ? 'embedding_profile') "
                f"FROM {self._table} WHERE tenant_id = %s",
                (self._tenant,),
            ).fetchone()
            return {
                **facts,
                "rows": int(counts[0]) if counts else 0,
                "rows_without_profile": int(counts[1]) if counts else 0,
            }

        return self._with_retry(_op)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self._supersession_cache = None  # metadata may change; recompute on next read
        self._with_retry(lambda conn: self._upsert_in(conn, chunks, embeddings))
        return len(chunks)

    def _upsert_in(
        self, conn: "psycopg.Connection", chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        # NUL bytes cannot be stored in a PostgreSQL text column, and psycopg's own error names
        # neither the row nor the source — indexing a real 792-file corpus failed on TWO bytes in
        # ONE file with no indication of which. Fail here instead, pointing at the chunk. The
        # Indexer strips them before this (with a warning); this catches the direct-API caller.
        for c in chunks:
            if "\x00" in c.text or "\x00" in c.id or "\x00" in c.source:
                raise ValueError(
                    f"chunk {c.id!r} from source {c.source!r} contains a NUL (0x00) byte, which "
                    f"PostgreSQL text columns cannot store — strip it before upserting"
                )
        # One transaction for the whole batch: a mid-loop failure rolls the batch back
        # instead of leaving earlier rows committed (the connection is autocommit). When called
        # from replace_sources' outer transaction this becomes a savepoint (same commit).
        t = self._table
        # executemany, not a Python loop of execute(): psycopg3 pipelines it into one round
        # trip per batch instead of one per row. A full re-index is thousands of rows, and at
        # ~0.2-0.5ms of round-trip each that loop was seconds of pure latency.
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {t}
                    (tenant_id, id, source, text, metadata, embedding,
                     indexed_at, first_indexed_at)
                VALUES (%s, %s, %s, %s, %s, %s, now(), now())
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    source = EXCLUDED.source,
                    text = EXCLUDED.text,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding,
                    indexed_at = now(),
                    -- LEAST over COALESCE, so re-writing a chunk never moves its first-seen
                    -- forward: a stored date IN THE PAST always wins (a stored date in the
                    -- FUTURE does not, and clock skew or a restore can produce one). A row
                    -- predating the column has NULL, and COALESCE gives it its own
                    -- `indexed_at` — the same fallback both read paths use — rather than
                    -- stamping it with this write, which would claim a memo written in January
                    -- was first seen the day someone re-indexed it.
                    first_indexed_at = LEAST(
                        COALESCE({t}.first_indexed_at, {t}.indexed_at),
                        EXCLUDED.first_indexed_at
                    )
                """,
                [
                    (self._tenant, c.id, c.source, c.text, json.dumps(c.metadata), Vector(e))
                    for c, e in zip(chunks, embeddings)
                ],
            )
            if chunks:
                pg_clear_pruned_holds(conn, self._tenant, t, sorted({chunk.source for chunk in chunks}))
                self._bump_supersession_revision(cur)

    def _bump_supersession_revision(self, cur: "psycopg.Cursor") -> None:
        """Advance this tenant's supersession revision, on the caller's transaction.

        Every write that changes a row's dates calls this, because other processes validate their
        cached graph on `(max(indexed_at), count(*), revision)`, and a write can leave the first
        two unchanged. Transaction-start timestamps can commit out of order; the revision cannot.
        """
        cur.execute(
            "INSERT INTO recall_supersession_revisions (tenant_id, revision) VALUES (%s, 1) "
            "ON CONFLICT (tenant_id) DO UPDATE "
            "SET revision = recall_supersession_revisions.revision + 1",
            (self._tenant,),
        )

    def analyze(self) -> bool:
        """Refresh the planner's statistics for this table. Best-effort; never raises.

        Worth doing explicitly because the planner's choice for `query_dense`'s source-filtered
        arm is decided by these statistics, and a freshly built table has none. Postgres reports
        `reltuples = -1` / `relpages = 0` and carries no `pg_stats` row for `source`, so it
        estimates ONE matching row and picks an exact plan (a Bitmap Heap Scan + Sort, cost ~15)
        over `Index Scan using <table>_emb_idx`. The answers stay correct — an exact scan is an
        exact search — but the HNSW index is not consulted at all, which also makes the
        `hnsw.ef_search` / `hnsw.iterative_scan` tuning in `_query_dense` inert. On a 20,000-row
        corpus that costs a millisecond or two per query; on a large one it is a full scan plus a
        sort of every matching row, per query, until autovacuum's analyze lands.

        Best-effort on purpose. This is an optimisation, not a correctness step: an index run
        that wrote every row correctly must not be reported as failed because a statistics
        refresh did not land, and autovacuum will make the same refresh in the background
        regardless — which is exactly today's behaviour, so failing soft is strictly better than
        never trying.

        `statement_timeout` is deliberately NOT lifted, unlike `ensure_schema`'s DDL. That lift
        is justified by an HNSW build being genuinely unbounded and by its failure stranding an
        INVALID index; neither applies here. ANALYZE samples a bounded number of rows
        (30,000 at the default `default_statistics_target`) whatever the table's size, so it fits
        an ordinary statement budget, and lifting a timeout for a pure optimisation is the wrong
        trade.

        ⚠️ Returns whether the statement COMPLETED, which is not the same as "statistics were
        refreshed". A role that does not own the table gets `WARNING: permission denied to
        analyze "<table>", skipping it` and a successful return — verified against the container,
        not assumed. Nothing is broken by that: `reltuples` stays -1, so `analyze_if_stale` keeps
        finding the table never-analyzed and retrying, and a permission-denied ANALYZE returns
        immediately. Autovacuum, which runs as a role that does have the privilege, still does
        the real work.
        """
        try:
            self._with_retry(lambda conn: conn.execute(f"ANALYZE {self._table}"))
            return True
        except psycopg.Error as exc:
            _log.warning("could not refresh planner statistics for %s: %s", self._table, exc)
            return False

    def analyze_if_stale(self, modified: int) -> bool:
        """`analyze()`, but only when autovacuum would have. Returns whether one was issued.

        `modified` is how many rows this run wrote. The rule mirrors autovacuum's own trigger
        (see `AUTOANALYZE_THRESHOLD` / `AUTOANALYZE_SCALE_FACTOR`), plus the case autovacuum
        cannot express: a table that has never been analyzed at all (`reltuples < 0`), which is
        every table a first index run builds and the case this exists for.

        The threshold is what keeps a never-analyzed check from being enough on its own. A table
        analyzed while it held three rows has `reltuples = 3` and is no longer "never analyzed",
        so the next run's bulk load would otherwise land against statistics describing three rows
        and reopen the same window.

        Both statements run inside ONE `_with_retry` op. In pooled mode each `_with_retry` is a
        separate borrow, so splitting them would decide against one connection's catalog view and
        then ANALYZE on another's.
        """

        def _op(conn: "psycopg.Connection") -> bool:
            row = conn.execute(
                "SELECT reltuples FROM pg_class WHERE oid = %s::regclass", (self._table,)
            ).fetchone()
            # A missing row means the table is not there (dropped from under us). Treated as
            # never-analyzed so the ANALYZE below is what reports the problem, rather than this
            # method inventing a diagnosis from a catalog miss.
            reltuples = float(row[0]) if row and row[0] is not None else -1.0
            # Autovacuum analyzes only when the change EXCEEDS its threshold, so equality skips.
            if reltuples >= 0 and modified <= AUTOANALYZE_THRESHOLD + (
                AUTOANALYZE_SCALE_FACTOR * reltuples
            ):
                return False
            conn.execute(f"ANALYZE {self._table}")
            return True

        try:
            return self._with_retry(_op)
        except psycopg.Error as exc:
            _log.warning("could not refresh planner statistics for %s: %s", self._table, exc)
            return False

    def _row_scope(self, alias: str = "") -> tuple[str, dict[str, Any]]:
        """The predicate, beyond the tenant, that confines a read to the rows this store serves.

        Empty here: this table holds one copy of a tenant's corpus. `GenerationStore` returns its
        pinned generation, because its table holds every generation the tenant has built and a
        read without the predicate would mix them. SQL beginning with ` AND `, with NAMED
        parameters; `_row_scope_args` is the positional form, spliced right after the tenant.
        """
        return "", {}

    def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]:
        """`_row_scope` for a statement with positional parameters."""
        return "", ()

    def _hit_first_write(self, alias: str = "") -> str:
        """The expression a scored hit reads `first_indexed_at` from."""
        return f"{alias}first_indexed_at"

    def _rows_to_hits(self, rows: list[tuple]) -> list[ScoredChunk]:
        hits: list[ScoredChunk] = []
        for cid, source, text, metadata, indexed_at, first_indexed_at, score in rows:
            md = metadata if isinstance(metadata, dict) else json.loads(metadata)
            hits.append(
                ScoredChunk(
                    chunk=Chunk(id=cid, source=source, text=text, metadata=md),
                    score=float(score),
                    indexed_at=indexed_at,
                    first_indexed_at=first_indexed_at,
                )
            )
        return hits

    def query_dense(
        self,
        vector: list[float],
        k: int,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Timed wrapper; the search itself is `_query_dense`.

        The `k` check stays OUTSIDE the timer on purpose: a rejected call issues no statement, and
        recording it would mix ~0 ms samples into a distribution meant to describe real queries.
        Everything after it is inside, including the HNSW tuning statements, which are part of what
        a dense retrieval costs and would flatter the measurement if excluded.
        """
        if k <= 0:
            raise ValueError("k must be a positive int")
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_DENSE):
            return self._query_dense(vector, k, source, scope)

    def query_dense_exact(
        self,
        vector: list[float],
        k: int,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Return exact dense ranks with stable hosted window tie ordering."""
        if k <= 0:
            raise ValueError("k must be a positive int")
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_DENSE):
            return self._query_dense_exact(vector, k, source, scope)

    # `supersession_dates()` deliberately does NOT exist. It was a second accessor onto the same
    # cache, and its own docstring had to warn that pairing it with `supersession()` reintroduced
    # the two-validation race `supersession_all()` was written to close. An API whose
    # documentation is a warning against using it is better deleted; it had no callers.

    #: The chunk table a `SupersessionRecord` of this store is scoped to.
    @property
    def record_scope(self) -> str:
        return self._table

    def newest_indexed_at(self) -> datetime | None:
        """Newest `indexed_at` for this tenant. Timed: `HybridRetriever` calls it EVERY search.

        Uncached, so this is a real round trip on the query path — see `LEG_META`. Timing it is
        what stops a latency attribution from booking it as Python glue.

        Subclasses override `_newest_indexed_at`, not this; see `TIMED_PUBLIC_METHODS`.
        """
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_META):
            return self._newest_indexed_at()

    def _newest_indexed_at(self) -> datetime | None:
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT max(indexed_at) FROM {self._table} WHERE tenant_id = %s",
                (self._tenant,),
            ).fetchone()
        )
        return row[0] if row else None

    def count(self) -> int:
        scope, scope_args = self._row_scope_args()
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT count(*) FROM {self._table} WHERE tenant_id = %s{scope}",
                (self._tenant, *scope_args),
            ).fetchone()
        )
        return int(row[0]) if row else 0

    def count_up_to(self, limit: int) -> int:
        """Count at most `limit` chunks in the bound tenant and generation."""
        scope, scope_args = self._row_scope_args()
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT count(*) FROM (SELECT 1 FROM {self._table} WHERE tenant_id = %s{scope} LIMIT %s) AS bounded",
                (self._tenant, *scope_args, limit),
            ).fetchone()
        )
        return int(row[0]) if row else 0

    def source_chunk_counts(self) -> dict[str, int]:
        """Chunks per source, so a change of chunk boundaries is not summed away.

        `count()` answers "how many rows" for the whole generation, and `source_raw_hashes()` is
        keyed by source with one file digest, so neither can see that one source gained chunks
        while another lost the same number. Same `_row_scope` as `count()`, so a generation view
        counts only its pinned generation. `source` is NOT NULL in the chunk table, so no row is
        counted under a NULL key.
        """
        scope, scope_args = self._row_scope_args()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT {self._SOURCE_COL}, count(*) FROM {self._table} "
                f"WHERE tenant_id = %s{scope} GROUP BY {self._SOURCE_COL}",
                (self._tenant, *scope_args),
            ).fetchall()
        )
        return {source: int(chunks) for source, chunks in rows}

    def holds_record_type(self, record_type: str, *, scope: Scope | None = None) -> bool:
        """Whether the bound tenant, generation and source scope contain this record type."""
        where, scope_params = coerce_scope(scope, None).predicate("c", source_column=self._SOURCE_COL)
        row_scope, row_params = self._row_scope("c.")
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT EXISTS (SELECT 1 FROM {self._table} c WHERE c.tenant_id = %(tenant)s"  # noqa: S608 (identifiers and predicates are validated; values are bound)
                f"{row_scope} AND c.metadata->>'record_type' = %(record_type)s {where})",
                {"tenant": self._tenant, "record_type": record_type, **row_params, **scope_params},
            ).fetchone()
        )
        return bool(row[0]) if row else False

    def authored_graph_relation_count(self) -> int:
        """Count persisted authored semantic relations for this tenant and generation."""
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT count(*) FROM recall_graph_relations_v1 "
                "WHERE tenant_id = %s AND generation_id = %s AND status = 'authored'",
                (self._tenant, self.generation_id),
            ).fetchone()
        )
        return int(row[0]) if row else 0
