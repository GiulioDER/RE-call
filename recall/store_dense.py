"""Dense PostgreSQL search, exact scoring, and their transaction-local planner settings.

`PgVectorStore` owns the public timed wrappers, connection handling, and row scope.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg
from pgvector import Vector

from recall.observability import get_logger
from recall.source_scope import Scope, coerce_scope
from recall.store_connection import _in_transaction
from recall.store_sql import (
    _HNSW_EF_SEARCH_MAX,
    _PGVECTOR_DEFAULT_EF_SEARCH,
    _RAISE_ONLY_EF_SEARCH_SQL,
    _lexical_tie_order,
    _segment_rank_sql,
)
from recall.types import ScoredChunk

_T = TypeVar("_T")
_log = get_logger("store")


#: HNSW tuning applied to a filtered `query_dense` call (see issue #11's third checkbox). An HNSW
#: index walk is filter-blind: it finds the globally nearest neighbours, THEN discards the ones
#: that fail `WHERE tenant_id = ...` or `WHERE source = ...`, so a selective filter can silently
#: return fewer than `k` rows, or fewer true neighbours than exist. Measured on 20,000 rows / dim
#: 64 / a filter matching 10% of rows / 40 queries, recall@10 against an exact scan:
#:
#:   default (ef_search=40, iterative_scan=off) ..................... 0.385 recall, 40/40 truncated
#:   ef_search=200 alone ............................................. 0.942 recall,  1/40 truncated
#:   iterative_scan=relaxed_order alone .............................. 0.825 recall,  0/40 truncated
#:   iterative_scan=strict_order alone ................................0.568 recall,  0/40 truncated
#:   iterative_scan=relaxed_order + ef_search=200 (the defaults below) 0.947 recall,  0/40 truncated
#:
#: Neither knob alone is enough: `ef_search` widens the candidate list (fixes recall) but a
#: filtered scan can still exhaust it before reaching k matches (truncation); `iterative_scan`
#: re-widens the scan on exhaustion (fixes truncation) but not recall by itself. Both are needed
#: together. These two knobs apply to FILTERED queries, which includes the normal tenant-scoped
#: arm. The defensive unfiltered path below retains its own widening for `k` past ef_search's
#: default (see `_PGVECTOR_DEFAULT_EF_SEARCH`), but a real `PgVectorStore` never takes that path:
#: its tenant predicate is always present.
#:
#: Both are read at CALL time (not import time) via `os.environ`, matching how
#: `RECALL_INDEX_MAX_FILES` / `RECALL_INDEX_MAX_BYTES` are read in
#: `recall.index_budget.budget_from_env`, so a
#: test can `monkeypatch.setenv` per-case and a long-lived process can pick up a changed value
#: without restarting.
DEFAULT_HNSW_EF_SEARCH_FILTERED = 200
DEFAULT_HNSW_ITERATIVE_SCAN_FILTERED = "relaxed_order"

#: How far past `k` to widen an unfiltered HNSW scan.
#:
#: `ef_search = k` is not enough. It returns k rows, but they are not the true top-k: the walk is
#: explored just wide enough to fill the answer and then stops. Measured on the 72,151-chunk
#: FinanceBench index (dim 1024) — overlap with an exact scan's top-k, and the resulting
#: evidence-page hit@5, over 60 questions:
#:
#:        ef_search |  k=50            |  k=100
#:       -----------+------------------+------------------
#:               50 |  0.911 / 0.3000  |       -
#:              100 |  0.960 / 0.3167  |  0.951 / 0.3167
#:              200 |  0.989 / 0.3333  |  0.983 / 0.3333
#:              400 |  1.000 / 0.3667  |  1.000 / 0.3667   <- exact-scan parity, BOTH k
#:              800 |       -          |  1.000 / 0.3667
#:
#: Read the columns, not the multiples: parity arrives at ef_search ~= 400 for k=50 AND k=100, so
#: on this index the requirement is an ABSOLUTE search width — a property of the graph — and not a
#: multiple of k. 4x merely happened to coincide with 400 at k=100, which is exactly the kind of
#: agreement that reads as a law until a second k is measured.
#:
#: A multiplier is nonetheless the right shape for the DEFAULT, for two reasons: `ef_search >= k`
#: is the part that is universal (below it, rows are silently dropped — the bug this closes), and
#: the absolute floor is corpus-dependent, so no single number can be shipped honestly from one
#: index. 4x buys 0.989 overlap at k=50 and 1.000 at k=100 while keeping that guarantee.
#: Deployments wanting exact-scan parity should raise RECALL_HNSW_EF_SEARCH_MULTIPLIER, and the
#: figure to tune toward is an absolute width measured on their own corpus.
#:
#: UNPROVEN: one index, one embedder, two values of k. Whether ~400 generalises across corpus size
#: or across `m` / `ef_construction` is untested.
#:
#: Latency, same index: k=100 at 4x costs 24.3 ms median / 57.6 ms p95 against 6.4 ms at 1x, while
#: the sparse leg it is fused with costs ~496 ms median — the widened dense walk stays an order of
#: magnitude cheaper than its own fusion partner. At the shipped default `candidate_k=20` this
#: moves ef_search 40 -> 80 for no measurable change (11.2 ms -> 9.0 ms, i.e. noise).
DEFAULT_HNSW_EF_SEARCH_MULTIPLIER = 4
#: pgvector's only valid values for this GUC, checked by `_hnsw_filtered_tuning()` below. The
#: value now travels as a bound parameter to `set_config`, so this is no longer an injection
#: guard; it keeps a typo from surfacing as a query-time error on every filtered search.
_HNSW_ITERATIVE_SCAN_VALUES = frozenset({"off", "relaxed_order", "strict_order"})

#: `SET LOCAL` statements that take every ORDERED index-scan path off the planner's table for the
#: rest of the transaction. One property, two consumers: a query whose answer must be EXACT must
#: not be servable by the approximate ordering index (`recall_chunks_v1_embedding_idx` and its
#: legacy twin), whose walk is filter-blind and returns "reachable", not "nearest".
#:
#: `top_cosine` needs this because "an aggregate has no ORDER BY, so the ordering index cannot
#: serve it" turned out to be false. Postgres's min/max optimization (planagg.c) rewrites
#: `min(embedding <=> v)` into `ORDER BY embedding <=> v LIMIT 1` behind an InitPlan whenever
#: that path costs less than the plain aggregate, and pgvector's HNSW index serves exactly that
#: ORDER BY. Whether the rewrite fires is a COST decision, so it tracks table statistics: CI run
#: 32988012712 (2026-08-26, commit aecc9dc1) planned the aggregate through the index that a green
#: run of the same commit had seq-scanned twenty minutes earlier, with identical resolved wheels.
#: `tests/test_calibration_scoring_is_exact.py` demonstrates the rewrite deterministically.
#:
#: `_dense_exact_fallback` needs it for the same reason from the other side: when a filtered HNSW
#: walk has demonstrably failed (zero rows), the retry must be a plan the index cannot serve.
#:
#: `enable_indexscan` / `enable_indexonlyscan` are the only plan types that can satisfy an ORDER
#: BY from an index. Bitmap scans stay enabled on purpose: they cannot produce ordering, and they
#: are what serves the tenant/generation filter cheaply on a large corpus.
#:
#: ONE statement for both, because each is a round trip on the query path: `set_config(name, v,
#: true)` is exactly `SET LOCAL name = v`. Kept a tuple so callers still iterate it.
_EXACT_SCAN_GUARDS: tuple[str, ...] = (
    "SELECT set_config('enable_indexscan', 'off', true), "
    "set_config('enable_indexonlyscan', 'off', true)",
)

#: The filtered HNSW tuning, both GUCs in one round trip. `set_config(name, value, true)` is
#: `SET LOCAL`, and unlike `SET` it takes bound parameters, so the validated values travel as
#: parameters rather than being spliced into the statement text.
_HNSW_FILTERED_TUNING_SQL = (
    "SELECT set_config('hnsw.ef_search', %s, true), "
    "set_config('hnsw.iterative_scan', %s, true)"
)


@contextmanager
def _local_settings_scope(conn: "psycopg.Connection") -> Iterator[None]:
    """Give a `SET LOCAL` a transaction to live in, opening one only on an idle connection.

    Per-store connections are autocommit, so they need a transaction opened here. A shared-pool
    connection is already inside `SharedPool.tenant_transaction`, which ends with the caller's
    operation; nesting would cost a SAVEPOINT and a RELEASE and scope nothing, because PostgreSQL
    keeps a released savepoint's `SET LOCAL` until the enclosing transaction ends.
    """
    if _in_transaction(conn):
        yield
        return
    with conn.transaction():
        yield


def _env_setting(name: str, default: str) -> str:
    """One HNSW setting, read at call time. Blank or whitespace means UNSET, so the default applies.

    The generated environment template lists these keys with an empty value, and a systemd
    `EnvironmentFile` can carry `NAME=`: either used to reach `int("")` or the vocabulary check
    and fail every filtered dense search, naming a value nobody meant to set.
    """
    value = os.environ.get(name, "").strip()
    return value or default


def _ef_search_multiplier() -> int:
    """How far past `k` to widen an unfiltered HNSW scan; see DEFAULT_HNSW_EF_SEARCH_MULTIPLIER.

    Read at call time, not import time — same convention as `_hnsw_filtered_tuning`, so a test
    can `monkeypatch.setenv` per case and a long-lived process picks up a change without a
    restart. Values below 1 are refused rather than clamped: a 0 would silently disable the
    widening and reintroduce the truncation this exists to prevent.
    """
    raw = _env_setting("RECALL_HNSW_EF_SEARCH_MULTIPLIER", str(DEFAULT_HNSW_EF_SEARCH_MULTIPLIER))
    try:
        mult = int(raw)
    except ValueError:
        raise ValueError(f"RECALL_HNSW_EF_SEARCH_MULTIPLIER={raw!r} is not an integer") from None
    if mult < 1:
        raise ValueError(f"RECALL_HNSW_EF_SEARCH_MULTIPLIER={mult} must be >= 1")
    return mult


def _bounded_ef_search(k: int, *, scan: str, stacklevel: int) -> int:
    """`k` times the multiplier, within pgvector's 1..1000; the dense arms' one derivation.

    `k` past the maximum is refused, because no legal scan then returns k rows and the caller
    would never learn of the truncation. Past the maximum only the over-fetch margin gives way,
    with a warning. `scan` names the arm in the refusal ("a filtered", "an unfiltered").
    `stacklevel` is passed through to `warnings.warn` as each arm had it, plus one for this frame.
    For the unfiltered arm it reaches the caller of `query_dense`: at a lower level the warning
    names this module's own line, so a `-W` filter keyed on the caller stops selecting it and every
    call site collapses onto one `__warningregistry__` entry. The filtered arm sits one frame
    deeper and still names `query_dense`, as it did before the two derivations were merged.
    """
    if k > _HNSW_EF_SEARCH_MAX:
        raise ValueError(
            f"k={k} exceeds pgvector's maximum hnsw.ef_search of {_HNSW_EF_SEARCH_MAX}, "
            f"so {scan} HNSW scan cannot be widened far enough to return k rows and "
            "would silently truncate. Ask for fewer candidates."
        )
    multiplier = _ef_search_multiplier()
    desired_ef = k * multiplier
    if desired_ef > _HNSW_EF_SEARCH_MAX:
        warnings.warn(
            f"hnsw.ef_search capped at {_HNSW_EF_SEARCH_MAX}: k={k} x multiplier "
            f"{multiplier} = {desired_ef}, above pgvector's maximum. The "
            f"scan still covers k={k}, so only the over-fetch margin is reduced.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return min(desired_ef, _HNSW_EF_SEARCH_MAX)


class DenseSearchMixin:
    if TYPE_CHECKING:
        _table: str
        _tenant: str
        _ID_COL: str
        _SOURCE_COL: str

        def _with_retry(self, op: Callable[[psycopg.Connection], _T]) -> _T: ...

        def _shown_rows(self, alias: str = "") -> tuple[str, dict[str, Any]]: ...

        def _shown_rows_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...

        def _hit_first_write(self, alias: str = "") -> str: ...

        def _rows_to_hits(self, rows: list[tuple]) -> list[ScoredChunk]: ...

    def _hnsw_filtered_tuning(self, k: int | None = None) -> tuple[int, str]:
        """`(ef_search, iterative_scan)` for a filtered dense query, from env or the defaults.

        Read fresh on every call (not cached at import/construction time) so a test can
        `monkeypatch.setenv` per-case and a long-lived process can pick up a changed value without
        restarting — the same convention `index_memory()` uses for `RECALL_INDEX_MAX_FILES`.

        When ``k`` is supplied, the scan is widened far enough to return the requested page even
        when it exceeds the default filtered width. The configured filtered width remains the
        floor, because the over-fetch multiplier is a correctness margin rather than a reason to
        narrow an operator's explicit setting.
        """
        raw_ef = _env_setting("RECALL_HNSW_EF_SEARCH_FILTERED", str(DEFAULT_HNSW_EF_SEARCH_FILTERED))
        try:
            ef_search = int(raw_ef)
        except ValueError:
            raise ValueError(
                f"RECALL_HNSW_EF_SEARCH_FILTERED={raw_ef!r} is not an integer"
            ) from None
        if not 1 <= ef_search <= _HNSW_EF_SEARCH_MAX:
            # An out-of-range value would only surface as a query-time error on every filtered
            # search. Catch it here, naming the variable, exactly as iterative_scan and the
            # multiplier do.
            raise ValueError(
                f"RECALL_HNSW_EF_SEARCH_FILTERED={ef_search} is out of range; "
                f"pgvector accepts 1..{_HNSW_EF_SEARCH_MAX}"
            )
        iterative_scan = _env_setting(
            "RECALL_HNSW_ITERATIVE_SCAN_FILTERED", DEFAULT_HNSW_ITERATIVE_SCAN_FILTERED
        ).lower()
        if iterative_scan not in _HNSW_ITERATIVE_SCAN_VALUES:
            raise ValueError(
                f"RECALL_HNSW_ITERATIVE_SCAN_FILTERED={iterative_scan!r} is not one of "
                f"{sorted(_HNSW_ITERATIVE_SCAN_VALUES)}"
            )
        if k is not None:
            ef_search = max(ef_search, _bounded_ef_search(k, scan="a filtered", stacklevel=4))
        return ef_search, iterative_scan

    def _query_dense_exact(
        self,
        vector: list[float],
        k: int,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        t = self._table
        effective = coerce_scope(scope, source)
        where, scope_params = effective.predicate("c", source_column=self._SOURCE_COL)
        rows_scope, rows_params = self._shown_rows("c.")
        sql = f"""
            SELECT c.{self._ID_COL}, c.{self._SOURCE_COL}, c.text, c.metadata, c.indexed_at,
                   {self._hit_first_write("c.")},
                   1 - (c.embedding <=> %(vec)s) AS score
            FROM {t} c
            WHERE c.tenant_id = %(tenant)s{rows_scope} {where}
            ORDER BY c.embedding <=> %(vec)s,
                     COALESCE(c.metadata->>'source_session_id', '') COLLATE "C",
                     {_segment_rank_sql("c.")},
                     c.{self._ID_COL}
            LIMIT %(k)s
        """
        params: dict = {"vec": Vector(vector), "k": k, "tenant": self._tenant}
        params.update(rows_params)
        params.update(scope_params)

        def _op(conn: "psycopg.Connection") -> list[tuple]:
            with _local_settings_scope(conn):
                for guard in _EXACT_SCAN_GUARDS:
                    conn.execute(guard)
                return conn.execute(sql, params).fetchall()

        return self._rows_to_hits(self._with_retry(_op))

    def _query_dense(
        self,
        vector: list[float],
        k: int,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        t = self._table
        # `recall.scope` owns what a scope predicate is, for all three legs, and every VALUE in it
        # travels as a bound parameter — only the fixed predicate shape is spliced.
        #
        # The `source` arm matches the caller-facing identifier: recall_search surfaces the
        # root-relative `metadata->>'file'` (never the absolute `source` column), so a `source=`
        # filter passed back from a hit must resolve against `file`, falling back to `source` for
        # legacy rows (no `file` metadata) and absolute-path callers. Same rule as recall_forget.
        effective = coerce_scope(scope, source)
        where, scope_params = effective.predicate("c", source_column=self._SOURCE_COL)
        rows_scope, rows_params = self._shown_rows("c.")
        # `hnsw.iterative_scan = relaxed_order` (the filtered default) lets the index walk return
        # rows slightly out of distance order, and every consumer ranks by position. pgvector's
        # documented remedy: take the walk's k rows in a MATERIALIZED CTE, which keeps the index
        # scan and its recall, then sort those rows by their distance outside it, ties by
        # where a chunk sits inside its corpus (`_lexical_tie_order`), never by the id alone. The
        # `+ 0` is load-bearing: PostgreSQL 17 carries the CTE's ORDER BY out as a presorted key,
        # and a bare `ORDER BY distance` then becomes an Incremental Sort that trusts the walk.
        sql = f"""
            WITH walked AS MATERIALIZED (
                SELECT c.{self._ID_COL} AS hit_id, c.{self._SOURCE_COL} AS hit_source,
                       c.text, c.metadata, c.indexed_at,
                       {self._hit_first_write("c.")} AS hit_first_indexed_at,
                       c.embedding <=> %(vec)s AS distance
                FROM {t} c
                WHERE c.tenant_id = %(tenant)s{rows_scope} {where}
                ORDER BY c.embedding <=> %(vec)s
                LIMIT %(k)s
            )
            SELECT hit_id, hit_source, text, metadata, indexed_at, hit_first_indexed_at,
                   1 - distance AS score
            FROM walked
            ORDER BY distance + 0, {_lexical_tie_order("", "hit_source", "hit_id")}
        """
        params: dict = {"vec": Vector(vector), "k": k, "tenant": self._tenant}
        params.update(rows_params)
        params.update(scope_params)

        if self._tenant or not effective.is_empty:
            # Every PgVectorStore query is tenant-filtered, even when `source` is absent. The
            # tenant predicate is a post-filter on the shared HNSW index just like the source
            # predicate, so the filtered tuning is required for the normal tenant-scoped path too.
            # A transaction-local setting only takes effect inside a transaction block
            # (`_local_settings_scope`); the GUCs are tuned and the query run before it closes
            # and the tuning reverts. Both GUCs are set in one statement
            # (`_HNSW_FILTERED_TUNING_SQL`).
            ef_search, iterative_scan = self._hnsw_filtered_tuning(k)

            def _op(conn: "psycopg.Connection") -> list[tuple]:
                with _local_settings_scope(conn):
                    conn.execute(_HNSW_FILTERED_TUNING_SQL, (str(ef_search), iterative_scan))
                    return conn.execute(sql, params).fetchall()

            rows = self._with_retry(_op)
        elif k * _ef_search_multiplier() > _PGVECTOR_DEFAULT_EF_SEARCH:
            # Unfiltered, and pgvector's default HNSW scan is too narrow for this k. Widen it, so
            # that `LIMIT k` is what decides the size of the answer AND the rows returned are
            # actually the nearest k rather than whatever the walk happened to reach.
            #
            # `set_config(..., is_local => true)` rather than `SET LOCAL <literal>` because it
            # takes a bound parameter and can therefore compute GREATEST(current, k * multiplier):
            # an operator who has already raised ef_search (per-database, per-role, or in
            # postgresql.conf) must not have it LOWERED by this call. Raise-only, never clamp down.
            #
            # Skipped entirely when the widened value would not exceed pgvector's own default —
            # there the scan is already at least this wide, so opening a transaction and issuing
            # the extra statement would buy nothing. That keeps the original rationale for leaving
            # the unfiltered arm alone intact over the range where it was actually correct.
            # Bound the DERIVED value the way the filtered path bounds its configured one.
            #
            # `k * multiplier` is over-fetch margin, not a requirement: correctness needs only
            # `ef_search >= k`, or the walk returns fewer than k rows and the caller never learns
            # — the silent truncation #84 exists to prevent. So past pgvector's 1..1000 range the
            # MARGIN is what gives way, and the request still succeeds at the widest legal scan.
            #
            # Unbounded, this reached Postgres as ef_search=2400 for a 600-candidate pool and
            # failed the query with a message naming `hnsw.ef_search` — a knob the caller never
            # set — instead of the `k` they did. The filtered arm has validated this since it was
            # written; the unfiltered arm computes the same quantity and checked nothing: one
            # derivation with the guard on only one of its two paths. Both now share
            # `_bounded_ef_search`, so the guard cannot be on one path only again.
            widen_params = {
                "default_ef": str(_PGVECTOR_DEFAULT_EF_SEARCH),
                "want_ef": _bounded_ef_search(k, scan="an unfiltered", stacklevel=4),
            }

            def _op_unfiltered(conn: "psycopg.Connection") -> list[tuple]:
                # set_config(local) only survives inside a transaction block, as in the
                # filtered arm above.
                with _local_settings_scope(conn):
                    conn.execute(_RAISE_ONLY_EF_SEARCH_SQL, widen_params)
                    return conn.execute(sql, params).fetchall()

            rows = self._with_retry(_op_unfiltered)
        else:
            rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        if not rows:
            rows = self._dense_exact_fallback(sql, params)
        return self._rows_to_hits(rows)

    def _dense_exact_fallback(self, sql: str, params: dict) -> list[tuple]:
        """Re-run a dense query that returned NOTHING, with ordered index scans disabled.

        A filtered HNSW walk can spend its entire candidate budget on rows that fail the tenant /
        generation / source filter and return zero rows while matching rows exist: the index is
        global and its walk is filter-blind, so every candidate it surfaces can belong to someone
        else. `ef_search` and `iterative_scan` push that boundary out (see the tuning above) but
        cannot remove it — an iterative scan still ends at `hnsw.max_scan_tuples`, and a graph
        region the walk cannot reach (duplicate-heavy clusters after vacuum) is unreachable at
        any setting. CI run 32988012712 (2026-08-26) hit exactly this: three `test_generations`
        tests got zero rows from one-chunk generations that a green run of the same commit had
        found.

        Only zero rows trigger it: returning [] from a populated scope would be wrong, while a
        partial result is the approximate contract this store documents, and re-running every
        short result would put an exact scan on the serving path.

        The retry is not cheap. With ordered index scans off, a bitmap scan on the tenant (and
        generation) index can narrow the rows, but every row in that tenant or generation is then
        read, its distance computed and the scope predicate tested before the sort; the cost
        grows with the tenant's size, not with `k`, even when the scope matches nothing. An exact
        `source=` scope can be narrowed further through the `file` and `source` indexes. A
        `source_prefixes` scope cannot: its predicate is a regular expression over
        `COALESCE(NULLIF(metadata->>'file', ''), source)`, which no index serves, so it is tested
        row by row across the whole tenant.
        """

        def _op(conn: "psycopg.Connection") -> list[tuple]:
            with _local_settings_scope(conn):
                for guard in _EXACT_SCAN_GUARDS:
                    conn.execute(guard)
                return conn.execute(sql, params).fetchall()

        rows = self._with_retry(_op)
        if rows:
            _log.warning(
                "dense index scan over %s returned no rows where an exact scan finds %d; the "
                "HNSW walk exhausted its candidates on rows outside the query's filter",
                self._table,
                len(rows),
            )
        return rows

    def top_cosine(self, vector: list[float]) -> float:
        """The BEST cosine any chunk in scope has with `vector`, computed EXACTLY.

        Not `query_dense(k=1)[0].score`, and the difference is the whole point. That is an
        `ORDER BY embedding <=> v LIMIT 1`, which Postgres may serve from the HNSW index — an
        APPROXIMATE structure whose walk is filter-blind, so a tenant- or generation-scoped query
        can return a row that is merely reachable rather than nearest, or no row at all. Whether
        that happens is decided by the planner from table size and statistics, so the SAME corpus
        yields a different "best cosine" depending on how much unrelated data shares the table.

        An aggregate has no ORDER BY and no LIMIT of its own, which keeps the ordering index out
        of the DIRECT plan.

        🔁 Corrected 2026-08-26: the aggregate alone is NOT exact by construction, which is what
        this docstring used to claim. Postgres's min/max optimization (planagg.c) rewrites
        `min(embedding <=> v)` into `ORDER BY embedding <=> v LIMIT 1` behind an InitPlan
        whenever that path costs less than the plain aggregate, and pgvector's HNSW index serves
        exactly that ORDER BY — approximately. Whether the rewrite fires is a cost decision, so
        it tracks table statistics: CI run 32988012712 (commit aecc9dc1) planned this aggregate
        through `recall_chunks_v1_embedding_idx` while a green run of the same commit, same
        wheels, twenty minutes earlier had seq-scanned it. So the statement runs under
        `_EXACT_SCAN_GUARDS`, which disable ordered index scans for the transaction; the
        aggregate FORM is still required, for the NaN semantics below, and the guards are what
        make it exact. Bitmap scans stay available for the tenant filter; they cannot produce
        ordering.

        ⛔ `1 - min(distance)`, NOT `max(1 - distance)`, and the two are not interchangeable. A
        zero-norm embedding makes pgvector's cosine distance NaN, and Postgres orders NaN as
        LARGER than every number in an aggregate but LAST in an ascending sort. So `max(1 - d)`
        returns NaN for a corpus holding one degenerate row, where the `ORDER BY d LIMIT 1` this
        replaces returns the real nearest neighbour. Taking the minimum DISTANCE reproduces the
        sort's semantics exactly: NaN is never the minimum unless every row is NaN, in which case
        both forms agree. Verified 2026-08-23 against pgvector on all four cases (no degenerate
        row, one, all, and an empty scope).

        That matters more than it looks. A NaN would flow into the calibration sample lists, and
        `NaN >= threshold` is false, so it would be counted as a correct abstention and lower
        `false_confirm_rate` — the same direction as the defect this method exists to remove.

        Measured 2026-08-22 on a 60,000-chunk generation, one query, same slice, same session:
        `query_dense(k=1)` reported **0.000000** where the true maximum was **0.707107** — the
        planner picked `recall_chunks_v1_embedding_idx` unprompted, because 60k chunks in one
        tenant is an ordinary corpus rather than an extreme. Cost of exactness there: 29.9 ms
        against 7.75 ms, on a path that runs once per labelled query at calibration time.

        Callers are measurement code (`recall.eval.calibrate.measure_top_cosines`, and through it
        `calibrate`, `carry_forward` and drift monitoring), where the number IS the finding. The
        serving path deliberately keeps the approximate search: a search may be approximate, but a
        measurement of whether a threshold still separates two classes may not be.

        Returns 0.0 for an empty scope. That is a measurement, not a fallback: an exact aggregate
        over no rows proves nothing in scope resembles the query. It is NOT what
        `measure_top_cosines` does when its approximate `query_dense` fallback returns nothing,
        which it refuses (since 62e008eb), because an empty approximate result proves only that
        the index walk found nothing.

        ⛔ Deliberately NOT in `TIMED_PUBLIC_METHODS`, and therefore deliberately safe for a
        subclass to override by this name — the opposite of the rule that tuple states, because
        the reason behind that rule does not reach here. `STORE_QUERY_METRIC` attributes cost on
        the QUERY path, and its legs exist so an operator can see what fusion costs; this runs at
        calibration time over a whole generation and would put 30 ms full-slice scans into a
        distribution that is read as serving latency. If a timer is ever wanted here it needs its
        own leg in `STORE_QUERY_LEGS`, not one of the serving ones — and at that point this method
        must gain a private `_top_cosine` twin and move into `TIMED_PUBLIC_METHODS`, or
        `GenerationStore`'s override silently drops the series for the third time.
        """

        rows_scope, rows_params = self._shown_rows()

        def _op(conn: "psycopg.Connection") -> "tuple[Any, ...] | None":
            # SET LOCAL needs a transaction block (`_local_settings_scope`), as in the tuned
            # arms of `_query_dense`.
            with _local_settings_scope(conn):
                for guard in _EXACT_SCAN_GUARDS:
                    conn.execute(guard)
                return conn.execute(
                    f"SELECT 1 - min(embedding <=> %(vec)s) FROM {self._table} "
                    f"WHERE tenant_id = %(tenant)s{rows_scope}",
                    {"vec": Vector(vector), "tenant": self._tenant, **rows_params},
                ).fetchone()

        row = self._with_retry(_op)
        return 0.0 if row is None or row[0] is None else float(row[0])

    def _cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]:
        # De-duplicated but order-preserving: a repeated id would not change the answer, only
        # the round trip's payload size, and `dict.fromkeys` is the standard way to do that
        # without reaching for a set (which would make the query non-deterministic to read).
        wanted = list(dict.fromkeys(str(i) for i in ids))

        scope, scope_args = self._shown_rows_args()

        def _op(conn: "psycopg.Connection") -> list[tuple]:
            return conn.execute(
                f"SELECT {self._ID_COL}, 1 - (embedding <=> %s) FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND {self._ID_COL} = ANY(%s)",
                (Vector(vec), self._tenant, *scope_args, wanted),
            ).fetchall()

        rows = self._with_retry(_op)
        return {str(row[0]): float(row[1]) for row in rows}
