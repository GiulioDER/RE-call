import contextlib
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from recall.generations import GenerationManager
from recall.schema import apply_migrations
from recall.store import (
    TENANT_GUC,
    PgVectorStore,
    resolve_supersession,
    warn_if_insecure_dsn,
)
from recall.types import Chunk

from tests.conftest import TEST_DSN, requires_db, sparse_vector


# --- resolve_supersession: pure, DB-free (the supersession-keying rule) ---------------------


def test_resolve_supersession_basic_basename():
    rows = [("v1.md", None), ("v2.md", "v1.md")]
    assert resolve_supersession(rows) == ({"v1.md": "v2.md"}, frozenset())


def test_resolve_supersession_empty_when_no_supersedes():
    assert resolve_supersession([("a.md", None), ("b.md", None)]) == ({}, frozenset())


def test_resolve_supersession_keys_on_relpath_no_basename_collision():
    # Two files share the basename old.md in different directories. A memo supersedes old.md by
    # basename; ONLY the file it actually points to may be marked superseded — but the basename
    # is ambiguous, so neither is (skip beats a silent mis-map). The unrelated sibling stays valid.
    rows = [
        ("a/old.md", None),
        ("b/old.md", None),
        ("a/new.md", "old.md"),
    ]
    # ...and both candidates are NAMED, so the read path can fail closed instead of serving
    # a possibly-superseded memo as healthy.
    assert resolve_supersession(rows) == ({}, frozenset({"a/old.md", "b/old.md"}))


def test_resolve_supersession_unique_nested_target_resolves():
    # Unambiguous basename in a nested layout resolves to its root-relative path.
    rows = [("sub/old.md", None), ("sub/new.md", "old.md")]
    assert resolve_supersession(rows) == ({"sub/old.md": "sub/new.md"}, frozenset())


def test_resolve_supersession_dangling_falls_back_to_the_normalised_key():
    # supersedes points at a name absent from the corpus (predecessor never indexed, or deleted).
    # Not ambiguous -- nothing to disambiguate -- so it resolves via the normalised key rather
    # than being silently dropped.
    assert resolve_supersession([("a/new.md", "ghost.md")]) == ({"ghost.md": "a/new.md"}, frozenset())


def test_resolve_supersession_accepts_the_forms_people_actually_write():
    """Every declared edge in a real 792-memo corpus failed to resolve on FORMAT, not because
    the target was missing: one used wikilink brackets, the other omitted the extension. Both
    targets existed. Matching on the stem makes all four spellings mean the same document."""
    for written in ("old.md", "old", "[old]", "[[old]]"):
        assert resolve_supersession([("old.md", None), ("new.md", written)]) == (
            {"old.md": "new.md"}, frozenset()
        ), f"failed to resolve {written!r}"


# --- warn_if_insecure_dsn: pure, DB-free (the default-credentials footgun guard) ---------------


def test_warn_insecure_dsn_flags_default_creds_on_remote_host(caplog):
    # Asserted through the logger, not stderr: the destination is the application's to choose,
    # but the warning being EMITTED at WARNING level is the contract.
    with caplog.at_level("WARNING", logger="recall.store"):
        msg = warn_if_insecure_dsn("postgresql://recall:recall@db.prod.internal:5432/recall")
    assert msg is not None
    assert any("db.prod.internal" in r.getMessage() for r in caplog.records)
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_warn_insecure_dsn_silent_on_localhost():
    assert warn_if_insecure_dsn("postgresql://recall:recall@localhost:5432/recall") is None
    assert warn_if_insecure_dsn("postgresql://recall:recall@127.0.0.1:5432/recall") is None


def test_warn_insecure_dsn_silent_when_creds_are_not_default():
    assert warn_if_insecure_dsn("postgresql://recall:s3cret@db.prod.internal:5432/recall") is None


# --- _with_retry: DB-free (broken-connection reconnect-and-retry-once) --------------------------


class _FakeConn:
    """Stands in for a psycopg connection; models the liveness flags the retry consults.

    `_with_retry` only reconnects when the connection is observably dead, so a fake must say
    whether it is — a bare object would make every connection look alive.
    """

    def __init__(self, closed: bool = True, broken: bool = False) -> None:
        self.closed = closed
        self.broken = broken


def _bare_store(conn: _FakeConn | None = None) -> PgVectorStore:
    """A PgVectorStore instance WITHOUT running __init__ (no real DB connection)."""
    store = PgVectorStore.__new__(PgVectorStore)
    store._table = "chunks"
    store._dim = 3
    store._supersession_cache = None
    store._closed = False
    # A real store always has this (set in __init__); the default is "no timeout configured",
    # which is what the CLI constructs. Tests that care set it explicitly.
    store._statement_timeout_ms = None
    store._conn = conn if conn is not None else _FakeConn()
    return store


def test_with_retry_reconnects_once_on_broken_connection():
    class _BrokenThenGood:
        def __init__(self):
            self.calls = 0

        def op(self):
            self.calls += 1
            if self.calls == 1:
                raise psycopg.OperationalError("server closed the connection unexpectedly")
            return "recovered"

    store = _bare_store()  # conn reports closed -> a genuine drop
    reconnects = {"n": 0}
    fresh_conn = _FakeConn(closed=False)

    def fake_reconnect():
        reconnects["n"] += 1
        store._conn = fresh_conn

    store._reconnect = fake_reconnect  # type: ignore[method-assign]
    target = _BrokenThenGood()

    result = store._with_retry(lambda conn: target.op())
    assert result == "recovered"
    assert reconnects["n"] == 1  # reconnected exactly once
    assert target.calls == 2  # original attempt + one retry


def test_with_retry_propagates_second_failure():
    store = _bare_store()
    store._reconnect = lambda: setattr(store, "_conn", _FakeConn())  # type: ignore[method-assign]

    def always_broken(_conn):
        raise psycopg.InterfaceError("connection already closed")

    with pytest.raises(psycopg.InterfaceError):
        store._with_retry(always_broken)


def test_with_retry_does_not_retry_non_connection_errors():
    store = _bare_store()
    reconnects = {"n": 0}
    store._reconnect = lambda: reconnects.__setitem__("n", reconnects["n"] + 1)  # type: ignore

    def bad_query(_conn):
        raise psycopg.errors.UndefinedColumn("no such column")

    with pytest.raises(psycopg.errors.UndefinedColumn):
        store._with_retry(bad_query)
    assert reconnects["n"] == 0  # a data/query error must NOT trigger a reconnect


#: The policy predicate `_enable_rls` converges on, as Postgres renders it back via
#: `pg_get_expr` — i.e. what a correctly-configured table reports. Derived from TENANT_GUC so it
#: cannot drift from the implementation.
POLICY_EXPR = f"(tenant_id = current_setting('{TENANT_GUC}'::text, true))"


class _Cursor:
    def __init__(self, row=(3,)):
        self._row = row

    def fetchone(self):
        return self._row


def _canned_row(sql: str, *, migrated: bool = True, rls_ok: bool = True):
    """The row a DB-free connection returns for each probe `ensure_schema` makes.

    Dispatched on the query rather than answering every probe with one canned tuple: the probes
    have different shapes (1 to 4 columns) and different meanings, so a single row had to be
    widened every time one changed, and each widening risked making an assertion vacuous by
    steering an unrelated branch. Keyed on the query, each probe gets an answer that means
    something, and `migrated`/`rls_ok` let a test choose which branch to exercise.
    """
    if "atttypmod" in sql:
        return (3,)  # embedding vector(3), matching _bare_store's dim: dimension check passes
    if "array_agg(attname)" in sql:
        # The whole-shape probe: a real recall table has every required column. Answering with
        # the set itself, rather than a placeholder, keeps this meaningful — a short list here
        # would steer `ensure_schema` into the "not a recall table" branch and quietly make
        # every assertion below vacuous.
        return (["id", "source", "text", "metadata", "embedding", "indexed_at", "tsv"],)
    if "pg_attribute" in sql and "tenant_id" in sql:
        return (1,) if migrated else None
    if "pg_constraint" in sql:
        return ("chunks_pkey", 2 if migrated else 1)
    if "relrowsecurity" in sql:
        # (relrowsecurity, relforcerowsecurity, has_policy, USING, WITH CHECK, roles==PUBLIC, cmd)
        return (
            (True, True, True, POLICY_EXPR, POLICY_EXPR, True, "*")
            if rls_ok
            else (False, False, False, None, None, False, None)
        )
    return (3,)


class _RecordingConn:
    """Records the SQL it is asked to run; optionally dies on its first statement.

    Records the statements themselves rather than a count, so the assertions below can say
    "the same work replayed" instead of pinning a number that drifts every time
    `ensure_schema` gains a statement.
    """

    def __init__(self, *, fail_first: bool = False, migrated: bool = True, rls_ok: bool = True):
        self.fail_first = fail_first
        self.migrated = migrated
        self.rls_ok = rls_ok
        self.sql: list[str] = []
        # the retry only reconnects when the connection reports itself dead; a dropped socket
        # is exactly that
        self.closed = fail_first
        self.broken = False

    @property
    def calls(self) -> int:
        return len(self.sql)

    @contextlib.contextmanager
    def transaction(self):
        """`conn.transaction()`, recording its boundaries into the same statement stream.

        A `nullcontext` would be simpler and would make every assertion below still pass — which
        is the problem. Statements inside a transaction are adjacent in the stream whether or not
        anything wrapped them, so a test asserting adjacency cannot tell an atomic pair from two
        separately-committed statements. Recording BEGIN/COMMIT lets a test assert the property
        it actually cares about.
        """
        self.sql.append("BEGIN")
        yield
        self.sql.append("COMMIT")

    def execute(self, sql="", *_args, **_kwargs):
        text = " ".join(str(sql).split())
        self.sql.append(text)
        if self.fail_first:
            self.fail_first = False
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return _Cursor(_canned_row(text, migrated=self.migrated, rls_ok=self.rls_ok))




















# --- _hnsw_filtered_tuning: HNSW ef_search/iterative_scan config for a filtered query_dense ----
# (issue #11's third checkbox — pure/DB-free: only reads os.environ + validates, never connects)


def test_hnsw_filtered_tuning_defaults():
    store = _bare_store(_RecordingConn())
    assert store._hnsw_filtered_tuning() == (200, "relaxed_order")
    assert store._hnsw_filtered_tuning(k=1) == (200, "relaxed_order")
    with pytest.warns(RuntimeWarning, match="hnsw.ef_search capped at 1000"):
        assert store._hnsw_filtered_tuning(k=500) == (1000, "relaxed_order")


def test_hnsw_filtered_tuning_reads_env(monkeypatch):
    store = _bare_store(_RecordingConn())
    monkeypatch.setenv("RECALL_HNSW_EF_SEARCH_FILTERED", "500")
    monkeypatch.setenv("RECALL_HNSW_ITERATIVE_SCAN_FILTERED", "strict_order")
    assert store._hnsw_filtered_tuning() == (500, "strict_order")


def test_hnsw_filtered_tuning_rejects_invalid_iterative_scan(monkeypatch):
    # Interpolated into `SET LOCAL` rather than bound (Postgres does not accept a parameter for a
    # GUC value), so an unvalidated value would be a SQL-injection vector, not just a bad setting.
    store = _bare_store(_RecordingConn())
    monkeypatch.setenv("RECALL_HNSW_ITERATIVE_SCAN_FILTERED", "off; DROP TABLE chunks; --")
    with pytest.raises(ValueError, match="RECALL_HNSW_ITERATIVE_SCAN_FILTERED"):
        store._hnsw_filtered_tuning()


def test_hnsw_filtered_tuning_rejects_non_int_ef_search(monkeypatch):
    store = _bare_store(_RecordingConn())
    monkeypatch.setenv("RECALL_HNSW_EF_SEARCH_FILTERED", "200; DROP TABLE chunks; --")
    with pytest.raises(ValueError):
        store._hnsw_filtered_tuning()


def test_hnsw_filtered_tuning_non_int_ef_search_names_the_variable(monkeypatch):
    # ENV-001: int() alone raises "invalid literal for int() with base 10: ..." — it names neither
    # the variable nor which knob is misconfigured. The error must name RECALL_HNSW_EF_SEARCH_FILTERED,
    # exactly as the sibling iterative_scan and RECALL_HNSW_EF_SEARCH_MULTIPLIER already do.
    store = _bare_store(_RecordingConn())
    monkeypatch.setenv("RECALL_HNSW_EF_SEARCH_FILTERED", "not-a-number")
    with pytest.raises(ValueError, match="RECALL_HNSW_EF_SEARCH_FILTERED"):
        store._hnsw_filtered_tuning()


def test_hnsw_filtered_tuning_rejects_out_of_range_ef_search(monkeypatch):
    # ENV-001: a valid int outside pgvector's 1..1000 range passes int() and is caught nowhere at
    # config time — it flows into `SET LOCAL hnsw.ef_search = {n}` and errors on EVERY filtered
    # search. Reject it up front with a message that names the variable.
    store = _bare_store(_RecordingConn())
    for bad in ("0", "-5", "100000"):
        monkeypatch.setenv("RECALL_HNSW_EF_SEARCH_FILTERED", bad)
        with pytest.raises(ValueError, match="RECALL_HNSW_EF_SEARCH_FILTERED"):
            store._hnsw_filtered_tuning()


class _ConnectReached(Exception):
    """Raised by a stubbed `_connect`: the constructor got past its argument checks."""


@pytest.mark.parametrize("blank", ["", "  ", "\t"], ids=["empty", "spaces", "tab"])
def test_constructor_refuses_a_blank_tenant(monkeypatch, blank):
    """A blank tenant scopes every read and write to an id no caller can address.

    red_proofs.toml#store-constructor-accepts-whitespace-tenant
    """

    def _refuse_connect(self):
        raise _ConnectReached

    monkeypatch.setattr(PgVectorStore, "_connect", _refuse_connect)
    with pytest.raises(Exception) as raised:
        PgVectorStore("postgresql://unused", 3, tenant=blank)
    assert type(raised.value) is ValueError
    assert "tenant must be a non-empty str" in str(raised.value)


# --- analyze / analyze_if_stale: keeping the planner's statistics current ----------------------
# (pure/DB-free: the decision rule and the best-effort contract, against a recording connection)


class _AnalyzeConn:
    """Records SQL and answers the `reltuples` probe with a configurable value.

    Separate from `_RecordingConn` because that one's `_canned_row` dispatch answers
    `ensure_schema`'s probes; this needs one probe answered with a value the test chooses, which
    is the whole input to the decision under test.
    """

    def __init__(self, reltuples: float = -1.0, analyze_raises: Exception | None = None) -> None:
        self._reltuples = reltuples
        self._analyze_raises = analyze_raises
        self.sql: list[str] = []
        # `_with_retry` only reconnects when the connection reports itself dead. This one is
        # alive throughout, so a raising ANALYZE propagates rather than being retried.
        self.closed = False
        self.broken = False

    @property
    def analyzed(self) -> bool:
        return any(s.startswith("ANALYZE") for s in self.sql)

    def execute(self, sql="", *_args, **_kwargs):
        text = " ".join(str(sql).split())
        self.sql.append(text)
        if text.startswith("ANALYZE") and self._analyze_raises is not None:
            raise self._analyze_raises
        return _Cursor((self._reltuples,))


def test_analyze_if_stale_fires_on_a_never_analyzed_table():
    # reltuples = -1 is Postgres' "never vacuumed or analyzed". This is the case the whole
    # feature exists for: with no statistics the planner estimates ONE matching row for a
    # source-filtered query and never reaches for the HNSW index.
    conn = _AnalyzeConn(reltuples=-1.0)
    store = _bare_store(conn)
    assert store.analyze_if_stale(1) is True
    assert conn.analyzed


def test_analyze_if_stale_skips_a_small_change_to_an_analyzed_table():
    # 100 chunks into a 100,000-row table is far below autovacuum's own trigger
    # (50 + 0.1 * 100000 = 10,050), so this must not spend a foreground ANALYZE that
    # autovacuum was never going to run either.
    conn = _AnalyzeConn(reltuples=100_000.0)
    store = _bare_store(conn)
    assert store.analyze_if_stale(100) is False
    assert not conn.analyzed


def test_analyze_if_stale_fires_once_the_change_reaches_autovacuums_threshold():
    # The boundary the rule mirrors: 50 + 0.1 * 1000 = 150, and autovacuum fires only ABOVE it.
    # DEF-26 (NUM-004) moved this from 150 to 151; red proof: with the pre-fix `<` comparison in
    # `PgVectorStore.analyze_if_stale`, `analyze_if_stale(150)` returns True and the first assert
    # below fails.
    store = _bare_store(_AnalyzeConn(reltuples=1000.0))
    assert store.analyze_if_stale(150) is False
    conn = _AnalyzeConn(reltuples=1000.0)
    store = _bare_store(conn)
    assert store.analyze_if_stale(151) is True
    assert conn.analyzed


def test_analyze_if_stale_fires_on_a_bulk_load_into_a_table_analyzed_while_tiny():
    """The hole a bare never-analyzed check would leave open.

    A table analyzed when it held 3 rows has `reltuples = 3`, so "never analyzed" is already
    false — and the next run bulk-loads 500,000 chunks against statistics describing 3 rows.
    Autovacuum would certainly analyze that; the point of this rule is that it happens before
    the next query rather than up to a naptime after it.
    """
    conn = _AnalyzeConn(reltuples=3.0)
    store = _bare_store(conn)
    assert store.analyze_if_stale(500_000) is True
    assert conn.analyzed


def test_analyze_is_best_effort_and_does_not_raise(caplog):
    """A failed statistics refresh must never fail the index run that triggered it.

    `statement_timeout` is deliberately NOT lifted for this statement (unlike `ensure_schema`'s
    DDL), so `QueryCanceled` is the realistic failure — and the run that reached it has already
    written every row correctly. Reported, because a silent one hides a planner that will go on
    choosing the wrong plan.
    """
    conn = _AnalyzeConn(analyze_raises=psycopg.errors.QueryCanceled("canceled on timeout"))
    store = _bare_store(conn)
    with caplog.at_level(logging.WARNING, logger="recall.store"):
        assert store.analyze() is False
    assert conn.analyzed  # it really was attempted
    assert "statistics" in caplog.text


def test_analyze_if_stale_is_best_effort_and_does_not_raise():
    conn = _AnalyzeConn(
        reltuples=-1.0, analyze_raises=psycopg.errors.QueryCanceled("canceled on timeout")
    )
    store = _bare_store(conn)
    assert store.analyze_if_stale(1) is False


def test_analyze_reads_reltuples_and_analyzes_on_one_connection():
    """Both statements go through a single `_with_retry` op.

    In pooled mode each `_with_retry` is a separate borrow, so splitting these would decide
    against one connection's catalog view and then ANALYZE on another's.
    """
    conn = _AnalyzeConn(reltuples=-1.0)
    store = _bare_store(conn)
    borrows = {"n": 0}
    real = store._with_retry

    def counting(op):
        borrows["n"] += 1
        return real(op)

    store._with_retry = counting  # type: ignore[method-assign]
    store.analyze_if_stale(1)
    assert borrows["n"] == 1
    assert [s.split()[0] for s in conn.sql] == ["SELECT", "ANALYZE"]


@requires_db
def test_upsert_and_dense_query_ranks_by_cosine(make_store):
    store = make_store(3)
    store.upsert(
        [Chunk("a", "f.md", "alpha"), Chunk("b", "f.md", "beta")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    hits = store.query_dense([1.0, 0.0, 0.0], k=2)
    assert hits[0].chunk.id == "a"
    assert hits[0].score > 0.99  # cosine ~1.0


@requires_db
def test_exact_dense_top100_uses_stable_session_window_ties(make_store):
    store = make_store(3)
    chunks = [
        Chunk(
            f"opaque-{100 - index:03}",
            "f.md",
            f"window {index}",
            metadata={
                "source_session_id": f"sessions/{index:03}.jsonl",
                "segment": 0,
            },
        )
        for index in reversed(range(101))
    ]
    store.upsert(chunks, [[1.0, 0.0, 0.0]] * len(chunks))

    hits = store.query_dense_exact([1.0, 0.0, 0.0], k=100)

    assert [
        hit.chunk.metadata["source_session_id"] for hit in hits
    ] == [f"sessions/{index:03}.jsonl" for index in range(100)]


@requires_db
def test_exact_dense_orders_a_segment_past_bigint_after_small_ones(make_store):
    """A 24 digit `segment` ranks numerically instead of failing the query: red_proofs.toml#exact-dense-segment-tie-break-casts-to-numeric."""
    store = make_store(3)
    huge = "123456789012345678901234"
    segments = {"z-text": "intro", "y-two": 2, "x-ten": "10", "w-huge": huge}
    chunks = [
        Chunk(chunk_id, "f.md", f"segment {segment}",
              metadata={"source_session_id": "sessions/a.jsonl", "segment": segment})
        for chunk_id, segment in segments.items()
    ]
    store.upsert(chunks, [[1.0, 0.0, 0.0]] * len(chunks))

    # The overflow is the defect, so it is reported as the observed order, not as an error.
    try:
        ranked = [hit.chunk.id for hit in store.query_dense_exact([1.0, 0.0, 0.0], k=10)]
    except psycopg.errors.NumericValueOutOfRange as exc:
        ranked = [f"one long segment failed the whole exact dense query: {exc}"]

    assert ranked == ["z-text", "y-two", "x-ten", "w-huge"]


@requires_db
def test_upsert_is_idempotent_on_id(make_store):
    store = make_store(3)
    store.upsert([Chunk("a", "f.md", "first")], [[1.0, 0.0, 0.0]])
    store.upsert([Chunk("a", "f.md", "second")], [[0.0, 1.0, 0.0]])
    hits = store.query_dense([0.0, 1.0, 0.0], k=5)
    ids = [h.chunk.id for h in hits]
    assert ids.count("a") == 1
    assert hits[0].chunk.text == "second"


@requires_db
def test_touch_files_bumps_indexed_at_without_reembedding(make_store):
    # deferred PERF-004/DAT-003: the trust eval's stale-touch re-embedded identical text to
    # refresh a timestamp; a store-level touch makes "only indexed_at changes" true by
    # construction (and works for nested corpora, which keyed the old path-join variant out)
    import time

    store = make_store(3)
    store.upsert(
        [Chunk("a", "f.md", "alpha", metadata={"file": "a.md", "ord": 0}),
         Chunk("b", "f.md", "beta", metadata={"file": "b.md", "ord": 0})],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    before = {h.chunk.id: (h.indexed_at, h.score)
              for h in store.query_dense([1.0, 0.0, 0.0], k=5)}
    time.sleep(0.01)
    touched = store.touch_files(["a.md"])
    assert touched == 1
    after = {h.chunk.id: (h.indexed_at, h.score)
             for h in store.query_dense([1.0, 0.0, 0.0], k=5)}
    assert after["a"][0] > before["a"][0]          # timestamp moved
    assert after["b"][0] == before["b"][0]         # untouched file untouched
    assert after["a"][1] == before["a"][1]         # embedding (hence score) unchanged


@requires_db
def test_sparse_query_matches_keyword(make_store):
    store = make_store(3)
    store.upsert(
        [Chunk("a", "f.md", "the caching layer decision"), Chunk("b", "f.md", "unrelated text")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    hits = store.query_sparse("caching", k=5)
    assert [h.chunk.id for h in hits] == ["a"]


@requires_db
def test_source_filter(make_store):
    store = make_store(3)
    store.upsert(
        [Chunk("a", "one.md", "alpha"), Chunk("b", "two.md", "alpha")],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    hits = store.query_dense([1.0, 0.0, 0.0], k=5, source="two.md")
    assert [h.chunk.id for h in hits] == ["b"]


@requires_db
def test_chunks_for_source_is_exact_tenant_scoped_and_stable(make_store):
    store = make_store(3)
    store.upsert(
        [
            Chunk("z", "one.md", "last"),
            Chunk("a", "one.md", "first"),
            Chunk("b", "two.md", "other"),
        ],
        [[1.0, 0.0, 0.0]] * 3,
    )
    assert [chunk.id for chunk in store.chunks_for_source("one.md")] == ["a", "z"]


@requires_db
def test_explicit_supersession_scan_is_not_limited_to_search_candidates(make_store):
    store = make_store(3)
    store.upsert(
        [
            Chunk("old", "one.md", "old"),
            Chunk("new", "two.md", "new", metadata={"supersedes": ["old"]}),
        ],
        [[1.0, 0.0, 0.0]] * 2,
    )
    assert store.explicit_superseded_chunk_ids() == frozenset({"old"})


@requires_db
def test_delete_tenant_data_removes_chunks_and_receipts_without_touching_peer(make_store):
    store = make_store(3)
    peer = PgVectorStore(TEST_DSN, 3, table=store.table, tenant="hosted-peer")
    try:
        store.upsert([Chunk("mine", "mine.md", "mine")], [[1.0, 0.0, 0.0]])
        peer.upsert([Chunk("peer", "peer.md", "peer")], [[0.0, 1.0, 0.0]])
        store.record_operation_receipt(
            "request", "result", operation="hosted_add_v1", request_fingerprint="fingerprint"
        )
        assert store.delete_tenant_data() == 1
        assert store.count() == 0
        assert (
            store.get_operation_receipt(
                "request", operation="hosted_add_v1", request_fingerprint="fingerprint"
            )
            is None
        )
        assert peer.count() == 1
    finally:
        peer.close()


@requires_db
def test_delete_tenant_data_strands_no_sparse_row_for_a_concurrent_insert(make_store, monkeypatch):
    """A chunk committed while the erasure runs leaves no sparse row behind it.

    red_proofs.toml#delete-tenant-data-sparse-ids-from-delete
    """
    table = make_store(3).table
    tenant = "erase-" + uuid.uuid4().hex
    eraser = PgVectorStore(TEST_DSN, 3, table=table, tenant=tenant)
    writer = PgVectorStore(TEST_DSN, 3, table=table, tenant=tenant)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        eraser.upsert([Chunk("early", "early.md", "early")], [[1.0, 0.0, 0.0]])
        eraser.upsert_sparse("profile", {"early": sparse_vector("early", {1: 1.0})})
        inserted = []

        class _InsertAfterFirstChunkStatement:
            def __init__(self, connection):
                self._connection = connection

            def __getattr__(self, name):
                return getattr(self._connection, name)

            def execute(self, query, *args, **kwargs):
                result = self._connection.execute(query, *args, **kwargs)
                text = query if isinstance(query, str) else query.as_string(self._connection)
                if not inserted and f" {table} " in text:
                    writer.upsert([Chunk("late", "late.md", "late")], [[0.0, 1.0, 0.0]])
                    inserted.append(
                        pool.submit(writer.upsert_sparse, "profile", {"late": sparse_vector("late", {2: 1.0})})
                    )
                    _blocked_on_an_advisory_lock(inserted[0])
                return result

        real_transaction = eraser._with_read_committed_transaction
        monkeypatch.setattr(
            eraser,
            "_with_read_committed_transaction",
            lambda op: real_transaction(lambda conn: op(_InsertAfterFirstChunkStatement(conn))),
        )
        eraser.delete_tenant_data()

        assert len(inserted) == 1
        inserted[0].result(timeout=30)
        assert _stranded_sparse_ids(table, tenant) == []
    finally:
        pool.shutdown()
        writer.close()
        eraser.close()


def _stranded_sparse_ids(table, tenant):
    """Sidecar rows of `tenant` whose chunk is gone: what an incomplete erasure leaves behind."""
    with psycopg.connect(TEST_DSN) as conn:
        return conn.execute(
            "SELECT id FROM recall_sparse_v1 s WHERE s.tenant_id = %s AND s.chunk_table = %s "
            f"AND NOT EXISTS (SELECT 1 FROM {table} c WHERE c.tenant_id = s.tenant_id "
            "AND c.id = s.id)",
            (tenant, table),
        ).fetchall()


def _blocked_on_an_advisory_lock(work):
    """Wait until the future `work` ends (False) or its session queues for an advisory lock (True)."""
    deadline = time.monotonic() + 30
    with psycopg.connect(TEST_DSN, autocommit=True) as probe:
        while time.monotonic() < deadline:
            if work.done():
                return False
            if probe.execute(
                "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
            ).fetchone():
                return True
            time.sleep(0.02)
    raise AssertionError("the concurrent store call neither finished nor waited on an advisory lock")


_ERASURES = pytest.mark.parametrize(
    "erase",
    [
        lambda store: store.delete_tenant_data(),
        lambda store: store.delete_sources(["x.md"]),
        lambda store: store.delete_sources_across([store.table], ["x.md"]),
        lambda store: store.replace_sources(["x.md"], [], []),
    ],
    ids=["tenant", "sources", "sources-across", "replace"],
)


@pytest.fixture
def erasure_race(make_store):
    """An eraser and a sparse writer, on sessions of their own, over one tenant holding chunk `x`.

    Both sessions default to REPEATABLE READ: a statement that reads the snapshot its transaction
    took before waiting for the other store would miss what that store committed.
    """
    table = make_store(3).table
    tenant = "erase-" + uuid.uuid4().hex
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        PgVectorStore(TEST_DSN, 3, table=table, tenant=tenant) as eraser,
        PgVectorStore(TEST_DSN, 3, table=table, tenant=tenant) as writer,
    ):
        eraser.upsert([Chunk("x", "x.md", "x")], [[1.0, 0.0, 0.0]])
        for store in (eraser, writer):
            store._direct.execute("SET default_transaction_isolation = 'repeatable read'")
        yield eraser, writer, pool


@requires_db
@_ERASURES
def test_a_sparse_upsert_after_the_erasure_writes_nothing(erasure_race, erase):
    """Term weights encoded before an erasure are not written once their chunk is gone.

    red_proofs.toml#upsert-sparse-writes-rows-for-absent-chunks
    """
    eraser, writer, _ = erasure_race
    erase(eraser)

    written = writer.upsert_sparse("profile", {"x": sparse_vector("x", {1: 1.0})})

    assert _stranded_sparse_ids(eraser.table, eraser.tenant) == []
    assert written == 0


@requires_db
@_ERASURES
def test_a_sparse_upsert_racing_an_uncommitted_erasure_strands_no_row(erasure_race, erase):
    """A sparse upsert started while an erasure is uncommitted waits for it, then writes nothing.

    red_proofs.toml#upsert-sparse-takes-no-erasure-lock
    red_proofs.toml#upsert-sparse-default-isolation
    """
    eraser, writer, pool = erasure_race
    with eraser._direct.transaction():
        eraser._direct.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        erase(eraser)
        upsert = pool.submit(writer.upsert_sparse, "profile", {"x": sparse_vector("x", {1: 1.0})})
        waited = _blocked_on_an_advisory_lock(upsert)
    written = upsert.result(timeout=30)

    assert _stranded_sparse_ids(eraser.table, eraser.tenant) == []
    assert written == 0
    assert waited


@requires_db
@_ERASURES
def test_an_erasure_waits_for_an_uncommitted_sparse_upsert_and_scrubs_its_row(erasure_race, erase):
    """An erasure started while a sparse upsert is uncommitted waits for it, then scrubs its row.

    red_proofs.toml#erasures-share-the-sparse-writer-lock
    red_proofs.toml#erasure-default-isolation
    """
    eraser, writer, pool = erasure_race
    with writer._direct.transaction():
        writer._direct.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        writer.upsert_sparse("profile", {"x": sparse_vector("x", {1: 1.0})})
        erasure = pool.submit(erase, eraser)
        waited = _blocked_on_an_advisory_lock(erasure)
    erasure.result(timeout=30)

    assert _stranded_sparse_ids(eraser.table, eraser.tenant) == []
    assert eraser.count() == 0
    assert waited


def _forget_legacy(store, dsn=TEST_DSN):
    return GenerationManager(dsn, store.tenant, actor="pytest", environment="test").forget(
        "x.md", legacy_table=store.table
    )


@requires_db
def test_a_legacy_forget_scrubs_the_sparse_rows_of_its_chunks_only(erasure_race):
    """Forgetting a source erases its adopted chunks' term weights under every profile, no others.

    red_proofs.toml#legacy-forget-leaves-sparse-rows
    """
    eraser, _, _ = erasure_race
    eraser.upsert([Chunk("kept", "kept.md", "kept")], [[0.0, 1.0, 0.0]])
    for profile in ("profile", "other"):
        eraser.upsert_sparse(
            profile, {"x": sparse_vector("x", {1: 1.0}), "kept": sparse_vector("kept", {2: 1.0})}
        )

    assert _forget_legacy(eraser).chunks_removed == 1

    assert _stranded_sparse_ids(eraser.table, eraser.tenant) == []
    assert [eraser.sparse_row_count(profile) for profile in ("profile", "other")] == [1, 1]


@requires_db
def test_a_legacy_forget_waits_for_an_uncommitted_sparse_upsert_and_scrubs_its_row(erasure_race):
    """A forget started while a sparse upsert is uncommitted waits for it, then scrubs its row.

    The manager's session defaults to REPEATABLE READ, as the stores' sessions do.

    red_proofs.toml#legacy-forget-takes-no-sparse-lock
    red_proofs.toml#legacy-forget-default-isolation
    """
    eraser, writer, pool = erasure_race
    dsn = make_conninfo(TEST_DSN, options=r"-c default_transaction_isolation=repeatable\ read")
    with writer._direct.transaction():
        writer._direct.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        writer.upsert_sparse("profile", {"x": sparse_vector("x", {1: 1.0})})
        erasure = pool.submit(_forget_legacy, eraser, dsn)
        waited = _blocked_on_an_advisory_lock(erasure)
    assert erasure.result(timeout=30).chunks_removed == 1

    assert _stranded_sparse_ids(eraser.table, eraser.tenant) == []
    assert waited


@requires_db
def test_newest_indexed_at_none_when_empty(make_store):
    store = make_store(3)
    assert store.newest_indexed_at() is None


@requires_db
def test_fresh_database_is_provisioned_before_the_serving_store_opens():
    """A brand-new database is migrated explicitly; store startup itself performs no DDL."""
    # Needs CREATEDB. A correctly-configured deployment role does not have it, and skipping
    # loudly is the honest outcome — the alternative is a check that silently only ever runs for
    # whoever happens to connect as a superuser.
    with psycopg.connect(TEST_DSN, autocommit=True) as probe:
        may_create = probe.execute(
            "SELECT rolcreatedb OR rolsuper FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if not (may_create and may_create[0]):
        pytest.skip("connected role lacks CREATEDB, so a fresh database cannot be provisioned")

    parts = urlsplit(TEST_DSN)
    fresh_name = "recall_fresh_" + uuid.uuid4().hex[:8]
    # Manage from the DSN's OWN database, not a hardcoded "recall": that name is the local
    # docker-compose default and does not exist on a real deployment, where this test then fails
    # with "database recall does not exist" — an environment assumption masquerading as a test.
    admin = urlunsplit(parts)
    fresh = urlunsplit(parts._replace(path="/" + fresh_name))
    conn = psycopg.connect(admin, autocommit=True)
    try:
        conn.execute(f'CREATE DATABASE "{fresh_name}"')
        apply_migrations(fresh, table="chunks", dim=8)
        with PgVectorStore(fresh, dim=8) as store:
            store.check_schema()
            store.upsert([Chunk("a", "f", "hello")], [[0.1] * 8])
            assert store.count() == 1
    finally:
        conn.execute(f'DROP DATABASE IF EXISTS "{fresh_name}" WITH (FORCE)')
        conn.close()


@requires_db
def test_hits_carry_indexed_at(make_store):
    from datetime import datetime, timedelta, timezone

    store = make_store(3)
    store.upsert([Chunk("a", "f.md", "cats")], [[1.0, 0.0, 0.0]])
    dense = store.query_dense([1.0, 0.0, 0.0], k=1)
    sparse = store.query_sparse("cats", k=1)
    for hit in (dense[0], sparse[0]):
        assert hit.indexed_at is not None
        assert hit.indexed_at.tzinfo is not None
        assert datetime.now(timezone.utc) - hit.indexed_at < timedelta(minutes=5)


@requires_db
def test_query_sparse_with_vec_returns_true_cosine(make_store):
    store = make_store(3)
    store.upsert([Chunk("a", "f.md", "cats")], [[1.0, 0.0, 0.0]])
    qvec = [0.6, 0.8, 0.0]
    dense_score = store.query_dense(qvec, k=1)[0].score
    sparse_hit = store.query_sparse("cats", k=1, vec=qvec)[0]
    assert abs(sparse_hit.score - dense_score) < 1e-6
    # without vec the score is still the ts_rank (unchanged behavior)
    plain = store.query_sparse("cats", k=1)[0]
    assert plain.score != sparse_hit.score or plain.score >= 0


@requires_db
def test_supersession_map_roundtrip(make_store):
    store = make_store(3)
    store.upsert(
        [
            Chunk("old", "v1.md", "old policy", metadata={"file": "v1.md", "ord": 0}),
            Chunk(
                "new",
                "v2.md",
                "new policy",
                metadata={"file": "v2.md", "ord": 0, "supersedes": "v1.md"},
            ),
        ],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    assert store.supersession_map() == {"v1.md": "v2.md"}


@requires_db
def test_supersession_map_empty_when_no_supersedes(make_store):
    store = make_store(3)
    store.upsert([Chunk("a", "f.md", "cats")], [[1.0, 0.0, 0.0]])
    assert store.supersession_map() == {}


@requires_db
def test_delete_sources_removes_all_rows_for_a_source(make_store):
    store = make_store(3)
    store.upsert(
        [Chunk("a1", "f.md", "one"), Chunk("a2", "f.md", "two"), Chunk("b1", "g.md", "keep")],
        [[1.0, 0.0, 0.0]] * 3,
    )
    removed = store.delete_sources(["f.md"])
    assert removed == 2
    assert store.count() == 1


@requires_db
def test_supersession_map_cache_invalidated_by_writes(make_store):
    store = make_store(3)
    store.upsert(
        [Chunk("old", "v1.md", "old", metadata={"file": "v1.md", "ord": 0})], [[1.0, 0.0, 0.0]]
    )
    assert store.supersession_map() == {}  # primes the cache
    store.upsert(
        [Chunk("new", "v2.md", "new",
               metadata={"file": "v2.md", "ord": 0, "supersedes": "v1.md"})],
        [[0.0, 1.0, 0.0]],
    )
    assert store.supersession_map() == {"v1.md": "v2.md"}  # upsert invalidated the cache
    # A delete is a forget, which keeps the edge (owner decision, 2026-10-22); a withdrawal is the
    # write that removes it. Changed 2026-10-23; red, mutation of `record_kind`
    # (recall/supersession_records.py) answering FORGOTTEN_RECORD: fails on the next line.
    store.delete_sources(["v2.md"], withdraw=True)
    assert store.supersession_map() == {}  # the withdrawal invalidated it too


@requires_db
def test_reconnect_does_not_swallow_a_statement_timeout(make_store):
    """QueryCanceled is an OperationalError raised on a LIVE connection.

    Retrying it re-runs the statement on a fresh session that no longer carries the limit which
    killed it — the guard is escaped rather than reported.
    """
    store = make_store(3)
    store._with_retry(lambda c: c.execute("SET statement_timeout = '150ms'"))
    try:
        with pytest.raises(psycopg.errors.QueryCanceled):
            store._with_retry(lambda c: c.execute("SELECT pg_sleep(0.5)"))
    finally:
        # `make_store` drops the table over this same connection.
        store._with_retry(lambda c: c.execute("RESET statement_timeout"))


@requires_db
def test_closed_store_stays_closed(make_store):
    # close() must be final: reconnecting on use silently leaks a connection nobody owns
    store = make_store(3)
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.count()


@requires_db
def test_reconnect_is_reported_and_counted(make_store, caplog):
    # a silent reconnect hides an outage: the unit stays 'active', NRestarts never moves
    from recall.observability import METRICS

    store = make_store(3)
    store.upsert([Chunk("a", "f.md", "cats")], [[1.0, 0.0, 0.0]])
    before = METRICS.snapshot()["counters"].get("recall_db_reconnects_total", 0)
    store._conn.close()
    with caplog.at_level("WARNING", logger="recall.store"):
        assert store.count() == 1
    assert any("reconnect" in r.getMessage().lower() for r in caplog.records)
    # counted as well as logged: a log line answers "did it happen", a counter answers
    # "how often", which is the one that reveals a flapping database.
    after = METRICS.snapshot()["counters"].get("recall_db_reconnects_total", 0)
    assert after == before + 1


def test_redacted_dsn_removes_the_password():
    from recall.store import redacted_dsn

    out = redacted_dsn("postgresql://recall:sup3rs3cret@db.example.com:5432/recall")
    assert "sup3rs3cret" not in out and "db.example.com" in out


def test_percent_encoded_default_password_is_still_detected():
    from recall.store import warn_if_insecure_dsn

    # urlsplit returns the RAW encoded form; "recal%6C" IS the password "recall"
    assert warn_if_insecure_dsn("postgresql://recall:recal%6C@db.example.com/recall")


def test_loopback_range_and_socket_dsns_are_treated_as_local():
    from recall.store import warn_if_insecure_dsn

    for dsn in (
        "postgresql://recall:recall@127.0.0.2:5432/recall",
        "postgresql://recall:recall@0.0.0.0:5432/recall",
        "postgresql://recall:recall@host.docker.internal:5432/recall",
        "postgresql://recall:recall@%2Fvar%2Frun%2Fpostgresql/recall",
    ):
        assert warn_if_insecure_dsn(dsn) is None, dsn


def test_with_retry_does_not_retry_a_conn_error_on_a_live_connection():
    """A connection-class error raised while the socket is FINE is not a dropped connection.

    QueryCanceled (statement_timeout), DeadlockDetected and SerializationFailure all subclass
    OperationalError. Reconnecting would re-run the statement on a fresh session without the
    setting that killed it — escaping the guard instead of reporting it.
    """
    store = _bare_store(_FakeConn(closed=False))
    reconnects = {"n": 0}
    store._reconnect = lambda: reconnects.__setitem__("n", reconnects["n"] + 1)  # type: ignore

    def cancelled(_conn):
        raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    with pytest.raises(psycopg.errors.QueryCanceled):
        store._with_retry(cancelled)
    assert reconnects["n"] == 0


@requires_db
def test_ensure_schema_indexes_every_hot_access_path(make_store):
    """The hot paths must be indexed, not just the vector and full-text ones.

    `newest_indexed_at()` runs a max() on EVERY search, a source-filtered search cannot use
    HNSW without an index on `source`, and the supersession map groups on metadata->>'file'.
    Left unindexed each is a sequential scan that grows with the corpus.
    """
    store = make_store(3)
    rows = store._with_retry(
        lambda c: c.execute(
            "SELECT indexdef FROM pg_indexes WHERE tablename = %s", (store.table,)
        ).fetchall()
    )
    defs = " ".join(r[0] for r in rows)
    assert "indexed_at" in defs, defs
    assert "(source)" in defs, defs
    assert "'file'" in defs, defs


@requires_db
def test_upsert_uses_one_round_trip_per_batch_not_per_row(make_store, monkeypatch):
    # 6k chunks at one execute() each is ~1-3s of pure round-trip latency on every re-index
    store = make_store(3)
    calls = {"execute": 0, "executemany": 0}
    real_cursor = store._conn.cursor

    class CountingCursor:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def execute(self, *a, **k):
            calls["execute"] += 1
            return self._inner.execute(*a, **k)

        def executemany(self, *a, **k):
            calls["executemany"] += 1
            return self._inner.executemany(*a, **k)

    monkeypatch.setattr(store._conn, "cursor", lambda *a, **k: CountingCursor(real_cursor()))
    store.upsert(
        [Chunk(f"c{i}", f"f{i}.md", f"text {i}") for i in range(50)],
        [[1.0, 0.0, 0.0]] * 50,
    )
    assert calls["executemany"] == 1
    # One DELETE clearing the archived holds of all the batch's sources, and one tenant revision
    # update: two statements, independent of how many rows or sources the batch has.
    assert calls["execute"] == 2


@requires_db
def test_the_textless_timed_reader_matches_the_public_one_except_for_text(make_store):
    """`PgVectorStore._iter_chunks_with_times(include_text=False)` is the public reader minus text.

    Red proof (2026-09-23, VPS3): with ``text_column`` forced to ``"text"`` for the textless form,
    it fails ``assert [chunk.text for chunk, _ in textless] == ["", ""]``.
    """
    store = make_store(3)
    store.upsert(
        [Chunk("b", "b.md", "second text", {"file": "b.md"}), Chunk("a", "a.md", "first text", {"file": "a.md"})],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    public = list(store.iter_chunks_with_times())
    textless = list(store._iter_chunks_with_times(1000, include_text=False))

    assert [chunk.text for chunk, _ in public] == ["first text", "second text"]
    assert [chunk.text for chunk, _ in textless] == ["", ""]
    assert [(c.id, c.source, c.metadata, at) for c, at in textless] == [
        (c.id, c.source, c.metadata, at) for c, at in public
    ]



@requires_db
def test_touch_refreshes_cached_supersession_after_timestamp_repair(make_store):
    """STAKES-001: a touch must invalidate the graph when its first-write date changes.

    Red proof: f961d148e repairs the DB timestamp and preserves max/count, but the same
    store's graph still reports the old future candidate; the candidate assertion fails.
    """
    from datetime import UTC, datetime

    store = make_store(3)
    store.upsert([
        Chunk("old", "a.md", "old", metadata={"file": "a.md"}),
        Chunk("new", "b.md", "new", metadata={"file": "b.md", "supersedes": "a.md"}),
        Chunk("pin", "c.md", "unrelated", metadata={"file": "c.md"}),
    ], [[1.0, 0.0, 0.0]] * 3)
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute(
            f"UPDATE {store._table} SET first_indexed_at = now() + interval '1 day', "
            "indexed_at = now() + interval '1 day' WHERE id = 'new'"
        )
        conn.execute(
            f"UPDATE {store._table} SET indexed_at = now() + interval '2 days' WHERE id = 'pin'"
        )
        before = conn.execute(f"SELECT max(indexed_at), count(*) FROM {store._table}").fetchone()
    graph = store.supersession_graph()
    assert graph.candidates["a.md"][0][1] > datetime.now(UTC)
    assert graph.successor("a.md", known_as_of=datetime.now(UTC)) is None
    assert store.touch_files(["b.md"]) == 1
    now = datetime.now(UTC)
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        after = conn.execute(f"SELECT max(indexed_at), count(*) FROM {store._table}").fetchone()
        repaired = conn.execute(
            f"SELECT first_indexed_at FROM {store._table} WHERE id = 'new'"
        ).fetchone()[0]
    assert before == after
    assert repaired <= now
    refreshed = store.supersession_graph()
    assert refreshed.candidates["a.md"][0][1] == repaired
    assert refreshed.successor("a.md", known_as_of=now) == "b.md"
