"""One indexer per corpus, and one bound on what an embedder is allowed to allocate.

The guard was broken on purpose and these tests watched to go red, which is the only thing that
makes a concurrency test evidence rather than decoration. Measured 2026-08-22:

* `single_writer` mutated into a no-op (`dsn = None` before it connects): **8 of these fail**;
* `Indexer.__init__` mutated to ignore `_batch_chunks_from_env()`:
  `test_the_host_bound_applies_to_a_caller_that_never_heard_of_it` fails.

⚠️ **And one mutation that nothing here catches, recorded rather than papered over.** Deleting the
explicit `pg_advisory_unlock` in `single_writer`'s `finally` leaves every test green. That is not a
gap in the tests, it is what the lock's design says: the release that matters is CLOSING the
connection, which the outer `finally` always does and which
`test_the_lock_is_released_when_the_process_dies` covers. The explicit unlock is belt and braces
for a future in which that connection is reused rather than closed, and no test can distinguish it
today. Anyone tempted to assert on it should change the design first.
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import Mock

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from recall import index_lock, store_sources
from recall.embeddings import HashingEmbedder
from recall.index import (
    DEFAULT_BATCH_CHUNKS,
    ENV_BATCH_CHUNKS,
    MAX_BATCH_CHUNKS,
    Indexer,
    _batch_chunks_from_env,
)
from recall.index_lock import (
    ENV_ALLOW_CONCURRENT,
    ConcurrentIndex,
    _application_name,
    _holder,
    lock_name,
    single_writer,
)
from recall.store import PgVectorStore
from recall.supersession_carry import carry_supersession_state
from recall.supersession_hold import HeldSupersession
from recall.types import Chunk

from tests.conftest import TEST_DSN, requires_db

DIM = 64


@pytest.fixture
def store():
    table = "lk_" + uuid.uuid4().hex[:8]
    s = PgVectorStore(TEST_DSN, dim=DIM, table=table)
    s.ensure_schema()
    yield s
    try:
        s.drop_table()
    finally:
        s.close()


def _corpus(tmp_path, n: int = 3):
    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(n):
        (root / f"note{i}.md").write_text(f"memory number {i}", encoding="utf-8")
    return root


# --- the lock itself -----------------------------------------------------------------------------


@requires_db
def test_a_second_indexer_refuses_while_the_first_holds_the_lock(store):
    """The headline. Refuses PROMPTLY: an unbounded wait on a command reads as a hang."""
    with single_writer(store) as taken:
        assert taken is True
        with pytest.raises(ConcurrentIndex):
            with single_writer(store, wait_seconds=0.0):
                pytest.fail("two writers held one corpus's lock at the same time")


@requires_db
def test_legacy_approval_cannot_persist_while_indexing_holds_the_lock(store, monkeypatch):
    """See `red_proofs.toml#supersession-approval-ignores-the-corpus-writer`."""
    monkeypatch.delenv(ENV_ALLOW_CONCURRENT, raising=False)
    claim = HeldSupersession("file:///notes/new.md", "new.md", ("old",), "0" * 64)
    persist = Mock()
    monkeypatch.setattr(store_sources, "pg_approve", persist)

    with PgVectorStore(TEST_DSN, dim=DIM, table=store._table) as index_store:
        with single_writer(index_store) as taken:
            assert taken
            with monkeypatch.context() as patch:
                ticks = iter((0.0, index_lock.DEFAULT_WAIT_SECONDS))
                patch.setattr(index_lock, "time", SimpleNamespace(monotonic=ticks.__next__))
                with suppress(ConcurrentIndex):
                    store.approve_supersession(claim, approved_by="reviewer")
            persist.assert_not_called()

    store.approve_supersession(claim, approved_by="reviewer")
    persist.assert_called_once()


@requires_db
def test_an_approval_holds_the_lock_under_its_own_name(store, monkeypatch):
    """An operator it blocks reads this name, and the index escape is not for an approval.

    red_proofs.toml#supersession-approval-names-itself-an-index-run
    """
    monkeypatch.delenv(ENV_ALLOW_CONCURRENT, raising=False)
    claim = HeldSupersession("file:///notes/new.md", "new.md", ("old",), "0" * 64)
    holders: list[str] = []
    monkeypatch.setattr(
        store_sources, "pg_approve",
        lambda conn, *_args, **_kwargs: holders.append(_holder(conn, lock_name(store._table, store._tenant))),
    )

    store.approve_supersession(claim, approved_by="reviewer")

    assert [f" recall approval {store._table}/" in holder for holder in holders] == [True], holders


@requires_db
def test_an_approval_and_a_route_change_without_the_writer_lock_do_not_deadlock(store, monkeypatch):
    """Both lock a note's chunks, here stored out of id order.

    red_proofs.toml#supersession-approval-locks-chunks-in-storage-order
    """
    monkeypatch.setenv(ENV_ALLOW_CONCURRENT, "1")
    source = "file:///notes/new.md"
    held = {"file": "new.md", "supersedes_held": "old", "content_hash": "r1"}
    chunks = [Chunk(id=f"new#{key}", source=source, text=key, metadata=dict(held)) for key in "zma"]
    store.upsert(chunks, HashingEmbedder(dim=DIM).embed([chunk.text for chunk in chunks]))
    claim, = store.held_supersessions()

    def carry(incoming: str) -> None:
        with psycopg.connect(TEST_DSN) as conn:
            carry_supersession_state(conn, store._tenant, store._table, incoming)

    with PgVectorStore(TEST_DSN, dim=DIM, table=store._table + "_in") as incoming:
        incoming.ensure_schema()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                with psycopg.connect(TEST_DSN) as blocker:
                    assert blocker.execute(
                        f"SELECT id FROM {store._table} WHERE id = 'new#m' FOR UPDATE"
                    ).fetchall()
                    running = [
                        pool.submit(store.approve_supersession, claim, approved_by="reviewer"),
                        pool.submit(carry, incoming._table),
                    ]
                    _wait_for_lock_waiters(store._table, len(running))
                assert [command.exception(timeout=30) for command in running] == [None, None]
        finally:
            incoming.drop_table()
    assert store.held_supersessions() == []


def _wait_for_lock_waiters(table: str, count: int) -> None:
    """Return once `count` statements on `table` wait for a lock."""
    deadline = time.monotonic() + 30
    with psycopg.connect(TEST_DSN, autocommit=True) as observer:
        while time.monotonic() < deadline:
            waiting = observer.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                "AND wait_event_type = 'Lock' AND position(%s IN query) > 0",
                (table,),
            ).fetchone()
            if waiting == (count,):
                return
            time.sleep(0.02)
    pytest.fail(f"{count} statements never waited for a lock on {table}")


@requires_db
def test_the_refusal_names_who_holds_the_lock(store):
    """Whose run is it? An error that cannot answer that sends the reader to `docker ps`.

    The holder's `application_name` carries host and pid, so the answer survives the message
    being copied into a chat window.
    """
    with single_writer(store):
        with pytest.raises(ConcurrentIndex) as excinfo:
            with single_writer(store, wait_seconds=0.0):
                pass
    message = str(excinfo.value)
    assert "pid " in message
    assert store._table in message and store._tenant in message
    # The way out is in the message, not only in the docs.
    assert ENV_ALLOW_CONCURRENT in message


@requires_db
def test_the_escape_is_offered_against_another_index_run_only(store):
    """Skipping the lock of a route change or an approval can undo it.

    red_proofs.toml#index-lock-offers-the-escape-against-any-holder
    """
    with single_writer(store):
        with pytest.raises(ConcurrentIndex) as excinfo:
            with single_writer(store, wait_seconds=0.0):
                pass
    advice = [line for line in str(excinfo.value).splitlines() if ENV_ALLOW_CONCURRENT in line]
    assert len(advice) == 1
    assert "only if the holder is another index run" in advice[0]
    assert "cannot touch the same files" in advice[0]


def _non_ascii_host(monkeypatch):
    # Ten 2-byte characters: 20 bytes, which the server stores as 80 escaped characters.
    monkeypatch.setattr(index_lock.socket, "gethostname", lambda: "é" * 10)


def test_a_non_ascii_host_is_sent_in_the_form_the_server_stores(monkeypatch):
    """The name is printable ASCII within 63 characters, so the server keeps it as sent.

    red_proofs.toml#index-lock-application-name-in-stored-form
    red_proofs.toml#index-lock-application-name-host-in-stored-form
    """
    _non_ascii_host(monkeypatch)
    name = _application_name("chunks", "ténant")
    assert name.isascii() and name.isprintable(), name
    assert len(name) <= 63
    assert f" pid={os.getpid()} " in name


@requires_db
def test_a_non_ascii_host_still_names_the_pid_in_pg_stat_activity(store, monkeypatch):
    """What a blocked run reads back is the server's copy, so the pid must survive there.

    red_proofs.toml#index-lock-application-name-host-in-stored-form
    """
    _non_ascii_host(monkeypatch)
    with single_writer(store):
        with pytest.raises(ConcurrentIndex) as excinfo:
            with single_writer(store, wait_seconds=0.0):
                pass
    assert f" pid={os.getpid()} recall index" in str(excinfo.value)


@requires_db
def test_the_holder_lookup_ignores_the_same_key_held_in_another_database(store):
    """Advisory locks are per database, `pg_locks` is cluster wide: another database's holder of
    the same key is not the one blocking this run and must not be named as it.

    red_proofs.toml#index-lock-holder-scoped-to-database
    """
    database = "lk_other_" + uuid.uuid4().hex[:12]
    key = lock_name(store._table, store._tenant)
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
        try:
            other_dsn = make_conninfo(TEST_DSN, dbname=database)
            with psycopg.connect(other_dsn, autocommit=True) as other:
                other.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
                with psycopg.connect(TEST_DSN, autocommit=True) as here:
                    described = _holder(here, key)
                assert f"pid {other.info.backend_pid}" not in described, described
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )


@requires_db
def test_the_lock_is_released_when_the_run_finishes(store):
    with single_writer(store) as taken:
        assert taken
    with single_writer(store) as taken:
        assert taken, "the lock outlived the block that took it"


@requires_db
def test_the_lock_is_released_when_the_run_raises(store):
    """A failed index must not wedge the corpus against every later one."""
    with pytest.raises(RuntimeError):
        with single_writer(store):
            raise RuntimeError("index blew up")
    with single_writer(store) as taken:
        assert taken


@requires_db
def test_two_tenants_are_not_each_other_s_business(store):
    """Different corpora index concurrently ON PURPOSE. Serialising them would be a bug."""
    other = PgVectorStore(TEST_DSN, dim=DIM, table=store._table, tenant="another-tenant")
    try:
        with single_writer(store):
            with single_writer(other, wait_seconds=0.0) as taken:
                assert taken
    finally:
        other.close()


@requires_db
def test_indexing_the_same_corpus_twice_at_once_is_refused(tmp_path, store):
    """End to end through `Indexer.index_path`, which is where every caller arrives.

    The first run is held open inside the embedder, so the second one meets a lock that a real
    run is holding rather than one a test took by hand.
    """
    root = _corpus(tmp_path)
    inside = threading.Event()
    release = threading.Event()

    class _BlockingEmbedder(HashingEmbedder):
        def embed(self, texts):
            inside.set()
            release.wait(timeout=30)
            return super().embed(texts)

    first = Indexer(store, _BlockingEmbedder(dim=DIM))
    failure: list[BaseException] = []

    def _run():
        try:
            first.index_path(root)
        except BaseException as exc:  # noqa: BLE001 - reported through the assertion below
            failure.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        assert inside.wait(timeout=30), "the first index never reached the embedder"
        second = Indexer(
            PgVectorStore(TEST_DSN, dim=DIM, table=store._table), HashingEmbedder(dim=DIM)
        )
        with pytest.raises(ConcurrentIndex):
            second.index_path(root)
    finally:
        release.set()
        worker.join(timeout=60)
    assert not failure, f"the first index failed: {failure[0]!r}"


@requires_db
def test_the_escape_hatch_lets_a_second_run_through_and_says_so(store, monkeypatch, caplog):
    """An escape nobody can see is an escape nobody audits, so it logs."""
    with single_writer(store):
        monkeypatch.setenv(ENV_ALLOW_CONCURRENT, "1")
        with caplog.at_level("WARNING"):
            with single_writer(store, wait_seconds=0.0) as taken:
                assert taken is False
    assert any(ENV_ALLOW_CONCURRENT in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_a_negative_escape_hatch_value_keeps_the_lock(value):
    """Only an affirmative value opts out, so `=0` still reaches for the lock.

    red_proofs.toml#index-lock-allow-concurrent-affirmative-only
    """

    class _Reached(Exception):
        pass

    class _FactoryStore:
        _table = "chunks"
        _tenant = "default"

        def _index_connection(self):
            raise _Reached

    with pytest.raises(_Reached):
        with single_writer(_FactoryStore(), env={ENV_ALLOW_CONCURRENT: value}):
            pass


def test_a_store_with_no_dsn_locks_nothing_rather_than_failing():
    """A stubbed store is process-local: there is no shared database to serialise against."""

    class _FakeStore:
        _table = "chunks"
        _tenant = "default"

    with single_writer(_FakeStore()) as taken:
        assert taken is False


def test_the_lock_name_cannot_be_forged_by_a_tenant_that_contains_the_separator():
    assert lock_name("chunks", "a") != lock_name("chunks\x1fa", "")


@requires_db
def test_the_lock_is_released_when_the_process_dies(store):
    """Why there is no `--force` for a stale lock: a session lock cannot outlive its backend.

    Killing the connection is the closest a test gets to killing the indexer, and it is the same
    mechanism — the backend goes away, Postgres drops its session locks.
    """
    key = lock_name(store._table, store._tenant)
    conn = psycopg.connect(TEST_DSN, autocommit=True)
    row = conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()
    assert row is not None and row[0]
    conn.close()
    with single_writer(store, wait_seconds=0.0) as taken:
        assert taken, "a dead process's lock was still standing"


# --- the allocation bound ------------------------------------------------------------------------


def test_the_batch_default_is_unchanged_when_the_host_says_nothing(monkeypatch):
    monkeypatch.delenv(ENV_BATCH_CHUNKS, raising=False)
    assert DEFAULT_BATCH_CHUNKS == 64
    assert _batch_chunks_from_env() == DEFAULT_BATCH_CHUNKS


def test_the_host_bound_applies_to_a_caller_that_never_heard_of_it(monkeypatch):
    """The point of the variable: bound every embedding run on a host, not the polite ones."""
    monkeypatch.setenv(ENV_BATCH_CHUNKS, "64")
    assert Indexer(object(), HashingEmbedder(dim=DIM))._batch_chunks == 64


def test_an_explicit_batch_beats_the_environment(monkeypatch):
    """A caller who names a batch has sized that run; the environment must not overrule it."""
    monkeypatch.setenv(ENV_BATCH_CHUNKS, "64")
    assert Indexer(object(), HashingEmbedder(dim=DIM), batch_chunks=8)._batch_chunks == 8


@pytest.mark.parametrize("raw", ["0", "-1", "", "sixty-four", "64.5", "65"])
def test_a_malformed_bound_falls_back_rather_than_being_clamped(monkeypatch, raw, caplog):
    """Substituting a different bound for the configured one is how a host gets OOM-killed by a
    setting somebody believed was in force. Ignore it, and say so."""
    monkeypatch.setenv(ENV_BATCH_CHUNKS, raw)
    with caplog.at_level("WARNING"):
        assert _batch_chunks_from_env() == DEFAULT_BATCH_CHUNKS
    assert any(ENV_BATCH_CHUNKS in record.getMessage() for record in caplog.records)


def test_an_explicit_zero_is_still_a_caller_bug(monkeypatch):
    monkeypatch.delenv(ENV_BATCH_CHUNKS, raising=False)
    with pytest.raises(ValueError):
        Indexer(object(), HashingEmbedder(dim=DIM), batch_chunks=0)


def test_an_explicit_batch_above_the_hard_ceiling_is_rejected(monkeypatch):
    monkeypatch.delenv(ENV_BATCH_CHUNKS, raising=False)
    with pytest.raises(ValueError, match=str(MAX_BATCH_CHUNKS)):
        Indexer(object(), HashingEmbedder(dim=DIM), batch_chunks=MAX_BATCH_CHUNKS + 1)
