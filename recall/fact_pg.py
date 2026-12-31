"""Tenant connections and advisory locks for PostgreSQL fact storage."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol

import psycopg


def fact_key_lock(tenant_id: str, key: str) -> str:
    """The advisory lock string a PostgreSQL writer of conflict key `key` holds (`lock_fact_keys`).
    `record_decision` takes none: a refusal or abstention changes no interval."""
    return f"fact\x1f{tenant_id}\x1f{key}"


def fact_request_lock(tenant_id: str, request_id: str) -> str:
    """The advisory lock string a PostgreSQL writer of request `request_id` holds (`lock_fact_request`)."""
    return f"fact-request\x1f{tenant_id}\x1f{request_id}"


def fact_current_lock(tenant_id: str) -> str:
    """The advisory lock string of a tenant's current-facts tables
    (`recall.fact_current.PostgresTables.lock_tenant`)."""
    return f"fact-current\x1f{tenant_id}"


#: How long an application or an erasure waits for the other before it gives up, in seconds. A
#: forget erases values in place and can outlast the ledger's statement timeout. An application
#: waits as long for a rebuild first (`PostgresFactLedger.application_lock`), and every writer as
#: long for a request id, a conflict key or the tenant's tables (`wait_for_xact_lock`).
ERASURE_LOCK_WAIT_S = 300

#: Seconds a facts-family PostgreSQL connection may take to open.
CONNECT_TIMEOUT_S = 10


def connect_tenant(dsn: str, tenant_id: str, statement_timeout_ms: int) -> psycopg.Connection:
    """An autocommit connection bound to `tenant_id` for row-level security, with a statement timeout.

    The one place the facts family binds its tenant (CODE-004): the ledger, the outbox, the
    current-facts tables and the redactor each held a copy, so a change to the binding made in
    three of them would have left the fourth reading under the wrong tenant scope. The evidence
    card store (`recall.provenance_cards`) and the fact observations (`recall.fact_observations`)
    connect through it too. Transactions are READ COMMITTED unless they set their own level,
    whatever the server's default is, because the family reads again under its locks to see what
    committed while it waited, and an older snapshot would repeat the first read.
    """
    conn = psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)
    try:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant_id,))
        conn.execute(
            "SET default_transaction_isolation = 'read committed'; "
            f"SET statement_timeout = {int(statement_timeout_ms)}"
        )
    except BaseException:
        conn.close()
        raise
    return conn


class _Connects(Protocol):
    def _connect(self) -> psycopg.Connection: ...


class TenantConnections:
    """One idle `connect_tenant` connection, kept for the owner's next operation.

    A connection per operation left each closed one's client port in TIME_WAIT for two minutes,
    which ran Windows out of ephemeral ports under the parallel suite (WinError 10048,
    2026-12-05). A borrowed connection is its borrower's alone: a second borrow while one is out
    opens another. An idle one is checked before reuse, and one that a failed operation used or
    that is not idle is closed rather than kept. A new connection comes from the owner's
    `_connect`, read through a weak reference so the finalizer that closes the idle connection
    does not keep the owner alive.
    """

    def __init__(self, owner: _Connects) -> None:
        self._owner = weakref.ref(owner)
        self._lock = threading.Lock()
        self._idle: psycopg.Connection | None = None
        weakref.finalize(owner, self.close)

    @contextmanager
    def borrow(self) -> Iterator[psycopg.Connection]:
        with self._lock:
            conn, self._idle = self._idle, None
        if conn is not None and not _alive(conn):
            conn.close()
            conn = None
        if conn is None:
            owner = self._owner()
            assert owner is not None, "borrow is reached only through its owner, which is alive"
            conn = owner._connect()
        try:
            yield conn
        except BaseException:
            conn.close()
            raise
        if conn.closed or conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            conn.close()
            return
        with self._lock:
            if self._idle is None:
                self._idle, conn = conn, None
        if conn is not None:
            conn.close()

    def close(self) -> None:
        with self._lock:
            conn, self._idle = self._idle, None
        if conn is not None:
            conn.close()


def _alive(conn: psycopg.Connection) -> bool:
    """Whether an idle connection still reaches its backend; the server may have ended it."""
    try:
        conn.execute("SELECT 1")
    except psycopg.Error:
        return False
    return True


def wait_for_xact_lock(conn: psycopg.Connection, name: str, *, shared: bool = False) -> None:
    """Take the transaction's advisory lock `name`, exclusive unless `shared`, waiting up to
    `ERASURE_LOCK_WAIT_S`.

    The statement timeout bounds the caller's own work. A wait is another writer's work, which can be
    a whole rebuild or erase, so while this waits the transaction's two limits are replaced, and then
    put back. Raises `LockNotAvailable` when the wait runs out. A free lock costs one statement.
    """
    mode = "_shared" if shared else ""
    row = conn.execute(f"SELECT pg_try_advisory_xact_lock{mode}(hashtextextended(%s, 0))", (name,)).fetchone()
    if row is not None and row[0]:
        return
    limits = conn.execute(
        "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')"
    ).fetchone()
    wait_ms = int(ERASURE_LOCK_WAIT_S * 1000)
    set_limits = "SELECT set_config('lock_timeout', %s, true), set_config('statement_timeout', %s, true)"
    conn.execute(set_limits, (str(wait_ms), str(wait_ms + 1000)))
    conn.execute(f"SELECT pg_advisory_xact_lock{mode}(hashtextextended(%s, 0))", (name,))
    conn.execute(set_limits, limits)


def lock_fact_request(conn: psycopg.Connection, tenant_id: str, request_id: str) -> None:
    """Take the transaction's advisory lock on a request id, before its prior event is read.

    Always before any conflict key lock, so every writer takes the two in one order.
    """
    wait_for_xact_lock(conn, fact_request_lock(tenant_id, request_id))


# Each statement has its own timeout. Bound the work it replaces from the serial path.
_FACT_LOCK_BATCH = 64
_TRY_FACT_LOCK_PREFIX = """
    WITH RECURSIVE names(lock_names) AS (VALUES (%s::text[])),
    attempted(key_index, locked) AS (
        VALUES (0, true)
        UNION ALL
        SELECT key_index + 1,
               pg_try_advisory_xact_lock(hashtextextended(lock_names[key_index + 1], 0))
        FROM attempted CROSS JOIN names
        WHERE locked AND key_index < cardinality(lock_names)
    )
    SELECT max(key_index) FILTER (WHERE locked) FROM attempted
"""


def lock_fact_keys(conn: psycopg.Connection, tenant_id: str, keys: Sequence[str]) -> None:
    """Take the transaction's advisory lock on each conflict key in `keys`, in sorted order.

    One definition for the ledger's writers, forget's retraction and withdrawal, the redactor and
    the current-facts tables: they exclude each other only while they lock the same strings.
    The nonblocking batch only tries the next lock after the previous one succeeds.
    """
    names = [fact_key_lock(tenant_id, key) for key in sorted(set(keys))]
    for start in range(0, len(names), _FACT_LOCK_BATCH):
        pending = names[start : start + _FACT_LOCK_BATCH]
        while pending:
            if len(pending) == 1:
                wait_for_xact_lock(conn, pending[0])
                break
            row = conn.execute(_TRY_FACT_LOCK_PREFIX, (pending,)).fetchone()
            assert row is not None
            acquired = row[0]
            if acquired == len(pending):
                break
            wait_for_xact_lock(conn, pending[acquired])
            pending = pending[acquired + 1 :]
