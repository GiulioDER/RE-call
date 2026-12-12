"""PostgreSQL connection modes, per-connection setup and the broken-connection retry."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg
from pgvector.psycopg import register_vector

from recall.db_constants import TENANT_GUC
from recall.observability import METRICS, _payload_bytes, current_performance_trace, get_logger

if TYPE_CHECKING:  # the pool extra is optional; the annotation must not require it at runtime
    from psycopg_pool import ConnectionPool

    from recall.pool import SharedPool

_log = get_logger("store")
_T = TypeVar("_T")


# An indexing operation must write on the session holding its advisory lock. A
# context-local map supports nested stores without sharing bindings with tenant
# views or unrelated threads. Each context installs a new map, never mutating it.
_INDEX_CONNECTIONS: ContextVar[Mapping[StoreConnectionMixin, psycopg.Connection] | None] = ContextVar(
    "recall_index_connections", default=None
)
_READ_SNAPSHOT_CONNECTIONS: ContextVar[Mapping[StoreConnectionMixin, psycopg.Connection] | None] = ContextVar(
    "recall_read_snapshot_connections", default=None
)


class _CountingCursor:
    """Small cursor proxy for request-local statement and result byte accounting."""

    def __init__(self, cursor: Any, trace: Any) -> None:
        self._cursor = cursor
        self._trace = trace

    def __enter__(self) -> "_CountingCursor":
        self._cursor.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        return self._cursor.__exit__(*args)

    def _record(self, value: Any) -> Any:
        self._trace.add("db_result_bytes", _payload_bytes(value))
        return value

    def fetchone(self) -> Any:
        return self._record(self._cursor.fetchone())

    def fetchmany(self, size: int | None = None) -> Any:
        result = self._cursor.fetchmany() if size is None else self._cursor.fetchmany(size)
        return self._record(result)

    def fetchall(self) -> Any:
        return self._record(self._cursor.fetchall())

    def __iter__(self) -> Iterator[Any]:
        for row in self._cursor:
            yield self._record(row)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


def _in_transaction(conn: Any) -> bool:
    """Whether `conn` is inside a transaction; a connection that reports no status is not."""
    idle = psycopg.pq.TransactionStatus.IDLE
    return getattr(getattr(conn, "info", None), "transaction_status", idle) != idle


class _CountingConnection:
    """Duck typed psycopg connection proxy used only while a performance trace is active."""

    def __init__(self, connection: Any, trace: Any) -> None:
        self._connection = connection
        self._trace = trace

    def execute(self, query: Any, params: Any = None, *args: Any, **kwargs: Any) -> _CountingCursor:
        self._trace.add("db_statement_count")
        self._trace.add("db_parameter_bytes", _payload_bytes(params))
        cursor = self._connection.execute(query, params, *args, **kwargs)
        return _CountingCursor(cursor, self._trace)

    def cursor(self, *args: Any, **kwargs: Any) -> _CountingCursor:
        return _CountingCursor(self._connection.cursor(*args, **kwargs), self._trace)

    @contextmanager
    def transaction(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        """Count transaction-control statements, which `execute` never sees.

        psycopg sends `BEGIN` and `COMMIT` (or `SAVEPOINT` and `RELEASE` when nested) for every
        `conn.transaction()`. Leaving them out made `db_statement_count` report a filtered dense
        query as three statements when it was five round trips.
        A nested rollback sends both `ROLLBACK TO` and `RELEASE`, including when
        requested by `force_rollback` or `psycopg.Rollback`.
        """
        nested = _in_transaction(self._connection)
        self._trace.add("db_statement_count")
        try:
            with self._connection.transaction(*args, **kwargs) as tx:
                failed = False
                try:
                    yield tx
                except BaseException:
                    failed = True
                    raise
                finally:
                    if nested and (failed or getattr(tx, "force_rollback", False)):
                        self._trace.add("db_statement_count")  # RELEASE after ROLLBACK TO
        finally:  # COMMIT, ROLLBACK, or the nested block's RELEASE/ROLLBACK TO
            self._trace.add("db_statement_count")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _observed_db_call(connection: Any, operation: Callable[[Any], _T]) -> _T:
    trace = current_performance_trace()
    if trace is None:
        return operation(connection)
    return operation(_CountingConnection(connection, trace))


def _read_committed_transaction(
    op: Callable[["psycopg.Connection"], _T], conn: "psycopg.Connection"
) -> _T:
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        return op(conn)


def _begin_read_snapshot(conn: "psycopg.Connection") -> None:
    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")


def _prepare_connection(
    conn: "psycopg.Connection", tenant: str, statement_timeout_ms: int | None
) -> None:
    """Per-connection setup, as a FREE function so a pool's `configure` need not hold the store.

    `ConnectionPool` keeps its `configure` callable for the pool's whole life. Passing a bound
    method here made `store -> _pool -> configure -> store` a reference cycle, so refcounting
    alone could never free a store and its connections; release waited on the cyclic collector.
    That is invisible while stores are long-lived and shows up when they are not: a store built
    and then rejected (a schema mismatch, say) held a live backend and its pool threads until a
    generational collection happened to run.

    Both values a connection needs are fixed at construction, so capturing them costs nothing and
    keeps the pool from pinning the store.
    """
    try:
        register_vector(conn)
    except psycopg.ProgrammingError as exc:
        # pgvector's own wording when the extension is absent: the database has not had even the
        # first migration, which is what `check_schema` would report if it got the chance.
        if "vector type not found" not in str(exc):
            raise
        from recall.schema import SchemaTooOld

        raise SchemaTooOld(
            "the database has no `vector` type: the pgvector extension and RE-call's schema "
            "migrations have not been applied. Run `recall schema apply`."
        ) from exc
    # Per-connection tenant for the RLS policy. Safe to set once at connection setup because a
    # store is bound to ONE tenant: the pool belongs to the store, so no connection is ever shared
    # between tenants. A server handling many tenants does not come here: it shares one
    # `SharedPool` (`shared_pool=`), which sets the tenant per transaction instead.
    conn.execute(f"SELECT set_config('{TENANT_GUC}', %s, false)", (tenant,))
    if statement_timeout_ms is not None:
        conn.execute(f"SET statement_timeout = {int(statement_timeout_ms)}")


class StoreConnectionMixin:
    if TYPE_CHECKING:
        _dsn: str
        _tenant: str
        _statement_timeout_ms: int | None
        _connect_timeout_s: int | None
        _closed: bool

        @property
        def generation_id(self) -> str: ...
        _conn: psycopg.Connection | None
        _pool: ConnectionPool | None
        _shared: SharedPool | None

    #: Errors that mean the connection itself is broken (dropped socket, server restart, idle
    #: timeout) — as opposed to a query/data error. These trigger a reconnect-and-retry.
    _CONN_ERRORS = (psycopg.OperationalError, psycopg.InterfaceError)

    def _connect_kwargs(self) -> dict:
        kw: dict = {"autocommit": True}
        if self._connect_timeout_s is not None:
            # Without this a dead host hangs the caller on the TCP handshake indefinitely.
            kw["connect_timeout"] = self._connect_timeout_s
        return kw

    def _open_pool(self, size: int) -> "ConnectionPool":
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                'pool_size requires the pool extra: pip install "recall-rag[pool]"'
            ) from exc

        # psycopg_pool logs and retries any error raised by `configure`, so a schema refusal there
        # reaches the caller only as a PoolTimeout. One plain prepared connection raises it as is.
        self._connect().close()

        # `configure` runs on every connection the pool creates, not just the first — the vector
        # type registration is per-connection state, so a pool that skipped it would work until
        # it opened its second connection and then fail on a Vector parameter.
        pool = ConnectionPool(
            self._dsn,
            min_size=1,
            max_size=size,
            kwargs=self._connect_kwargs(),
            # `partial` over a free function, NOT `self._prepare`: a bound method would make the
            # pool hold the store (`store -> _pool -> configure -> store`), a cycle only the
            # collector can break. See `_prepare_connection`.
            configure=partial(
                _prepare_connection,
                tenant=self._tenant,
                statement_timeout_ms=self._statement_timeout_ms,
            ),
            # Recover idle disconnects before an operation can commit. This pool is
            # autocommit, so the checker probes the connection without changing its attributes.
            check=partial(_observed_db_call, operation=ConnectionPool.check_connection),
            open=False,
        )
        pool.open(wait=True, timeout=self._connect_timeout_s or 30)
        return pool

    def _prepare(self, conn: "psycopg.Connection") -> None:
        """Per-connection setup: vector codec, tenant context and statement timeout.

        Deliberately contains no DDL. A missing pgvector extension is a pending migration, not
        something a serving credential is allowed to repair during startup.
        """
        _prepare_connection(conn, self._tenant, self._statement_timeout_ms)

    def _connect(self) -> "psycopg.Connection":
        """Open one autocommit serving connection and prepare its session state."""
        conn = psycopg.connect(self._dsn, **self._connect_kwargs())
        try:
            self._prepare(conn)  # same per-connection setup the pool applies via `configure`
        except Exception:  # BROAD-CATCH: fail-closed
            conn.close()
            raise
        return conn

    @property
    def _direct(self) -> "psycopg.Connection":
        """The single long-lived connection, for the non-pooled mode only.

        `__init__` establishes the invariant "`_conn` is not None exactly when `_pool` is None",
        and every caller below is already on the non-pooled branch — but that is a correlation
        between two attributes, which no type checker can follow. This accessor states it once
        and turns a violation into a named error instead of `AttributeError: 'NoneType'`.
        """
        if self._conn is None:  # pragma: no cover - unreachable while the invariant holds
            raise RuntimeError("no direct connection: this store is in pooled mode")
        return self._conn

    def _reconnect(self) -> None:
        """Discard the (broken) connection and open a fresh, prepared one."""
        try:
            self._direct.close()
        except Exception:  # BROAD-CATCH: fail-open
            pass
        self._conn = self._connect()

    @contextmanager
    def _indexing_session(self, conn: "psycopg.Connection") -> Iterator[None]:
        """Use the lock-owning session for this indexing call, without reconnecting."""
        token = _INDEX_CONNECTIONS.set({**(_INDEX_CONNECTIONS.get() or {}), self: conn})
        try:
            yield
        finally:
            _INDEX_CONNECTIONS.reset(token)

    @contextmanager
    def read_snapshot(self) -> "Iterator[str]":
        """Pin store reads to one PostgreSQL repeatable-read transaction."""
        if self._closed:
            raise RuntimeError("store is closed")
        current = (_READ_SNAPSHOT_CONNECTIONS.get() or {}).get(self)
        if current is not None:
            yield str(self.generation_id)
            return

        if self._shared is not None:
            with self._shared.tenant_transaction(self._tenant, repeatable_read=True) as conn:
                token = _READ_SNAPSHOT_CONNECTIONS.set(
                    {**(_READ_SNAPSHOT_CONNECTIONS.get() or {}), self: conn}
                )
                try:
                    yield str(self.generation_id)
                finally:
                    _READ_SNAPSHOT_CONNECTIONS.reset(token)
            return

        if self._pool is not None:
            with self._pool.connection() as conn:
                with conn.transaction():
                    _begin_read_snapshot(conn)
                    token = _READ_SNAPSHOT_CONNECTIONS.set(
                        {**(_READ_SNAPSHOT_CONNECTIONS.get() or {}), self: conn}
                    )
                    try:
                        yield str(self.generation_id)
                    finally:
                        _READ_SNAPSHOT_CONNECTIONS.reset(token)
            return

        writer = (_INDEX_CONNECTIONS.get() or {}).get(self)
        conn = self._connect() if writer is not None else self._direct
        try:
            with conn.transaction():
                _begin_read_snapshot(conn)
                token = _READ_SNAPSHOT_CONNECTIONS.set(
                    {**(_READ_SNAPSHOT_CONNECTIONS.get() or {}), self: conn}
                )
                try:
                    yield str(self.generation_id)
                finally:
                    _READ_SNAPSHOT_CONNECTIONS.reset(token)
        finally:
            if writer is not None:
                conn.close()

    def _index_connection(self) -> "psycopg.Connection":
        """Open a dedicated guard/write session with the normal store policy."""
        if self._closed:
            raise RuntimeError("store is closed")
        if self._shared is None:
            return self._connect()
        conn = self._shared._connect_dedicated()
        try:
            # The shared pool's timeout and transport settings remain authoritative.
            # This session is dedicated to one tenant and is never returned to it.
            conn.execute("SELECT set_config(%s, %s, false)", (TENANT_GUC, self._tenant))
        except Exception:  # BROAD-CATCH: fail-closed
            conn.close()
            raise
        return conn

    def _borrowed(self) -> "AbstractContextManager[psycopg.Connection]":
        """Hold ONE connection for the whole of a streaming read.

        `_with_retry` borrows per operation, which is right for a single statement and wrong for
        a server-side cursor: the cursor lives in the session that declared it, so returning the
        connection to the pool between `FETCH`es would invalidate it.

        Typed as the store mixins declare it, so their `_borrowed` stubs agree with this base.
        """
        return self._borrowed_session()

    @contextmanager
    def _borrowed_session(self) -> "Iterator[psycopg.Connection]":
        if self._closed:
            raise RuntimeError("store is closed")
        pinned = (_READ_SNAPSHOT_CONNECTIONS.get() or {}).get(self)
        if pinned is None:
            pinned = (_INDEX_CONNECTIONS.get() or {}).get(self)
        if pinned is not None:
            yield pinned
        elif self._shared is not None:
            # One transaction spanning the whole iteration, deliberately. A server-side cursor
            # lives in the transaction that declared it, so the tenant `SET LOCAL` and the cursor
            # have exactly the same lifetime here — which is what a streaming read needs, and is
            # why this cannot go through `_with_retry_shared`'s per-operation transaction.
            with self._shared.tenant_transaction(self._tenant) as conn:
                yield conn
        elif self._pool is not None:
            with self._pool.connection() as conn:
                yield conn
        else:
            yield self._direct

    def _with_retry(self, op: Callable[["psycopg.Connection"], _T]) -> _T:
        """Run ``op(conn)``; on a broken-connection error, reconnect once and retry.

        Per-store pools recover idle connections during checkout and execute the operation
        once: an operation error cannot establish whether its writes committed.

        A single long-lived autocommit connection can be severed by the server (idle timeout,
        restart, transient network blip). Rather than failing every subsequent call, transparently
        reconnect and retry the operation exactly once — a second failure propagates. Safe because
        every ``op`` here is a single self-contained statement or an atomic transaction that rolls
        back cleanly, so re-running it on a fresh connection cannot double-apply.

        The retry is deliberately narrow. ``OperationalError`` is NOT a synonym for "the
        connection is gone" — ``QueryCanceled`` (statement_timeout), ``DeadlockDetected`` and
        ``SerializationFailure`` are all subclasses raised on a perfectly LIVE connection.
        Retrying those re-runs the statement on a fresh session that no longer carries the
        setting which killed it, i.e. silently escapes the very guard that fired. So the retry
        additionally requires the connection to be observably dead.

        A reconnect is REPORTED to stderr: a silent one hides an outage behind a process that
        still looks healthy, which is how a dead dependency goes unnoticed for days.
        """
        return self._run_with_retry(op)

    def _with_read_committed_transaction(self, op: Callable[["psycopg.Connection"], _T]) -> _T:
        """Run work in a tenant-bound transaction with a fresh snapshot for each statement."""
        return self._run_with_retry(op, read_committed=True)

    def _run_with_retry(
        self, op: Callable[["psycopg.Connection"], _T], *, read_committed: bool = False
    ) -> _T:
        if self._closed:
            raise RuntimeError("store is closed")
        pinned = (_READ_SNAPSHOT_CONNECTIONS.get() or {}).get(self)
        if pinned is None:
            pinned = (_INDEX_CONNECTIONS.get() or {}).get(self)
        if pinned is None and self._shared is not None:
            return self._with_retry_shared(op, read_committed=read_committed)
        if read_committed:
            op = partial(_read_committed_transaction, op)
        if pinned is not None:
            # Reconnecting here would resume writes after losing the writer lock.
            return _observed_db_call(pinned, op)
        if self._pool is not None:
            return self._with_retry_pooled(op)
        try:
            return _observed_db_call(self._direct, op)
        except self._CONN_ERRORS:
            # getattr: `broken` only exists from psycopg 3.2 and the declared floor is 3.1 —
            # without the default this except-block would raise AttributeError and mask the
            # original database error on an older install.
            if not (self._direct.closed or getattr(self._direct, "broken", False)):
                raise
            _log.warning("database connection lost — reconnecting")
            METRICS.increment("recall_db_reconnects_total")
            self._reconnect()
            return _observed_db_call(self._direct, op)

    def _with_retry_pooled(self, op: Callable[["psycopg.Connection"], _T]) -> _T:
        """Borrow a checked connection and execute the operation exactly once.

        Checkout replaces idle connections that fail the pool's health check. Once an operation
        begins, a connection error may mean its COMMIT succeeded but the acknowledgement was
        lost. Replaying it could overwrite a newer concurrent write. Propagate that unknown
        outcome, and live-connection timeouts, without replaying the operation.
        """
        pool = self._pool
        assert pool is not None  # caller checked; restates the mode invariant for the checker
        with pool.connection() as conn:
            return _observed_db_call(conn, op)

    def _with_retry_shared(
        self, op: Callable[["psycopg.Connection"], _T], *, read_committed: bool = False
    ) -> _T:
        """Shared-pool variant: one transaction per operation, tenant scoped to that transaction.

        Unlike the execute-once per-store pool, this mode can retry a dead connection inside
        its transaction body, before COMMIT. A per-tenant pool could set the tenant once per
        CONNECTION because no other tenant would
        ever use it. A shared pool cannot, so the tenant is set per TRANSACTION with `SET LOCAL`
        and the database discards it at COMMIT or ROLLBACK. `recall.pool` explains why that is the
        property that makes sharing safe at all.

        The retry predicate is deliberately the same narrow one as single-connection mode: an
        `OperationalError` is only retried when the connection is observably dead. `QueryCanceled`
        from `statement_timeout` is an `OperationalError` on a perfectly live connection, and
        retrying it would silently escape the guard that fired.
        """
        shared = self._shared
        assert shared is not None  # caller checked; restates the mode invariant for the checker
        for attempt in (0, 1):
            # Decided INSIDE the lease, deliberately. Reading `conn.closed` after the context
            # manager exits inspects an object the pool has already taken back — and because a
            # pool configured with a `reset` hook returns connections on a background worker
            # thread, that read is a race in both directions: a genuinely dead connection usually
            # still reports alive, and if the worker wins, a `QueryCanceled` from
            # `statement_timeout` gets judged "dead" and re-run on a fresh transaction, which is
            # exactly the escape from the timeout this predicate exists to prevent.
            retryable = False
            try:
                with shared.tenant_transaction(self._tenant, read_committed=read_committed) as conn:
                    trace = current_performance_trace()
                    if trace is not None:
                        # Transaction control, tenant setup and the optional
                        # isolation setting run outside the counted proxy.
                        trace.add("db_statement_count", 4 if read_committed else 3)
                    try:
                        return _observed_db_call(conn, op)
                    except self._CONN_ERRORS:
                        retryable = conn.closed or getattr(conn, "broken", False)
                        raise
            except self._CONN_ERRORS:
                # The COMMIT happens in `tenant_transaction.__exit__`, i.e. OUTSIDE the inner try,
                # so a failure there leaves `retryable` False and propagates unretried. That is
                # required, not incidental: a connection error at commit time has an indeterminate
                # outcome, and re-running the whole mutation could double-apply it.
                if not retryable or attempt == 1:
                    raise
                _log.warning("shared-pool database connection lost — retrying on another")
                METRICS.increment("recall_db_reconnects_total", pooled="true")
        raise AssertionError("unreachable: the loop either returns or raises")  # pragma: no cover - the loop returns or raises
