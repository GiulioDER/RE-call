"""PostgreSQL fact ledger and outbox, with compatibility exports for local adapters.

The controller owns the decision. The PostgreSQL adapters own tenant connections and durable
event recording, using the same tenant GUC and row-level security as RE-call's chunk store.
"""
# The SQL identifiers in this module are fixed module constants. Values from requests remain
# bound parameters; the file-level exemption covers only identifier interpolation.
# ruff: noqa: S608
from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from dataclasses import replace
from typing import Any, Protocol
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from recall.fact_events import fact_erasure_lock as fact_erasure_lock
from recall.fact_ledger_local import (
    SQLITE_FACT_LEDGER_DDL as SQLITE_FACT_LEDGER_DDL,
    SQLITE_FACT_LEDGER_TRIGGERS as SQLITE_FACT_LEDGER_TRIGGERS,
    SQLITE_REDACTION_SESSION_DDL as SQLITE_REDACTION_SESSION_DDL,
    InMemoryMaterializationOutbox as InMemoryMaterializationOutbox,
    SQLiteFactLedger as SQLiteFactLedger,
    SQLiteMaterializationOutbox as SQLiteMaterializationOutbox,
)
from recall.fact_ledger_records import (
    CREATED_AT_COLUMN as CREATED_AT_COLUMN,
    FACT_LEDGER_TABLE,
    FACT_REDACTIONS_TABLE,
    LEDGER_COLUMNS,
    LEDGER_COLUMN_NAMES as LEDGER_COLUMN_NAMES,
    _decode_fact as _decode_fact,
    _event_from_payload,
    _event_from_row,
    _event_to_payload,
    _is_stored_event,
    decode_ledger_row as decode_ledger_row,
    refuse_erased_event,
)
from recall.fact_projection import (
    RetractionPlan,
    plan_retractions as plan_retractions,
    plan_withdrawals as plan_withdrawals,
)
from recall.provenance_controller import (
    CONTROLLER_POLICY_VERSION,
    CONTROLLER_SCHEMA_VERSION,
    MAX_OUTBOX_ERROR_CHARS,
    DecisionCode,
    FactEvent,
    InMemoryFactLedger as InMemoryFactLedger,
    LedgerApplyResult,
    FactApplicationPermit,
    _consume_permit,
    _as_utc,
    ServedSources,
    absent_fact_ids,
    assertion_is_duplicate as assertion_is_duplicate,
    decision_event_type as decision_event_type,
    fact_supersession,
    ordered_after,
    project_candidates,
    project_current,
    replays_request,
    RETRACTION_REQUEST_PREFIX,
    SUPERSESSION_REQUEST_SUFFIX,
    WITHDRAWAL_REQUEST_PREFIX,
    supersession_ids as supersession_ids,
    fact_conflict_key,
    fact_identity,
)
from recall.schema import FACT_LEDGER_APPEND_FUNCTION, FACT_MATERIALIZATION_APPEND_FUNCTION
from recall.provenance_json import encode_jsonb
from recall.provenance_ledger import check_claim_limit
from recall.types import AtomicFact, EvidenceCard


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


def wait_for_xact_lock(conn: psycopg.Connection, name: str) -> None:
    """Take the transaction's exclusive advisory lock `name`, waiting up to `ERASURE_LOCK_WAIT_S`.

    The statement timeout bounds the caller's own work. A wait is another writer's work, which can be
    a whole rebuild or erase, so while this waits the transaction's two limits are replaced, and then
    put back. Raises `LockNotAvailable` when the wait runs out. A free lock costs one statement.
    """
    row = conn.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))", (name,)).fetchone()
    if row is not None and row[0]:
        return
    limits = conn.execute(
        "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')"
    ).fetchone()
    wait_ms = int(ERASURE_LOCK_WAIT_S * 1000)
    set_limits = "SELECT set_config('lock_timeout', %s, true), set_config('statement_timeout', %s, true)"
    conn.execute(set_limits, (str(wait_ms), str(wait_ms + 1000)))
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (name,))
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

#: The writer `recall_forget` records on the retractions it appends.
RETRACTION_WRITER = "recall_forget"
#: The writer `generation gc` records when it retracts the facts of a memo no generation holds.
GC_RETRACTION_WRITER = "recall_generation_gc"
#: The decision codes a `retracted` event may carry (migration 0027 enforces the same pairing):
#: SOURCE_FORGOTTEN for `recall_forget`, SOURCE_REMOVED for a memo gc removed from every generation.
RETRACTION_CODES = frozenset({DecisionCode.SOURCE_FORGOTTEN, DecisionCode.SOURCE_REMOVED})


#: The writer `recall_withdraw` records on the withdrawals it appends.
WITHDRAWAL_WRITER = "recall_withdraw"


def withdrawal_ids(tenant_id: str, assertion: FactEvent) -> tuple[str, str]:
    """The event id and request id of the `withdrawn` event for `assertion`, on every backend.

    The request id names the assertion's event id (`WITHDRAWAL_REQUEST_PREFIX`), which is how
    the event identifies what it takes back without carrying the assertion's cards.
    """
    request_id = WITHDRAWAL_REQUEST_PREFIX + assertion.event_id
    return decision_event_id(tenant_id, request_id, "withdrawn"), request_id


def retraction_ids(tenant_id: str, assertion: FactEvent) -> tuple[str, str]:
    """The event id and request id of the `retracted` event for `assertion`, on every backend.

    One retraction per assertion, ever: the request id is unique per tenant, and a retracted
    assertion is never planned again, so a forget run twice appends nothing the second time.
    """
    request_id = RETRACTION_REQUEST_PREFIX + assertion.event_id
    return decision_event_id(tenant_id, request_id, "retracted"), request_id


def assertion_event_id(tenant_id: str, fact: AtomicFact, request_id: str) -> str:
    """The id of an `asserted` event: the same on PostgreSQL and in a lite store for the same application.

    `InMemoryFactLedger` and `SQLiteFactLedger` do not use it: their ids also depend on the
    event's position in the ledger (`InMemoryFactLedger._event`).
    """
    return "evt_" + hashlib.sha256(
        f"{tenant_id}\0{fact_identity(fact)}\0{request_id}\0asserted".encode("utf-8")
    ).hexdigest()[:32]


def decision_event_id(tenant_id: str, request_id: str, event_type: str) -> str:
    """The id of a refusal event: the same on PostgreSQL and in a lite store for the same request.

    Not on `InMemoryFactLedger` or `SQLiteFactLedger`, as for `assertion_event_id`.
    """
    return "evt_" + hashlib.sha256(
        f"{tenant_id}\0{request_id}\0{event_type}".encode("utf-8")
    ).hexdigest()[:32]


def _planned_keys(events: Sequence[FactEvent]) -> list[str]:
    """The conflict keys a forget's first plan locks: one rule for retraction and withdrawal."""
    return [fact_conflict_key(event.fact) for event in events if event.fact]


class PostgresFactLedger:
    """Production append-only ledger; applications of one conflict key are serialized by its
    advisory lock (`lock_fact_keys`).

    Reads and conflict checks are answered from the materialized current facts
    (`recall.fact_current`) whenever those reflect every event of the tenant, and replay the
    history otherwise. With `materialize` (the default) every append attempts to materialize the events
    it wrote, in a savepoint in its own transaction. If materialization fails, the append
    commits and reads replay until reconciliation or rebuilding repairs the derived tables.
    `last_read` says which way the latest read went: ``"table"`` or ``"replay"``.
    """

    def __init__(
        self, dsn: str, *, tenant_id: str, statement_timeout_ms: int = 15000, materialize: bool = True,
    ) -> None:
        if not dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.statement_timeout_ms = statement_timeout_ms
        self.materialize = materialize
        self.last_read: str | None = None
        self._connections = TenantConnections(self)

    def _connect(self) -> psycopg.Connection:
        return connect_tenant(self.dsn, self.tenant_id, self.statement_timeout_ms)

    @contextmanager
    def erasure_lock(self, *, shared: bool) -> Iterator[None]:
        """Order this tenant's fact applications against its erasures.

        An application (`ProvenanceController.apply_fact`, and the stated reconcile in
        `recall.stated_facts`; `apply_stated` itself takes none, because its caller holds it)
        holds it shared from its card checks to its append; a forget or withdraw (`recall_mcp.lifecycle`) holds it
        exclusively from its plan to its redaction. So a forget either sees an assertion in its
        plan or runs first, and the application then finds the memo gone. Without it an
        assertion checked before a forget deleted its memo was appended after the forget's
        retraction, never retracted and its value never erased (STAKES-003, 2026-11-04 owner
        decision). A session lock on a connection of its own, released when that closes; waits
        up to `ERASURE_LOCK_WAIT_S` and then raises, before anything is written.
        """
        with self._lock_session() as conn:
            self._take_erasure_lock(conn, shared=shared)
            yield

    @contextmanager
    def application_lock(self) -> Iterator[None]:
        """`erasure_lock(shared=True)`, after a wait for a rebuild of the tenant's current facts.

        A rebuild can outlast the ledger's statement timeout, so the wait is here, for up to
        `ERASURE_LOCK_WAIT_S`, and before the erasure lock, so that a forget does not wait behind
        it. The session is autocommit, so the shared lock is released as soon as it is granted: an
        erasure that holds the erasure lock can need it exclusively on another connection.
        When the wait runs out the application goes on, and waits for the tables again under the
        ledger's own statement timeout.
        """
        with self._lock_session() as conn:
            with suppress(psycopg.errors.LockNotAvailable):
                conn.execute(
                    "SELECT pg_advisory_xact_lock_shared(hashtextextended(%s, 0))",
                    (fact_current_lock(self.tenant_id),),
                )
            self._take_erasure_lock(conn, shared=True)
            yield

    def _take_erasure_lock(self, conn: psycopg.Connection, *, shared: bool) -> None:
        function = "pg_advisory_lock_shared" if shared else "pg_advisory_lock"
        conn.execute(
            f"SELECT {function}(hashtextextended(%s, 0))", (fact_erasure_lock(self.tenant_id),)
        )

    @contextmanager
    def _lock_session(self) -> Iterator[psycopg.Connection]:
        """A connection of its own for session locks; each wait lasts up to `ERASURE_LOCK_WAIT_S`."""
        conn = self._connect()
        try:
            # The lock lives as long as this session, which sits idle while the forget or the
            # application works on other connections: a server's idle-session timeout would end it
            # and release the lock unseen (2026-11-04 audit, ENV-001; `recall.index_lock` does
            # the same for its own lock).
            # One round trip for the three (2026-11-05 deferred pass, PERF-004).
            conn.execute(
                "SET idle_session_timeout = 0; "
                f"SET lock_timeout = {int(ERASURE_LOCK_WAIT_S * 1000)}; "
                f"SET statement_timeout = {int(ERASURE_LOCK_WAIT_S * 1000) + 1000}"
            )
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _select_sql() -> str:
        return f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE}"

    def _events(self, conn: psycopg.Connection, *, request_id: str | None = None) -> list[FactEvent]:
        suffix = " WHERE tenant_id = %s"
        params: list[Any] = [self.tenant_id]
        if request_id is not None:
            suffix += " AND request_id = %s"
            params.append(request_id)
        rows = conn.execute(self._select_sql() + suffix + " ORDER BY created_at, event_id", params).fetchall()
        return [_event_from_row(row) for row in rows]

    @property
    def events(self) -> tuple[FactEvent, ...]:
        """Read the tenant's immutable event stream for recovery reconciliation."""
        with self._connections.borrow() as conn:
            return tuple(self._events(conn))

    def current(
        self, *, tenant_id: str, now: datetime, served: ServedSources | None = None
    ) -> tuple[FactEvent, ...]:
        return self.current_view(tenant_id=tenant_id, now=now, served=served)[0]

    def current_view(
        self, *, tenant_id: str, now: datetime, served: ServedSources | None = None
    ) -> tuple[tuple[FactEvent, ...], tuple[FactEvent, ...]]:
        """`current`, and the events `live_sources` must read to name the sources of what it lists.

        From the materialized current facts when they reflect the whole ledger (the second item is
        then each listed fact's live assertions), else from the history replayed (the second item
        is the history). Either way the answer is `project_current`'s.
        """
        from recall.fact_current import pg_current_view

        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        events: list[FactEvent] = []
        with self._connections.borrow() as conn:
            view = pg_current_view(conn, self.tenant_id, now, served)
            if view is None:
                events = self._events(conn)
        if view is not None:
            self.last_read = "table"
            return view.current, view.support
        self.last_read = "replay"
        return project_current(events, now, served), tuple(events)

    def conflict_history(self, *, tenant_id: str, fact: AtomicFact) -> tuple[FactEvent, ...]:
        """The events a conflict check for `fact` must read, in ledger order.

        Its conflict key's events when the materialized current facts reflect the whole ledger,
        else the tenant's history: every rule the check applies reads only the claim's key
        (`recall.fact_current.key_history`), so it decides the same on either.
        """
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._connections.borrow() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return tuple(self._history(conn, fact))

    def _history(self, conn: psycopg.Connection, fact: AtomicFact) -> list[FactEvent]:
        from recall.fact_current import pg_key_history

        history = pg_key_history(conn, self.tenant_id, fact)
        self.last_read = "replay" if history is None else "table"
        return self._events(conn) if history is None else history

    def _materialized(self, conn: psycopg.Connection, events: Sequence[FactEvent]) -> None:
        """Materialize what this transaction appended (`recall.fact_current`); never raises."""
        if self.materialize:
            from recall.fact_current import pg_materialize_appended

            pg_materialize_appended(conn, self.tenant_id, events)

    def request_event(self, *, tenant_id: str, request_id: str) -> FactEvent | None:
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._connections.borrow() as conn:
            events = self._events(conn, request_id=request_id)
        return events[0] if events else None

    def _insert(
        self,
        conn: psycopg.Connection,
        *,
        event_id: str,
        event_type: str,
        generation_id: str,
        fact: AtomicFact | None,
        cards: tuple[EvidenceCard, ...],
        supersedes_fact_ids: tuple[str, ...],
        request_id: str,
        writer: str,
        decision_code: str,
        now: datetime,
        policy_version: str = CONTROLLER_POLICY_VERSION,
    ) -> FactEvent:
        conn.execute(
            f"SELECT {FACT_LEDGER_APPEND_FUNCTION}(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                event_id, self.tenant_id, generation_id, event_type,
                fact_identity(fact) if fact else None,
                Jsonb(encode_jsonb(fact.to_payload())) if fact else None,
                Jsonb([encode_jsonb(card.to_payload()) for card in cards]),
                Jsonb(list(supersedes_fact_ids)), request_id, writer, decision_code,
                policy_version, CONTROLLER_SCHEMA_VERSION, _as_utc(now),
            ),
        )
        return FactEvent(
            event_id=event_id, event_type=event_type, tenant_id=self.tenant_id,
            generation_id=generation_id, fact=fact, fact_id=fact_identity(fact) if fact else None,
            evidence_cards=cards, supersedes_fact_ids=supersedes_fact_ids,
            request_id=request_id, writer=writer, decision_code=decision_code,
            policy_version=policy_version, controller_version=CONTROLLER_SCHEMA_VERSION,
            created_at=_as_utc(now),
        )

    def apply_assertion(
        self, *, tenant_id: str, generation_id: str, fact: AtomicFact,
        cards: tuple[EvidenceCard, ...], request_id: str, writer: str,
        permit: FactApplicationPermit | None = None,
        supersedes_fact_ids: tuple[str, ...] = (),
        policy_version: str = CONTROLLER_POLICY_VERSION,
        controller_version: int = CONTROLLER_SCHEMA_VERSION,
        now: datetime | None = None,
        materialization_outbox: Any | None = None,
        served: ServedSources | None = None,
        stated: bool = False,
        refuted: frozenset[str] = frozenset(),
    ) -> LedgerApplyResult:
        del controller_version
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        moment = _as_utc(now or datetime.now(UTC))
        event_id = assertion_event_id(self.tenant_id, fact, request_id)
        with self._connections.borrow() as conn, conn.transaction():
            _consume_permit(
                permit,
                tenant_id=tenant_id,
                generation_id=generation_id,
                request_id=request_id,
                fact=fact,
                cards=cards,
            )
            lock_fact_request(conn, self.tenant_id, request_id)
            lock_fact_keys(conn, self.tenant_id, (fact_conflict_key(fact),))
            prior = self._events(conn, request_id=request_id)
            if prior:
                if not replays_request(prior[0], fact, cards):
                    raise ValueError(DecisionCode.REQUEST_ID_REUSED)
                if materialization_outbox is not None:
                    self._enqueue_materialization(conn, materialization_outbox, prior[0])
                return LedgerApplyResult(prior[0], duplicate=True)
            # The claim's conflict key only, when the current facts reflect the whole ledger: under
            # the key's lock nothing else can change it, and nothing outside it bears on the rules.
            history = self._history(conn, fact)
            index = fact_supersession(history)
            candidates = project_candidates(history, index=index)
            moment = ordered_after(moment, history, fact)
            absent = absent_fact_ids(history, served, moment) | refuted
            if assertion_is_duplicate(
                candidates, fact, supersedes_fact_ids, absent, stated=stated, index=index,
                history=history, moment=moment,
            ):
                event = self._insert(
                    conn, event_id=event_id, event_type="asserted", generation_id=generation_id,
                    fact=fact, cards=cards, supersedes_fact_ids=(), request_id=request_id,
                    writer=writer, decision_code=DecisionCode.DUPLICATE, now=moment,
                    policy_version=policy_version,
                )
                if materialization_outbox is not None:
                    self._enqueue_materialization(conn, materialization_outbox, event)
                self._materialized(conn, (event,))
                return LedgerApplyResult(event, duplicate=True)
            event = self._insert(
                conn, event_id=event_id, event_type="asserted", generation_id=generation_id,
                fact=fact, cards=cards, supersedes_fact_ids=supersedes_fact_ids,
                request_id=request_id, writer=writer, decision_code=DecisionCode.APPLIED, now=moment,
                policy_version=policy_version,
            )
            appended = [event]
            if supersedes_fact_ids:
                sup_event_id, sup_request_id = supersession_ids(event_id, request_id)
                appended.append(self._insert(
                    conn, event_id=sup_event_id, event_type="superseded",
                    generation_id=generation_id, fact=None, cards=cards,
                    supersedes_fact_ids=supersedes_fact_ids, request_id=sup_request_id,
                    writer=writer, decision_code=DecisionCode.APPLIED, now=moment,
                    policy_version=policy_version,
                ))
            if materialization_outbox is not None:
                self._enqueue_materialization(conn, materialization_outbox, event)
            self._materialized(conn, appended)
            return LedgerApplyResult(event)

    @staticmethod
    def _enqueue_materialization(
        conn: psycopg.Connection, outbox: Any, event: FactEvent
    ) -> None:
        enqueue = getattr(outbox, "_enqueue_in_transaction", None)
        if not callable(enqueue):
            raise TypeError("PostgreSQL atomic materialization requires its PostgreSQL outbox adapter")
        enqueue(conn, event)

    def apply_assertion_with_outbox(self, **kwargs: Any) -> LedgerApplyResult:
        """Append the ledger event and outbox snapshot in one PostgreSQL transaction."""
        outbox = kwargs.pop("materialization_outbox", None)
        if outbox is None:
            raise ValueError("materialization_outbox is required")
        return self.apply_assertion(materialization_outbox=outbox, **kwargs)

    def retract_forgotten(
        self, *, tenant_id: str, touched: Callable[[EvidenceCard], bool],
        gone: Callable[[EvidenceCard], bool], writer: str = RETRACTION_WRITER,
        now: datetime | None = None, decision_code: str = DecisionCode.SOURCE_FORGOTTEN,
        plans: list[RetractionPlan] | None = None,
    ) -> tuple[FactEvent, ...]:
        """Append a `retracted` event for each assertion `plan_retractions` selects; return them.

        `decision_code` is one of `RETRACTION_CODES`: why the evidence is gone for good. `plans`,
        when given, receives the plan the returned retractions were written from
        (`recall.fact_projection.retracted_facts` counts with it).

        The plan is made twice: once to learn which conflict keys to lock, and again under those
        keys' advisory locks (the ones `apply_assertion` takes), so an application of a locked key
        that lands between the two reads is seen before anything is retracted. Only the first
        plan's keys are locked: an assertion first selected by the second read is retracted
        without its key's lock. A first plan that selects nothing locks no key, so it is final: what
        keeps an application from landing after it is the erasure lock the caller holds (`erasure_lock`).
        """
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        if decision_code not in RETRACTION_CODES:
            raise ValueError(f"{decision_code!r} is not a retraction code")
        moment = _as_utc(now or datetime.now(UTC))
        with self._connections.borrow() as conn, conn.transaction():
            first = plan_retractions(self._events(conn), touched=touched, gone=gone).assertions
            if not first:
                return ()
            lock_fact_keys(conn, self.tenant_id, _planned_keys(first))
            plan = plan_retractions(self._events(conn), touched=touched, gone=gone)
            if plans is not None:
                plans.append(plan)
            written: list[FactEvent] = []
            for assertion in plan.assertions:
                event_id, request_id = retraction_ids(self.tenant_id, assertion)
                written.append(self._insert(
                    conn, event_id=event_id, event_type="retracted",
                    generation_id=assertion.generation_id, fact=None,
                    cards=assertion.evidence_cards, supersedes_fact_ids=(str(assertion.fact_id),),
                    request_id=request_id, writer=writer,
                    decision_code=decision_code, now=moment,
                ))
            self._materialized(conn, written)
            return tuple(written)

    def withdraw_forgotten(
        self, *, tenant_id: str, touched: Callable[[EvidenceCard], bool],
        gone: Callable[[EvidenceCard], bool], writer: str = WITHDRAWAL_WRITER,
        now: datetime | None = None,
    ) -> tuple[FactEvent, ...]:
        """Append a `withdrawn` event for each assertion `plan_withdrawals` selects; return them.

        Planned twice under the conflict-key locks of the first plan, as `retract_forgotten` is,
        with the same limit; an assertion whose value a redaction erased carries no key and is
        withdrawn unlocked. A withdrawn event carries no fact and no card: its request id names the
        assertion (`withdrawal_ids`).
        """
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        moment = _as_utc(now or datetime.now(UTC))
        with self._connections.borrow() as conn, conn.transaction():
            first = plan_withdrawals(self._events(conn), touched=touched, gone=gone)
            if not first:
                return ()
            lock_fact_keys(conn, self.tenant_id, _planned_keys(first))
            written: list[FactEvent] = []
            for assertion in plan_withdrawals(self._events(conn), touched=touched, gone=gone):
                event_id, request_id = withdrawal_ids(self.tenant_id, assertion)
                written.append(self._insert(
                    conn, event_id=event_id, event_type="withdrawn",
                    generation_id=assertion.generation_id, fact=None, cards=(),
                    supersedes_fact_ids=(str(assertion.fact_id),), request_id=request_id,
                    writer=writer, decision_code=DecisionCode.WITHDRAWN, now=moment,
                ))
            self._materialized(conn, written)
            return tuple(written)

    def record_decision(
        self, *, tenant_id: str, generation_id: str, request_id: str, writer: str,
        decision_code: str, fact: AtomicFact | None, cards: tuple[EvidenceCard, ...] = (),
        now: datetime | None = None,
    ) -> FactEvent:
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        moment = _as_utc(now or datetime.now(UTC))
        event_type = decision_event_type(decision_code)
        event_id = decision_event_id(self.tenant_id, request_id, event_type)
        with self._connections.borrow() as conn, conn.transaction():
            lock_fact_request(conn, self.tenant_id, request_id)
            prior = self._events(conn, request_id=request_id)
            if prior:
                return prior[0]
            event = self._insert(
                conn, event_id=event_id, event_type=event_type, generation_id=generation_id,
                fact=fact, cards=cards, request_id=request_id, writer=writer,
                decision_code=decision_code, supersedes_fact_ids=(), now=moment,
            )
            self._materialized(conn, (event,))
            return event


class PostgresMaterializationOutbox:
    """Tenant-scoped durable delivery queue for downstream fact materializers."""

    TABLE = "recall_fact_materialization_outbox"
    ERASED_IN_DELIVERY = SQLiteMaterializationOutbox.ERASED_IN_DELIVERY

    def __init__(self, dsn: str, *, tenant_id: str, lease_seconds: int = 300,
                 statement_timeout_ms: int = 15000) -> None:
        if not dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if lease_seconds < 1 or statement_timeout_ms < 1:
            raise ValueError("lease_seconds and statement_timeout_ms must be positive")
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.lease_seconds = lease_seconds
        self.statement_timeout_ms = statement_timeout_ms
        self._connections = TenantConnections(self)

    def _connect(self) -> psycopg.Connection:
        return connect_tenant(self.dsn, self.tenant_id, self.statement_timeout_ms)

    def enqueue(self, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._connections.borrow() as conn, conn.transaction():
            self._enqueue_in_transaction(conn, event)

    def _erasure_keys(self, conn: psycopg.Connection, event: FactEvent) -> list[str]:
        """The conflict keys a redaction that rewrites `event` locks (`recall.fact_redaction.conflict_keys`).

        An event without a fact is rewritten only with one that has it: an assertion of a fact it
        names, or the assertion its supersession was written beside."""
        if event.fact is not None:
            return [fact_conflict_key(event.fact)]
        rows = conn.execute(
            f"SELECT fact FROM {FACT_LEDGER_TABLE} WHERE tenant_id = %s AND fact IS NOT NULL "
            "AND (fact_id = ANY(%s::text[]) OR request_id = %s)",
            (
                self.tenant_id, list(event.supersedes_fact_ids),
                event.request_id.removesuffix(SUPERSESSION_REQUEST_SUFFIX),
            ),
        ).fetchall()
        facts = [_decode_fact(payload)[0] for (payload,) in rows]
        return [fact_conflict_key(fact) for fact in facts if fact is not None]

    def _refuse_erased_event(self, conn: psycopg.Connection, event: FactEvent) -> None:
        """`refuse_erased_event`, when the tenant had a redaction; waits for one that is running.

        The caller's transaction keeps the key locks, so a later redaction sees the queued row. It
        must hold no outbox row yet: a redaction locks the keys first. Not the erasure lock: a
        waiting forget would block this shared request while the application it waits for makes it."""
        lock_fact_keys(conn, self.tenant_id, self._erasure_keys(conn, event))
        if conn.execute(
            f"SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE tenant_id = %s LIMIT 1", (self.tenant_id,)
        ).fetchone() is None:
            return
        row = conn.execute(
            f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = %s AND event_id = %s",
            (self.tenant_id, event.event_id),
        ).fetchone()
        refuse_erased_event(_event_from_row(row) if row else None, event)

    def _enqueue_in_transaction(self, conn: psycopg.Connection, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        # A database before migration 0029, or a role its grants were not renewed for, cannot check.
        with suppress(psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege), conn.transaction():
            self._refuse_erased_event(conn, event)
        prior = conn.execute(
            f"SELECT event FROM {self.TABLE} WHERE event_id = %s AND tenant_id = %s FOR UPDATE",
            (event.event_id, self.tenant_id),
        ).fetchone()
        if prior is not None:
            if not _is_stored_event(prior[0], event):
                raise ValueError(f"materialization event collision for {event.event_id}")
            return
        event_payload = _event_to_payload(event)
        if event.fact is not None:
            event_payload["fact"] = encode_jsonb(event.fact.to_payload())
        event_payload["evidence_cards"] = [encode_jsonb(card.to_payload()) for card in event.evidence_cards]
        conn.execute(
            f"SELECT {FACT_MATERIALIZATION_APPEND_FUNCTION}(%s, %s, %s)",
            (event.event_id, self.tenant_id, Jsonb(event_payload)),
        )
        # The append function inserts nothing, and says nothing, when the id was taken: by another
        # tenant, or by a writer of this one that committed after the read above.
        stored = conn.execute(
            f"SELECT event FROM {self.TABLE} WHERE event_id = %s AND tenant_id = %s",
            (event.event_id, self.tenant_id),
        ).fetchone()
        if stored is None or not _is_stored_event(stored[0], event):
            raise ValueError(f"materialization event collision for {event.event_id}")

    def claim(
        self, *, tenant_id: str, event_id: str | None = None, limit: int = 100,
        now: datetime | None = None,
    ) -> tuple[FactEvent, ...]:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        check_claim_limit(limit)
        moment = _as_utc(now or datetime.now(UTC)).astimezone(UTC)
        with self._connections.borrow() as conn, conn.transaction():
            where = (
                "tenant_id = %s AND (status IN ('pending', 'failed') "
                "OR (status = 'processing' AND lease_until IS NOT NULL AND lease_until <= %s))"
            )
            params: list[Any] = [self.tenant_id, moment]
            if event_id is not None:
                where += " AND event_id = %s"
                params.append(event_id)
            params.append(limit)
            rows = conn.execute(
                f"SELECT event_id, event FROM {self.TABLE} WHERE {where} "
                "ORDER BY attempts, created_at, event_id FOR UPDATE SKIP LOCKED LIMIT %s",
                params,
            ).fetchall()
            if not rows:
                return ()
            lease_until = moment + timedelta(seconds=self.lease_seconds)
            events: list[FactEvent] = []
            updates: list[tuple[Any, ...]] = []
            for row_event_id, payload in rows:
                token = uuid4().hex
                updates.append((lease_until, token, moment, self.ERASED_IN_DELIVERY, row_event_id, self.tenant_id))
                events.append(replace(_event_from_payload(payload), lease_token=token))
            # One batch, not a round trip per row while the FOR UPDATE locks are held (up to `limit`).
            with conn.cursor() as cursor:
                cursor.executemany(
                    f"UPDATE {self.TABLE} SET status = 'processing', attempts = attempts + 1, "
                    "lease_until = %s, lease_token = %s, updated_at = %s, last_error = NULLIF(last_error, %s) "
                    "WHERE event_id = %s AND tenant_id = %s",
                    updates,
                )
            return tuple(events)

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._connections.borrow() as conn:
            params: list[Any] = [self.ERASED_IN_DELIVERY, event_id, self.tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = %s"
                params.append(lease_token)
            result = conn.execute(
                f"UPDATE {self.TABLE} SET status = 'applied', lease_until = NULL, lease_token = NULL, "
                f"last_error = NULLIF(last_error, %s), updated_at = clock_timestamp() WHERE event_id = %s AND tenant_id = %s{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._connections.borrow() as conn:
            params: list[Any] = [
                self.ERASED_IN_DELIVERY, error[:MAX_OUTBOX_ERROR_CHARS], event_id, self.tenant_id,
            ]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = %s"
                params.append(lease_token)
            result = conn.execute(
                f"UPDATE {self.TABLE} SET status = 'failed', lease_until = NULL, lease_token = NULL, "
                "last_error = CASE WHEN last_error = %s THEN last_error ELSE %s END, "
                f"updated_at = clock_timestamp() WHERE event_id = %s AND tenant_id = %s{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")

    def status(self, event_id: str) -> str | None:
        with self._connections.borrow() as conn:
            row = conn.execute(
                f"SELECT status FROM {self.TABLE} WHERE event_id = %s AND tenant_id = %s",
                (event_id, self.tenant_id),
            ).fetchone()
        return str(row[0]) if row else None

    def leased_event(self, event_id: str, lease_token: str) -> FactEvent | None:
        with self._connections.borrow() as conn:
            row = conn.execute(
                f"SELECT event FROM {self.TABLE} WHERE event_id = %s AND tenant_id = %s AND lease_token = %s",
                (event_id, self.tenant_id, lease_token),
            ).fetchone()
        return replace(_event_from_payload(row[0]), lease_token=lease_token) if row else None


__all__ = [
    "FACT_LEDGER_TABLE", "InMemoryFactLedger", "InMemoryMaterializationOutbox",
    "PostgresFactLedger", "PostgresMaterializationOutbox", "SQLiteFactLedger",
    "SQLiteMaterializationOutbox",
]
