"""Append-only fact-ledger adapters.

The controller owns the decision. This module owns durable event recording and current-state
projection. The PostgreSQL adapter uses the tenant GUC and row-level security already used by
RE-call's chunk store.
"""
# The SQL identifiers in this module are fixed module constants. Values from requests remain
# bound parameters; the file-level exemption covers only identifier interpolation.
# ruff: noqa: S608
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from dataclasses import replace
from typing import Any, Protocol
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from recall.provenance_controller import (
    CONTROLLER_POLICY_VERSION,
    CONTROLLER_SCHEMA_VERSION,
    DecisionCode,
    FactEvent,
    InMemoryFactLedger,
    LedgerApplyResult,
    FactApplicationPermit,
    _consume_permit,
    _as_utc,
    FactSupersession,
    ServedSources,
    absent_fact_ids,
    applications as counted_applications,
    fact_supersession,
    ordered_after,
    project_candidates,
    project_current,
    repeats_assertion,
    unresolved_conflicts,
    retracted_keys,
    retraction_key,
    replays_request,
    RETRACTION_REQUEST_PREFIX,
    SUPERSESSION_REQUEST_SUFFIX,
    WITHDRAWAL_REQUEST_PREFIX,
    withdrawn_event_ids,
    canonical_json,
    evidence_card_from_payload,
    fact_conflict_key,
    fact_identity,
)
from recall.schema import FACT_LEDGER_APPEND_FUNCTION, FACT_MATERIALIZATION_APPEND_FUNCTION
from recall.provenance_json import encode_jsonb
from recall.types import AtomicFact, EvidenceCard, is_redaction_marker


FACT_LEDGER_TABLE = "recall_fact_ledger_events"


def fact_key_lock(tenant_id: str, key: str) -> str:
    """The advisory lock string a PostgreSQL writer of conflict key `key` holds (`lock_fact_keys`).
    `record_decision` takes none: a refusal or abstention changes no interval."""
    return f"fact\x1f{tenant_id}\x1f{key}"


def fact_erasure_lock(tenant_id: str) -> str:
    """The advisory lock string that orders a tenant's fact applications against its erasures
    (`PostgresFactLedger.erasure_lock`)."""
    return f"fact-erasure\x1f{tenant_id}"


#: How long an application or an erasure waits for the other before it gives up, in seconds. A
#: forget erases values in place and can outlast the ledger's statement timeout.
ERASURE_LOCK_WAIT_S = 300

#: Seconds a facts-family PostgreSQL connection may take to open.
CONNECT_TIMEOUT_S = 10


def connect_tenant(dsn: str, tenant_id: str, statement_timeout_ms: int) -> psycopg.Connection:
    """An autocommit connection bound to `tenant_id` for row-level security, with a statement timeout.

    The one place the facts family binds its tenant (CODE-004): the ledger, the outbox, the
    current-facts tables and the redactor each held a copy, so a change to the binding made in
    three of them would have left the fourth reading under the wrong tenant scope.
    """
    conn = psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)
    conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant_id,))
    conn.execute(f"SET statement_timeout = {int(statement_timeout_ms)}")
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


def lock_fact_keys(conn: psycopg.Connection, tenant_id: str, keys: Sequence[str]) -> None:
    """Take the transaction's advisory lock on each conflict key in `keys`, in sorted order.

    One definition for the ledger's writers, forget's retraction and withdrawal, the redactor and
    the current-facts tables: they exclude each other only while they lock the same strings.
    """
    for key in sorted(set(keys)):
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (fact_key_lock(tenant_id, key),)
        )

#: The SQLite stand-in for PostgreSQL's transaction-local `recall.redaction` setting (migration
#: 0029): a row exists only inside the transaction `recall.fact_redaction` erases values in, so no
#: other connection ever sees one. A main-schema table, because SQLite refuses a trigger in the
#: main schema that reads a TEMP table ("cannot reference objects in database temp").
SQLITE_REDACTION_SESSION_DDL = """
CREATE TABLE IF NOT EXISTS recall_redaction_session (redaction_id TEXT NOT NULL);
"""

# The SQLite ledger table: `SQLiteFactLedger` and the lite store's `recall.lite.facts` both run it.
# Its triggers refuse every UPDATE and DELETE, except an UPDATE made while a redaction session row
# exists that changes only what a redaction erases, into the marker shape (migration 0029's rule).
SQLITE_FACT_LEDGER_DDL = SQLITE_REDACTION_SESSION_DDL + f"""
CREATE TABLE IF NOT EXISTS {FACT_LEDGER_TABLE} (
    event_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('asserted', 'superseded', 'rejected', 'abstained', 'retracted', 'withdrawn')),
    fact_id TEXT,
    fact TEXT,
    evidence_cards TEXT NOT NULL,
    supersedes_fact_ids TEXT NOT NULL,
    request_id TEXT NOT NULL,
    writer TEXT NOT NULL,
    decision_code TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    controller_version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (tenant_id, request_id),
    -- PostgreSQL's recall_fact_ledger_fact_shape (migrations 0018, 0026 and 0032); a table made before it lacks it.
    CHECK ((event_type IN ('asserted', 'rejected') AND fact IS NOT NULL) OR event_type IN ('superseded', 'abstained', 'retracted', 'withdrawn'))
);
CREATE INDEX IF NOT EXISTS recall_fact_ledger_current_idx
    ON {FACT_LEDGER_TABLE} (tenant_id, fact_id, created_at);
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_no_update BEFORE UPDATE ON {FACT_LEDGER_TABLE}
WHEN NOT EXISTS (SELECT 1 FROM recall_redaction_session)
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_redaction_shape BEFORE UPDATE ON {FACT_LEDGER_TABLE}
WHEN EXISTS (SELECT 1 FROM recall_redaction_session) AND NOT (
    NEW.tenant_id IS OLD.tenant_id AND NEW.generation_id IS OLD.generation_id
    AND NEW.event_type IS OLD.event_type AND NEW.writer IS OLD.writer
    AND NEW.decision_code IS OLD.decision_code AND NEW.policy_version IS OLD.policy_version
    AND NEW.controller_version IS OLD.controller_version AND NEW.created_at IS OLD.created_at
    AND NEW.event_id GLOB 'evt_*' AND length(NEW.request_id) > 0
    AND (NEW.fact IS OLD.fact OR (
        OLD.fact IS NOT NULL
        AND json_extract(NEW.fact, '$.redacted') IS 1
        AND json_extract(NEW.fact, '$.redaction_id') IS (SELECT max(redaction_id) FROM recall_redaction_session)
        AND json_extract(NEW.fact, '$.fact_id') IS NEW.fact_id
        AND (SELECT count(*) FROM json_each(NEW.fact)) = 3))
    AND (NEW.fact_id IS OLD.fact_id OR NEW.fact IS NOT OLD.fact)
    AND json_array_length(NEW.evidence_cards) = json_array_length(OLD.evidence_cards)
    AND json_array_length(NEW.supersedes_fact_ids) = json_array_length(OLD.supersedes_fact_ids)
    AND NOT EXISTS (
        SELECT 1 FROM json_each(NEW.evidence_cards) AS n JOIN json_each(OLD.evidence_cards) AS o ON n.key = o.key
        WHERE n.value IS NOT o.value AND NOT (
            json_extract(n.value, '$.redacted') IS 1
            AND json_extract(n.value, '$.redaction_id') IS (SELECT max(redaction_id) FROM recall_redaction_session)
            AND json_extract(n.value, '$.tenant_id') IS json_extract(o.value, '$.tenant_id')
            AND json_extract(n.value, '$.generation_id') IS json_extract(o.value, '$.generation_id')
            AND json_extract(n.value, '$.source') IS json_extract(o.value, '$.source')
            AND (SELECT count(*) FROM json_each(n.value)) = 6))
)
BEGIN SELECT RAISE(ABORT, 'recall fact ledger redaction may change only what it erases'); END;
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_no_delete BEFORE DELETE ON {FACT_LEDGER_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
"""

#: The ledger's update triggers, by name: an old file's unconditional `no_update` is replaced by
#: these (`recall.lite.facts`), and a table rebuild drops them with the table's other triggers.
SQLITE_FACT_LEDGER_TRIGGERS = (
    "recall_fact_ledger_no_update", "recall_fact_ledger_redaction_shape", "recall_fact_ledger_no_delete",
)


def _decode_fact(payload: object) -> tuple[AtomicFact | None, str | None, str | None]:
    """`(fact, fact_id, redaction_id)` for a stored fact payload.

    A payload `recall_forget` erased (`recall.fact_redaction`) has no fact; its id is the fresh one
    the redaction recorded, which every event naming it was given too: the `retracted`,
    `withdrawn` and `superseded` events, and every `supersedes_fact_ids` naming the fact, a
    successor's assertion included.
    """
    if isinstance(payload, Mapping):
        if is_redaction_marker(payload):
            return None, str(payload["fact_id"]), str(payload["redaction_id"])
        fact = AtomicFact.from_payload(payload) if payload else None
        return fact, (fact_identity(fact) if fact else None), None
    if payload:
        raise ValueError("a ledger fact payload must be a JSON object")
    return None, None, None


def _parse_time(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("ledger timestamp must be an ISO string")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _event_from_row(row: tuple[Any, ...]) -> FactEvent:
    (
        event_id, event_type, tenant_id, generation_id, fact_json, cards_json, supersedes_json,
        request_id, writer, decision_code, policy_version, controller_version, created_at,
    ) = row
    fact, fact_id, redaction_id = _decode_fact(fact_json)
    cards = tuple(evidence_card_from_payload(item) for item in (cards_json or ()))
    created = _parse_time(created_at) if isinstance(created_at, str) else created_at
    if not isinstance(created, datetime):
        raise ValueError("ledger event timestamp is invalid")
    return FactEvent(
        event_id=str(event_id),
        event_type=str(event_type),
        tenant_id=str(tenant_id),
        generation_id=str(generation_id),
        fact=fact,
        fact_id=fact_id,
        evidence_cards=cards,
        supersedes_fact_ids=tuple(supersedes_json or ()),
        request_id=str(request_id),
        writer=str(writer),
        decision_code=str(decision_code),
        policy_version=str(policy_version),
        controller_version=int(controller_version),
        created_at=_as_utc(created),
        redaction_id=redaction_id,
    )


def _fact_payload(event: FactEvent) -> dict[str, Any] | None:
    if event.redaction_id is not None and event.fact is None and event.fact_id is not None:
        return {"fact_id": event.fact_id, "redacted": True, "redaction_id": event.redaction_id}
    return event.fact.to_payload() if event.fact else None


def _event_to_payload(event: FactEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "event_type": event.event_type,
        "tenant_id": event.tenant_id,
        "generation_id": event.generation_id,
        "fact": _fact_payload(event),
        "evidence_cards": [card.to_payload() for card in event.evidence_cards],
        "supersedes_fact_ids": list(event.supersedes_fact_ids),
        "request_id": event.request_id,
        "writer": event.writer,
        "decision_code": event.decision_code,
        "policy_version": event.policy_version,
        "controller_version": event.controller_version,
        "created_at": _as_utc(event.created_at).isoformat(),
    }


def _event_from_payload(payload: dict[str, Any]) -> FactEvent:
    fact, fact_id, redaction_id = _decode_fact(payload.get("fact"))
    cards = tuple(evidence_card_from_payload(item) for item in payload.get("evidence_cards", ()))
    created = _parse_time(payload.get("created_at"))
    if created is None:
        raise ValueError("materialization event timestamp is invalid")
    return FactEvent(
        event_id=str(payload["event_id"]),
        event_type=str(payload["event_type"]),
        tenant_id=str(payload["tenant_id"]),
        generation_id=str(payload["generation_id"]),
        fact=fact,
        fact_id=fact_id,
        redaction_id=redaction_id,
        evidence_cards=cards,
        supersedes_fact_ids=tuple(payload.get("supersedes_fact_ids", ())),
        request_id=str(payload["request_id"]),
        writer=str(payload["writer"]),
        decision_code=str(payload["decision_code"]),
        policy_version=str(payload["policy_version"]),
        controller_version=int(payload["controller_version"]),
        created_at=_as_utc(created),
    )


LEDGER_COLUMN_NAMES = (
    "event_id", "event_type", "tenant_id", "generation_id", "fact", "evidence_cards",
    "supersedes_fact_ids", "request_id", "writer", "decision_code", "policy_version",
    "controller_version", "created_at",
)
LEDGER_COLUMNS = ", ".join(LEDGER_COLUMN_NAMES)
# Positions read by index, named so a column added before them cannot silently shift the reads.
_FACT_AT = LEDGER_COLUMN_NAMES.index("fact")
_EVIDENCE_CARDS_AT = LEDGER_COLUMN_NAMES.index("evidence_cards")
_SUPERSEDES_AT = LEDGER_COLUMN_NAMES.index("supersedes_fact_ids")
CREATED_AT_COLUMN = LEDGER_COLUMN_NAMES.index("created_at")


def decode_ledger_row(row: Sequence[Any]) -> FactEvent:
    """A ledger row whose JSON columns are TEXT (SQLite) rather than decoded JSONB."""
    values = list(row)
    values[_FACT_AT] = json.loads(values[_FACT_AT]) if values[_FACT_AT] else None
    values[_EVIDENCE_CARDS_AT] = json.loads(values[_EVIDENCE_CARDS_AT])
    values[_SUPERSEDES_AT] = json.loads(values[_SUPERSEDES_AT])
    return _event_from_row(tuple(values))


#: The writer `recall_forget` records on the retractions it appends.
RETRACTION_WRITER = "recall_forget"
#: The writer `generation gc` records when it retracts the facts of a memo no generation holds.
GC_RETRACTION_WRITER = "recall_generation_gc"
#: The decision codes a `retracted` event may carry (migration 0027 enforces the same pairing):
#: SOURCE_FORGOTTEN for `recall_forget`, SOURCE_REMOVED for a memo gc removed from every generation.
RETRACTION_CODES = frozenset({DecisionCode.SOURCE_FORGOTTEN, DecisionCode.SOURCE_REMOVED})


def plan_retractions(
    events: Sequence[FactEvent],
    *,
    touched: Callable[[EvidenceCard], bool],
    gone: Callable[[EvidenceCard], bool],
) -> tuple[FactEvent, ...]:
    """The live assertions a forget retracts: every one of each fact it leaves without evidence.

    A fact is retracted when at least one of its cards names a source this forget erased
    (`touched`) and every card on every live assertion of it, the APPLIED one and any DUPLICATE
    re-application alike, names a source that is gone. One surviving card keeps the fact, so a
    fact two memos support survives forgetting one of them. A value its successors hide over its
    whole window is left as it is: forgetting never makes a fact current again. One hidden only
    part of the time (a successor that starts next month) is still in force and is retracted.
    """
    index = fact_supersession(events)
    hidden = {
        event.event_id
        for event in counted_applications(events).values()
        if event.fact is not None and not index.in_force(event)
    }
    retracted = retracted_keys(events)
    live: dict[str, list[FactEvent]] = {}
    for event in events:
        if (
            event.event_type == "asserted"
            and event.fact is not None  # a redacted assertion was retracted or erased already
            and event.fact_id is not None
            and event.event_id not in hidden
            and retraction_key(event) not in retracted
        ):
            live.setdefault(event.fact_id, []).append(event)
    planned: list[FactEvent] = []
    for assertions in live.values():
        cards = [card for event in assertions for card in event.evidence_cards]
        if cards and any(touched(card) for card in cards) and all(gone(card) for card in cards):
            planned.extend(assertions)
    return tuple(planned)


#: The writer `recall_withdraw` records on the withdrawals it appends.
WITHDRAWAL_WRITER = "recall_withdraw"


def plan_withdrawals(
    events: Sequence[FactEvent],
    *,
    touched: Callable[[EvidenceCard], bool],
    gone: Callable[[EvidenceCard], bool],
) -> tuple[FactEvent, ...]:
    """The assertions a withdrawal of memos takes back (owner decision, 2026-10-22).

    An application is withdrawn when one of its cards names a memo this withdrawal names or
    erases (`touched`) and every one of its cards is gone, and no live application of the same
    fact still has a card that is not: a fact another memo still states stays, and so does the
    supersession it made. Unlike `plan_retractions`, an application its successors hide, or one an
    earlier forget retracted, is withdrawn too, since withdrawing is what undoes the supersession
    it made (`fact_supersession`): withdrawing the middle of a chain, or a memo forgotten earlier,
    must reach it. An application of another memo that was forgotten, not withdrawn, keeps its
    supersession. One already withdrawn is never planned again.
    """
    withdrawn = withdrawn_event_ids(events)
    retracted = retracted_keys(events)
    by_fact: dict[str, list[FactEvent]] = {}
    for event in events:
        if event.event_type == "asserted" and event.fact_id is not None and event.event_id not in withdrawn:
            by_fact.setdefault(event.fact_id, []).append(event)
    planned: list[FactEvent] = []
    for applications in by_fact.values():
        if any(
            retraction_key(event) not in retracted and not all(gone(card) for card in event.evidence_cards)
            for event in applications
        ):
            continue
        planned.extend(
            event
            for event in applications
            if event.evidence_cards
            and any(touched(card) for card in event.evidence_cards)
            and all(gone(card) for card in event.evidence_cards)
        )
    return tuple(planned)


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
    """The id of an `asserted` event: the same on every backend for the same application."""
    return "evt_" + hashlib.sha256(
        f"{tenant_id}\0{fact_identity(fact)}\0{request_id}\0asserted".encode("utf-8")
    ).hexdigest()[:32]


def assertion_is_duplicate(
    candidates: Sequence[FactEvent],
    fact: AtomicFact,
    supersedes_fact_ids: Sequence[str],
    absent: frozenset[str] = frozenset(),
    *,
    history: Sequence[FactEvent],
    stated: bool = False,
    index: FactSupersession | None = None,
    moment: datetime | None = None,
) -> bool:
    """Whether `fact` repeats a current candidate; refuses one it contradicts without superseding.

    The decision every ledger makes before it appends an `asserted` event, so that PostgreSQL and
    a lite store decide the same application the same way. A fact in `absent` (its memos are
    not served now) still makes a re-application a DUPLICATE, so it is never listed twice when its
    memo returns, but it is never a conflict: a deleted memo cannot block a new value.

    `stated` is the path a memo's own facts take (`recall.stated_facts`): a disagreement is
    recorded, not refused, and the projection lists both values as contested
    (`recall.provenance_controller.split_contested`).

    A repeat is a DUPLICATE only when it adds nothing (`repeats_assertion`). A conflict is judged
    over `history` as if `fact` were already recorded (`unresolved_conflicts`), the rule the
    controller refuses on; `index` is that history's supersession index, when the caller has it.
    The fallback that judged `candidates` alone was unreachable once every ledger passed its
    history, and was removed (2026-10-21 audit, CODE-003).
    """
    if repeats_assertion(candidates, fact, supersedes_fact_ids):
        return True
    if stated:
        return False
    if unresolved_conflicts(history, fact, supersedes_fact_ids, absent, moment=moment, index=index):
        raise ValueError(DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION)
    return False


#: The suffix of the `superseded` event's id after its assertion's (`supersession_ids`).
SUPERSESSION_EVENT_SUFFIX = "_sup"


def supersession_ids(event_id: str, request_id: str) -> tuple[str, str]:
    """The event id and request id of the `superseded` event that follows an applied assertion."""
    return event_id + SUPERSESSION_EVENT_SUFFIX, request_id + SUPERSESSION_REQUEST_SUFFIX


def decision_event_type(decision_code: str) -> str:
    """A refusal is `abstained` when fresh evidence was insufficient, `rejected` otherwise."""
    return "abstained" if decision_code == DecisionCode.FRESH_SEARCH_INSUFFICIENT else "rejected"


def decision_event_id(tenant_id: str, request_id: str, event_type: str) -> str:
    """The id of a refusal event: the same on every backend for the same request."""
    return "evt_" + hashlib.sha256(
        f"{tenant_id}\0{request_id}\0{event_type}".encode("utf-8")
    ).hexdigest()[:32]


def _by_instant(events: Iterable[FactEvent]) -> list[FactEvent]:
    """`events` in time order. SQLite stores `created_at` as ISO text with the writer's offset, so
    its `ORDER BY created_at` sorts the text: 14:00+02:00 (12:00 UTC) came after 13:00+00:00
    (CCA NUM-001, owner decision 2026-11-18). PostgreSQL's timestamptz already sorts by instant."""
    return sorted(events, key=lambda event: (_as_utc(event.created_at), event.event_id))


class SQLiteFactLedger(InMemoryFactLedger):
    """Durable local adapter that preserves the controller's in-memory semantics."""

    def __init__(self, path: str, *, tenant_id: str) -> None:
        if not path or not tenant_id:
            raise ValueError("path and tenant_id must be non-empty")
        super().__init__()
        self.path = path
        self.tenant_id = tenant_id
        self._sqlite_lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.executescript(SQLITE_FACT_LEDGER_DDL)
        rows = self._conn.execute(
            f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ? ORDER BY created_at, event_id",
            (tenant_id,),
        ).fetchall()
        for event in _by_instant(decode_ledger_row(row) for row in rows):
            self._events.append(event)
            self._by_request[(event.tenant_id, event.request_id)] = event

    def _persist_in_transaction(self, events: tuple[FactEvent, ...]) -> None:
        for event in events:
            self._conn.execute(
                "INSERT INTO recall_fact_ledger_events "
                "(event_id, tenant_id, generation_id, event_type, fact_id, fact, evidence_cards, "
                "supersedes_fact_ids, request_id, writer, decision_code, policy_version, "
                "controller_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.event_id, event.tenant_id, event.generation_id, event.event_type,
                    event.fact_id, json.dumps(event.fact.to_payload(), ensure_ascii=False,
                                             separators=(",", ":"), sort_keys=True) if event.fact else None,
                    json.dumps([card.to_payload() for card in event.evidence_cards], ensure_ascii=False,
                               separators=(",", ":"), sort_keys=True),
                    json.dumps(list(event.supersedes_fact_ids), separators=(",", ":")),
                    event.request_id, event.writer, event.decision_code, event.policy_version,
                    event.controller_version, event.created_at.isoformat(),
                ),
            )

    def _reload_from_db(self) -> None:
        rows = self._conn.execute(
            f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ? ORDER BY created_at, event_id",
            (self.tenant_id,),
        ).fetchall()
        events: list[FactEvent] = []
        requests: dict[tuple[str, str], FactEvent] = {}
        for event in _by_instant(decode_ledger_row(row) for row in rows):
            events.append(event)
            requests[(event.tenant_id, event.request_id)] = event
        self._events[:] = events
        self._by_request.clear()
        self._by_request.update(requests)

    def apply_assertion(self, **kwargs: Any) -> LedgerApplyResult:
        if kwargs.get("tenant_id") != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            old_events = tuple(self._events)
            old_requests = dict(self._by_request)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._reload_from_db()
                before = len(self._events)
                result = super().apply_assertion(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
                self._conn.execute("COMMIT")
                return result
            except Exception:  # BROAD-CATCH: fail-closed
                # Restored first, and ROLLBACK only while a transaction is open: after SQLITE_FULL
                # or an I/O error SQLite has already rolled back, and a bare ROLLBACK raised "no
                # transaction is active", masking the error and leaving unpersisted events served.
                self._events[:] = old_events
                self._by_request.clear()
                self._by_request.update(old_requests)
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def record_decision(self, **kwargs: Any) -> FactEvent:
        if kwargs.get("tenant_id") != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            old_events = tuple(self._events)
            old_requests = dict(self._by_request)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._reload_from_db()
                before = len(self._events)
                event = super().record_decision(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
                self._conn.execute("COMMIT")
                return event
            except Exception:  # BROAD-CATCH: fail-closed
                # Restored first, and ROLLBACK only while a transaction is open: after SQLITE_FULL
                # or an I/O error SQLite has already rolled back, and a bare ROLLBACK raised "no
                # transaction is active", masking the error and leaving unpersisted events served.
                self._events[:] = old_events
                self._by_request.clear()
                self._by_request.update(old_requests)
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def request_event(self, *, tenant_id: str, request_id: str) -> FactEvent | None:
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            row = self._conn.execute(
                f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ? AND request_id = ?",
                (tenant_id, request_id),
            ).fetchone()
            if row is None:
                return None
            return decode_ledger_row(row)

    def close(self) -> None:
        with self._sqlite_lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteFactLedger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class InMemoryMaterializationOutbox:
    """Reference delivery queue used by tests and small local workflows."""

    def __init__(self, *, lease_seconds: int = 300) -> None:
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be positive")
        self.lease_seconds = lease_seconds
        self._events: dict[str, FactEvent] = {}
        self._state: dict[str, tuple[str, int, datetime | None, str | None]] = {}
        self._lease_tokens: dict[str, str] = {}
        self._lock = threading.RLock()

    def enqueue(self, event: FactEvent) -> None:
        with self._lock:
            prior = self._events.get(event.event_id)
            if prior is not None and _event_to_payload(prior) != _event_to_payload(event):
                raise ValueError(f"materialization event collision for {event.event_id}")
            if prior is None:
                self._events[event.event_id] = event
                self._state[event.event_id] = ("pending", 0, None, None)

    def claim(
        self, *, tenant_id: str, event_id: str | None = None, limit: int = 100,
        now: datetime | None = None,
    ) -> tuple[FactEvent, ...]:
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("outbox tenant must be non-empty")
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        moment = _as_utc(now or datetime.now(UTC)).astimezone(UTC)
        with self._lock:
            selected: list[FactEvent] = []
            for key, event in self._events.items():
                if event.tenant_id != tenant_id or (event_id is not None and key != event_id):
                    continue
                status, attempts, lease_until, error = self._state[key]
                if status == "applied":
                    continue
                if status == "processing" and lease_until is not None and moment < lease_until:
                    continue
                self._state[key] = (
                    "processing", attempts + 1, moment + timedelta(seconds=self.lease_seconds), error
                )
                token = uuid4().hex
                self._lease_tokens[key] = token
                selected.append(replace(event, lease_token=token))
                if len(selected) >= limit:
                    break
            return tuple(selected)

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None:
        with self._lock:
            event = self._events.get(event_id)
            if event is None or event.tenant_id != tenant_id:
                raise KeyError(event_id)
            if lease_token is not None and self._lease_tokens.get(event_id) != lease_token:
                raise ValueError("outbox lease lost")
            _status, attempts, _lease, error = self._state[event_id]
            self._state[event_id] = ("applied", attempts, None, error)

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        with self._lock:
            event = self._events.get(event_id)
            if event is None or event.tenant_id != tenant_id:
                raise KeyError(event_id)
            if lease_token is not None and self._lease_tokens.get(event_id) != lease_token:
                raise ValueError("outbox lease lost")
            _status, attempts, _lease, _old_error = self._state[event_id]
            self._state[event_id] = ("failed", attempts, None, error[:2000])

    def status(self, event_id: str) -> str | None:
        with self._lock:
            return self._state[event_id][0]


class SQLiteMaterializationOutbox(InMemoryMaterializationOutbox):
    """Durable local materialization queue with immutable event snapshots."""

    def __init__(self, path: str, *, tenant_id: str, lease_seconds: int = 300) -> None:
        super().__init__(lease_seconds=lease_seconds)
        if not path or not tenant_id:
            raise ValueError("path and tenant_id must be non-empty")
        self.path = path
        self.tenant_id = tenant_id
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS recall_fact_materialization_outbox (
                event_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                event TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'failed', 'applied')),
                attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
                lease_until TEXT,
                lease_token TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS recall_fact_materialization_pending_idx "
            "ON recall_fact_materialization_outbox (tenant_id, status, updated_at)"
        )
        columns = {row[1] for row in self._conn.execute(
            "PRAGMA table_info(recall_fact_materialization_outbox)"
        ).fetchall()}
        if "lease_token" not in columns:
            self._conn.execute(
                "ALTER TABLE recall_fact_materialization_outbox ADD COLUMN lease_token TEXT"
            )
        self._conn.executescript(
            """CREATE TRIGGER IF NOT EXISTS recall_fact_materialization_no_delete
               BEFORE DELETE ON recall_fact_materialization_outbox
               BEGIN SELECT RAISE(ABORT, 'recall materialization outbox is append-only history'); END;
               CREATE TRIGGER IF NOT EXISTS recall_fact_materialization_immutable_event
               BEFORE UPDATE OF event_id, tenant_id, event ON recall_fact_materialization_outbox
               BEGIN SELECT RAISE(ABORT, 'recall materialization event is immutable'); END;"""
        )
        rows = self._conn.execute(
            "SELECT event_id, tenant_id, event, status, attempts, lease_until, lease_token, last_error "
            "FROM recall_fact_materialization_outbox WHERE tenant_id = ? ORDER BY created_at, event_id",
            (tenant_id,),
        ).fetchall()
        for event_id, _row_tenant, payload, status, attempts, lease_until, lease_token, error in rows:
            event = _event_from_payload(json.loads(payload))
            self._events[str(event_id)] = event
            self._state[str(event_id)] = (
                str(status), int(attempts), _parse_time(lease_until), error,
            )
            if lease_token:
                self._lease_tokens[str(event_id)] = str(lease_token)

    def enqueue(self, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        now = _as_utc(event.created_at).isoformat()
        payload = json.dumps(_event_to_payload(event), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        with self._lock:
            super().enqueue(event)
            try:
                self._conn.execute(
                    "INSERT INTO recall_fact_materialization_outbox "
                    "(event_id, tenant_id, event, status, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?) "
                    "ON CONFLICT(event_id) DO NOTHING",
                    (event.event_id, event.tenant_id, payload, now, now),
                )
            except Exception:  # BROAD-CATCH: fail-closed
                self._events.pop(event.event_id, None)
                self._state.pop(event.event_id, None)
                raise

    def status(self, event_id: str) -> str | None:
        """Read delivery state from SQLite, including changes made by another worker."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM recall_fact_materialization_outbox "
                "WHERE event_id = ? AND tenant_id = ?", (event_id, self.tenant_id),
            ).fetchone()
        return str(row[0]) if row else None

    def claim(self, **kwargs: Any) -> tuple[FactEvent, ...]:
        with self._lock:
            tenant_id = kwargs.get("tenant_id")
            event_id = kwargs.get("event_id")
            limit = kwargs.get("limit", 100)
            if tenant_id != self.tenant_id:
                raise ValueError("outbox tenant mismatch")
            if not isinstance(limit, int) or not 1 <= limit <= 1000:
                raise ValueError("limit must be between 1 and 1000")
            moment = _as_utc(kwargs.get("now") or datetime.now(UTC)).astimezone(UTC)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                params: list[Any] = [self.tenant_id]
                where = "tenant_id = ? AND status IN ('pending', 'failed', 'processing')"
                if event_id is not None:
                    where += " AND event_id = ?"
                    params.append(event_id)
                # Existing rows may hold any UTC offset. Compare parsed instants, including
                # microseconds, rather than ISO text or SQLite's millisecond date functions.
                cursor = self._conn.execute(
                    "SELECT event_id, event, attempts, last_error, status, lease_until FROM "
                    "recall_fact_materialization_outbox WHERE " + where +
                    " ORDER BY created_at, event_id",
                    params,
                )
                rows = []
                try:
                    for row in cursor:
                        expiry = _parse_time(row[5])
                        if row[4] == "processing" and (expiry is None or expiry > moment):
                            continue
                        rows.append(row[:4])
                        if len(rows) == limit:
                            break
                finally:
                    cursor.close()
                lease_until = moment + timedelta(seconds=self.lease_seconds)
                events: list[FactEvent] = []
                for row_event_id, payload, attempts, error in rows:
                    token = uuid4().hex
                    updated = self._conn.execute(
                        "UPDATE recall_fact_materialization_outbox SET status = 'processing', "
                        "attempts = attempts + 1, lease_until = ?, lease_token = ?, updated_at = ? "
                        "WHERE event_id = ? AND tenant_id = ?",
                        (lease_until.isoformat(), token, moment.isoformat(), row_event_id, self.tenant_id),
                    )
                    if updated.rowcount != 1:
                        continue
                    event = replace(_event_from_payload(json.loads(payload)), lease_token=token)
                    self._events[str(row_event_id)] = replace(event, lease_token=None)
                    self._state[str(row_event_id)] = (
                        "processing", int(attempts) + 1, lease_until, error,
                    )
                    self._lease_tokens[str(row_event_id)] = token
                    events.append(event)
                self._conn.execute("COMMIT")
                return tuple(events)
            except Exception:  # BROAD-CATCH: fail-closed
                if self._conn.in_transaction:  # SQLite may have rolled back already (BUG-006)
                    self._conn.execute("ROLLBACK")
                raise

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None:
        with self._lock:
            _status, attempts, _lease, error = self._state[event_id]
            params: list[Any] = ["applied", attempts, error, datetime.now(UTC).isoformat(), event_id, tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = ?"
                params.append(lease_token)
            result = self._conn.execute(
                "UPDATE recall_fact_materialization_outbox SET status = ?, attempts = ?, lease_until = NULL, "
                "lease_token = NULL, "
                f"last_error = ? , updated_at = ? WHERE event_id = ? AND tenant_id = ?{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")
            super().mark_applied(tenant_id=tenant_id, event_id=event_id, lease_token=lease_token)

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        with self._lock:
            _status, attempts, _lease, _saved_error = self._state[event_id]
            params: list[Any] = ["failed", attempts, error[:2000], datetime.now(UTC).isoformat(), event_id, tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = ?"
                params.append(lease_token)
            result = self._conn.execute(
                "UPDATE recall_fact_materialization_outbox SET status = ?, attempts = ?, lease_until = NULL, "
                "lease_token = NULL, "
                f"last_error = ? , updated_at = ? WHERE event_id = ? AND tenant_id = ?{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")
            super().mark_failed(
                tenant_id=tenant_id,
                event_id=event_id,
                error=error,
                lease_token=lease_token,
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteMaterializationOutbox":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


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
            function = "pg_advisory_lock_shared" if shared else "pg_advisory_lock"
            conn.execute(
                f"SELECT {function}(hashtextextended(%s, 0))", (fact_erasure_lock(self.tenant_id),)
            )
            yield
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
            absent = absent_fact_ids(history, served, moment)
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
    ) -> tuple[FactEvent, ...]:
        """Append a `retracted` event for each assertion `plan_retractions` selects; return them.

        `decision_code` is one of `RETRACTION_CODES`: why the evidence is gone for good.

        The plan is made twice: once to learn which conflict keys to lock, and again under those
        keys' advisory locks (the ones `apply_assertion` takes), so an application of a locked key
        that lands between the two reads is seen before anything is retracted. Only the first
        plan's keys are locked: an assertion first selected by the second read is retracted
        without its key's lock.
        """
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        if decision_code not in RETRACTION_CODES:
            raise ValueError(f"{decision_code!r} is not a retraction code")
        moment = _as_utc(now or datetime.now(UTC))
        with self._connections.borrow() as conn, conn.transaction():
            first = plan_retractions(self._events(conn), touched=touched, gone=gone)
            lock_fact_keys(conn, self.tenant_id, _planned_keys(first))
            written: list[FactEvent] = []
            for assertion in plan_retractions(self._events(conn), touched=touched, gone=gone):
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

    def _enqueue_in_transaction(self, conn: psycopg.Connection, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        event_payload = _event_to_payload(event)
        if event.fact is not None:
            event_payload["fact"] = encode_jsonb(event.fact.to_payload())
        event_payload["evidence_cards"] = [encode_jsonb(card.to_payload()) for card in event.evidence_cards]
        payload = Jsonb(event_payload)
        prior = conn.execute(
            f"SELECT event FROM {self.TABLE} WHERE event_id = %s AND tenant_id = %s FOR UPDATE",
            (event.event_id, self.tenant_id),
        ).fetchone()
        if prior is not None and canonical_json(_event_to_payload(_event_from_payload(prior[0]))) != canonical_json(_event_to_payload(event)):
            raise ValueError(f"materialization event collision for {event.event_id}")
        conn.execute(
            f"SELECT {FACT_MATERIALIZATION_APPEND_FUNCTION}(%s, %s, %s)",
            (event.event_id, self.tenant_id, payload),
        )

    def claim(
        self, *, tenant_id: str, event_id: str | None = None, limit: int = 100,
        now: datetime | None = None,
    ) -> tuple[FactEvent, ...]:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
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
                "ORDER BY created_at, event_id FOR UPDATE SKIP LOCKED LIMIT %s",
                params,
            ).fetchall()
            if not rows:
                return ()
            lease_until = moment + timedelta(seconds=self.lease_seconds)
            events: list[FactEvent] = []
            updates: list[tuple[Any, ...]] = []
            for row_event_id, payload in rows:
                token = uuid4().hex
                updates.append((lease_until, token, moment, row_event_id, self.tenant_id))
                events.append(replace(_event_from_payload(payload), lease_token=token))
            # One batch, not a round trip per row while the FOR UPDATE locks are held (up to 1000).
            with conn.cursor() as cursor:
                cursor.executemany(
                    f"UPDATE {self.TABLE} SET status = 'processing', attempts = attempts + 1, "
                    "lease_until = %s, lease_token = %s, updated_at = %s "
                    "WHERE event_id = %s AND tenant_id = %s",
                    updates,
                )
            return tuple(events)

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._connections.borrow() as conn:
            params: list[Any] = [event_id, self.tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = %s"
                params.append(lease_token)
            result = conn.execute(
                f"UPDATE {self.TABLE} SET status = 'applied', lease_until = NULL, updated_at = clock_timestamp() "
                f"WHERE event_id = %s AND tenant_id = %s{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._connections.borrow() as conn:
            params: list[Any] = [error[:2000], event_id, self.tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = %s"
                params.append(lease_token)
            result = conn.execute(
                f"UPDATE {self.TABLE} SET status = 'failed', lease_until = NULL, last_error = %s, "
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


__all__ = [
    "FACT_LEDGER_TABLE", "InMemoryFactLedger", "InMemoryMaterializationOutbox",
    "PostgresFactLedger", "PostgresMaterializationOutbox", "SQLiteFactLedger",
    "SQLiteMaterializationOutbox",
]
