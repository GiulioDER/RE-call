"""SQLite fact ledger and local materialization outboxes."""

# SQL interpolates fixed identifiers and clauses. Request values are bound separately.
# ruff: noqa: S608
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from recall.fact_events import FactEvent, _as_utc
from recall.fact_ledger_records import (
    FACT_LEDGER_TABLE,
    FACT_REDACTIONS_TABLE,
    LEDGER_COLUMNS,
    REDACTION_SESSION_TABLE,
    SQLITE_OUTBOX_TRIGGERS,
    _event_from_payload,
    _event_to_payload,
    _is_stored_event,
    decode_ledger_row,
    queued_json,
    refuse_erased_event,
    sqlite_ledger_event,
)
from recall.lite.store_schema import _BUSY_TIMEOUT_S
from recall.provenance_controller import (
    MAX_OUTBOX_ERROR_CHARS,
    InMemoryFactLedger,
    LedgerApplyResult,
)
from recall.provenance_ledger import check_claim_limit
from recall.types import AtomicFact, parse_iso_time


#: The SQLite stand-in for PostgreSQL's transaction-local `recall.redaction` setting (migration
#: 0029): a row exists only inside the transaction `recall.fact_redaction` erases values in, so no
#: other connection ever sees one. A main-schema table, because SQLite refuses a trigger in the
#: main schema that reads a TEMP table ("cannot reference objects in database temp").
SQLITE_REDACTION_SESSION_DDL = f"""
CREATE TABLE IF NOT EXISTS {REDACTION_SESSION_TABLE} (redaction_id TEXT NOT NULL);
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
WHEN NOT EXISTS (SELECT 1 FROM {REDACTION_SESSION_TABLE})
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_redaction_shape BEFORE UPDATE ON {FACT_LEDGER_TABLE}
WHEN EXISTS (SELECT 1 FROM {REDACTION_SESSION_TABLE}) AND NOT (
    NEW.tenant_id IS OLD.tenant_id AND NEW.generation_id IS OLD.generation_id
    AND NEW.event_type IS OLD.event_type AND NEW.writer IS OLD.writer
    AND NEW.decision_code IS OLD.decision_code AND NEW.policy_version IS OLD.policy_version
    AND NEW.controller_version IS OLD.controller_version AND NEW.created_at IS OLD.created_at
    AND NEW.event_id GLOB 'evt_*' AND length(NEW.request_id) > 0
    AND (NEW.fact IS OLD.fact OR (
        OLD.fact IS NOT NULL
        AND json_type(NEW.fact, '$.redacted') IS 'true'
        AND json_extract(NEW.fact, '$.redaction_id') IS (SELECT max(redaction_id) FROM {REDACTION_SESSION_TABLE})
        AND json_extract(NEW.fact, '$.fact_id') IS NEW.fact_id
        AND (SELECT count(*) FROM json_each(NEW.fact) WHERE key IN ('fact_id', 'redacted', 'redaction_id')) = 3
        AND (SELECT count(DISTINCT key) FROM json_each(NEW.fact)) = (SELECT count(*) FROM json_each(NEW.fact))
        AND (SELECT count(*) FROM json_each(NEW.fact)) IN (3, 3 + (
            SELECT count(*) FROM json_each(OLD.fact)
            WHERE key IN ('valid_from', 'valid_until') AND value IS NOT NULL))
        AND NOT EXISTS (
            SELECT 1 FROM json_each(NEW.fact) AS kept
            WHERE kept.key NOT IN ('fact_id', 'redacted', 'redaction_id')
              AND (kept.value IS NULL OR kept.value IS NOT CASE kept.key
                  WHEN 'valid_from' THEN json_extract(OLD.fact, '$.valid_from')
                  WHEN 'valid_until' THEN json_extract(OLD.fact, '$.valid_until') END))))
    AND (NEW.fact_id IS OLD.fact_id OR NEW.fact IS NOT OLD.fact)
    AND json_array_length(NEW.evidence_cards) = json_array_length(OLD.evidence_cards)
    AND json_array_length(NEW.supersedes_fact_ids) = json_array_length(OLD.supersedes_fact_ids)
    AND NOT EXISTS (
        SELECT 1 FROM json_each(NEW.evidence_cards) AS n JOIN json_each(OLD.evidence_cards) AS o ON n.key = o.key
        WHERE n.value IS NOT o.value AND NOT (
            json_type(n.value, '$.redacted') IS 'true'
            AND json_extract(n.value, '$.redaction_id') IS (SELECT max(redaction_id) FROM {REDACTION_SESSION_TABLE})
            AND json_extract(n.value, '$.tenant_id') IS json_extract(o.value, '$.tenant_id')
            AND json_extract(n.value, '$.generation_id') IS json_extract(o.value, '$.generation_id')
            AND json_extract(n.value, '$.source') IS json_extract(o.value, '$.source')
            AND (SELECT count(*) FROM json_each(n.value)) = 6))
)
BEGIN SELECT RAISE(ABORT, 'recall fact ledger redaction may change only what it erases'); END;
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_no_delete BEFORE DELETE ON {FACT_LEDGER_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
"""

# REPLACE deletes the row it conflicts with and fires no DELETE trigger, so this one refuses the insert
# on each key it can conflict on. SQLite gives NEW.rowid as -1 when the insert names none, so -1 is not
# checked, and a row stored at exactly -1 can be replaced by an insert that names it.
# Each append runs it in its own transaction, not the open: an older file lacks it, and adding it needs
# the write lock, which a file only being read may not give.
SQLITE_FACT_LEDGER_NO_REPLACE_DDL = f"""
CREATE TRIGGER IF NOT EXISTS recall_fact_ledger_no_replace BEFORE INSERT ON {FACT_LEDGER_TABLE}
WHEN EXISTS (SELECT 1 FROM {FACT_LEDGER_TABLE} WHERE event_id = NEW.event_id)
    OR EXISTS (SELECT 1 FROM {FACT_LEDGER_TABLE} WHERE tenant_id = NEW.tenant_id AND request_id = NEW.request_id)
    OR (NEW.rowid <> -1 AND EXISTS (SELECT 1 FROM {FACT_LEDGER_TABLE} WHERE rowid = NEW.rowid))
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
"""

#: The ledger's update triggers, by name: an old file's unconditional `no_update` is replaced by
#: these (`recall.lite.facts`), and a table rebuild drops them with the table's other triggers.
SQLITE_FACT_LEDGER_TRIGGERS = (
    "recall_fact_ledger_no_update", "recall_fact_ledger_redaction_shape", "recall_fact_ledger_no_delete",
)


def _by_instant(events: Iterable[FactEvent]) -> list[FactEvent]:
    """`events` in time order. SQLite stores `created_at` as ISO text with the writer's offset, so
    its `ORDER BY created_at` sorts the text: 14:00+02:00 (12:00 UTC) came after 13:00+00:00
    (CCA NUM-001, owner decision 2026-11-18). PostgreSQL's timestamptz already sorts by instant."""
    return sorted(events, key=lambda event: (_as_utc(event.created_at), event.event_id))


def connect_fact_file(path: str) -> sqlite3.Connection:
    """An autocommit connection that waits for another writer as long as the lite store, which can be the same file."""
    return sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=_BUSY_TIMEOUT_S)


@contextmanager
def _immediate_transaction(
    conn: sqlite3.Connection, restore: Callable[[], None] = lambda: None
) -> Iterator[None]:
    """One `BEGIN IMMEDIATE` transaction: any exception, an interrupt included, undoes it.

    On a connection already in a transaction, BEGIN is refused and that transaction is left alone.
    """
    outer = conn.in_transaction
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield
        conn.execute("COMMIT")
    except BaseException:  # BROAD-CATCH: fail-closed
        # Restored first, and ROLLBACK only while a transaction is open: after SQLITE_FULL
        # or an I/O error SQLite has already rolled back, and a bare ROLLBACK raised "no
        # transaction is active", masking the error and leaving unpersisted events served.
        restore()
        if conn.in_transaction and not outer:
            conn.execute("ROLLBACK")
        raise


class SQLiteFactLedger(InMemoryFactLedger):
    """Durable local adapter that preserves the controller's in-memory semantics.

    `current` and `events` answer from the snapshot this handle loaded, which a completed write of
    this handle refreshes when the file changed. `request_event` and `conflict_history` answer from
    the file. To see in `current` and `events` what another handle committed, open a new ledger.
    """

    def __init__(self, path: str, *, tenant_id: str) -> None:
        if not path or not tenant_id:
            raise ValueError("path and tenant_id must be non-empty")
        super().__init__()
        self.path = path
        self.tenant_id = tenant_id
        self._sqlite_lock = threading.RLock()
        self._conn = connect_fact_file(path)
        self._conn.executescript(SQLITE_FACT_LEDGER_DDL)
        self._reload_from_db()
        # That load ran outside a transaction, so a redaction may have committed between its reads.
        # None forces the first write to load the existing tenant history. Thereafter PRAGMA
        # data_version lets this connection notice commits made by other connections without
        # re-reading its own already committed events on every write.
        self._data_version: int | None = None
        self._loaded_redaction: int | None = None

    def _persist_in_transaction(self, events: tuple[FactEvent, ...]) -> None:
        for event in events:
            self._conn.execute(SQLITE_FACT_LEDGER_NO_REPLACE_DDL)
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

    def _read_events(self) -> list[FactEvent]:
        """The tenant's events as the file holds them now, in time order."""
        rows = self._conn.execute(
            f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ? ORDER BY created_at, event_id",
            (self.tenant_id,),
        ).fetchall()
        return _by_instant(decode_ledger_row(row) for row in rows)

    def _latest_redaction(self) -> int:
        """The file's newest redaction, of any tenant; 0 when it never had one."""
        if not self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (FACT_REDACTIONS_TABLE,)
        ).fetchone():
            return 0
        return int(self._conn.execute(f"SELECT coalesce(max(rowid), 0) FROM {FACT_REDACTIONS_TABLE}").fetchone()[0])

    def _events_are_current(self) -> bool:
        """Whether `_events` is what the file holds.

        A commit to any table of the file moves `data_version`. The ledger's triggers let its rows
        change only by an append, which the count shows, or by a redaction, which records itself.
        Neither number ever falls, so a commit between the two reads cannot make stale events match.
        """
        if self._database_version() == self._data_version:
            return True
        held = self._conn.execute(
            f"SELECT count(*) FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ?", (self.tenant_id,)
        ).fetchone()[0]
        return held == len(self._events) and self._latest_redaction() == self._loaded_redaction

    def _reload_from_db(self) -> None:
        self._events[:] = self._read_events()
        self._loaded_redaction = self._latest_redaction()
        self._by_request.clear()
        self._by_request.update({(event.tenant_id, event.request_id): event for event in self._events})

    def _database_version(self) -> int:
        return int(self._conn.execute("PRAGMA data_version").fetchone()[0])

    def _refresh_if_database_changed(self) -> int:
        if not self._events_are_current():
            self._reload_from_db()
        return self._database_version()

    def _restore_point(self) -> Callable[[], None]:
        """Return what puts the events served now back after a failed write."""
        old_events = tuple(self._events)
        old_requests = dict(self._by_request)
        old_redaction = self._loaded_redaction

        def restore() -> None:
            self._events[:] = old_events
            self._by_request.clear()
            self._by_request.update(old_requests)
            self._loaded_redaction = old_redaction
            # An interrupt can arrive after COMMIT, and `data_version` does not show this
            # connection its own commit: the next write must read the file again.
            self._data_version = None

        return restore

    def apply_assertion(self, **kwargs: Any) -> LedgerApplyResult:
        if kwargs.get("tenant_id") != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            with _immediate_transaction(self._conn, self._restore_point()):
                data_version = self._refresh_if_database_changed()
                before = len(self._events)
                result = super().apply_assertion(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
            self._data_version = data_version
            return result

    def record_decision(self, **kwargs: Any) -> FactEvent:
        if kwargs.get("tenant_id") != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            with _immediate_transaction(self._conn, self._restore_point()):
                data_version = self._refresh_if_database_changed()
                before = len(self._events)
                event = super().record_decision(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
            self._data_version = data_version
            return event

    def current(self, **kwargs: Any) -> tuple[FactEvent, ...]:
        with self._sqlite_lock:
            return super().current(**kwargs)

    @property
    def events(self) -> tuple[FactEvent, ...]:
        with self._sqlite_lock:
            return super().events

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

    def conflict_history(self, *, tenant_id: str, fact: AtomicFact) -> tuple[FactEvent, ...]:
        """The tenant's events as the file holds them now, which `apply_assertion` judges on.

        Every key's, as `PostgresFactLedger.conflict_history` answers without its materialized
        tables: this ledger keeps none. `current` and `events` stay the loaded snapshot.
        """
        del fact
        if tenant_id != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            if self._events_are_current():
                return tuple(self._events)
            return tuple(self._read_events())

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
        check_claim_limit(limit)
        moment = _as_utc(now or datetime.now(UTC)).astimezone(UTC)
        with self._lock:
            selected: list[FactEvent] = []
            # `sorted` is stable, so equally attempted events keep their enqueue order.
            for key, event in sorted(self._events.items(), key=lambda item: self._state[item[0]][1]):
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
            self._lease_tokens.pop(event_id, None)

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        with self._lock:
            event = self._events.get(event_id)
            if event is None or event.tenant_id != tenant_id:
                raise KeyError(event_id)
            if lease_token is not None and self._lease_tokens.get(event_id) != lease_token:
                raise ValueError("outbox lease lost")
            _status, attempts, _lease, _old_error = self._state[event_id]
            self._state[event_id] = ("failed", attempts, None, error[:MAX_OUTBOX_ERROR_CHARS])
            self._lease_tokens.pop(event_id, None)

    def status(self, event_id: str) -> str | None:
        with self._lock:
            state = self._state.get(event_id)
            return state[0] if state is not None else None

    def leased_event(self, event_id: str, lease_token: str) -> FactEvent | None:
        with self._lock:
            if self._lease_tokens.get(event_id) != lease_token:
                return None
            return replace(self._events[event_id], lease_token=lease_token)


class SQLiteMaterializationOutbox:
    """Durable local materialization queue with immutable event snapshots."""

    #: What an erase writes as the error of an event in delivery (`recall.fact_redaction`). The
    #: materializer may still hold what was erased, so `mark_failed` keeps this in place of its error.
    #: A delivery that succeeds removes it, and so does the next claim, which reads the redacted event.
    ERASED_IN_DELIVERY = "error withheld: facts were erased while this event was being delivered"

    def __init__(self, path: str, *, tenant_id: str, lease_seconds: int = 300) -> None:
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be positive")
        if not path or not tenant_id:
            raise ValueError("path and tenant_id must be non-empty")
        self.path = path
        self.tenant_id = tenant_id
        self.lease_seconds = lease_seconds
        self._lock = threading.RLock()
        self._conn = connect_fact_file(path)
        # A delivery update can move a row, and an erase zeroes only the copy it deletes.
        self._conn.execute("PRAGMA secure_delete = ON")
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

    def _refuse_erased_event(self, event: FactEvent) -> None:
        """`refuse_erased_event`, when the ledger shares this file and the tenant had a redaction."""
        tables = self._conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
            (FACT_LEDGER_TABLE, FACT_REDACTIONS_TABLE),
        ).fetchone()[0]
        if tables == 2 and self._conn.execute(
            f"SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE tenant_id = ? LIMIT 1", (self.tenant_id,)
        ).fetchone():
            refuse_erased_event(sqlite_ledger_event(self._conn, self.tenant_id, event.event_id), event)

    def enqueue(self, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        now = _as_utc(event.created_at).isoformat()
        payload = queued_json(event)
        with self._lock, _immediate_transaction(self._conn):
            # Not at the open: an older file needs the write lock for them, which a reader may not get.
            for statement in (SQLITE_REDACTION_SESSION_DDL, *SQLITE_OUTBOX_TRIGGERS):
                self._conn.execute(statement)
            self._conn.execute(
                "INSERT INTO recall_fact_materialization_outbox "
                "(event_id, tenant_id, event, status, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?) "
                "ON CONFLICT(event_id) DO NOTHING",
                (event.event_id, event.tenant_id, payload, now, now),
            )
            row = self._conn.execute(
                "SELECT tenant_id, event FROM recall_fact_materialization_outbox WHERE event_id = ?",
                (event.event_id,),
            ).fetchone()
            if row is None or row[0] != event.tenant_id or not _is_stored_event(json.loads(row[1]), event):
                raise ValueError(f"materialization event collision for {event.event_id}")
            self._refuse_erased_event(event)

    def status(self, event_id: str) -> str | None:
        """Read delivery state from SQLite, including changes made by another worker."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM recall_fact_materialization_outbox "
                "WHERE event_id = ? AND tenant_id = ?", (event_id, self.tenant_id),
            ).fetchone()
        return str(row[0]) if row else None

    def leased_event(self, event_id: str, lease_token: str) -> FactEvent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT event FROM recall_fact_materialization_outbox "
                "WHERE event_id = ? AND tenant_id = ? AND lease_token = ?",
                (event_id, self.tenant_id, lease_token),
            ).fetchone()
        return replace(_event_from_payload(json.loads(row[0])), lease_token=lease_token) if row else None

    def claim(self, **kwargs: Any) -> tuple[FactEvent, ...]:
        with self._lock:
            tenant_id = kwargs.get("tenant_id")
            event_id = kwargs.get("event_id")
            limit = kwargs.get("limit", 100)
            if tenant_id != self.tenant_id:
                raise ValueError("outbox tenant mismatch")
            check_claim_limit(limit)
            with _immediate_transaction(self._conn):
                moment = _as_utc(kwargs.get("now") or datetime.now(UTC)).astimezone(UTC)
                params: list[Any] = [self.tenant_id]
                where = "tenant_id = ? AND status IN ('pending', 'failed', 'processing')"
                if event_id is not None:
                    where += " AND event_id = ?"
                    params.append(event_id)
                # Existing rows may hold any UTC offset. Compare and order parsed instants, including
                # microseconds, rather than ISO text or SQLite's millisecond date functions.
                rows = self._conn.execute(
                    "SELECT event_id, status, lease_until, attempts, created_at FROM "
                    "recall_fact_materialization_outbox WHERE " + where,
                    params,
                ).fetchall()
                due = [
                    row for row in rows
                    if row[1] != "processing" or ((expiry := parse_iso_time(row[2])) is not None and expiry <= moment)
                ]
                due.sort(key=lambda row: (row[3], parse_iso_time(row[4]), row[0]))
                lease_until = moment + timedelta(seconds=self.lease_seconds)
                events: list[FactEvent] = []
                for row_event_id, *_ in due[:limit]:
                    token = uuid4().hex
                    updated = self._conn.execute(
                        "UPDATE recall_fact_materialization_outbox SET status = 'processing', "
                        "attempts = attempts + 1, lease_until = ?, lease_token = ?, updated_at = ?, "
                        "last_error = NULLIF(last_error, ?) WHERE event_id = ? AND tenant_id = ?",
                        (
                            lease_until.isoformat(), token, moment.isoformat(), self.ERASED_IN_DELIVERY,
                            row_event_id, self.tenant_id,
                        ),
                    )
                    if updated.rowcount != 1:
                        continue
                    payload = self._conn.execute(
                        "SELECT event FROM recall_fact_materialization_outbox WHERE event_id = ?", (row_event_id,),
                    ).fetchone()[0]
                    events.append(replace(_event_from_payload(json.loads(payload)), lease_token=token))
            return tuple(events)

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._lock:
            params: list[Any] = [datetime.now(UTC).isoformat(), self.ERASED_IN_DELIVERY, event_id, self.tenant_id]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = ?"
                params.append(lease_token)
            result = self._conn.execute(
                "UPDATE recall_fact_materialization_outbox SET status = 'applied', lease_until = NULL, "
                "lease_token = NULL, updated_at = ?, last_error = NULLIF(last_error, ?) "
                f"WHERE event_id = ? AND tenant_id = ?{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None:
        if tenant_id != self.tenant_id:
            raise ValueError("outbox tenant mismatch")
        with self._lock:
            params: list[Any] = [
                self.ERASED_IN_DELIVERY, error[:MAX_OUTBOX_ERROR_CHARS], datetime.now(UTC).isoformat(),
                event_id, self.tenant_id,
            ]
            lease_clause = ""
            if lease_token is not None:
                lease_clause = " AND lease_token = ?"
                params.append(lease_token)
            result = self._conn.execute(
                "UPDATE recall_fact_materialization_outbox SET status = 'failed', "
                "last_error = CASE WHEN last_error = ? THEN last_error ELSE ? END, lease_until = NULL, "
                f"lease_token = NULL, updated_at = ? WHERE event_id = ? AND tenant_id = ?{lease_clause}",
                params,
            )
            if result.rowcount != 1:
                raise ValueError("outbox lease lost")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteMaterializationOutbox":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


REASONS = frozenset({"forget", "tenant_erase"})
#: The lite file's redaction record, PostgreSQL's `recall_fact_redactions` (migration 0029).
SQLITE_FACT_REDACTIONS_DDL = f"""
CREATE TABLE IF NOT EXISTS {FACT_REDACTIONS_TABLE} (
    redaction_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ({', '.join(f"'{reason}'" for reason in sorted(REASONS))})),
    writer TEXT NOT NULL,
    facts_redacted INTEGER NOT NULL,
    events_rewritten INTEGER NOT NULL,
    cards_redacted INTEGER NOT NULL,
    receipts_deleted INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_update BEFORE UPDATE ON {FACT_REDACTIONS_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_delete BEFORE DELETE ON {FACT_REDACTIONS_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
"""
#: Run by each insert, as the ledger's is (`recall.fact_ledger_local.SQLITE_FACT_LEDGER_NO_REPLACE_DDL`).
SQLITE_FACT_REDACTIONS_NO_REPLACE_DDL = f"""
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_replace BEFORE INSERT ON {FACT_REDACTIONS_TABLE}
WHEN EXISTS (SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE redaction_id = NEW.redaction_id)
    OR (NEW.rowid <> -1 AND EXISTS (SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE rowid = NEW.rowid))
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
"""
