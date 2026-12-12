"""SQLite fact ledger and local materialization outboxes."""

# SQL interpolates fixed identifiers and clauses. Request values are bound separately.
# ruff: noqa: S608
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from recall.fact_events import FactEvent, _as_utc
from recall.fact_ledger_records import (
    FACT_LEDGER_TABLE,
    LEDGER_COLUMNS,
    _event_from_payload,
    _event_to_payload,
    _parse_time,
    decode_ledger_row,
)
from recall.provenance_controller import InMemoryFactLedger, LedgerApplyResult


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
        # None forces the first write to load the existing tenant history. Thereafter PRAGMA
        # data_version lets this connection notice commits made by other connections without
        # re-reading its own already committed events on every write.
        self._data_version: int | None = None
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

    def _refresh_if_database_changed(self) -> int:
        version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        if self._data_version is None or version != self._data_version:
            self._reload_from_db()
        return version

    def apply_assertion(self, **kwargs: Any) -> LedgerApplyResult:
        if kwargs.get("tenant_id") != self.tenant_id:
            raise ValueError("ledger tenant mismatch")
        with self._sqlite_lock:
            old_events = tuple(self._events)
            old_requests = dict(self._by_request)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                data_version = self._refresh_if_database_changed()
                before = len(self._events)
                result = super().apply_assertion(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
                self._conn.execute("COMMIT")
                self._data_version = data_version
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
                data_version = self._refresh_if_database_changed()
                before = len(self._events)
                event = super().record_decision(**kwargs)
                self._persist_in_transaction(tuple(self._events[before:]))
                self._conn.execute("COMMIT")
                self._data_version = data_version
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
            state = self._state.get(event_id)
            return state[0] if state is not None else None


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
                row = self._conn.execute(
                    "SELECT tenant_id, event FROM recall_fact_materialization_outbox WHERE event_id = ?",
                    (event.event_id,),
                ).fetchone()
                if row is None or row[0] != event.tenant_id or row[1] != payload:
                    raise ValueError(f"materialization event collision for {event.event_id}")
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
