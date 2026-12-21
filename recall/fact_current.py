"""Current facts, materialized: which assertions of the fact ledger are in force, and when.

`project_current` answers a read by decoding the tenant's whole event history and resolving
supersession over it, and `ProvenanceController.apply_fact` resolved it twice more for its conflict
check. This module keeps the answer beside the ledger as derived state instead: one row per
effective interval of each applied assertion that no retraction or withdrawal takes back, its own
window less the windows of the successors that hide it (`FactSupersession.in_force`), so a read at
any instant is a range lookup and a write's conflict check reads one conflict key's history rather
than the tenant's.

Three tables, on PostgreSQL (migration 0030) and in a lite file alike:

- `recall_fact_current_events`: every ledger event the tables reflect, filed under the conflict
  key it bears on, with `live` set on an assertion no retraction or withdrawal takes back. Ids and
  hashes only: no table here holds a fact value, so the ledger stays the one place a value lives.
- `recall_fact_current`: the effective intervals, indexed on `(tenant_id, conflict_key,
  valid_from, valid_until)` for a key's history and, from migration 0041 on, on `(tenant_id,
  valid_until, valid_from, event_id, fact_id)` for a read at an instant, which skips what closed
  before it. A correction for 2020 to 2022 splits an open-ended fact into two rows.
- `recall_fact_current_state`: per tenant, `replay` when the tables may not answer (an event names
  a fact of another conflict key, or a fact the ledger never recorded; no write path does either).

**Derived, and exact or silent.** A conflict key's rows are recomputed from that key's ledger
events with the ledger's own functions (`fact_supersession`, `retracted_keys`, `applications`),
which read nothing outside the key, so the tables can always be rebuilt from the immutable ledger
(`rebuild_tables`). A read uses them only when, in one snapshot, they file every event the ledger
holds for the tenant and every id they name resolves there (`current_view`, `key_history`);
otherwise it replays the ledger, which is the definition the tables must equal. `project_key`
cuts every interval to the instants from `_EARLIEST` up to, not including, `_LATEST`, so a read at
any other instant replays too. That is chosen over failing closed because a replay can never
answer differently, while a lag is routine: an older build writing the same database feeds nothing.
A read does not notice rows an older build filed by another rule; `verify` reports them and
`rebuild` replaces them.

The ledgers materialize each event in the transaction that appends it, in a savepoint, so a
failure here never fails an append; the tables then lag and reads replay until
`PostgresCurrentFacts.reconcile` or `SQLiteCurrentFacts.reconcile` (`recall provenance rebuild
--reconcile`) or `rebuild` catches them up. `MaterializationRecovery.reconcile` does it as well,
but only through an outbox dedicated to these tables: a row already acknowledged for another
materializer is not delivered again, so its event would stay unfiled.
"""
# The SQL identifiers in this module are fixed module constants; values are bound parameters.
# ruff: noqa: S608
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import psycopg

from recall.fact_current_replay import (
    DerivedTables,
    EventRow,
    FiledRow,
    HeldFact,
    KeyProjection,
    NamedKey,
    StoredInterval,
    Verification,
    derive_tables,
    file_events,
    project_key,
    resolve_key,
)
from recall.fact_ledger_records import (
    CREATED_AT_COLUMN,
    FACT_LEDGER_TABLE,
    LEDGER_COLUMNS,
    _event_from_row,
    decode_ledger_row,
)
from recall.fact_ledger_local import _immediate_transaction
from recall.fact_pg import (
    TenantConnections,
    connect_tenant,
    fact_current_lock,
    lock_fact_keys,
    wait_for_xact_lock,
)
from recall.fact_projection import _EARLIEST, _LATEST
from recall.observability import get_logger
from recall.provenance_controller import (
    FactEvent,
    ServedSources,
    _as_utc,
    absent_fact_ids,
    asserts_fact,
    fact_conflict_key,
)
from recall.types import AtomicFact, is_redaction_marker

CURRENT_TABLE = "recall_fact_current"
CURRENT_EVENTS_TABLE = "recall_fact_current_events"
CURRENT_STATE_TABLE = "recall_fact_current_state"
#: The limit on each statement of a whole-tenant rebuild of the tables: `PostgresCurrentFacts`' and
#: that of a redaction, which runs the same rebuild (`recall.fact_redaction.PostgresFactRedactor`).
REBUILD_STATEMENT_TIMEOUT_MS = 60000
#: Every event type the tables file. A refusal or an abstention changes no interval, but it is
#: part of its key's history (`ordered_after` reads it), so a key's history from the tables must
#: hold it, and the ledger's event count is only matched when every event is filed.
MATERIALIZED_EVENT_TYPES = frozenset(
    {"asserted", "superseded", "rejected", "abstained", "retracted", "withdrawn"}
)
#: The types whose filing cannot change a key's intervals or its `live` flags.
_INERT = frozenset({"rejected", "abstained"})
_log = get_logger("fact_current")

SQLITE_FACT_CURRENT_DDL = f"""
CREATE TABLE IF NOT EXISTS {CURRENT_EVENTS_TABLE} (
    tenant_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    conflict_key TEXT,
    fact_id TEXT,
    event_type TEXT NOT NULL,
    live INTEGER NOT NULL DEFAULT 0 CHECK (live IN (0, 1)),
    PRIMARY KEY (tenant_id, event_id)
);
CREATE INDEX IF NOT EXISTS recall_fact_current_events_key_idx
    ON {CURRENT_EVENTS_TABLE} (tenant_id, conflict_key);
CREATE INDEX IF NOT EXISTS recall_fact_current_events_fact_idx
    ON {CURRENT_EVENTS_TABLE} (tenant_id, fact_id);
CREATE TABLE IF NOT EXISTS {CURRENT_TABLE} (
    tenant_id TEXT NOT NULL,
    conflict_key TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_until TEXT NOT NULL,
    event_id TEXT NOT NULL,
    fact_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, event_id, valid_from),
    CHECK (valid_from < valid_until)
);
CREATE INDEX IF NOT EXISTS recall_fact_current_window_idx
    ON {CURRENT_TABLE} (tenant_id, conflict_key, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS recall_fact_current_instant_idx
    ON {CURRENT_TABLE} (tenant_id, valid_until, valid_from, event_id, fact_id);
CREATE TABLE IF NOT EXISTS {CURRENT_STATE_TABLE} (
    tenant_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('table', 'replay')),
    reason TEXT,
    updated_at TEXT NOT NULL
);
-- A lite file's ledger is the store's own: indexing it here blocks only the one local writer.
-- PostgreSQL builds the same index CONCURRENTLY in its own migration, 0031.
CREATE INDEX IF NOT EXISTS recall_fact_ledger_order_idx
    ON {FACT_LEDGER_TABLE} (tenant_id, created_at, event_id);
"""

def _payload_key(payload: object) -> str | None:
    """The conflict key of a stored fact payload; None for a redaction marker, which holds no value."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, Mapping) or is_redaction_marker(payload):
        return None
    return fact_conflict_key(AtomicFact.from_payload(payload))


@dataclass(frozen=True)
class CurrentView:
    """A read the tables answered: `project_current`'s answer, and the events `live_sources` needs."""

    current: tuple[FactEvent, ...]
    #: Every live assertion of each fact in force at the instant, in ledger order.
    support: tuple[FactEvent, ...]


class Tables(Protocol):
    """The tables of one tenant on one connection; `PostgresTables` and `SQLiteTables`."""

    tenant_id: str

    def counts(self) -> tuple[int, int, str | None]:
        """The ledger's event count, the filed event count, and the tenant's mode."""
        ...

    def events(self, event_ids: Sequence[str] | None) -> list[FactEvent]:
        """Ledger events by id (all of the tenant's when None), in ledger order."""
        ...

    def key_events(self, key: str) -> list[FactEvent] | None:
        """The ledger events filed under `key`, in ledger order; None when one is not in the ledger."""
        ...

    def key_histories(self, keys: Sequence[str]) -> dict[str, list[FactEvent]] | None:
        """`key_events` of each of the distinct `keys`; None when it is None for one of them."""
        ...

    def filed(self, event_ids: Sequence[str]) -> set[str]: ...

    def held_facts(self, fact_ids: Sequence[str]) -> dict[str, HeldFact | None]:
        """What the tenant's ledger holds of each of the distinct `fact_ids`, whatever is filed."""
        ...

    def file(self, rows: Sequence[FiledRow]) -> None:
        """Record `(event_id, conflict_key, fact_id, event_type, live)` rows, skipping filed ones."""
        ...

    def add_intervals(self, projections: Mapping[str, KeyProjection]) -> None:
        """Insert every interval of `projections`, by conflict key; none of the keys may hold any."""
        ...

    def write_keys(self, projections: Mapping[str, KeyProjection]) -> None:
        """Replace the intervals and the `live` flags of each key of `projections`; their events are filed."""
        ...

    def set_replay(self, reason: str) -> None: ...

    def intervals_at(self, moment: datetime) -> list[tuple[str, str]] | None:
        """`(event_id, fact_id)` of the intervals holding `moment`, in ledger order; None when one
        names an event the ledger does not hold."""
        ...

    def support_ids(self, fact_ids: Sequence[str]) -> list[str]: ...

    def unfiled(self, *, limit: int | None = None) -> list[str]:
        """The ids of the tenant's ledger events the tables do not file, in ledger order."""
        ...

    def stored(self) -> tuple[set[FiledRow], set[StoredInterval], str | None]:
        """Every row the tables hold for the tenant, as `derive_tables` would write it, and the mode."""
        ...

    def clear(self) -> None: ...

    def lock_keys(self, keys: Sequence[str]) -> None: ...

    def lock_tenant(self, *, exclusive: bool) -> None: ...


def _tables_answer(ledger_events: int, filed_events: int, mode: str | None) -> bool:
    """Whether reads use the tables, given what `Tables.counts` answers."""
    return ledger_events == filed_events and mode != "replay"


def usable(tables: Tables) -> bool:
    """Whether the tables file every ledger event of the tenant and may answer for it.

    Filing only ever copies an id the ledger holds, so equal counts are equal sets; ids the
    ledger stopped holding (a redaction that rewrote them without a rebuild) are caught where
    they are read (`intervals_at`, `key_events`, `current_view`).
    """
    return _tables_answer(*tables.counts())


def current_view(tables: Tables, now: datetime, served: ServedSources | None) -> CurrentView | None:
    """`project_current(events, now, served)` from the tables, or None when they cannot answer.

    Of each fact's assertions in force at `now`, the first in ledger order is listed, as
    `project_current` lists it; a fact none of whose live assertions has a card the store serves
    is left out (`absent_fact_ids` over `_absence_history`).
    """
    if not _EARLIEST <= _as_utc(now) < _LATEST:
        # The tables store an absent end as the first or last instant of the UTC years 1 to 9999:
        # from the last one on, or before the first, only a replay tells it from an explicit end.
        return None
    if not usable(tables):
        return None
    rows = tables.intervals_at(now)
    if rows is None:
        return None
    first: dict[str, str] = {}
    for event_id, fact_id in rows:
        first.setdefault(fact_id, event_id)
    ids = list(dict.fromkeys(tables.support_ids(list(first))))
    support = tables.events(ids)
    if len(support) != len(ids) or not set(first.values()) <= {event.event_id for event in support}:
        return None
    listed = set(first.values())
    history = support if served is None else _absence_history(tables, support, listed)
    if history is None:
        return None
    absent = absent_fact_ids(history, served, now)
    return CurrentView(
        tuple(event for event in support if event.event_id in listed and event.fact_id not in absent),
        tuple(support),
    )


def _absence_history(
    tables: Tables, support: Sequence[FactEvent], listed: set[str]
) -> list[FactEvent] | None:
    """The events `absent_fact_ids` must read for the listed facts, or None when one is missing.

    It counts only the cards of assertions still in force, and what retired an earlier assertion
    of a fact is another event of its conflict key, which `support` does not hold. So a fact with
    more than its one listed assertion live is judged on its key's whole history.
    """
    keys = {event.fact_id: fact_conflict_key(event.fact)
            for event in support if event.event_id in listed and event.fact is not None}
    restated = {keys[event.fact_id] for event in support
                if event.fact_id in keys and (event.event_id not in listed or not asserts_fact(event))}
    history = [event for event in support if keys.get(event.fact_id) not in restated]
    if restated:
        histories = tables.key_histories(sorted(restated))
        if histories is None:
            return None
        for events in histories.values():
            history.extend(events)
    return history


def key_history(tables: Tables, fact: AtomicFact) -> list[FactEvent] | None:
    """The history of `fact`'s conflict key, or None when the tables cannot answer.

    What a write's conflict check reads (`assertion_is_duplicate`, `unresolved_conflicts`,
    `ordered_after`): each reads only events of the claim's key, so their answers over this
    history are their answers over the tenant's.
    """
    if not usable(tables):
        return None
    return tables.key_events(fact_conflict_key(fact))


def _recomputed_keys(rows: Sequence[EventRow]) -> set[str]:
    """The conflict keys whose intervals filing `rows` may change."""
    return {key for _event_id, key, _fact_id, event_type in rows if key is not None and event_type not in _INERT}


def _ledger_keys(tables: Tables, events: Sequence[FactEvent]) -> NamedKey:
    """`resolve_key` over the ledger, for the facts `events` name and those they lead to, read in bulk.

    The answer depends on the ledger alone, so an event is filed under the key a rebuild files it
    under whatever was filed before it. A fact id that was not read raises `KeyError`.
    """
    named: set[str] = set()

    def collect(fact_id: str) -> tuple[bool, str | None]:
        named.add(fact_id)
        return True, None

    file_events(events, collect)
    held: dict[str, HeldFact | None] = {}
    while named:
        found = tables.held_facts(sorted(named))
        held.update(found)
        named = {below for fact in found.values() if fact is not None for below in fact[1]} - held.keys()
    return lambda fact_id: resolve_key(fact_id, held.__getitem__)


def materialize_events(tables: Tables, event_ids: Sequence[str]) -> None:
    """File the ledger events `event_ids` and recompute every key they bear on. Idempotent.

    Each event is read from the ledger, never taken from a caller or an outbox snapshot, so the
    tables can only reflect what the ledger holds. Key locks are taken before the tenant's shared
    lock, the order every writer uses, so a rebuild (exclusive) can never deadlock against them.
    """
    filed = tables.filed(event_ids)
    wanted = [event_id for event_id in dict.fromkeys(event_ids) if event_id not in filed]
    if not wanted:
        return
    events = tables.events(wanted)
    if len(events) != len(wanted):
        # A count, not the ids: an erasure may have replaced them, and an id from before it hashes the
        # erased value. This text reaches the log.
        raise LookupError(f"{len(wanted) - len(events)} of these events are not in the ledger")
    rows, _reasons = file_events(events, _ledger_keys(tables, events))
    locked = _recomputed_keys(rows)
    tables.lock_keys(sorted(locked))
    tables.lock_tenant(exclusive=False)
    # Decide again under the locks: a redaction committed since the first read has rewritten ids that
    # hash the erased value, here or in the facts these events name, and what that read gave may hold
    # the old ones. The first read only says which keys to lock.
    events = tables.events(wanted)
    rows, reasons = file_events(events, _ledger_keys(tables, events))
    affected = _recomputed_keys(rows)
    if len(events) != len(wanted) or not affected <= locked:
        raise LookupError("events were rewritten while they were materialized; reconcile again")
    tables.file([(*row, False) for row in rows])
    if affected:
        histories = tables.key_histories(sorted(affected))
        if histories is None:
            raise LookupError("a conflict key of these events files an event the ledger does not hold")
        tables.write_keys({key: project_key(history) for key, history in histories.items()})
    if reasons:
        tables.set_replay(reasons[0])


def rebuild_tables(tables: Tables, *, check_freshness: bool = False) -> None:
    """Rebuild from the whole ledger, or verify its erased projection, under the exclusive tenant lock."""
    tables.lock_tenant(exclusive=True)
    derived = None
    if check_freshness:
        filed, intervals, mode = tables.stored()
        if not intervals and mode is None:
            derived = derive_tables(tables.events(None))
            if not derived.reasons and not derived.intervals() and filed == set(derived.filed().values()):
                return
    tables.clear()
    if derived is None:
        derived = derive_tables(tables.events(None))
    tables.file(tuple(derived.filed().values()))
    tables.add_intervals(derived.projections)
    if derived.reasons:
        tables.set_replay(derived.reasons[0])



def verify_tables(tables: Tables) -> Verification:
    """Compare every row the tables hold with what the tenant's ledger derives now. Reads only.

    Run it in one snapshot: an append between the two reads would show as a difference.
    """
    derived = derive_tables(tables.events(None))
    expected = derived.filed()
    filed, stored_intervals, mode = tables.stored()
    have = {row[0]: row for row in filed}
    wanted = derived.intervals()
    return Verification(
        tenant_id=tables.tenant_id,
        events_missing=tuple(event_id for event_id in expected if event_id not in have),
        events_changed=tuple(
            event_id for event_id, row in expected.items() if event_id in have and have[event_id] != row
        ),
        events_extra=tuple(event_id for event_id in have if event_id not in expected),
        intervals_missing=tuple(interval[0] for interval in wanted - stored_intervals),
        intervals_extra=tuple(interval[0] for interval in stored_intervals - wanted),
        mode_stored=mode or "table",
        mode_derived="replay" if derived.reasons else "table",
    )


def reconcile_tables(tables: Tables, *, limit: int | None = None) -> int:
    """Materialize the tenant's ledger events the tables lack (at most `limit`); return how many."""
    missing = tables.unfiled(limit=limit)
    if missing:
        materialize_events(tables, missing)
    return len(missing)


def _sqlite_stamp(moment: datetime) -> str:
    """Fixed width and UTC, as the lite ledger stamps its events, so text order is time order."""
    return _as_utc(moment).astimezone(UTC).isoformat(timespec="microseconds")


def _parse_stamp(value: object) -> datetime | None:
    """A stored SQLite stamp back to the aware datetime it was written from; None for a malformed
    one, which no derived interval equals, so it is reported rather than raised."""
    try:
        return _as_utc(datetime.fromisoformat(str(value)))
    except ValueError:
        return None


def _placeholders(count: int) -> str:
    return ", ".join("?" for _ in range(count))


#: SQLite's default host-parameter limit is 32,766; ids are fetched in batches well under it.
_SQLITE_BATCH = 900

#: `_held_facts`' two reads, for both backends: `{p}` is the placeholder, `{ids}` the condition on the
#: fact ids. The first takes each fact's earliest payload.
_HELD_VALUE_SQL = (
    "SELECT fact_id, fact FROM (SELECT fact_id, fact, "
    "row_number() OVER (PARTITION BY fact_id ORDER BY created_at, event_id) AS place "
    f"FROM {FACT_LEDGER_TABLE} WHERE tenant_id = {{p}} AND fact IS NOT NULL AND fact_id {{ids}}) AS held "
    "WHERE place = 1"
)
_HELD_SUPERSEDED_SQL = (
    f"SELECT fact_id, supersedes_fact_ids FROM {FACT_LEDGER_TABLE} "
    "WHERE tenant_id = {p} AND event_type = 'asserted' AND fact_id {ids}"
)


def _held_facts(
    read: Callable[[str, Sequence[str]], Iterable[tuple[Any, ...]]], fact_ids: Sequence[str]
) -> dict[str, HeldFact | None]:
    """`Tables.held_facts`: `read` runs one of the two statements above for a list of fact ids."""
    held: dict[str, HeldFact | None] = dict.fromkeys(fact_ids)
    redacted: dict[str, set[str]] = {}
    for fact_id, payload in read(_HELD_VALUE_SQL, fact_ids):
        key = _payload_key(payload)
        held[fact_id] = (key, () if key is not None else redacted.setdefault(fact_id, set()))
    if redacted:
        for fact_id, stored in read(_HELD_SUPERSEDED_SQL, list(redacted)):
            ids = json.loads(stored) if isinstance(stored, str) else stored
            if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                raise ValueError(f"fact {fact_id} stores superseded fact ids that are not a list of strings")
            redacted[fact_id].update(ids)
    return held


#: `key_histories`' read up to its condition on `f.conflict_key`, for both backends: the columns of a
#: ledger row, then the key it is filed under.
_KEY_HISTORIES_SQL = (
    f"SELECT {', '.join('l.' + name.strip() for name in LEDGER_COLUMNS.split(','))}, f.conflict_key "
    f"FROM {CURRENT_EVENTS_TABLE} f LEFT JOIN {FACT_LEDGER_TABLE} l "
    "ON l.event_id = f.event_id AND l.tenant_id = f.tenant_id WHERE f.tenant_id = {p} AND f.conflict_key "
)
_KEY_HISTORIES_ORDER = " ORDER BY l.created_at, l.event_id"


def _histories(
    keys: Sequence[str], rows: Iterable[tuple[Any, ...]], decode: Callable[[tuple[Any, ...]], FactEvent]
) -> dict[str, list[FactEvent]] | None:
    """The rows `_KEY_HISTORIES_SQL` read, by key; None when a filed event is not in the ledger."""
    histories: dict[str, list[FactEvent]] = {key: [] for key in keys}
    for row in rows:
        if row[0] is None:
            return None
        histories[row[-1]].append(decode(row[:-1]))
    return histories


class SQLiteTables:
    """`Tables` on a lite store's SQLite file, which holds the ledger (`recall.lite.facts`). The
    `--sqlite-path` adapter keeps no current-facts tables."""

    def __init__(self, conn: sqlite3.Connection, tenant_id: str) -> None:
        self._conn = conn
        self.tenant_id = tenant_id

    def counts(self) -> tuple[int, int, str | None]:
        row = self._conn.execute(
            f"SELECT (SELECT count(*) FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ?), "
            f"(SELECT count(*) FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = ?), "
            f"(SELECT mode FROM {CURRENT_STATE_TABLE} WHERE tenant_id = ?)",
            (self.tenant_id, self.tenant_id, self.tenant_id),
        ).fetchone()
        return int(row[0]), int(row[1]), row[2]

    def events(self, event_ids: Sequence[str] | None) -> list[FactEvent]:
        sql = f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = ?"
        if event_ids is None:
            rows = self._conn.execute(sql + " ORDER BY created_at, event_id", (self.tenant_id,)).fetchall()
            return [decode_ledger_row(row) for row in rows]
        found: list[tuple[Any, ...]] = []
        ids = list(event_ids)
        for start in range(0, len(ids), _SQLITE_BATCH):
            batch = ids[start:start + _SQLITE_BATCH]
            found.extend(self._conn.execute(
                sql + f" AND event_id IN ({_placeholders(len(batch))})", (self.tenant_id, *batch)
            ).fetchall())
        # Batches cannot be ordered in SQL; `created_at, event_id` under SQLite's BINARY collation
        # is Python's string order, so this is the ledger's `ORDER BY created_at, event_id`.
        found.sort(key=lambda row: (row[CREATED_AT_COLUMN], row[0]))
        return [decode_ledger_row(row) for row in found]

    def key_events(self, key: str) -> list[FactEvent] | None:
        histories = self.key_histories([key])
        return None if histories is None else histories[key]

    def key_histories(self, keys: Sequence[str]) -> dict[str, list[FactEvent]] | None:
        rows: list[tuple[Any, ...]] = []
        for start in range(0, len(keys), _SQLITE_BATCH):
            batch = keys[start:start + _SQLITE_BATCH]
            rows.extend(self._conn.execute(
                _KEY_HISTORIES_SQL.format(p="?") + f"IN ({_placeholders(len(batch))})" + _KEY_HISTORIES_ORDER,
                (self.tenant_id, *batch),
            ).fetchall())
        return _histories(keys, rows, decode_ledger_row)

    def filed(self, event_ids: Sequence[str]) -> set[str]:
        ids = list(event_ids)
        out: set[str] = set()
        for start in range(0, len(ids), _SQLITE_BATCH):
            batch = ids[start:start + _SQLITE_BATCH]
            out.update(str(row[0]) for row in self._conn.execute(
                f"SELECT event_id FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = ? "
                f"AND event_id IN ({_placeholders(len(batch))})",
                (self.tenant_id, *batch),
            ).fetchall())
        return out

    def held_facts(self, fact_ids: Sequence[str]) -> dict[str, HeldFact | None]:
        def read(sql: str, ids: Sequence[str]) -> Iterator[tuple[Any, ...]]:
            for start in range(0, len(ids), _SQLITE_BATCH):
                batch = ids[start:start + _SQLITE_BATCH]
                yield from self._conn.execute(
                    sql.format(p="?", ids=f"IN ({_placeholders(len(batch))})"), (self.tenant_id, *batch)
                ).fetchall()

        return _held_facts(read, fact_ids)

    def file(self, rows: Sequence[FiledRow]) -> None:
        self._conn.executemany(
            f"INSERT INTO {CURRENT_EVENTS_TABLE} (tenant_id, event_id, conflict_key, fact_id, event_type, live) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (tenant_id, event_id) DO NOTHING",
            [(self.tenant_id, *row) for row in rows],
        )

    def add_intervals(self, projections: Mapping[str, KeyProjection]) -> None:
        self._conn.executemany(
            f"INSERT INTO {CURRENT_TABLE} (tenant_id, conflict_key, valid_from, valid_until, event_id, fact_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (self.tenant_id, key, _sqlite_stamp(low), _sqlite_stamp(high), event_id, fact_id)
                for key, projection in projections.items()
                for event_id, fact_id, low, high in projection.intervals
            ],
        )

    def write_keys(self, projections: Mapping[str, KeyProjection]) -> None:
        keys = list(projections)
        for start in range(0, len(keys), _SQLITE_BATCH):
            batch = keys[start:start + _SQLITE_BATCH]
            chosen = f"tenant_id = ? AND conflict_key IN ({_placeholders(len(batch))})"
            self._conn.execute(f"DELETE FROM {CURRENT_TABLE} WHERE {chosen}", (self.tenant_id, *batch))
            self._conn.execute(
                f"UPDATE {CURRENT_EVENTS_TABLE} SET live = 0 WHERE {chosen} AND live = 1", (self.tenant_id, *batch)
            )
        self.add_intervals(projections)
        live = sorted(event_id for projection in projections.values() for event_id in projection.live)
        for start in range(0, len(live), _SQLITE_BATCH):
            batch = live[start:start + _SQLITE_BATCH]
            self._conn.execute(
                f"UPDATE {CURRENT_EVENTS_TABLE} SET live = 1 WHERE tenant_id = ? "
                f"AND event_id IN ({_placeholders(len(batch))})",
                (self.tenant_id, *batch),
            )

    def set_replay(self, reason: str) -> None:
        self._conn.execute(
            f"INSERT INTO {CURRENT_STATE_TABLE} (tenant_id, mode, reason, updated_at) VALUES (?, 'replay', ?, ?) "
            "ON CONFLICT (tenant_id) DO UPDATE SET mode = 'replay', reason = excluded.reason, "
            "updated_at = excluded.updated_at",
            (self.tenant_id, reason[:2000], _sqlite_stamp(datetime.now(UTC))),
        )

    def intervals_at(self, moment: datetime) -> list[tuple[str, str]] | None:
        stamp = _sqlite_stamp(moment)
        rows = self._conn.execute(
            f"SELECT c.event_id, c.fact_id, l.event_id FROM {CURRENT_TABLE} c "
            f"LEFT JOIN {FACT_LEDGER_TABLE} l ON l.event_id = c.event_id AND l.tenant_id = c.tenant_id "
            "WHERE c.tenant_id = ? AND c.valid_from <= ? AND c.valid_until > ? "
            "ORDER BY l.created_at, l.event_id",
            (self.tenant_id, stamp, stamp),
        ).fetchall()
        if any(row[2] is None for row in rows):
            return None
        return [(str(row[0]), str(row[1])) for row in rows]

    def support_ids(self, fact_ids: Sequence[str]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(fact_ids), _SQLITE_BATCH):
            batch = list(fact_ids[start:start + _SQLITE_BATCH])
            out.extend(str(row[0]) for row in self._conn.execute(
                f"SELECT event_id FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = ? AND live = 1 "
                f"AND fact_id IN ({_placeholders(len(batch))})",
                (self.tenant_id, *batch),
            ).fetchall())
        return out

    def unfiled(self, *, limit: int | None = None) -> list[str]:
        return [str(row[0]) for row in self._conn.execute(
            f"SELECT l.event_id FROM {FACT_LEDGER_TABLE} l WHERE l.tenant_id = ? AND NOT EXISTS ("
            f"SELECT 1 FROM {CURRENT_EVENTS_TABLE} f WHERE f.tenant_id = l.tenant_id "
            "AND f.event_id = l.event_id) ORDER BY l.created_at, l.event_id" + (" LIMIT ?" if limit is not None else ""),
            (self.tenant_id, limit) if limit is not None else (self.tenant_id,),
        ).fetchall()]

    def stored(self) -> tuple[set[FiledRow], set[StoredInterval], str | None]:
        filed = {
            (str(event_id), key, fact_id, str(event_type), bool(live))
            for event_id, key, fact_id, event_type, live in self._conn.execute(
                f"SELECT event_id, conflict_key, fact_id, event_type, live FROM {CURRENT_EVENTS_TABLE} "
                "WHERE tenant_id = ?", (self.tenant_id,),
            ).fetchall()
        }
        intervals = {
            (str(event_id), str(fact_id), str(key), _parse_stamp(low), _parse_stamp(high))
            for event_id, fact_id, key, low, high in self._conn.execute(
                f"SELECT event_id, fact_id, conflict_key, valid_from, valid_until FROM {CURRENT_TABLE} "
                "WHERE tenant_id = ?", (self.tenant_id,),
            ).fetchall()
        }
        return filed, intervals, self.counts()[2]

    def clear(self) -> None:
        for table in (CURRENT_TABLE, CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE):
            self._conn.execute(f"DELETE FROM {table} WHERE tenant_id = ?", (self.tenant_id,))

    def lock_keys(self, keys: Sequence[str]) -> None:
        """Nothing: a SQLite writer holds the whole file (`BEGIN IMMEDIATE`)."""

    def lock_tenant(self, *, exclusive: bool) -> None:
        """Nothing: a SQLite writer holds the whole file (`BEGIN IMMEDIATE`)."""


class PostgresTables:
    """`Tables` on a PostgreSQL connection with the tenant GUC set; the caller owns the transaction."""

    def __init__(self, conn: psycopg.Connection, tenant_id: str) -> None:
        self._conn = conn
        self.tenant_id = tenant_id

    def counts(self) -> tuple[int, int, str | None]:
        row = self._conn.execute(
            f"SELECT (SELECT count(*) FROM {FACT_LEDGER_TABLE} WHERE tenant_id = %s), "
            f"(SELECT count(*) FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = %s), "
            f"(SELECT mode FROM {CURRENT_STATE_TABLE} WHERE tenant_id = %s)",
            (self.tenant_id, self.tenant_id, self.tenant_id),
        ).fetchone()
        assert row is not None
        return int(row[0]), int(row[1]), row[2]

    def events(self, event_ids: Sequence[str] | None) -> list[FactEvent]:
        sql = f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} WHERE tenant_id = %s"
        params: list[Any] = [self.tenant_id]
        if event_ids is not None:
            sql += " AND event_id = ANY(%s::text[])"
            params.append(list(event_ids))
        rows = self._conn.execute(sql + " ORDER BY created_at, event_id", params).fetchall()
        return [_event_from_row(row) for row in rows]

    def key_events(self, key: str) -> list[FactEvent] | None:
        histories = self.key_histories([key])
        return None if histories is None else histories[key]

    def key_histories(self, keys: Sequence[str]) -> dict[str, list[FactEvent]] | None:
        rows = self._conn.execute(
            _KEY_HISTORIES_SQL.format(p="%s") + "= ANY(%s::text[])" + _KEY_HISTORIES_ORDER,
            (self.tenant_id, list(keys)),
        ).fetchall()
        return _histories(keys, rows, _event_from_row)

    def filed(self, event_ids: Sequence[str]) -> set[str]:
        return {str(row[0]) for row in self._conn.execute(
            f"SELECT event_id FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = %s AND event_id = ANY(%s::text[])",
            (self.tenant_id, list(event_ids)),
        ).fetchall()}

    def held_facts(self, fact_ids: Sequence[str]) -> dict[str, HeldFact | None]:
        return _held_facts(
            lambda sql, ids: self._conn.execute(
                sql.format(p="%s", ids="= ANY(%s::text[])"), (self.tenant_id, list(ids))
            ).fetchall(),
            fact_ids,
        )

    def file(self, rows: Sequence[FiledRow]) -> None:
        if not rows:
            return
        with self._conn.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {CURRENT_EVENTS_TABLE} (tenant_id, event_id, conflict_key, fact_id, event_type, live) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (tenant_id, event_id) DO NOTHING",
                [(self.tenant_id, *row) for row in rows],
            )

    def add_intervals(self, projections: Mapping[str, KeyProjection]) -> None:
        rows = [
            (self.tenant_id, key, low, high, event_id, fact_id)
            for key, projection in projections.items()
            for event_id, fact_id, low, high in projection.intervals
        ]
        if rows:
            with self._conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT INTO {CURRENT_TABLE} "
                    "(tenant_id, conflict_key, valid_from, valid_until, event_id, fact_id) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    rows,
                )

    def write_keys(self, projections: Mapping[str, KeyProjection]) -> None:
        keys = list(projections)
        self._conn.execute(
            f"DELETE FROM {CURRENT_TABLE} WHERE tenant_id = %s AND conflict_key = ANY(%s::text[])",
            (self.tenant_id, keys),
        )
        self.add_intervals(projections)
        live = sorted(event_id for projection in projections.values() for event_id in projection.live)
        self._conn.execute(
            f"UPDATE {CURRENT_EVENTS_TABLE} SET live = (event_id = ANY(%s::text[])) WHERE tenant_id = %s "
            "AND conflict_key = ANY(%s::text[]) AND live IS DISTINCT FROM (event_id = ANY(%s::text[]))",
            (live, self.tenant_id, keys, live),
        )

    def set_replay(self, reason: str) -> None:
        self._conn.execute(
            f"INSERT INTO {CURRENT_STATE_TABLE} (tenant_id, mode, reason) VALUES (%s, 'replay', %s) "
            "ON CONFLICT (tenant_id) DO UPDATE SET mode = 'replay', reason = EXCLUDED.reason, "
            "updated_at = clock_timestamp()",
            (self.tenant_id, reason[:2000]),
        )

    def intervals_at(self, moment: datetime) -> list[tuple[str, str]] | None:
        instant = _as_utc(moment)
        rows = self._conn.execute(
            f"SELECT c.event_id, c.fact_id, l.event_id FROM {CURRENT_TABLE} c "
            f"LEFT JOIN {FACT_LEDGER_TABLE} l ON l.event_id = c.event_id AND l.tenant_id = c.tenant_id "
            "WHERE c.tenant_id = %s AND c.valid_from <= %s AND c.valid_until > %s "
            "ORDER BY l.created_at, l.event_id",
            (self.tenant_id, instant, instant),
        ).fetchall()
        if any(row[2] is None for row in rows):
            return None
        return [(str(row[0]), str(row[1])) for row in rows]

    def support_ids(self, fact_ids: Sequence[str]) -> list[str]:
        return [str(row[0]) for row in self._conn.execute(
            f"SELECT event_id FROM {CURRENT_EVENTS_TABLE} WHERE tenant_id = %s AND live "
            "AND fact_id = ANY(%s::text[])",
            (self.tenant_id, list(fact_ids)),
        ).fetchall()]

    def unfiled(self, *, limit: int | None = None) -> list[str]:
        return [str(row[0]) for row in self._conn.execute(
            f"SELECT l.event_id FROM {FACT_LEDGER_TABLE} l WHERE l.tenant_id = %s AND NOT EXISTS ("
            f"SELECT 1 FROM {CURRENT_EVENTS_TABLE} f WHERE f.tenant_id = l.tenant_id "
            "AND f.event_id = l.event_id) ORDER BY l.created_at, l.event_id" + (" LIMIT %s" if limit is not None else ""),
            (self.tenant_id, limit) if limit is not None else (self.tenant_id,),
        ).fetchall()]

    def stored(self) -> tuple[set[FiledRow], set[StoredInterval], str | None]:
        filed = {
            (str(event_id), key, fact_id, str(event_type), bool(live))
            for event_id, key, fact_id, event_type, live in self._conn.execute(
                f"SELECT event_id, conflict_key, fact_id, event_type, live FROM {CURRENT_EVENTS_TABLE} "
                "WHERE tenant_id = %s", (self.tenant_id,),
            ).fetchall()
        }
        # Read in UTC without a zone, so the year 1 and 9999 bounds load in any session time zone.
        # PostgreSQL holds bounds outside those years, which an older build stored: those are read as NULL.
        bounds = ", ".join(
            f"CASE WHEN {column} BETWEEN %(earliest)s AND %(latest)s THEN {column} AT TIME ZONE 'UTC' END"
            for column in ("valid_from", "valid_until")
        )
        intervals = {
            (str(event_id), str(fact_id), str(key), low and low.replace(tzinfo=UTC), high and high.replace(tzinfo=UTC))
            for event_id, fact_id, key, low, high in self._conn.execute(
                f"SELECT event_id, fact_id, conflict_key, {bounds} FROM {CURRENT_TABLE} "
                "WHERE tenant_id = %(tenant)s",
                {"earliest": _EARLIEST, "latest": _LATEST, "tenant": self.tenant_id},
            ).fetchall()
        }
        state = self._conn.execute(
            f"SELECT mode FROM {CURRENT_STATE_TABLE} WHERE tenant_id = %s", (self.tenant_id,),
        ).fetchone()
        return filed, intervals, state[0] if state is not None else None

    def clear(self) -> None:
        for table in (CURRENT_TABLE, CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE):
            self._conn.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (self.tenant_id,))

    def lock_keys(self, keys: Sequence[str]) -> None:
        lock_fact_keys(self._conn, self.tenant_id, keys)

    def lock_tenant(self, *, exclusive: bool) -> None:
        """Exclusive for a rebuild, an erase's included, which waits as long as any writer's lock
        (`wait_for_xact_lock`). Shared for a conflict check or a materialization, under the
        connection's statement timeout: an application has waited for a rebuild already
        (`PostgresFactLedger.application_lock`)."""
        name = fact_current_lock(self.tenant_id)
        if exclusive:
            wait_for_xact_lock(self._conn, name)
        else:
            self._conn.execute("SELECT pg_advisory_xact_lock_shared(hashtextextended(%s, 0))", (name,))


#: The errors a read of the tables degrades on: a database migrated before 0030, a role not yet
#: granted them. The read replays and says so once per process; anything else raises.
_DEGRADE = (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege)
_warned: set[str] = set()


def _warn_once(what: str, exc: BaseException) -> None:
    if what not in _warned:
        _warned.add(what)
        _log.warning("current-facts tables unavailable for %s (%s); reads replay the ledger", what, exc)


def pg_current_view(
    conn: psycopg.Connection, tenant_id: str, now: datetime, served: ServedSources | None
) -> CurrentView | None:
    """`current_view` in one REPEATABLE READ snapshot of an autocommit connection, or None."""
    try:
        with conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return current_view(PostgresTables(conn, tenant_id), now, served)
    except _DEGRADE as exc:
        _warn_once("reads", exc)
        return None


def pg_key_history(conn: psycopg.Connection, tenant_id: str, fact: AtomicFact) -> list[FactEvent] | None:
    """`key_history` inside the caller's transaction, in a savepoint, or None."""
    try:
        with conn.transaction():
            tables = PostgresTables(conn, tenant_id)
            # Writers already hold the key lock; purge/rebuild holds the tenant exclusively.
            # Retain its shared lock through the append, including this freshness check.
            tables.lock_tenant(exclusive=False)
            return key_history(tables, fact)
    except _DEGRADE as exc:
        _warn_once("conflict checks", exc)
        return None


def pg_materialize_appended(conn: psycopg.Connection, tenant_id: str, events: Iterable[FactEvent]) -> bool:
    """Materialize events the caller just appended, inside its transaction, in a savepoint.

    Returns whether they were. A failure is logged and rolled back to the savepoint, never raised:
    the append is the durable decision and the tables are derived from it, so they lag (and reads
    replay) rather than fail it.
    """
    ids = [event.event_id for event in events]
    if not ids:
        return True
    try:
        with conn.transaction():
            materialize_events(PostgresTables(conn, tenant_id), ids)
        return True
    except Exception as exc:  # BROAD-CATCH: fail-open  # derived state; reads replay until reconciled
        _log.warning("could not materialize %d fact event(s) for tenant %s: %s", len(ids), tenant_id, exc)
        return False


def sqlite_materialize_appended(conn: sqlite3.Connection, tenant_id: str, events: Iterable[FactEvent]) -> bool:
    """`pg_materialize_appended` for a SQLite connection inside its write transaction."""
    ids = [event.event_id for event in events]
    if not ids:
        return True
    conn.execute("SAVEPOINT recall_fact_current")
    try:
        materialize_events(SQLiteTables(conn, tenant_id), ids)
    except Exception as exc:  # BROAD-CATCH: fail-open  # derived state; reads replay until reconciled
        if not conn.in_transaction:
            raise  # SQLite ended the whole transaction (a full disk): the append is gone too
        conn.execute("ROLLBACK TO SAVEPOINT recall_fact_current")
        conn.execute("RELEASE SAVEPOINT recall_fact_current")
        _log.warning("could not materialize %d fact event(s) for tenant %s: %s", len(ids), tenant_id, exc)
        return False
    conn.execute("RELEASE SAVEPOINT recall_fact_current")
    return True


@dataclass(frozen=True)
class CurrentFactsStatus:
    """What `recall provenance rebuild --check` reports for a tenant."""

    tenant_id: str
    ledger_events: int
    filed_events: int
    intervals: int
    mode: str
    reason: str | None

    @property
    def current(self) -> bool:
        return _tables_answer(self.ledger_events, self.filed_events, self.mode)

    def to_payload(self) -> dict[str, object]:
        return {
            "tenant_id": self.tenant_id, "ledger_events": self.ledger_events,
            "filed_events": self.filed_events, "intervals": self.intervals, "mode": self.mode,
            "reason": self.reason, "current": self.current,
            "reads": "table" if self.current else "replay",
        }


class PostgresCurrentFacts:
    """The current-facts `FactMaterializer` on PostgreSQL, with its rebuild, reconcile and purge.

    `materialize` is idempotent by event id and reads the event from the ledger, so delivering it
    through an outbox (`MaterializationRecovery`; a dedicated one, as the module docstring says)
    twice, or after the ledger's own in-transaction materialization, changes nothing. `materializes` names every event type, so `reconcile`
    enqueues refusals, retractions and withdrawals as well as assertions.
    """

    materializes = MATERIALIZED_EVENT_TYPES

    def __init__(
        self, dsn: str, *, tenant_id: str, statement_timeout_ms: int = REBUILD_STATEMENT_TIMEOUT_MS,
    ) -> None:
        if not dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.statement_timeout_ms = statement_timeout_ms
        self._connections = TenantConnections(self)

    def _connect(self) -> psycopg.Connection:
        return connect_tenant(self.dsn, self.tenant_id, self.statement_timeout_ms)

    def materialize(self, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("materializer tenant mismatch")
        with self._connections.borrow() as conn, conn.transaction():
            materialize_events(PostgresTables(conn, self.tenant_id), (event.event_id,))

    def unfiled_events(self) -> tuple[FactEvent, ...]:
        """The tenant's ledger events the tables lack, for `MaterializationRecovery.reconcile` through
        a dedicated outbox (see the module docstring); `reconcile` files them without one."""
        with self._connections.borrow() as conn:
            tables = PostgresTables(conn, self.tenant_id)
            return tuple(tables.events(tables.unfiled()))

    def reconcile(self, *, limit: int | None = None) -> int:
        """Materialize missing events, at most `limit`, in one transaction; return how many."""
        with self._connections.borrow() as conn, conn.transaction():
            return reconcile_tables(PostgresTables(conn, self.tenant_id), limit=limit)

    def rebuild(self) -> CurrentFactsStatus:
        """Replace the tenant's rows with ones derived from its ledger, in one transaction."""
        with self._connections.borrow() as conn:
            with conn.transaction():
                rebuild_tables(PostgresTables(conn, self.tenant_id))
            return self._status(conn)

    def purge(self) -> None:
        """Delete the tenant's rows: reads replay until `rebuild`.

        A redaction (`recall.fact_redaction`) rewrites event ids, fact ids and
        payloads in place, so the rows naming the old ones go in the same transaction:
        `recall.fact_redaction._rebuild_pg_current_facts` rebuilds them there with
        `rebuild_tables`.
        """
        with self._connections.borrow() as conn, conn.transaction():
            tables = PostgresTables(conn, self.tenant_id)
            tables.lock_tenant(exclusive=True)
            tables.clear()

    def status(self) -> CurrentFactsStatus:
        with self._connections.borrow() as conn:
            return self._status(conn)

    def verify(self) -> Verification:
        """`verify_tables` in one REPEATABLE READ snapshot."""
        with self._connections.borrow() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return verify_tables(PostgresTables(conn, self.tenant_id))

    def _status(self, conn: psycopg.Connection) -> CurrentFactsStatus:
        ledger, filed, mode = PostgresTables(conn, self.tenant_id).counts()
        row = conn.execute(
            f"SELECT count(*), (SELECT reason FROM {CURRENT_STATE_TABLE} WHERE tenant_id = %s) "
            f"FROM {CURRENT_TABLE} WHERE tenant_id = %s",
            (self.tenant_id, self.tenant_id),
        ).fetchone()
        assert row is not None
        return CurrentFactsStatus(self.tenant_id, ledger, filed, int(row[0]), mode or "table", row[1])


class SQLiteCurrentFacts:
    """`PostgresCurrentFacts` for a SQLite file that holds the ledger, on a connection it is given.

    `recall provenance rebuild` builds it on a lite store's file. `materialize`, `reconcile`,
    `rebuild` and `purge` each write in one transaction: the one the caller's `write` opens, else a
    `BEGIN IMMEDIATE` of their own. `verify` reads in one transaction, its own or the caller's open
    one. `status` opens none, so outside a caller's transaction its two reads can see different
    states of the file. `verify` and `status` also work on a read only connection.
    """

    materializes = MATERIALIZED_EVENT_TYPES

    def __init__(
        self, conn: sqlite3.Connection, *, tenant_id: str,
        write: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> None:
        self._conn = conn
        self.tenant_id = tenant_id
        self._write = write

    def _transaction(self) -> AbstractContextManager[object]:
        if self._write is not None:
            return self._write()
        return _immediate_transaction(self._conn)

    def materialize(self, event: FactEvent) -> None:
        if event.tenant_id != self.tenant_id:
            raise ValueError("materializer tenant mismatch")
        with self._transaction():
            materialize_events(SQLiteTables(self._conn, self.tenant_id), (event.event_id,))

    def reconcile(self) -> int:
        with self._transaction():
            return reconcile_tables(SQLiteTables(self._conn, self.tenant_id))

    def rebuild(self) -> CurrentFactsStatus:
        with self._transaction():
            rebuild_tables(SQLiteTables(self._conn, self.tenant_id))
        return self.status()

    def purge(self) -> None:
        with self._transaction():
            SQLiteTables(self._conn, self.tenant_id).clear()

    def verify(self) -> Verification:
        """`verify_tables` in one read transaction (or the caller's, when one is open)."""
        if self._conn.in_transaction:
            return verify_tables(SQLiteTables(self._conn, self.tenant_id))
        self._conn.execute("BEGIN")
        try:
            return verify_tables(SQLiteTables(self._conn, self.tenant_id))
        finally:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")

    def status(self) -> CurrentFactsStatus:
        ledger, filed, mode = SQLiteTables(self._conn, self.tenant_id).counts()
        row = self._conn.execute(
            f"SELECT count(*), (SELECT reason FROM {CURRENT_STATE_TABLE} WHERE tenant_id = ?) "
            f"FROM {CURRENT_TABLE} WHERE tenant_id = ?",
            (self.tenant_id, self.tenant_id),
        ).fetchone()
        return CurrentFactsStatus(self.tenant_id, ledger, filed, int(row[0]), mode or "table", row[1])


__all__ = [
    "CURRENT_EVENTS_TABLE", "CURRENT_STATE_TABLE", "CURRENT_TABLE", "CurrentFactsStatus",
    "CurrentView", "KeyProjection", "MATERIALIZED_EVENT_TYPES", "PostgresCurrentFacts",
    "PostgresTables", "SQLITE_FACT_CURRENT_DDL", "SQLiteCurrentFacts", "SQLiteTables",
    "DerivedTables", "Verification", "current_view", "derive_tables", "key_history",
    "materialize_events", "project_key", "rebuild_tables", "reconcile_tables", "usable",
    "verify_tables",
]
