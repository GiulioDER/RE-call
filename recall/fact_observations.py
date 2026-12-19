"""Observations: exact measurements of a fact key, checked against the facts served for it.

An observation is the value one key had at one instant, measured by a probe the server ran and
parsed itself (`recall.fact_probes`), never typed by a model. A claim **fits** an observation when
the observation's instant lies outside the claim's validity window, or the two values are equal
(`values_equal`). Everything here follows from that one rule:

- a served fact that misfits a live observation of its key is **refuted**: it is listed under
  `refuted`, beside the observations that refuted it, and not as current (`refutations`);
- a claim sent to `ProvenanceController.apply_fact` that misfits a live, unexpired observation is
  refused (`contradiction`, decision `CONTRADICTS_OBSERVATION`) after the request id's recorded
  event, the cards and the conflict set are read, and before anything is written. A request sent
  again is answered from its recorded event, without this check, when that event is a refusal or
  holds the same cards;
- a ledger value an observation refutes is no conflict for a claim that fits it, so writing the
  measured value needs no authored supersession link (`refuted_ids`);
- a refuted value comes back only with a window that excludes every instant that refuted it, when
  it is claimed again after every observation that refuted it expired, or when the observation is
  removed: nothing is stored about the fact, so a removal undoes it all.

An observation judges only assertions recorded before it expires (`expires_at`), and a fact is
judged by its latest one: the last claim of it, a DUPLICATE included, in its current episode whose
memo still stands behind it (`recall.provenance_listing.latest_assertions`). So what an observation
refuted stays refuted after it expires until the fact is claimed again, and that claim is neither
refused nor hidden by it. Only a single-valued predicate is checked: one observed email does not
refute another.

The rows are append-only, with one exception: `recall provenance erase` takes the value and the
output hash out of an observation that measured a value it erases (`Observation.erased`), and the
same hash out of every other observation that holds it, whose value stays. Nothing
can say any more whether a claim agrees with an erased row, so it contradicts every claim that holds at
its instant until it expires or an operator removes it: what it refuted does not come back with the
erasure. A `removed` row names the observation it removes (`target_id`); an
observation with such a row is not live. Two provenances judge facts (`CAPTURED`):
`captured-server`, a probe the serving host ran, and `captured-local`, a probe of the owner's
workstation registry that `recall observe` ran and signed. The `provenance` column also admits
`reported`, which nothing writes yet and nothing here reads as evidence.
"""
# The SQL identifiers in this module are fixed module constants; values are bound parameters.
# ruff: noqa: S608
from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from recall import eval_clock
from recall.fact_events import canonical_json
from recall.fact_projection import _as_utc, _holds, fact_conflict_key, fact_window
from recall.provenance_json import decode_jsonb_value, encode_jsonb_value
from recall.provenance_listing import predicate_cardinality
from recall.schema import (
    FACT_OBSERVATION_APPEND_FUNCTION,
    FACT_OBSERVATION_TABLES,
    FACT_PROBE_RESERVATION_TABLES,
    FACT_PROBE_RESERVE_FUNCTION,
    REDACTION_SESSION_TABLE,
)
from recall.types import AtomicFact, is_redaction_marker

if TYPE_CHECKING:
    import sqlite3

    import psycopg

    from recall.fact_events import FactEvent
    from recall.lite import LiteStore

OBSERVATION_TABLE = FACT_OBSERVATION_TABLES[0]
PROBE_RESERVATION_TABLE = FACT_PROBE_RESERVATION_TABLES[0]
RowKind = Literal["observed", "removed"]
Provenance = Literal["captured-server", "captured-local", "reported"]
#: The provenances that judge facts: the serving host ran the probe (`captured-server`), or
#: `recall observe` ran a probe of the owner's local registry and signed what it measured
#: (`captured-local`, `recall.fact_probes.verify_signed`).
CAPTURED: frozenset[str] = frozenset({"captured-server", "captured-local"})


@dataclass(frozen=True)
class Observation:
    """One row of the observation table.

    A `removed` row (`removal`) carries its target's namespace, subject, predicate and context, so
    that a read of one key returns both rows, and its target's provenance. It has no value, and no
    instant but `recorded_at`.
    """

    observation_id: str
    tenant_id: str
    row_kind: RowKind
    namespace: str
    subject: str
    predicate: str
    recorded_at: datetime
    writer: str
    context: Mapping[str, Any] = field(default_factory=dict)
    value: Any = None
    observed_at: datetime | None = None
    expires_at: datetime | None = None
    provenance: Provenance = "captured-server"
    probe: str | None = None
    probe_sha256: str | None = None
    output_sha256: str | None = None
    method: str = ""
    session_id: str = ""
    target_id: str | None = None

    def __post_init__(self) -> None:
        """Refuse a row the table's shape check refuses: a lite file keeps the check it was made with."""
        if self.row_kind == "removed":
            fits = self.target_id is not None
        else:
            fits = self.row_kind == "observed" and self.target_id is None and self.observed_at is not None
        if not fits:
            raise ValueError(
                f"observation {self.observation_id} is misshapen: an `observed` row needs `observed_at`"
                " and no `target_id`, a `removed` row needs `target_id`"
            )

    @property
    def key(self) -> str:
        """The conflict key of the facts this observation measures (`fact_conflict_key`)."""
        return fact_conflict_key(
            AtomicFact(self.namespace, self.subject, self.predicate, None, dict(self.context))
        )

    @property
    def erased(self) -> bool:
        """Whether a tenant erase took the value out. `redacted: true` alone does not say so, because
        a probe may have measured an object that holds it, and the erase of another observation may
        have cleared that row's hash: the marker an erase writes names its redaction and holds no
        more."""
        return (
            self.output_sha256 is None and is_redaction_marker(self.value)
            and set(self.value) == {"redacted", "redaction_id"}
            and re.fullmatch("red_[0-9a-f]{32}", str(self.value.get("redaction_id"))) is not None
        )

    def to_payload(self) -> dict[str, Any]:
        """The observation as the tool and the CLI print it."""
        return {
            "observation_id": self.observation_id,
            "namespace": self.namespace,
            "subject": self.subject,
            "predicate": self.predicate,
            "context": dict(self.context),
            "value": self.value,
            "observed_at": _iso(self.observed_at),
            "expires_at": _iso(self.expires_at),
            "provenance": self.provenance,
            "probe": self.probe,
            "probe_sha256": self.probe_sha256,
            "output_sha256": self.output_sha256,
            "method": self.method,
            "writer": self.writer,
            "recorded_at": _iso(self.recorded_at),
        }


def _iso(moment: datetime | None) -> str | None:
    return None if moment is None else _as_utc(moment).isoformat()


def new_observation_id() -> str:
    return f"obs_{uuid.uuid4().hex}"


def live(rows: Iterable[Observation]) -> tuple[Observation, ...]:
    """The `observed` rows no `removed` row names."""
    rows = tuple(rows)
    removed = {row.target_id for row in rows if row.row_kind == "removed"}
    return tuple(
        row for row in rows if row.row_kind == "observed" and row.observation_id not in removed
    )


def values_equal(left: object, right: object) -> bool:
    """Whether a fact's value and an observed value are the same value.

    Equal canonical JSON, or a number and a number or text that reads as the same decimal (a fact
    `5432` and a probe that read the text `5432`). A float also equals a number or text that rounds
    to it, since a JSON number with a fraction or an exponent is read as a float (any other is read
    exactly); a number other than zero never equals `0.0`. A float inside a list or object is
    compared as JSON only. Two texts are equal only as the same text: `3.1` is not `3.10`. That
    holds also for the text the `number` parser answers when no float holds a fraction exactly, so a
    text fact must spell such a number as the observation does, which is not always as the output
    did (`+` is dropped, a small fraction gets an exponent). `true`, `false` and null are equal to
    no text: a probe measures them with `json_pointer`, since `exact` and `regex` answer text.
    """
    if canonical_json(left) == canonical_json(right):
        return True
    if isinstance(left, str) and isinstance(right, str):
        return False
    left_number, right_number = _decimal(left), _decimal(right)
    if left_number is None or right_number is None:
        return False
    if left_number == right_number:
        return True
    if isinstance(left, float) == isinstance(right, float):
        return False
    if not left_number or not right_number:
        return False
    return float(left_number) == float(right_number)


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def measured_ids(observations: Iterable[Observation], values: Iterable[object]) -> tuple[str, ...]:
    """The ids of the `observed` rows, removed ones included, whose value equals one of `values`
    (`values_equal`) and is not erased already."""
    spelled = {canonical_json(value): value for value in values}
    # Beyond one spelling, `values_equal` holds only between two values that read as numbers.
    numbers = [value for value in spelled.values() if _decimal(value) is not None]
    return tuple(
        row.observation_id for row in observations
        if row.row_kind == "observed" and not row.erased and (
            canonical_json(row.value) in spelled
            or (_decimal(row.value) is not None and any(values_equal(row.value, value) for value in numbers))
        )
    )


def judges(observation: Observation, recorded_at: datetime) -> bool:
    """Whether `observation` judges a claim recorded at `recorded_at`: a live captured row that
    had not expired by then."""
    return (
        observation.row_kind == "observed"
        and observation.provenance in CAPTURED
        and observation.observed_at is not None
        and (observation.expires_at is None or _as_utc(recorded_at) < _as_utc(observation.expires_at))
    )


def misfits(fact: AtomicFact, recorded_at: datetime, observation: Observation) -> bool:
    """Whether `fact`, recorded at `recorded_at`, contradicts `observation`: one key, a
    single-valued predicate (whatever `cardinality` the fact declares), the observed instant inside
    the fact's window, another value."""
    return (
        fact_conflict_key(fact) == observation.key
        and _single_valued(fact)
        and _misfits_key_row(fact, recorded_at, observation)
    )


def _single_valued(fact: AtomicFact) -> bool:
    """Whether the fact's predicate holds one value, whatever `cardinality` the fact declares."""
    return predicate_cardinality(replace(fact, cardinality=None)) == "single"


def _misfits_key_row(fact: AtomicFact, recorded_at: datetime, observation: Observation) -> bool:
    """`misfits` for a single-valued `fact` and an `observation` of its own key."""
    if not judges(observation, recorded_at):
        return False
    assert observation.observed_at is not None
    if not _holds(fact_window(fact), _as_utc(observation.observed_at)):
        return False
    return observation.erased or not values_equal(fact.object, observation.value)


def contradiction(
    fact: AtomicFact, now: datetime, observations: Iterable[Observation]
) -> Observation | None:
    """The latest live observation, unexpired at `now`, that a claim recorded then would contradict."""
    found = [row for row in live(observations) if misfits(fact, now, row)]
    return max(found, key=_observed_order, default=None)


def refutations(
    events: Iterable[FactEvent], observations: Iterable[Observation],
    latest: Mapping[str, datetime] = MappingProxyType({}),
) -> dict[str, tuple[Observation, ...]]:
    """Per refuted assertion's event id, the live observations it misfits, latest last.

    `latest` says when each fact was last asserted (`recall.provenance_listing.latest_assertions`);
    a fact it does not name is judged by its event's own time."""
    by_key: dict[str, list[Observation]] = {}
    for row in sorted(live(observations), key=_observed_order):
        by_key.setdefault(row.key, []).append(row)
    out: dict[str, tuple[Observation, ...]] = {}
    for event in events:
        if event.fact is None or not _single_valued(event.fact):
            continue
        rows = by_key.get(fact_conflict_key(event.fact), ())
        recorded_at = latest.get(event.fact_id or "", event.created_at)
        found = tuple(row for row in rows if _misfits_key_row(event.fact, recorded_at, row))
        if found:
            out[event.event_id] = found
    return out


def refuted_ids(
    events: Iterable[FactEvent], observations: Iterable[Observation], latest: Mapping[str, datetime]
) -> frozenset[str]:
    """The fact ids of the assertions in `events` that a live observation refutes (`refutations`)."""
    events = tuple(events)
    refuted = refutations(events, observations, latest)
    return frozenset(
        event.fact_id for event in events if event.event_id in refuted and event.fact_id
    )


def _observed_order(row: Observation) -> tuple[datetime, datetime]:
    assert row.observed_at is not None
    return _as_utc(row.observed_at), _as_utc(row.recorded_at)


def output_digest(output: bytes) -> str:
    return hashlib.sha256(output).hexdigest()


# --------------------------------------------------------------------------------------------
# Stores: the lite file's table, and PostgreSQL's behind its protected append function.

_COLUMNS = (
    "observation_id", "tenant_id", "row_kind", "target_id", "namespace", "subject", "predicate",
    "context", "conflict_key", "value", "observed_at", "expires_at", "provenance", "probe",
    "probe_sha256", "output_sha256", "method", "writer", "session_id", "recorded_at",
)
#: Text in the lite file, jsonb (which psycopg decodes) on PostgreSQL.
_JSON_COLUMNS = ("context", "value")

#: The only UPDATE the table admits is a tenant erase's, inside a redaction session: it clears
#: `output_sha256`, and puts the marker in `value` or leaves it. An older file has a trigger that refuses every UPDATE, which
#: the erase replaces (`erase_sqlite_observations`).
SQLITE_OBSERVATION_NO_UPDATE_DDL = f"""CREATE TRIGGER IF NOT EXISTS {OBSERVATION_TABLE}_no_update
    BEFORE UPDATE ON {OBSERVATION_TABLE}
    WHEN NOT (
        OLD.row_kind IS 'observed' AND NEW.output_sha256 IS NULL
        AND EXISTS (
            SELECT 1 FROM {REDACTION_SESSION_TABLE}
            WHERE NEW.value IS OLD.value
            OR NEW.value IS json_object('redacted', json('true'), 'redaction_id', redaction_id))
        AND {' AND '.join(f'NEW.{name} IS OLD.{name}' for name in _COLUMNS if name not in ('value', 'output_sha256'))}
    )
    BEGIN SELECT RAISE(ABORT, 'recall fact observations are append-only'); END"""

SQLITE_OBSERVATION_DDL = f"""
CREATE TABLE IF NOT EXISTS {OBSERVATION_TABLE} (
    observation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    row_kind TEXT NOT NULL CHECK (row_kind IN ('observed', 'removed')),
    target_id TEXT,
    namespace TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    context TEXT NOT NULL,
    conflict_key TEXT NOT NULL,
    value TEXT,
    observed_at TEXT,
    expires_at TEXT,
    provenance TEXT NOT NULL CHECK (provenance IN ('captured-server', 'captured-local', 'reported')),
    probe TEXT,
    probe_sha256 TEXT,
    output_sha256 TEXT,
    method TEXT NOT NULL,
    writer TEXT NOT NULL,
    session_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    CONSTRAINT {OBSERVATION_TABLE}_shape CHECK (
        (row_kind = 'removed' AND target_id IS NOT NULL)
        OR (row_kind = 'observed' AND target_id IS NULL AND observed_at IS NOT NULL)
    )
);
CREATE INDEX IF NOT EXISTS {OBSERVATION_TABLE}_key_idx
    ON {OBSERVATION_TABLE} (tenant_id, conflict_key);
CREATE INDEX IF NOT EXISTS {OBSERVATION_TABLE}_probe_cooldown_idx
    ON {OBSERVATION_TABLE} (tenant_id, conflict_key, probe, recorded_at);
CREATE TABLE IF NOT EXISTS {REDACTION_SESSION_TABLE} (redaction_id TEXT NOT NULL);
{SQLITE_OBSERVATION_NO_UPDATE_DDL};
CREATE TRIGGER IF NOT EXISTS {OBSERVATION_TABLE}_no_delete
    BEFORE DELETE ON {OBSERVATION_TABLE}
    BEGIN SELECT RAISE(ABORT, 'recall fact observations are append-only'); END;
CREATE TABLE IF NOT EXISTS {PROBE_RESERVATION_TABLE} (
    tenant_id TEXT NOT NULL,
    probe TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, probe)
);
"""
#: Run by each append, as the ledger's is (`recall.fact_ledger_local.SQLITE_FACT_LEDGER_NO_REPLACE_DDL`).
SQLITE_OBSERVATION_NO_REPLACE_DDL = f"""
CREATE TRIGGER IF NOT EXISTS {OBSERVATION_TABLE}_no_replace BEFORE INSERT ON {OBSERVATION_TABLE}
    WHEN EXISTS (SELECT 1 FROM {OBSERVATION_TABLE} WHERE observation_id = NEW.observation_id)
        OR (NEW.rowid <> -1 AND EXISTS (SELECT 1 FROM {OBSERVATION_TABLE} WHERE rowid = NEW.rowid))
    BEGIN SELECT RAISE(ABORT, 'recall fact observations are append-only'); END;
"""


def removal(target: Observation, *, writer: str, now: datetime) -> Observation:
    """The `removed` row that takes `target` back."""
    return Observation(
        observation_id=new_observation_id(), tenant_id=target.tenant_id, row_kind="removed",
        namespace=target.namespace, subject=target.subject, predicate=target.predicate,
        context=target.context, recorded_at=now, writer=writer, target_id=target.observation_id,
        provenance=target.provenance, method="removed",
    )


def _row(observation: Observation, stamp: Any) -> tuple[Any, ...]:
    value = None if observation.row_kind == "removed" else canonical_json(observation.value)
    return (
        observation.observation_id, observation.tenant_id, observation.row_kind,
        observation.target_id, observation.namespace, observation.subject, observation.predicate,
        canonical_json(dict(observation.context)), observation.key, value,
        stamp(observation.observed_at), stamp(observation.expires_at), observation.provenance,
        observation.probe, observation.probe_sha256, observation.output_sha256,
        observation.method, observation.writer, observation.session_id,
        stamp(observation.recorded_at),
    )


def _decode(record: Sequence[Any]) -> Observation:
    data = dict(zip(_COLUMNS, record, strict=True))

    def moment(value: Any) -> datetime | None:
        if value is None or isinstance(value, datetime):
            return value
        return datetime.fromisoformat(str(value))

    recorded = moment(data["recorded_at"])
    assert recorded is not None
    return Observation(
        observation_id=data["observation_id"], tenant_id=data["tenant_id"],
        row_kind=data["row_kind"], namespace=data["namespace"], subject=data["subject"],
        predicate=data["predicate"], recorded_at=recorded, writer=data["writer"],
        context=data["context"],
        value=data["value"],
        observed_at=moment(data["observed_at"]), expires_at=moment(data["expires_at"]),
        provenance=data["provenance"], probe=data["probe"], probe_sha256=data["probe_sha256"],
        output_sha256=data["output_sha256"], method=data["method"],
        session_id=data["session_id"], target_id=data["target_id"],
    )


def _sqlite_stamp(moment: datetime | None) -> str | None:
    return None if moment is None else _as_utc(moment).astimezone(UTC).isoformat(timespec="microseconds")


def sqlite_observation_rows(
    read: Callable[[str, Sequence[str]], Iterable[Sequence[Any]]],
    tenant_id: str,
    key: str | None = None,
) -> tuple[Observation, ...]:
    sql = f"SELECT {', '.join(_COLUMNS)} FROM {OBSERVATION_TABLE} WHERE tenant_id = ?"
    params = [tenant_id]
    if key is not None:
        sql += " AND conflict_key = ?"
        params.append(key)
    return tuple(
        _decode([
            json.loads(value) if column in _JSON_COLUMNS and value is not None else value
            for column, value in zip(_COLUMNS, record, strict=True)
        ])
        for record in read(sql + " ORDER BY recorded_at", params)
    )


def erase_sqlite_observations(conn: sqlite3.Connection, ids: Iterable[str], redaction_id: str) -> None:
    """Erase the value of each observation in `ids`, and its output hash wherever an observation of
    its tenant holds it, inside the caller's transaction and redaction session."""
    ids = tuple(ids)
    conn.execute(f"DROP TRIGGER IF EXISTS {OBSERVATION_TABLE}_no_update")
    conn.execute(SQLITE_OBSERVATION_NO_UPDATE_DDL)
    marker = canonical_json({"redacted": True, "redaction_id": redaction_id})
    conn.executemany(
        f"UPDATE {OBSERVATION_TABLE} SET output_sha256 = NULL WHERE row_kind = 'observed' "
        "AND (tenant_id, output_sha256) IN "
        f"(SELECT tenant_id, output_sha256 FROM {OBSERVATION_TABLE} WHERE observation_id = ?)",
        [(observation_id,) for observation_id in ids],
    )
    conn.executemany(
        f"UPDATE {OBSERVATION_TABLE} SET value = ?, output_sha256 = NULL WHERE observation_id = ?",
        [(marker, observation_id) for observation_id in ids],
    )


class SQLiteObservationStore:
    """The observation table in a lite store's file: written in one `LiteStore._write()`
    transaction, read through the store's own reader, as the lite fact ledger is."""

    def __init__(self, store: LiteStore) -> None:
        self._store = store
        self.tenant_id = store.tenant
        store.ensure_schema(SQLITE_OBSERVATION_DDL)

    def reserve_probe(self, probe_id: str, key: str, *, cooldown: timedelta) -> bool:
        """Commit one admission if the probe and its recorded history are out of cooldown."""
        with self._store._write():
            now = eval_clock.now() or datetime.now(UTC)
            since = now - cooldown
            updated = self._store._conn.execute(
                f"INSERT INTO {PROBE_RESERVATION_TABLE} (tenant_id, probe, reserved_at) "
                "SELECT :tenant, :probe, :now WHERE NOT EXISTS ("
                f"SELECT 1 FROM {OBSERVATION_TABLE} WHERE tenant_id = :tenant AND conflict_key = :key "
                "AND probe = :probe AND recorded_at > :since) "
                "ON CONFLICT (tenant_id, probe) DO UPDATE SET reserved_at = excluded.reserved_at "
                f"WHERE {PROBE_RESERVATION_TABLE}.reserved_at <= :since",
                {"tenant": self.tenant_id, "probe": probe_id, "key": key,
                 "now": _sqlite_stamp(now), "since": _sqlite_stamp(since)},
            ).rowcount
        return updated == 1

    def append(self, observation: Observation) -> Observation:
        if observation.tenant_id != self.tenant_id:
            raise ValueError("observation tenant mismatch")
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._store._write():
            self._store._conn.execute(SQLITE_OBSERVATION_NO_REPLACE_DDL)
            self._store._conn.execute(
                f"INSERT INTO {OBSERVATION_TABLE} ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                _row(observation, _sqlite_stamp),
            )
        return observation

    def rows(self, key: str | None = None) -> tuple[Observation, ...]:
        return sqlite_observation_rows(self._store._metadata_values, self.tenant_id, key)


def postgres_observation_rows(
    conn: psycopg.Connection, tenant_id: str, key: str | None = None
) -> tuple[Observation, ...]:
    sql = f"SELECT {', '.join(_COLUMNS)} FROM {OBSERVATION_TABLE} WHERE tenant_id = %s"
    params: list[Any] = [tenant_id]
    if key is not None:
        sql += " AND conflict_key = %s"
        params.append(key)
    records = conn.execute(sql + " ORDER BY recorded_at", params).fetchall()
    return tuple(
        _decode([
            decode_jsonb_value(value) if column in _JSON_COLUMNS else value
            for column, value in zip(_COLUMNS, record, strict=True)
        ])
        for record in records
    )


class PostgresObservationStore:
    """The observation table on PostgreSQL (migration 0037), appended through its protected
    function and read under the tenant's row-level security."""

    def __init__(self, dsn: str, *, tenant_id: str, statement_timeout_ms: int = 15000) -> None:
        if not dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.statement_timeout_ms = statement_timeout_ms

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection]:
        from recall.fact_ledger import connect_tenant

        conn = connect_tenant(self.dsn, self.tenant_id, self.statement_timeout_ms)
        try:
            yield conn
        finally:
            conn.close()

    def reserve_probe(self, probe_id: str, key: str, *, cooldown: timedelta) -> bool:
        """Pass an application-clock history cutoff to the database-timed reservation."""
        with self._connection() as conn:
            history_since = datetime.now(UTC) - cooldown
            row = conn.execute(
                f"SELECT public.{FACT_PROBE_RESERVE_FUNCTION}(%s, %s, %s, %s, %s)",
                (self.tenant_id, probe_id, key, cooldown, history_since),
            ).fetchone()
        return row == (True,)

    def append(self, observation: Observation) -> Observation:
        if observation.tenant_id != self.tenant_id:
            raise ValueError("observation tenant mismatch")
        # PostgreSQL keeps JSON values as jsonb: pass the canonical text for the cast.
        values = [
            canonical_json(encode_jsonb_value(json.loads(value)))
            if column in _JSON_COLUMNS and value is not None else value
            for column, value in zip(_COLUMNS, _row(observation, lambda moment: moment), strict=True)
        ]
        placeholders = ", ".join(
            "%s::jsonb" if column in _JSON_COLUMNS else "%s" for column in _COLUMNS
        )
        with self._connection() as conn:
            conn.execute(f"SELECT {FACT_OBSERVATION_APPEND_FUNCTION}({placeholders})", values)
        return observation

    def rows(self, key: str | None = None) -> tuple[Observation, ...]:
        with self._connection() as conn:
            return postgres_observation_rows(conn, self.tenant_id, key)


ObservationStore = SQLiteObservationStore | PostgresObservationStore
