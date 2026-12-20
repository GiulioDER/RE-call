"""Regression tests for the deferred findings of the 2026-12-15 CCA hunt of the current facts.

Each test's docstring names its finding and says what the test does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from recall.control_plane import ControlPlane
from recall.fact_current import (
    CURRENT_STATE_TABLE,
    PostgresCurrentFacts,
    PostgresTables,
    SQLiteCurrentFacts,
    SQLiteTables,
    _payload_key,
    current_view,
    materialize_events,
    reconcile_tables,
    usable,
)
from recall.fact_ledger import PostgresFactLedger, connect_tenant
from recall.fact_observations import PostgresObservationStore
from recall.fact_redaction import LiteFactRedactor, PostgresFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_controller import FactEvent, evidence_card_from_payload, fact_conflict_key, project_current
from recall.types import RedactedEvidenceCard
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW
from tests.test_fact_current import DAY, PARIS, TENANT, apply, card, city, lite
from tests.test_fact_current_hunt_cca import _CountedConnection, _fill_keys

SECOND = timedelta(seconds=1)


class _RacedTables(SQLiteTables):
    """`SQLiteTables` on which `race` runs once, after the first `events` read or, with `at_lock`, when
    the tenant lock is taken: what another connection may commit between two statements of a READ
    COMMITTED transaction."""

    def __init__(self, store: LiteStore, race: Callable[[], object], *, at_lock: bool = False) -> None:
        super().__init__(store._conn, TENANT)
        self.race: Callable[[], object] | None = race
        self._at_lock = at_lock

    def _run_race(self) -> None:
        if self.race is not None:
            race, self.race = self.race, None
            race()

    def events(self, event_ids: Sequence[str] | None) -> list[FactEvent]:
        read = super().events(event_ids)
        if not self._at_lock:
            self._run_race()
        return read

    def lock_tenant(self, *, exclusive: bool) -> None:
        self._run_race()
        super().lock_tenant(exclusive=exclusive)


class _RacedPostgresTables(PostgresTables):
    """`PostgresTables` on which `race` runs once, after the first `events` read, on what it read."""

    def __init__(self, conn: psycopg.Connection, tenant_id: str, race: Callable[[list[FactEvent]], object]) -> None:
        super().__init__(conn, tenant_id)
        self.race: Callable[[list[FactEvent]], object] | None = race

    def events(self, event_ids: Sequence[str] | None) -> list[FactEvent]:
        read = super().events(event_ids)
        if self.race is not None:
            race, self.race = self.race, None
            race(read)
        return read


def _erase(store: LiteStore, memo: str) -> None:
    report = LiteFactRedactor(store).redact(erased=lambda name: name == memo, names=[memo])
    assert report.facts_redacted == 1, f"control: the value of {memo} was not erased"


def _reconcile(tables: _RacedTables | _RacedPostgresTables) -> str | None:
    """Reconcile; the message of the `LookupError` it raises, or None when it finishes."""
    try:
        reconcile_tables(tables)
    except LookupError as exc:
        return str(exc)
    finally:
        assert tables.race is None, "control: the race did not run"
    return None


def _assert_stored_as_a_rebuild_stores(store: LiteStore) -> None:
    tables = SQLiteTables(store._conn, TENANT)
    stored = tables.stored()
    SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write).rebuild()
    assert stored == tables.stored(), "the tables differ from a rebuild"


def test_sec002_a_redaction_during_a_reconcile_leaves_no_erased_id_in_the_replay_reason(tmp_path: Path) -> None:
    """SEC-002. Rome supersedes Paris and is not filed yet. Paris is erased after the reconcile has
    first read Rome's event, which names Paris's old fact id. The test checks that the reconcile
    finishes, that it writes no replay reason, and that the tables equal a rebuild.

    Red proof: red_proofs.toml#fact-current-decided-before-the-locks.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        erased_id = apply(ledger, PARIS, "paris", now=NOW).fact_id
        unfiled = LiteFactLedger(store, materialize=False)
        rome = apply(unfiled, city("rome"), "rome", supersedes=(PARIS,), now=NOW + SECOND)
        assert erased_id in rome.supersedes_fact_ids, "control: Rome does not name Paris"

        tables = _RacedTables(store, lambda: _erase(store, "paris.md"))
        refused = _reconcile(tables)

        (after,) = tables.events([rome.event_id])
        assert erased_id not in after.supersedes_fact_ids, "control: the redaction left the old id in Rome's event"
        state = store._conn.execute(f"SELECT mode, reason FROM {CURRENT_STATE_TABLE}").fetchall()
        assert state == [], f"the reconcile left a replay reason: {state}"
        assert refused is None, f"the reconcile did not finish: {refused}"
        _assert_stored_as_a_rebuild_stores(store)


@requires_db
def test_sec002_postgres_a_redaction_during_a_reconcile_leaves_no_erased_id_in_the_replay_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SEC-002 on PostgreSQL, with two connections. Rome supersedes Paris and is not filed yet. One
    connection reconciles in a transaction; after its first read of Rome's event, another erases
    Paris and commits. The test checks that the reconcile finishes, that it writes no row to the
    state table, and that the tables equal a rebuild.

    Red proof: red_proofs.toml#fact-current-decided-before-the-locks-postgres.
    """
    name = f"current-{uuid4().hex}"
    # A connection that waits for a lock of the other one fails instead of hanging.
    monkeypatch.setattr("recall.fact_ledger.ERASURE_LOCK_WAIT_S", 3)
    dsn = make_conninfo(TEST_DSN, options="-c lock_timeout=3000")
    ledger = PostgresFactLedger(dsn, tenant_id=name)
    erased_id = apply(ledger, PARIS, "paris", now=NOW, tenant=name).fact_id
    unfiled = PostgresFactLedger(dsn, tenant_id=name, materialize=False)
    rome = apply(unfiled, city("rome"), "rome", supersedes=(PARIS,), now=NOW + SECOND, tenant=name)

    with connect_tenant(dsn, name, 15000) as conn:

        def erase(read: list[FactEvent]) -> None:
            named = {event.event_id: event.supersedes_fact_ids for event in read}
            assert erased_id in named[rome.event_id], "control: the first read does not name Paris"
            report = PostgresFactRedactor(dsn, tenant_id=name).redact(
                erased=lambda memo: memo == "paris.md", names=["paris.md"]
            )
            assert report.facts_redacted == 1, "control: the value of paris.md was not erased"
            # `ledger` reads on a connection of its own, so it sees what was committed.
            (after,) = (event for event in ledger.events if event.event_id == rome.event_id)
            assert erased_id not in after.supersedes_fact_ids, "control: the redaction is not committed"
            status = conn.info.transaction_status
            assert status == psycopg.pq.TransactionStatus.INTRANS, f"control: no open transaction: {status!r}"

        with conn.transaction():
            isolation = conn.execute("SHOW transaction_isolation").fetchone()
            assert isolation == ("read committed",), f"control: {isolation}"
            refused = _reconcile(_RacedPostgresTables(conn, name, erase))

        state = conn.execute(
            f"SELECT mode, reason FROM {CURRENT_STATE_TABLE} WHERE tenant_id = %s", (name,)
        ).fetchall()
        assert state == [], f"the reconcile left a replay reason: {state} (Paris was {erased_id})"
        assert refused is None, f"the reconcile did not finish: {refused}"
        tables = PostgresTables(conn, name)
        stored = tables.stored()
        assert rome.event_id in {row[0] for row in stored[0]}, "the reconcile did not file Rome's event"
        PostgresCurrentFacts(dsn, tenant_id=name).rebuild()
        assert stored == tables.stored(), "the tables differ from a rebuild"


@pytest.fixture
def repeatable_read_dsn(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """`TEST_DSN` as a role of its own, whose transactions are REPEATABLE READ by default."""
    role = f"recall_snapshot_probe_{uuid4().hex[:12]}"
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {role} LOGIN SUPERUSER PASSWORD 'probe'")
    try:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"ALTER ROLE {role} SET default_transaction_isolation = 'repeatable read'")
        # A connection that waits for a lock of another one fails instead of hanging.
        monkeypatch.setattr("recall.fact_ledger.ERASURE_LOCK_WAIT_S", 3)
        login = {"user": role, "password": "probe", "options": "-c lock_timeout=3000"}
        yield make_conninfo(**{**conninfo_to_dict(TEST_DSN), **login})
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"DROP ROLE IF EXISTS {role}")


@requires_db
def test_sec002_postgres_a_reconcile_files_no_erased_id_under_a_repeatable_read_default(
    repeatable_read_dsn: str,
) -> None:
    """SEC-002 where the role's default isolation is REPEATABLE READ. Paris is the only event and is
    not filed yet. One connection reconciles; after its first read, another erases Paris, which
    gives the event a new event id and fact id. The test checks that no current facts table holds
    an old id, and that the reconcile refuses and asks to be run again.

    Red proof: red_proofs.toml#fact-connections-server-isolation.
    """
    dsn, name = repeatable_read_dsn, f"current-{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as plain:
        isolation = plain.execute("SHOW transaction_isolation").fetchone()
        assert isolation == ("repeatable read",), f"control: the role's default is {isolation}"
    paris = apply(PostgresFactLedger(dsn, tenant_id=name, materialize=False), PARIS, "paris", now=NOW, tenant=name)

    def erase(read: list[FactEvent]) -> None:
        assert [event.event_id for event in read] == [paris.event_id], "control: the first read is not Paris"
        report = PostgresFactRedactor(dsn, tenant_id=name).redact(
            erased=lambda memo: memo == "paris.md", names=["paris.md"]
        )
        assert report.facts_redacted == 1, "control: the value of paris.md was not erased"

    with connect_tenant(dsn, name, 15000) as conn:
        with conn.transaction():
            refused = _reconcile(_RacedPostgresTables(conn, name, erase))

        (after,) = PostgresFactLedger(dsn, tenant_id=name).events
        assert after.event_id != paris.event_id and after.fact_id != paris.fact_id, "control: an id was kept"
        filed, intervals, _mode = PostgresTables(conn, name).stored()
        state = conn.execute(f"SELECT reason FROM {CURRENT_STATE_TABLE} WHERE tenant_id = %s", (name,)).fetchall()
    held = repr((filed, intervals, state))
    assert str(paris.event_id) not in held and str(paris.fact_id) not in held, f"an erased id is stored: {held}"
    assert refused is not None and "reconcile again" in refused, f"the reconcile did not refuse: {refused}"


def test_sec002_an_event_id_gone_between_the_two_reads_refuses(tmp_path: Path) -> None:
    """SEC-002. Rome's own value is erased after the reconcile has first read its event, so the
    event has a new id. The test checks that the reconcile refuses and files nothing under the old
    id, and that the tables equal a rebuild.

    Red proof: red_proofs.toml#fact-current-gone-event-accepted.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        unfiled = LiteFactLedger(store, materialize=False)
        rome = apply(unfiled, city("rome"), "rome", supersedes=(PARIS,), now=NOW + SECOND)

        tables = _RacedTables(store, lambda: _erase(store, "rome.md"))
        refused = _reconcile(tables)

        assert tables.events([rome.event_id]) == [], "control: the redaction kept the id of Rome's event"
        assert refused is not None and "reconcile again" in refused, f"the reconcile did not refuse: {refused}"
        assert tables.filed([rome.event_id]) == set(), "the old event id was filed"
        _assert_stored_as_a_rebuild_stores(store)


def test_sec002_a_key_first_seen_at_the_second_read_refuses(tmp_path: Path) -> None:
    """SEC-002. An unfiled event names a fact of another conflict key that the ledger does not hold
    yet; that fact is appended after the reconcile has chosen the keys it locks. The test checks
    that the reconcile refuses the key it has not locked and leaves the event unfiled, and that a
    second reconcile files it.

    Red proof: red_proofs.toml#fact-current-unlocked-key-accepted, and
    red_proofs.toml#fact-current-decided-before-the-locks.
    """
    other = city("italy", predicate="country")
    first, last = sorted((PARIS, other), key=fact_conflict_key)
    with lite(tmp_path / "f.db") as (store, ledger):
        naming = apply(LiteFactLedger(store, materialize=False), last, "last", supersedes=(first,), now=NOW)

        tables = _RacedTables(store, lambda: apply(ledger, first, "first", now=NOW + SECOND), at_lock=True)
        refused = _reconcile(tables)

        assert refused is not None and "reconcile again" in refused, f"the reconcile did not refuse: {refused}"
        assert tables.filed([naming.event_id]) == set(), "the event was filed under a key that was not locked"
        reconcile_tables(tables)
        assert tables.filed([naming.event_id]) == {naming.event_id}, "a second reconcile did not file it"
        _assert_stored_as_a_rebuild_stores(store)


def _append_unfiled(unfiled: LiteFactLedger | PostgresFactLedger, tenant: str, keys: int) -> int:
    """On each key of `_fill_keys`, whose events are filed: its value asserted again, then a successor
    that names it. Returns how many events that appended."""
    before = len(unfiled.events)
    for position in range(keys):
        predicate = f"p{position}"
        red = city("red", predicate=predicate)
        apply(unfiled, red, f"again{position}", now=NOW + SECOND, tenant=tenant)
        replaced = (red, city("blue", NOW, NOW + DAY, predicate=predicate)) if position == 0 else (red,)
        green = city("green", predicate=predicate)
        apply(unfiled, green, f"green{position}", supersedes=replaced, now=NOW + 2 * SECOND, tenant=tenant)
    return len(unfiled.events) - before


def test_perf004_a_reconcile_issues_as_many_statements_for_many_keys_as_for_few(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERF-004. A reconcile of a restated value and a successor that names it, both unfiled, on each
    of 3 or 30 conflict keys that already hold rows. The test checks that it makes the same number of
    `execute` and `executemany` calls for both, and that `verify` then reports no difference, also
    when 30 keys take several batches (lowered to 5).

    Red proof: red_proofs.toml#fact-current-reconcile-fact-at-a-time,
    red_proofs.toml#fact-current-reconcile-per-key,
    red_proofs.toml#fact-current-reconcile-history-per-key, red_proofs.toml#fact-current-reconcile-first-batch.
    """
    calls: dict[tuple[int, int], int] = {}
    for keys, batch in ((3, 900), (30, 900), (30, 5)):
        monkeypatch.setattr("recall.fact_current._SQLITE_BATCH", batch)
        with lite(tmp_path / f"{keys}-{batch}.db") as (store, ledger):
            _fill_keys(ledger, TENANT, keys)
            unfiled = _append_unfiled(LiteFactLedger(store, materialize=False), TENANT, keys)
            counted = _CountedConnection(store._conn)
            with store._write():
                filed = reconcile_tables(SQLiteTables(counted, TENANT))  # type: ignore[arg-type]  # the calls SQLiteTables makes
            assert filed == unfiled >= 2 * keys, f"control: {filed} of {unfiled} events were filed on {keys} keys"
            calls[keys, batch] = counted.calls
            verdict = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write).verify()
            assert verdict.matches, f"{keys} keys in batches of {batch}: {verdict.to_payload()}"
    assert calls[30, 900] == calls[3, 900], f"calls made, by number of keys and batch size: {calls}"


@requires_db
def test_perf004_postgres_a_reconcile_issues_as_many_statements_for_many_keys_as_for_few() -> None:
    """PERF-004 on PostgreSQL, for 3 and 12 keys, counting conflict key lock statements separately
    from the other reconcile calls.

    Red proof: red_proofs.toml#fact-current-reconcile-fact-at-a-time,
    red_proofs.toml#fact-current-reconcile-per-key, red_proofs.toml#fact-current-reconcile-history-per-key.
    """
    calls: list[int] = []
    lock_statements: list[int] = []

    class Counted(psycopg.Cursor[Any]):
        def execute(self, query: Any, *args: Any, **kwargs: Any) -> Counted:
            (lock_statements if "advisory_xact_lock(" in str(query) else calls)[-1] += 1
            return super().execute(query, *args, **kwargs)

        def executemany(self, *args: Any, **kwargs: Any) -> None:
            calls[-1] += 1
            super().executemany(*args, **kwargs)

    for keys in (3, 12):
        name = f"current-{uuid4().hex}"
        _fill_keys(PostgresFactLedger(TEST_DSN, tenant_id=name), name, keys)
        unfiled = _append_unfiled(PostgresFactLedger(TEST_DSN, tenant_id=name, materialize=False), name, keys)
        facts = PostgresCurrentFacts(TEST_DSN, tenant_id=name)
        calls.append(0)
        lock_statements.append(0)
        with facts._connect() as conn, conn.transaction():
            conn.cursor_factory = Counted
            filed = reconcile_tables(PostgresTables(conn, name))
        assert filed == unfiled >= 2 * keys, f"control: {filed} of {unfiled} events were filed on {keys} keys"
        verdict = facts.verify()
        assert verdict.matches, f"{keys} keys: {verdict.to_payload()}"
    assert lock_statements == [1, 1], f"control: key lock statements for 3 and 12 keys: {lock_statements}"
    assert calls[1] == calls[0], f"calls made for 3 and 12 keys: {calls}"


@pytest.mark.parametrize("batch", [1, 900])
def test_perf004_a_reconcile_files_named_facts_under_the_keys_a_rebuild_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch: int,
) -> None:
    """PERF-004. One reconcile files a whole ledger. Rome supersedes Paris, Lima supersedes Rome, Rome
    is restated over Lima, and Oslo supersedes Rome; all but Paris are redacted, then Oslo is
    withdrawn, so its withdrawal reaches Paris's key through Oslo and Rome. On another key, a value
    names a fact the ledger never held. The test checks that every event of the first key is filed under
    it, and that the rows, the mode and the replay reason are those of a rebuild.

    Red proof: red_proofs.toml#fact-current-redacted-key-from-ledger.
    """
    monkeypatch.setattr("recall.fact_current._SQLITE_BATCH", batch)
    rome, lima, oslo = city("rome"), city("lima"), city("oslo")
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        steps = ((rome, "rome", PARIS), (lima, "lima", rome), (rome, "again", lima), (oslo, "oslo", rome))
        for position, (fact, name, replaced) in enumerate(steps, start=1):
            apply(ledger, fact, name, supersedes=(replaced,), now=NOW + position * SECOND)
        names = [f"{name}.md" for _fact, name, _replaced in steps]
        LiteFactRedactor(store).redact(erased=lambda name: name in names, names=names)
        ledger.withdraw_forgotten(
            tenant_id=TENANT, touched=lambda c: c.source == "oslo.md", gone=lambda _c: True, now=NOW + 5 * SECOND,
        )
        cities = {event.event_id for event in ledger.events}
        tea = city("tea", predicate="drink")
        never_held = city("water", predicate="drink")
        apply(ledger, tea, "tea", supersedes=(never_held,), now=NOW + 6 * SECOND)

        events = ledger.events
        valued = [event.fact.object for event in events if event.event_type == "asserted" and event.fact is not None]
        assert valued == ["paris", "tea"], f"control: values left: {valued}"
        assert "withdrawn" in {event.event_type for event in events}, "control: nothing was withdrawn"
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)
        facts.purge()
        tables = SQLiteTables(store._conn, TENANT)

        def written() -> tuple[object, list[tuple[str, str]]]:
            state = store._conn.execute(f"SELECT mode, reason FROM {CURRENT_STATE_TABLE}").fetchall()
            return tables.stored(), state

        with store._write():
            filed = reconcile_tables(tables)
        assert filed == len(events), f"control: {filed} of {len(events)} events were unfiled"
        reconciled = written()
        keys = {event_id: key for event_id, key, *_rest in tables.stored()[0]}
        assert {keys[event_id] for event_id in cities} == {fact_conflict_key(PARIS)}, f"filed under another key: {keys}"
        facts.rebuild()
        assert reconciled == written(), "the reconciled tables differ from a rebuild"
        ((mode, reason),) = reconciled[1]
        assert mode == "replay" and "which the ledger does not hold" in reason, f"control: {mode}: {reason}"


def test_code003_reads_and_the_reported_status_follow_one_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CODE-003. `usable`, which reads obey, and `CurrentFactsStatus.current`, which
    `recall provenance rebuild --check` reports. The test replaces the rule with one that says no of
    tables that file the ledger, then with one that says yes of tables that miss an event, and checks
    that both answers follow it.

    Red proof: red_proofs.toml#fact-current-usable-own-rule,
    red_proofs.toml#fact-current-status-own-rule.
    """
    rule = "recall.fact_current._tables_answer"
    with lite(tmp_path / "f.db") as (store, ledger):
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)

        def answers() -> dict[str, bool]:
            return {"usable": usable(SQLiteTables(store._conn, TENANT)), "current": facts.status().current}

        apply(ledger, PARIS, "paris", now=NOW)
        assert answers() == {"usable": True, "current": True}, "control: the tables do not file the ledger"
        with monkeypatch.context() as patched:
            patched.setattr(rule, lambda *_: False, raising=False)
            assert answers() == {"usable": False, "current": False}, "an answer ignores the shared rule"

        unfiled = LiteFactLedger(store, materialize=False)
        apply(unfiled, city("rome"), "rome", supersedes=(PARIS,), now=NOW + SECOND)
        assert answers() == {"usable": False, "current": False}, "control: the tables miss no event"
        monkeypatch.setattr(rule, lambda *_: True, raising=False)
        assert answers() == {"usable": True, "current": True}, "an answer ignores the shared rule"


def test_code002_both_payload_readers_follow_the_redaction_marker_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """CODE-002. `_payload_key` and `evidence_card_from_payload` each read a stored payload that may
    be a redaction marker. The test gives them a fact and a card that hold their values, replaces
    `is_redaction_marker` in both modules with one that says yes, and checks that both read a marker.

    Red proof: red_proofs.toml#redaction-marker-own-check-card,
    red_proofs.toml#redaction-marker-own-check-payload-key.
    """
    fact = PARIS.to_payload()
    stored_card = {**card(PARIS, "paris.md").to_payload(), "redaction_id": "redaction-1"}

    def read_as_markers() -> dict[str, bool]:
        return {
            "fact": _payload_key(fact) is None,
            "card": isinstance(evidence_card_from_payload(stored_card), RedactedEvidenceCard),
        }

    assert read_as_markers() == {"fact": False, "card": False}, "control: a payload with its values reads as a marker"
    for module in ("fact_current", "provenance_controller"):
        monkeypatch.setattr(f"recall.{module}.is_redaction_marker", lambda _: True, raising=False)
    assert read_as_markers() == {"fact": True, "card": True}, "a reader ignores the shared predicate"


@pytest.mark.parametrize("timeout_ms", [0, -1])
@pytest.mark.parametrize("owner", [PostgresCurrentFacts, PostgresFactRedactor, PostgresObservationStore])
def test_env003_a_statement_timeout_below_one_is_refused_when_the_object_is_built(
    owner: Callable[..., object], timeout_ms: int,
) -> None:
    """ENV-003. PostgreSQL reads a `statement_timeout` of 0 as no timeout. The test builds each class
    with 1, then checks that it refuses 0 and -1. Nothing connects.

    Red proof: red_proofs.toml#fact-current-timeout-unchecked,
    red_proofs.toml#fact-redactor-timeout-unchecked, red_proofs.toml#fact-observations-timeout-unchecked.
    """
    owner("postgresql://unused", tenant_id=TENANT, statement_timeout_ms=1)
    refused: Exception | None = None
    try:
        owner("postgresql://unused", tenant_id=TENANT, statement_timeout_ms=timeout_ms)
    except ValueError as exc:
        refused = exc
    assert type(refused) is ValueError and str(refused) == "statement_timeout_ms must be positive", (
        f"a timeout of {timeout_ms} was not refused: {refused!r}"
    )


@pytest.mark.parametrize("timeout_ms", [0, -1])
def test_the_control_plane_refuses_a_statement_timeout_below_one(timeout_ms: int) -> None:
    """PostgreSQL reads 0 as no timeout. Nothing connects.

    Red proof: red_proofs.toml#control-plane-timeout-unchecked
    """
    ControlPlane("postgresql://unused", statement_timeout_ms=1)
    with pytest.raises(ValueError, match="statement_timeout_ms must be positive"):
        ControlPlane("postgresql://unused", statement_timeout_ms=timeout_ms)


def test_an_event_missing_from_the_ledger_is_counted_not_named(tmp_path: Path) -> None:
    """An erasure replaces event ids, and an id from before it hashes the erased value. The error, which
    reaches the server log, holds none.

    Red proof: red_proofs.toml#fact-current-missing-events-named
    """
    with lite(tmp_path / "facts.db") as (store, _ledger):
        with pytest.raises(LookupError, match="^2 of these events") as raised:
            materialize_events(SQLiteTables(store._conn, TENANT), ("id-one", "id-two"))
    assert "id-one" not in str(raised.value) and "id-two" not in str(raised.value)


def test_perf004_a_read_issues_as_many_statements_for_many_restated_facts_as_for_few(tmp_path: Path) -> None:
    """PERF-004 on the read path. 3 or 30 facts are each asserted from two memos, and the store
    serves neither memo of the first fact and one memo of the second. The test checks that
    `current_view` makes the same number of `execute` calls for both, and that it lists what a
    replay of the ledger lists.

    Red proof: red_proofs.toml#fact-absence-reads-a-key-at-a-time.
    """
    gone = {"r0.md", "again0.md", "r1.md"}
    at = NOW + 2 * SECOND
    calls: dict[int, int] = {}
    for keys in (3, 30):
        with lite(tmp_path / f"{keys}.db") as (store, ledger):
            for position in range(keys):
                fact = city("red", predicate=f"p{position}")
                apply(ledger, fact, f"r{position}", now=NOW)
                apply(ledger, fact, f"again{position}", now=NOW + SECOND)
            counted = _CountedConnection(store._conn)
            view = current_view(
                SQLiteTables(counted, TENANT),  # type: ignore[arg-type]  # the calls SQLiteTables makes
                at, lambda names: names - gone,
            )
            calls[keys] = counted.calls
            replayed = project_current(ledger.events, at, lambda names: names - gone)
            assert len(replayed) == keys - 1, f"control: {keys} facts, the replay lists {len(replayed)}"
            assert view is not None, f"{keys} facts: the tables did not answer"
            assert view.current == replayed, f"{keys} facts: the tables list {len(view.current)}"
    assert calls[30] == calls[3], f"calls made, by number of restated facts: {calls}"
