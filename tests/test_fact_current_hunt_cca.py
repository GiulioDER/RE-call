"""Regression tests for the 2026-12-15 CCA hunt of the materialized current facts.

Each test's docstring names its finding and what it protects. Answers are asserted against
`project_current` over the ledger: `verify()` derives its rows with the code under test, so it
agrees with a wrong table.
"""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from recall.fact_current import (
    CURRENT_EVENTS_TABLE,
    CURRENT_TABLE,
    PostgresCurrentFacts,
    SQLiteCurrentFacts,
    SQLiteTables,
    current_view,
    rebuild_tables,
    reconcile_tables,
)
from recall.fact_current_replay import derive_tables
from recall.fact_ledger import PostgresFactLedger
from recall.fact_redaction import LiteFactRedactor, PostgresFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_controller import (
    FactEvent,
    current_fact_listing,
    project_current,
)
from recall.types import AtomicFact
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW
from tests.test_fact_current import DAY, PARIS, TENANT, apply, city, lite, objects

SECOND = timedelta(seconds=1)


@pytest.mark.parametrize("successors", [("rome",), ("rome", "oslo")])
def test_stakes001_a_withdrawal_stamped_before_its_redacted_assertion_gives_the_value_back(
    tmp_path: Path, successors: tuple[str, ...],
) -> None:
    """STAKES-001. Paris, then each successor superseding the value before it; every successor is
    redacted, then withdrawn by a writer whose clock is behind, so the withdrawals sort before the
    assertions they name. Paris is current again, and the rebuilt tables must list it. With two
    successors the last one reaches Paris's key only through the other, whose value is erased too.

    Red proof: red_proofs.toml#fact-current-redacted-key-any-order.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        previous: AtomicFact = PARIS
        for position, value in enumerate(successors):
            fact = city(value)
            apply(ledger, fact, value, supersedes=(previous,), now=NOW + (2 + position) * SECOND)
            previous = fact
        names = [f"{value}.md" for value in successors]
        LiteFactRedactor(store).redact(erased=lambda name: name in names, names=names)
        ledger.withdraw_forgotten(
            tenant_id=TENANT, touched=lambda c: c.source in names, gone=lambda _c: True, now=NOW + SECOND,
        )
        SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write).rebuild()

        events = ledger.events
        kinds = [event.event_type for event in events if event.event_type != "superseded"]
        assert kinds == ["asserted", *["withdrawn"] * len(names), *["asserted"] * len(names)], (
            f"control: the withdrawals do not sort before the assertions they name: {kinds}"
        )
        replayed = project_current(events, NOW + DAY)
        assert objects(replayed) == ["paris"], "control: the replay does not give Paris back"
        view = current_view(SQLiteTables(store._conn, TENANT), NOW + DAY, None)
        assert view is not None, "control: the tables did not answer"
        assert view.current == tuple(replayed), (
            f"the tables list {objects(view.current)}, the replay {objects(replayed)}"
        )


def _redacted(event: FactEvent, name: str, supersedes: Sequence[str]) -> FactEvent:
    return replace(
        event, event_id=f"asserted-{name}", fact=None, fact_id=name, supersedes_fact_ids=tuple(supersedes),
        request_id=f"request-{name}", redaction_id="redaction",
    )


def test_stakes001_redacted_facts_superseding_each_other_are_filed_under_the_key_they_reach(tmp_path: Path) -> None:
    """STAKES-001. Two redacted facts supersede each other (a value restated after its successor),
    and one of them also supersedes Paris: both, and the events naming them, are filed under
    Paris's key in any order. A cycle that reaches no value is filed under no key.

    Red proof: red_proofs.toml#fact-current-redacted-key-any-order, and
    red_proofs.toml#fact-current-redacted-key-transitive.
    """
    with lite(tmp_path / "f.db") as (_store, ledger):
        paris = apply(ledger, PARIS, "paris")
    assert paris.fact_id is not None
    rome = _redacted(paris, "rome", [paris.fact_id, "oslo"])
    oslo = _redacted(paris, "oslo", ["rome"])
    withdrawals = [
        replace(
            paris, event_id=f"withdrawn-{name}", event_type="withdrawn", fact=None, fact_id=None,
            evidence_cards=(), supersedes_fact_ids=(name,), request_id=f"withdraw-{name}",
        )
        for name in ("rome", "oslo")
    ]
    ordered = [paris, rome, oslo, *withdrawals]
    for events in (ordered, ordered[::-1]):
        derived = derive_tables(events)
        keys = {event_id: key for event_id, key, _fact_id, _type in derived.rows}
        assert set(keys.values()) == {keys[paris.event_id]}, f"filed under another key, or none: {keys}"
        assert derived.reasons == ()

    unreachable = derive_tables([_redacted(paris, "rome", ["oslo"]), oslo, *withdrawals])
    assert {key for _event_id, key, _fact_id, _type in unreachable.rows} == {None}


def test_code001_reconciling_one_event_at_a_time_files_an_early_withdrawal_with_its_redacted_successor(
    tmp_path: Path,
) -> None:
    """CODE-001. Paris, Rome superseding it, Rome redacted, then withdrawn by a writer whose clock
    is behind. Reconciled one event at a time, the withdrawal is filed before Rome's assertion is;
    it must still be filed under Paris's key, or Paris stays hidden.

    Red proof: red_proofs.toml#fact-current-redacted-key-from-ledger.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        apply(ledger, city("rome"), "rome", supersedes=(PARIS,), now=NOW + 2 * SECOND)
        LiteFactRedactor(store).redact(erased=lambda name: name == "rome.md", names=["rome.md"])
        ledger.withdraw_forgotten(
            tenant_id=TENANT, touched=lambda c: c.source == "rome.md", gone=lambda _c: True, now=NOW + SECOND,
        )
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)
        facts.purge()
        tables = SQLiteTables(store._conn, TENANT)
        filed = 1
        while filed:
            with store._write():
                filed = reconcile_tables(tables, limit=1)

        events = ledger.events
        kinds = [event.event_type for event in events if event.event_type != "superseded"]
        assert kinds == ["asserted", "withdrawn", "asserted"], f"control: the withdrawal is not early: {kinds}"
        replayed = project_current(events, NOW + DAY)
        assert objects(replayed) == ["paris"], "control: the replay does not give Paris back"
        view = current_view(tables, NOW + DAY, None)
        assert view is not None, "control: the tables did not answer"
        assert view.current == tuple(replayed), (
            f"the tables list {objects(view.current)}, the replay {objects(replayed)}"
        )
        verdict = facts.verify()
        assert verdict.matches, verdict.to_payload()


def test_code001_a_redacted_duplicate_delivered_before_the_assertion_it_repeats_is_filed_with_it(
    tmp_path: Path,
) -> None:
    """CODE-001. Rome supersedes Paris and is stated again by a second memo (a DUPLICATE, stored
    with no supersession); both are redacted and the first is withdrawn, so the DUPLICATE stands in
    for it and Paris stays retired. The DUPLICATE is delivered to the tables before the assertion
    it repeats: filed under no key, it would not stand in, and the tables would list Paris.

    Red proof: red_proofs.toml#fact-current-redacted-key-from-ledger.
    """
    rome = city("rome")
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        apply(ledger, rome, "rome", supersedes=(PARIS,), now=NOW + SECOND)
        apply(ledger, rome, "again", supersedes=(PARIS,), now=NOW + 2 * SECOND)
        names = ["rome.md", "again.md"]
        LiteFactRedactor(store).redact(erased=lambda name: name in names, names=names)
        ledger.withdraw_forgotten(
            tenant_id=TENANT, touched=lambda c: c.source == "rome.md", gone=lambda _c: True, now=NOW + 3 * SECOND,
        )
        events = ledger.events
        (duplicate,) = [event for event in events if event.decision_code == "DUPLICATE"]
        assert duplicate.fact is None and not duplicate.supersedes_fact_ids, "control: not a redacted DUPLICATE"
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)
        facts.purge()
        for event in (duplicate, *events):
            facts.materialize(event)

        replayed = project_current(events, NOW + DAY)
        assert "paris" not in objects(replayed), "control: the replay gives Paris back"
        view = current_view(SQLiteTables(store._conn, TENANT), NOW + DAY, None)
        assert view is not None, "control: the tables did not answer"
        assert view.current == tuple(replayed), (
            f"the tables list {objects(view.current)}, the replay {objects(replayed)}"
        )
        verdict = facts.verify()
        assert verdict.matches, verdict.to_payload()


@requires_db
def test_code001_postgres_reconciling_one_event_at_a_time_files_an_early_withdrawal() -> None:
    """CODE-001 on PostgreSQL, whose `reconcile` takes the limit: the withdrawal of a redacted Rome
    is filed in an earlier transaction than Rome's assertion, and Paris is still given back.

    Red proof: red_proofs.toml#fact-current-redacted-key-from-ledger.
    """
    name = f"current-{uuid4().hex}"
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=name)
    apply(ledger, PARIS, "paris", now=NOW, tenant=name)
    apply(ledger, city("rome"), "rome", supersedes=(PARIS,), now=NOW + 2 * SECOND, tenant=name)
    PostgresFactRedactor(TEST_DSN, tenant_id=name).redact(erased=lambda memo: memo == "rome.md", names=["rome.md"])
    ledger.withdraw_forgotten(
        tenant_id=name, touched=lambda c: c.source == "rome.md", gone=lambda _c: True, now=NOW + SECOND,
    )
    facts = PostgresCurrentFacts(TEST_DSN, tenant_id=name)
    facts.purge()
    while facts.reconcile(limit=1):
        pass

    replayed = project_current(ledger.events, NOW + DAY)
    assert objects(replayed) == ["paris"], "control: the replay does not give Paris back"
    listed = ledger.current(tenant_id=name, now=NOW + DAY)
    assert ledger.last_read == "table", "control: the tables did not answer"
    assert listed == replayed, f"the tables list {objects(listed)}, the replay {objects(replayed)}"
    verdict = facts.verify()
    assert verdict.matches, verdict.to_payload()


@contextmanager
def _redacted_rome(path: Path) -> Iterator[tuple[LiteStore, LiteFactLedger]]:
    """Paris, and Rome superseding it, both filed; then Rome is redacted, so the conflict key of an
    event that only names Rome is read through the superseded ids Rome's assertion stores."""
    with lite(path) as (store, ledger):
        apply(ledger, PARIS, "paris", now=NOW)
        apply(ledger, city("rome"), "rome", supersedes=(PARIS,), now=NOW + SECOND)
        LiteFactRedactor(store).redact(erased=lambda name: name == "rome.md", names=["rome.md"])
        yield store, ledger


def _store_superseded_ids(store: LiteStore, stored: str) -> None:
    """Make redacted Rome's assertion store the text `stored`, as an edited file can: no ledger
    writes anything but a list of fact ids, and the trigger dropped here refuses the update."""
    store._conn.execute("DROP TRIGGER recall_fact_ledger_no_update")
    changed = store._conn.execute(
        "UPDATE recall_fact_ledger_events SET supersedes_fact_ids = ? "
        "WHERE event_type = 'asserted' AND json_extract(fact, '$.redacted') = 1",
        (stored,),
    ).rowcount
    assert changed == 1, f"control: {changed} rows were changed, not Rome's one"


def _withdraw_rome(ledger: LiteFactLedger) -> FactEvent:
    (withdrawal,) = ledger.withdraw_forgotten(
        tenant_id=TENANT, touched=lambda c: c.source == "rome.md", gone=lambda _c: True, now=NOW + 2 * SECOND,
    )
    return withdrawal


def _listed(read: Callable[[], Sequence[FactEvent]]) -> list[object] | str:
    """The values `read` lists, or the type of the error a malformed row makes it raise."""
    try:
        return objects(read())
    except (TypeError, ValueError) as exc:
        return type(exc).__name__


@pytest.mark.parametrize(
    "stored",
    ["not json", '"rome"', "5", "null", "{}", "[5]"],
    ids=["not_json", "string", "number", "null", "object", "list_of_numbers"],
)
def test_code001_a_reconcile_refuses_malformed_superseded_ids_before_it_files_an_event_by_them(
    tmp_path: Path, stored: str,
) -> None:
    """CODE-001. A withdrawal of redacted Rome is reconciled while Rome's row stores superseded ids
    that are not a list of strings. The withdrawal's key cannot be read, so nothing is filed and
    reads replay: filed under no key, it would leave Paris hidden by tables that claim to be current.

    Red proof: red_proofs.toml#fact-current-malformed-superseded-ids-skipped, and
    red_proofs.toml#fact-current-unparsable-superseded-ids-skipped.
    """
    with _redacted_rome(tmp_path / "f.db") as (store, ledger):
        withdrawal = _withdraw_rome(LiteFactLedger(store, materialize=False))
        _store_superseded_ids(store, stored)
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)
        tables = SQLiteTables(store._conn, TENANT)
        before = tables.stored()
        assert tables.unfiled() == [withdrawal.event_id], "control: the withdrawal is not the one event to file"

        refused = False
        try:
            facts.reconcile()
        except (TypeError, ValueError):
            refused = True

        replayed = _listed(lambda: project_current(ledger.events, NOW + DAY))
        read = _listed(lambda: ledger.current(tenant_id=TENANT, now=NOW + DAY))
        assert read == replayed, f"the read answers {read}, the replay {replayed}"
        assert not facts.status().current, "the tables claim to be current without the withdrawal's key"
        assert refused, "the reconcile did not refuse"
        assert tables.stored() == before, "the refused reconcile wrote to the tables"


def test_code001_malformed_superseded_ids_do_not_fail_the_append_that_reads_them(tmp_path: Path) -> None:
    """CODE-001. Redacted Rome is withdrawn while its row stores a string for its superseded ids. The
    withdrawal is appended, the tables do not file it, and reads replay the ledger.

    Red proof: red_proofs.toml#fact-current-malformed-superseded-ids-skipped.
    """
    with _redacted_rome(tmp_path / "f.db") as (store, ledger):
        _store_superseded_ids(store, '"rome"')
        withdrawal = _withdraw_rome(ledger)

        events = ledger.events
        assert withdrawal.event_id in {event.event_id for event in events}, "the withdrawal was not appended"
        replayed = objects(project_current(events, NOW + DAY))
        assert replayed == ["paris"], "control: the replay does not give Paris back"
        read = objects(ledger.current(tenant_id=TENANT, now=NOW + DAY))
        assert read == replayed, f"the read answers {read}, the replay {replayed}"
        assert SQLiteTables(store._conn, TENANT).unfiled() == [withdrawal.event_id]


def _without(*missing: str) -> Callable[[frozenset[str]], Collection[str]]:
    """A store that serves every memo but `missing`."""
    return lambda names: names - set(missing)


def _answers(
    store: LiteStore, ledger: LiteFactLedger, served: Callable[[frozenset[str]], Collection[str]],
) -> dict[str, object]:
    """What each reader of `ledger` lists a day later: the replay, the tables, and the public
    listing from the tables and from a lagging ledger's replay, each value with its sources."""
    at = NOW + DAY
    view = current_view(SQLiteTables(store._conn, TENANT), at, served)
    assert view is not None, "control: the tables did not answer"

    def listing(read: str) -> list[tuple[object, list[str]]]:
        events, evidence = current_fact_listing(ledger, TENANT, at, served)
        assert ledger.last_read == read, f"control: the listing read the {ledger.last_read}, not the {read}"
        return [
            (value, sorted(card.source for card in evidence.get(str(event.fact_id), ())))
            for value, event in zip(objects(events), events, strict=True)
        ]

    answers: dict[str, object] = {
        "replay": objects(project_current(ledger.events, at, served)),
        "tables": objects(view.current),
        "listing from the tables": listing("table"),
    }
    store._conn.execute(f"DELETE FROM {CURRENT_EVENTS_TABLE}")
    answers["listing from the replay"] = listing("replay")
    return answers


def _all_answer(value: str | None, *sources: str) -> dict[str, object]:
    values = [] if value is None else [value]
    rows = [] if value is None else [(value, list(sources))]
    return {
        "replay": values, "tables": values, "listing from the tables": rows, "listing from the replay": rows,
    }


@pytest.mark.parametrize(("missing", "value"), [("m3.md", None), ("m1.md", "paris")])
def test_sec001_a_retired_episodes_memo_does_not_vouch_for_the_reasserted_value(
    tmp_path: Path, missing: str, value: str | None,
) -> None:
    """SEC-001. Paris from m1, Rome superseding it from m2, Paris again superseding Rome from m3.
    Only m3 stands behind the current Paris: with m3 not served nothing is listed, though m1 is
    served. With m1 missing instead, Paris is listed from m3.

    Red proof: red_proofs.toml#fact-current-served-check-partial-history.
    """
    rome = city("rome")
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "m1", now=NOW)
        apply(ledger, rome, "m2", supersedes=(PARIS,), now=NOW + SECOND)
        apply(ledger, PARIS, "m3", supersedes=(rome,), now=NOW + 2 * SECOND)
        assert _answers(store, ledger, _without(missing)) == _all_answer(value, "m3.md")


@pytest.mark.parametrize(("missing", "value"), [("c.md", None), ("a.md", "paris")])
def test_sec001_a_duplicate_standing_in_for_a_withdrawn_application_needs_its_own_memo(
    tmp_path: Path, missing: str, value: str | None,
) -> None:
    """SEC-001. Paris from a, stated again by c (a DUPLICATE), then a withdrawn while c is gone but
    not named: the DUPLICATE stands in. With c not served Paris is not listed, not even without a
    source. With a missing instead, Paris is listed from c.

    Red proof: red_proofs.toml#fact-current-served-check-partial-history.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, PARIS, "a", now=NOW)
        duplicate = apply(ledger, PARIS, "c", now=NOW + SECOND)
        assert duplicate.decision_code == "DUPLICATE", "control: c did not repeat a"
        written = ledger.withdraw_forgotten(
            tenant_id=TENANT, touched=lambda c: c.source == "a.md", gone=lambda _c: True, now=NOW + 2 * SECOND,
        )
        assert len(written) == 1, "control: the withdrawal did not take a's application alone"
        assert _answers(store, ledger, _without(missing)) == _all_answer(value, "c.md")


#: The random ledgers' values: two keys, and for `city` one value that expires while the test looks.
_VALUES = {
    "city": (PARIS, city("rome"), city("oslo", None, NOW + 2 * DAY)),
    "team": (city("red", predicate="team"), city("blue", predicate="team")),
}
_MEMOS = ("a.md", "b.md", "c.md", "d.md")


def _random_step(rng: random.Random, store: LiteStore, ledger: LiteFactLedger, position: int) -> str:
    """Append one random write to `ledger`, and say what it was."""
    now = NOW + position * SECOND
    memo = rng.choice(_MEMOS)
    kind = rng.choice(("apply", "apply", "apply", "withdraw", "retract"))
    if kind == "apply":
        values = _VALUES[rng.choice(("city", "city", "team"))]
        fact = rng.choice(values)
        recorded = [event.fact for event in ledger.events if event.event_type == "asserted"]
        others = [other for other in values if other != fact and other in recorded]
        named = rng.choice(([], others[:1], others))
        stated = rng.random() < 0.3
        step = f"apply {fact.object} from {memo} over {[other.object for other in named]}, stated={stated}"
        try:
            event = apply(ledger, fact, f"r{position}", supersedes=named, source=memo, now=now, stated=stated)
        except ValueError:
            return f"{step}: refused"
        return f"{step}: {event.decision_code}"
    gone = {memo, *rng.sample(_MEMOS, rng.randrange(3))}
    append = ledger.withdraw_forgotten if kind == "withdraw" else ledger.retract_forgotten
    append(tenant_id=TENANT, touched=lambda c: c.source == memo, gone=lambda c: c.source in gone, now=now)
    redacted = rng.random() < 0.5
    if redacted:
        LiteFactRedactor(store).redact(erased=lambda name: name == memo, names=[memo])
    return f"{kind} {memo} with {sorted(gone)} gone, redacted={redacted}"


def test_sec001_the_tables_list_what_the_replay_lists_for_any_served_set(tmp_path: Path) -> None:
    """SEC-001. On random short ledgers, after every write, at a random instant and for a random set
    of served memos, the tables list the assertions `project_current` lists.

    Red proof: red_proofs.toml#fact-current-served-check-partial-history, and
    red_proofs.toml#fact-current-duplicate-support-dropped.
    """
    compared = hidden = 0
    for seed in range(40):
        rng = random.Random(seed)
        steps: list[str] = []
        with lite(tmp_path / f"{seed}.db") as (store, ledger):
            for position in range(8):
                steps.append(_random_step(rng, store, ledger, position))
                events = ledger.events
                for _ in range(3):
                    missing = rng.sample(_MEMOS, rng.randrange(len(_MEMOS) + 1))
                    at = NOW + rng.choice((-1, 1, 3)) * DAY
                    view = current_view(SQLiteTables(store._conn, TENANT), at, _without(*missing))
                    if view is None:
                        continue
                    replayed = project_current(events, at, _without(*missing))
                    assert [event.event_id for event in view.current] == [event.event_id for event in replayed], (
                        f"seed {seed}, at {at}, without {missing}, the tables list {objects(view.current)} "
                        f"and the replay {objects(replayed)}, after {steps}"
                    )
                    compared += 1
                    hidden += len(project_current(events, at)) > len(replayed)
    assert compared > 700, f"control: the tables answered only {compared} reads"
    assert hidden > 100, f"control: a missing memo hid a fact in only {hidden} reads"


EARLIEST = datetime.min.replace(tzinfo=UTC)
LATEST = datetime.max.replace(tzinfo=UTC)
MICROSECOND = timedelta(microseconds=1)
HOUR = timedelta(hours=1)
#: Bounds whose offset puts them outside the years 1 to 9999 in UTC.
BEFORE_EARLIEST = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=2)))
PAST_LATEST = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(hours=-5)))
#: The windows of facts with such a bound; the last two lie wholly outside those years.
EXTREME_WINDOWS = {
    "until-past-latest": (None, PAST_LATEST),
    "from-before-earliest": (BEFORE_EARLIEST, None),
    "both": (BEFORE_EARLIEST, PAST_LATEST),
    "wholly-past-latest": (PAST_LATEST - HOUR, PAST_LATEST),
    "wholly-before-earliest": (BEFORE_EARLIEST, BEFORE_EARLIEST + HOUR),
}
extreme_windows = pytest.mark.parametrize("window", EXTREME_WINDOWS.values(), ids=EXTREME_WINDOWS.keys())
#: The first and last instants the tables answer for, those just inside them, and an ordinary one.
EXTREME_INSTANTS = (EARLIEST, EARLIEST + MICROSECOND, NOW, LATEST - 2 * MICROSECOND, LATEST - MICROSECOND)


def _range_error(act: Callable[[], object]) -> str | None:
    """What `act` raised because an instant is not representable, or None."""
    try:
        act()
    except (OverflowError, psycopg.DataError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


@extreme_windows
def test_num001_a_bound_outside_the_utc_years_does_not_stop_the_tables(
    tmp_path: Path, window: tuple[datetime | None, datetime | None],
) -> None:
    """NUM-001. A fact with a bound outside the years 1 to 9999 in UTC is filed when it is appended,
    rebuilt and reconciled beside an ordinary fact, and the tables list what the replay lists at each
    of `EXTREME_INSTANTS`.

    Red proof: red_proofs.toml#fact-current-bounds-not-clamped.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, city("red", *window, predicate="team"), "team")
        apply(ledger, PARIS, "paris", now=NOW + SECOND)
        facts = SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write)

        ledger.current(tenant_id=TENANT, now=NOW)
        read = ledger.last_read
        rebuilt = _range_error(facts.rebuild)
        facts.purge()
        reconciled = _range_error(facts.reconcile)
        assert (read, rebuilt, reconciled) == ("table", None, None), (
            f"after the append the read was a {read}; rebuild: {rebuilt}; reconcile: {reconciled}"
        )
        verdict = facts.verify()
        assert verdict.matches, verdict.to_payload()
        for at in EXTREME_INSTANTS:
            listed = ledger.current(tenant_id=TENANT, now=at)
            assert ledger.last_read == "table", f"{at}: the tables did not answer"
            replayed = project_current(ledger.events, at)
            assert "paris" in objects(replayed), "control: the ordinary fact is not listed"
            assert listed == replayed, f"{at}: the tables list {objects(listed)}, the replay {objects(replayed)}"


@extreme_windows
def test_num001_an_unrelated_memo_is_redacted_beside_a_bound_outside_the_utc_years(
    tmp_path: Path, window: tuple[datetime | None, datetime | None],
) -> None:
    """NUM-001. Forgetting a memo erases its value though another memo's fact has a bound outside
    the years 1 to 9999 in UTC: the redaction rebuilds the tables in its own transaction.

    Red proof: red_proofs.toml#fact-current-bounds-not-clamped.
    """
    with lite(tmp_path / "f.db") as (store, ledger):
        apply(ledger, city("red", *window, predicate="team"), "team")
        apply(ledger, PARIS, "paris", now=NOW + SECOND)
        failed = _range_error(
            lambda: LiteFactRedactor(store).redact(erased=lambda name: name == "paris.md", names=["paris.md"])
        )
        assert failed is None, f"the redaction rolled back: {failed}"
        assert objects(ledger.events) == ["red", None], "the forgotten value is still in the ledger"


@pytest.mark.parametrize(
    "window", [(None, PAST_LATEST), (BEFORE_EARLIEST, None)], ids=["past-latest", "before-earliest"],
)
def test_num001_an_application_in_force_only_outside_the_utc_years_vouches_as_in_the_replay(
    tmp_path: Path, window: tuple[datetime | None, datetime | None],
) -> None:
    """NUM-001. A set-valued key: Paris from m1, an open-ended Rome superseding it, Paris again
    from m3 superseding Oslo and not Rome. From `EARLIEST` up to, not including, `LATEST`, Rome
    hides the first Paris, so the tables hold no interval of it, and the replay counts m1 behind
    Paris: with m3 not served the read must list what the replay lists.

    Red proof: red_proofs.toml#fact-current-unstored-interval-read-as-hidden, and
    red_proofs.toml#fact-current-bounds-not-clamped.
    """
    paris, rome, oslo = (
        replace(fact, cardinality="set") for fact in (city("paris", *window), city("rome"), city("oslo"))
    )
    with lite(tmp_path / "f.db") as (_store, ledger):
        apply(ledger, oslo, "m0", now=NOW - SECOND)
        apply(ledger, paris, "m1", now=NOW)
        apply(ledger, rome, "m2", supersedes=(paris,), now=NOW + SECOND)
        apply(ledger, paris, "m3", supersedes=(oslo,), now=NOW + 2 * SECOND)
        assert objects(ledger.current(tenant_id=TENANT, now=NOW + DAY)) == ["rome", "paris"]
        assert ledger.last_read == "table", "the tables did not answer a read that checks no memo"
        for missing in ("m1.md", "m3.md"):
            replayed = project_current(ledger.events, NOW + DAY, _without(missing))
            assert objects(replayed) == ["rome", "paris"], "control: the replay does not list Paris"
            listed = ledger.current(tenant_id=TENANT, now=NOW + DAY, served=_without(missing))
            assert listed == replayed, (
                f"without {missing} the read lists {objects(listed)}, the replay {objects(replayed)}"
            )


def test_num001_every_projected_bound_is_an_instant_utc_can_represent(tmp_path: Path) -> None:
    """NUM-001. For sampled offsets and bounds near either end of the calendar, the derived intervals
    lie between `EARLIEST` and `LATEST` and, at each of `EXTREME_INSTANTS`, hold the instant exactly
    when the fact is listed at it.

    Red proof: red_proofs.toml#fact-current-bounds-not-clamped.
    """
    with lite(tmp_path / "f.db") as (_store, ledger):
        asserted = apply(ledger, PARIS, "paris")

    @settings(max_examples=200, deadline=None)
    @given(st.integers(-840, 840), st.integers(0, 172_800), st.booleans(), st.booleans())
    def check(offset: int, seconds: int, late: bool, starts: bool) -> None:
        wall = datetime.max - seconds * SECOND if late else datetime.min + seconds * SECOND
        bound = wall.replace(tzinfo=timezone(timedelta(minutes=offset)))
        event = replace(asserted, fact=city("paris", *((bound, None) if starts else (None, bound))))
        derived = [
            (low, high)
            for projection in derive_tables([event]).projections.values()
            for _event_id, _fact_id, low, high in projection.intervals
        ]
        assert all(EARLIEST <= low < high <= LATEST for low, high in derived), derived
        for at in EXTREME_INSTANTS:
            assert any(low <= at < high for low, high in derived) == bool(project_current([event], at)), at

    check()


@requires_db
def test_num001_postgres_verifies_bounds_outside_the_utc_years() -> None:
    """NUM-001 on PostgreSQL, which can store such bounds: verify must read every row, and the tables
    list what the replay lists at each of `EXTREME_INSTANTS`.

    Red proof: red_proofs.toml#fact-current-bounds-not-clamped.
    """
    name = f"current-{uuid4().hex}"
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=name)
    for position, (label, window) in enumerate(EXTREME_WINDOWS.items()):
        fact = city("red", *window, predicate=label)
        apply(ledger, fact, label, now=NOW + position * SECOND, tenant=name)
    facts = PostgresCurrentFacts(TEST_DSN, tenant_id=name)
    failed = _range_error(facts.verify)
    assert failed is None, f"verify could not read the tables: {failed}"
    verdict = facts.verify()
    assert verdict.matches, verdict.to_payload()
    for at in EXTREME_INSTANTS:
        listed = ledger.current(tenant_id=name, now=at)
        assert ledger.last_read == "table", f"{at}: the tables did not answer"
        assert listed == project_current(ledger.events, at), f"{at}: the tables list {objects(listed)}"


@requires_db
@pytest.mark.parametrize(
    ("window", "column", "stored"),
    [
        ((None, PAST_LATEST), "valid_until", "10000-01-01 04:59:59+00"),
        ((BEFORE_EARLIEST, None), "valid_from", "0001-12-31 22:00:00+00 BC"),
    ],
    ids=["until-past-latest", "from-before-earliest"],
)
def test_num001_postgres_verify_reports_a_bound_an_older_build_stored_outside_the_utc_years(
    window: tuple[datetime | None, datetime | None], column: str, stored: str,
) -> None:
    """NUM-001, FA-1-1. An older build stored such a bound as the fact gave it, and PostgreSQL holds
    it: verify reports that interval, and only it, and a rebuild replaces it.

    Red proof: red_proofs.toml#fact-current-unreadable-bound-loaded.
    """
    name = f"current-{uuid4().hex}"
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=name)
    apply(ledger, city("red", *window, predicate="team"), "team", tenant=name)
    apply(ledger, PARIS, "paris", now=NOW + SECOND, tenant=name)
    edge = next(event.event_id for event in ledger.events if event.fact and event.fact.predicate == "team")
    facts = PostgresCurrentFacts(TEST_DSN, tenant_id=name)
    assert facts.verify().matches, "control: the tables did not match before the older row"
    with facts._connect() as conn:
        older = conn.execute(
            f"UPDATE {CURRENT_TABLE} SET {column} = %s::timestamptz WHERE tenant_id = %s AND event_id = %s",
            (stored, name, edge),
        )
        assert older.rowcount == 1, "control: the fact has no stored interval"

    failed = _range_error(facts.verify)
    assert failed is None, f"verify could not read the older build's row: {failed}"
    verdict = facts.verify()
    assert not verdict.matches
    assert (verdict.intervals_missing, verdict.intervals_extra) == ((edge,), (edge,))
    facts.rebuild()
    assert facts.verify().matches, facts.verify().to_payload()


#: Reads before `EARLIEST` and at or past `LATEST`, where the sentinels that stand for an open end no
#: longer bound the instant, and the nearest instants the tables answer for, offsets included.
OUTSIDE_INSTANTS = {
    "past-latest": PAST_LATEST,
    "just-past-latest": (LATEST - HOUR).replace(tzinfo=timezone(-HOUR)) + MICROSECOND,
    "latest": LATEST,
    "just-before-earliest": (EARLIEST + HOUR).replace(tzinfo=timezone(HOUR)) - MICROSECOND,
    "before-earliest": BEFORE_EARLIEST,
}
INSIDE_INSTANTS = {
    "earliest": (EARLIEST + HOUR).replace(tzinfo=timezone(HOUR)),
    "before-latest": (LATEST - HOUR - MICROSECOND).replace(tzinfo=timezone(-HOUR)),
}
read_instants = pytest.mark.parametrize(
    ("at", "source"),
    [(at, "replay") for at in OUTSIDE_INSTANTS.values()] + [(at, "table") for at in INSIDE_INSTANTS.values()],
    ids=[*OUTSIDE_INSTANTS, *INSIDE_INSTANTS],
)


def _check_read_at(ledger: LiteFactLedger | PostgresFactLedger, tenant: str, at: datetime, source: str) -> None:
    """The ledger's read at `at` lists an open-ended fact as the replay does, and comes from `source`."""
    apply(ledger, PARIS, "paris", tenant=tenant)
    listed: list[FactEvent] = []
    failed = _range_error(lambda: listed.extend(ledger.current(tenant_id=tenant, now=at)))
    assert failed is None, f"the read at {at} raised {failed}"
    replayed = project_current(ledger.events, at)
    assert objects(replayed) == ["paris"], "control: the replay does not list the open-ended fact"
    assert tuple(listed) == replayed, f"{at}: the read lists {objects(listed)}, the replay {objects(replayed)}"
    assert ledger.last_read == source, f"{at}: the read was a {ledger.last_read}"


@read_instants
def test_num002_a_read_outside_the_utc_years_lists_what_the_replay_lists(
    tmp_path: Path, at: datetime, source: str,
) -> None:
    """NUM-002. A read before `EARLIEST`, or at or past `LATEST`, replays the ledger, which lists an
    open-ended fact there; `EARLIEST` and the instant before `LATEST` are read from the tables.

    Red proof: red_proofs.toml#fact-current-now-outside-utc-years.
    """
    with lite(tmp_path / "f.db") as (_store, ledger):
        _check_read_at(ledger, TENANT, at, source)


@requires_db
@read_instants
def test_num002_postgres_reads_outside_the_utc_years_as_the_replay_does(at: datetime, source: str) -> None:
    """NUM-002 on PostgreSQL, whose tables hold an open end as the last instant of those years, so
    a later one matched no row and the fact was left out of the answer.

    Red proof: red_proofs.toml#fact-current-now-outside-utc-years.
    """
    name = f"current-{uuid4().hex}"
    _check_read_at(PostgresFactLedger(TEST_DSN, tenant_id=name), name, at, source)


class _CountedConnection:
    """A SQLite connection that counts the `execute` and `executemany` calls made through it."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.calls = 0

    def execute(self, sql: str, params: Sequence[object] = ()) -> sqlite3.Cursor:
        self.calls += 1
        return self._conn.execute(sql, params)

    def executemany(self, sql: str, rows: Sequence[Sequence[object]]) -> sqlite3.Cursor:
        self.calls += 1
        return self._conn.executemany(sql, rows)


def _fill_keys(ledger: LiteFactLedger | PostgresFactLedger, tenant: str, keys: int) -> None:
    """One value on each of `keys` conflict keys, the first split by a bounded successor and the
    second withdrawn."""
    for position in range(keys):
        apply(ledger, city("red", predicate=f"p{position}"), f"r{position}", tenant=tenant)
    if keys:
        fix = city("blue", NOW, NOW + DAY, predicate="p0")
        apply(ledger, fix, "fix", supersedes=(city("red", predicate="p0"),), tenant=tenant)
        ledger.withdraw_forgotten(tenant_id=tenant, touched=lambda c: c.source == "r1.md", gone=lambda _c: True)


def _check_rebuilt(
    ledger: LiteFactLedger | PostgresFactLedger, facts: SQLiteCurrentFacts | PostgresCurrentFacts, keys: int,
) -> None:
    """The rebuilt tables answer as the replay does, inside the split window and after it."""
    verdict = facts.verify()
    assert verdict.matches, f"{keys} keys: {verdict.to_payload()}"
    for at in (NOW, NOW + 2 * DAY):
        replayed = project_current(ledger.events, at)
        assert len(replayed) == max(keys - 1, 0), f"control: {keys} keys, the replay lists {len(replayed)}"
        listed = ledger.current(tenant_id=ledger.tenant_id, now=at)
        assert ledger.last_read == "table", f"{keys} keys at {at}: the tables did not answer"
        assert listed == replayed, f"{keys} keys at {at}: the tables list {len(listed)} facts"


def test_perf001_a_rebuild_issues_as_many_statements_for_many_keys_as_for_few(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERF-001. A forget that erases a value rebuilds the tenant's tables under its exclusive lock,
    so the number of `execute` and `executemany` calls a rebuild makes must not grow with the
    tenant's conflict keys. Covers a tenant with no events, and one with more live events than fit
    one id batch (lowered to 5).

    Red proof: red_proofs.toml#fact-current-rebuild-per-key, red_proofs.toml#fact-current-rebuild-live.
    """
    monkeypatch.setattr("recall.fact_current._SQLITE_BATCH", 5)
    calls: dict[int, int] = {}
    for keys in (0, 3, 30):
        with lite(tmp_path / f"{keys}.db") as (store, ledger):
            _fill_keys(ledger, TENANT, keys)
            counted = _CountedConnection(store._conn)
            with store._write():
                rebuild_tables(SQLiteTables(counted, TENANT))  # type: ignore[arg-type]  # the calls SQLiteTables makes
            calls[keys] = counted.calls
            _check_rebuilt(ledger, SQLiteCurrentFacts(store._conn, tenant_id=TENANT, write=store._write), keys)
    assert calls[30] == calls[3], f"calls made, by number of keys: {calls}"


@requires_db
def test_perf001_postgres_rebuild_issues_as_many_statements_for_many_keys_as_for_few() -> None:
    """PERF-001 on PostgreSQL, counting the same calls on a psycopg cursor.

    Red proof: red_proofs.toml#fact-current-rebuild-per-key, red_proofs.toml#fact-current-rebuild-live.
    """
    calls: list[int] = []

    class Counted(psycopg.Cursor[Any]):
        def execute(self, *args: Any, **kwargs: Any) -> Counted:
            calls[-1] += 1
            return super().execute(*args, **kwargs)

        def executemany(self, *args: Any, **kwargs: Any) -> None:
            calls[-1] += 1
            super().executemany(*args, **kwargs)

    for keys in (0, 3, 12):
        name = f"current-{uuid4().hex}"
        ledger = PostgresFactLedger(TEST_DSN, tenant_id=name)
        _fill_keys(ledger, name, keys)
        facts = PostgresCurrentFacts(TEST_DSN, tenant_id=name)
        with facts._connect() as conn, conn.transaction():
            conn.cursor_factory = Counted
            calls.append(0)
            facts.rebuild_in(conn)
        _check_rebuilt(ledger, facts, keys)
    assert calls[2] == calls[1], f"calls made for 0, 3 and 12 keys: {calls}"


class _ExplainingConnection:
    """A SQLite connection that keeps the query plan of every statement executed through it."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.plans: list[str] = []

    def execute(self, sql: str, params: Sequence[object] = ()) -> sqlite3.Cursor:
        steps = self._conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
        self.plans.append("\n".join(str(step[3]) for step in steps))
        return self._conn.execute(sql, params)


def test_perf002_a_read_at_an_instant_is_bounded_by_the_intervals_end(tmp_path: Path) -> None:
    """PERF-002. The current facts of a tenant are read through an index on when an interval ends,
    so closed history is skipped rather than walked. A lite file made before that index existed
    gets it when its fact ledger is opened.

    Red proof: red_proofs.toml#fact-current-instant-index.
    """
    path = tmp_path / "f.db"
    with lite(path) as (store, ledger):
        for position in range(6):
            closed = city(f"city-{position}", NOW - 2 * DAY, NOW - DAY)
            apply(ledger, replace(closed, subject=f"closed-{position}"), f"closed-{position}")
        apply(ledger, PARIS, "paris")
        store._conn.execute("DROP INDEX IF EXISTS recall_fact_current_instant_idx")
        store._conn.commit()
    with lite(path) as (store, _ledger):
        explained = _ExplainingConnection(store._conn)
        listed = SQLiteTables(explained, TENANT).intervals_at(NOW)  # type: ignore[arg-type]  # the calls intervals_at makes
        assert listed is not None and len(listed) == 1, f"control: the read lists {listed}"
        [plan] = explained.plans
    assert "COVERING INDEX recall_fact_current_instant_idx (tenant_id=? AND valid_until>?)" in plan, plan
