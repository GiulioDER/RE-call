"""Observations of a fact key: the fit rule, the write gate, the successor rule, expiry, removal,
and the listing that serves a refuted fact beside the observation that refuted it."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from recall.fact_ledger import SQLiteFactLedger
from recall.fact_observations import (
    Observation,
    Provenance,
    SQLiteObservationStore,
    contradiction,
    live,
    misfits,
    new_observation_id,
    removal,
    values_equal,
)
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_controller import (
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    InMemoryFactLedger,
    ProvenanceController,
    listing_payload,
    project_current,
)
from recall.types import AtomicFact
from tests.fact_fixtures import evidence_card

TENANT = "tenant-observations"
GEN = "generation-observations"
NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def port(value: object, *, start: datetime | None = None, end: datetime | None = None) -> AtomicFact:
    return AtomicFact("ops", "billing service", "port", value, valid_from=start, valid_until=end)


def seen(
    value: object, *, at: datetime = NOW, expires: datetime | None = None,
    provenance: Provenance = "captured-server", predicate: str = "port",
) -> Observation:
    return Observation(
        observation_id=new_observation_id(), tenant_id=TENANT, row_kind="observed",
        namespace="ops", subject="billing service", predicate=predicate, recorded_at=at,
        writer="test", value=value, observed_at=at, expires_at=expires,
        provenance=provenance,
        probe="port-probe", method="probe port-probe (file, number)",
    )


# -- the fit rule ----------------------------------------------------------------------------


def test_a_number_and_its_text_are_one_value() -> None:
    assert values_equal(5432, "5432")
    assert values_equal("5432.0", 5432)
    assert not values_equal(5432, "5433")
    assert not values_equal(True, "true") and not values_equal(True, 1)
    assert values_equal({"a": [1]}, {"a": [1]}) and not values_equal({"a": 1}, {"a": 2})


def test_a_claim_misfits_only_inside_its_window_and_on_another_value() -> None:
    """red_proofs.toml#observation-fit-ignores-the-window"""
    observation = seen(5433)
    assert misfits(port(5432), NOW, observation)
    assert not misfits(port(5433), NOW, observation)
    assert not misfits(port(5432, end=NOW), NOW, observation), "the window ends before the observation"
    assert not misfits(port(5432, start=NOW + timedelta(seconds=1)), NOW, observation)
    assert misfits(port(5432, start=NOW - timedelta(days=1), end=NOW + timedelta(days=1)), NOW, observation)


def test_only_a_live_captured_unexpired_observation_of_the_same_single_valued_key_judges() -> None:
    """red_proofs.toml#observation-judges-after-expiry"""
    expires = NOW + timedelta(hours=1)
    observation = seen(5433, expires=expires)
    assert misfits(port(5432), expires - timedelta(seconds=1), observation)
    assert not misfits(port(5432), expires, observation), "an expired observation judged a later claim"
    assert misfits(port(5432), NOW, seen(5433, provenance="captured-local"))
    assert not misfits(port(5432), NOW, seen(5433, provenance="reported"))
    email = AtomicFact("ops", "billing service", "email", "a@example.test")
    assert not misfits(email, NOW, seen("b@example.test", predicate="email"))
    gone = removal(observation, writer="operator", now=NOW)
    assert live([observation, gone]) == ()
    assert contradiction(port(5432), NOW, [observation, gone]) is None


# -- the controller ---------------------------------------------------------------------------


class Env:
    """A controller over one ledger and a list of observations, with a clock the test moves."""

    def __init__(self, ledger: Any) -> None:
        self.ledger = ledger
        self.cards = EvidenceCardStore()
        self.clock = NOW
        self.observations: list[Observation] = []

    def apply(self, fact: AtomicFact, memo: str, rid: str, links: tuple[str, ...] = ()) -> Any:
        card = evidence_card(fact, tenant=TENANT, generation=GEN, chunk=f"chunk-{memo}", source=memo, links=links)
        self.cards.put([card])
        controller = ProvenanceController(
            tenant_id=TENANT, generation_id=GEN, cards=self.cards, ledger=self.ledger,
            source_digest_for=lambda _card: "digest", now=lambda: self.clock, writer="observations",
            observations=lambda _fact: tuple(self.observations),
        )
        return controller.apply_fact(FactApplicationRequest(fact, (card.card_id,), rid))

    def listing(self) -> dict[str, Any]:
        events = self.ledger.current(tenant_id=TENANT, now=self.clock)
        return listing_payload(events, {}, None, self.observations)


LEDGERS: dict[str, Callable[[Path], Any]] = {
    "memory": lambda _tmp: InMemoryFactLedger(),
    "sqlite": lambda tmp: SQLiteFactLedger(str(tmp / "ledger.db"), tenant_id=TENANT),
    "lite": lambda tmp: LiteFactLedger(LiteStore(tmp / "lite.db", dim=4, tenant=TENANT)),
}


@pytest.fixture(params=sorted(LEDGERS))
def env(request: pytest.FixtureRequest, tmp_path: Path) -> Env:
    return Env(LEDGERS[request.param](tmp_path))


def test_a_claim_that_contradicts_an_observation_is_refused_and_not_recorded(env: Env) -> None:
    """red_proofs.toml#observation-gate-removed"""
    env.observations.append(seen(5433))
    decision = env.apply(port(5432), "m1.md", "r1")
    assert decision.code == DecisionCode.CONTRADICTS_OBSERVATION, decision
    assert env.observations[0].observation_id in decision.detail
    assert env.ledger.request_event(tenant_id=TENANT, request_id="r1") is None, "the refusal was recorded"
    assert env.apply(port(5433), "m2.md", "r2").code == DecisionCode.APPLIED


def test_the_measured_value_replaces_a_refuted_one_without_a_link(env: Env) -> None:
    """red_proofs.toml#observation-successor-still-conflicts"""
    assert env.apply(port(5432), "m1.md", "r1").code == DecisionCode.APPLIED
    env.clock = NOW + timedelta(minutes=5)
    env.observations.append(seen(5433, at=env.clock))
    listing = env.listing()
    assert listing["facts"] == [] and [r["fact"]["object"] for r in listing["refuted"]] == [5432]
    assert listing["refuted"][0]["refuted_by"][0]["value"] == 5433
    decision = env.apply(port(5433), "m2.md", "r2")
    assert decision.code == DecisionCode.APPLIED, decision
    listing = env.listing()
    assert [f["fact"]["object"] for f in listing["facts"]] == [5433]
    assert listing["contested"] == []
    assert [o["value"] for o in listing["facts"][0]["observations"]] == [5433]


def test_removing_the_observation_restores_what_it_caused(env: Env) -> None:
    env.apply(port(5432), "m1.md", "r1")
    observation = seen(5433, at=NOW + timedelta(minutes=1))
    env.observations.append(observation)
    env.clock = NOW + timedelta(minutes=2)
    assert env.listing()["facts"] == []
    env.observations.append(removal(observation, writer="operator", now=env.clock))
    assert [f["fact"]["object"] for f in env.listing()["facts"]] == [5432]
    assert env.listing()["refuted"] == []
    assert env.apply(port(5432), "m1b.md", "r2").code in {DecisionCode.APPLIED, DecisionCode.DUPLICATE}


def test_an_expired_observation_keeps_what_it_refuted_but_does_not_judge_later_claims(env: Env) -> None:
    env.apply(port(5432), "m1.md", "r1")
    env.observations.append(seen(5433, at=NOW + timedelta(minutes=1), expires=NOW + timedelta(hours=1)))
    env.clock = NOW + timedelta(hours=2)
    assert [r["fact"]["object"] for r in env.listing()["refuted"]] == [5432], "expiry gave a refuted fact back"
    assert env.apply(port(5434), "m3.md", "r3", links=("m1.md",)).code == DecisionCode.APPLIED


def test_a_refuted_value_returns_only_with_a_window_that_excludes_its_refutation(env: Env) -> None:
    at = NOW + timedelta(minutes=1)
    env.observations.append(seen(5433, at=at))
    assert env.apply(port(5432), "m1.md", "r1").code == DecisionCode.CONTRADICTS_OBSERVATION
    history = port(5432, start=NOW - timedelta(days=30), end=at)
    assert env.apply(history, "m2.md", "r2").code == DecisionCode.APPLIED


def test_a_failed_observation_read_refuses_the_write() -> None:
    ledger = InMemoryFactLedger()
    cards = EvidenceCardStore()
    card = evidence_card(port(5432), tenant=TENANT, generation=GEN, chunk="c", source="m.md")
    cards.put([card])

    def broken(_fact: AtomicFact) -> tuple[Observation, ...]:
        raise OSError("observation table unreachable")

    controller = ProvenanceController(
        tenant_id=TENANT, generation_id=GEN, cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, observations=broken,
    )
    decision = controller.apply_fact(FactApplicationRequest(port(5432), (card.card_id,), "r1"))
    assert decision.code == DecisionCode.LEDGER_UNAVAILABLE and "OSError" in decision.detail
    assert project_current(ledger.events, NOW) == ()


# -- the lite store's table --------------------------------------------------------------------


def test_the_lite_table_round_trips_and_is_append_only(tmp_path: Path) -> None:
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    table = SQLiteObservationStore(store)
    first = table.append(seen(5433, expires=NOW + timedelta(days=1)))
    table.append(seen({"nested": [1, "a"]}, predicate="config"))
    rows = table.rows(first.key)
    assert rows == (first,), rows
    assert len(table.rows()) == 2
    with pytest.raises(Exception, match="append-only"):
        store._conn.execute("UPDATE recall_fact_observations SET value = '1'")
    with pytest.raises(Exception, match="append-only"):
        store._conn.execute("DELETE FROM recall_fact_observations")


def _replace_first_observation(store: LiteStore, rowid: str, observation_id: str) -> tuple[str | None, bool]:
    """Why the file refused an `INSERT OR REPLACE` of its first observation with another value
    (None: it did not), and whether its rows are unchanged."""
    everything = "SELECT rowid, * FROM recall_fact_observations ORDER BY rowid"
    columns = [row[1] for row in store._conn.execute("PRAGMA table_info(recall_fact_observations)")]
    new = {"observation_id": observation_id, "value": "'1'"}
    before = store._conn.execute(everything).fetchall()
    refused = None
    try:
        store._conn.execute(
            f"INSERT OR REPLACE INTO recall_fact_observations (rowid, {', '.join(columns)}) "
            f"SELECT {rowid}, {', '.join(new.get(name, name) for name in columns)} "
            "FROM recall_fact_observations ORDER BY rowid LIMIT 1"
        )
    except sqlite3.IntegrityError as error:
        refused = str(error)
    return refused, store._conn.execute(everything).fetchall() == before


@pytest.mark.parametrize(("rowid", "observation_id"), [
    pytest.param("NULL", "observation_id", id="observation_id"),
    pytest.param("rowid", "'obs_other'", id="rowid"),
])
def test_a_stored_lite_observation_cannot_be_replaced(
    tmp_path: Path, rowid: str, observation_id: str
) -> None:
    """Whichever key the new row shares with it
    (`red_proofs.toml#fact-ledger-sqlite-observation-replace-by-id`,
    `red_proofs.toml#fact-ledger-sqlite-observation-replace-by-rowid`); a new one is still appended."""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    table = SQLiteObservationStore(store)
    first = table.append(seen(5433))
    refused = _replace_first_observation(store, rowid, observation_id)
    assert refused == ("recall fact observations are append-only", True)
    second = table.append(seen(5434, at=NOW + timedelta(minutes=1)))
    assert table.rows() == (first, second)


@pytest.mark.parametrize("rowid", [-1, -2, -3])
def test_a_stored_negative_observation_rowid_does_not_stop_the_appends(tmp_path: Path, rowid: int) -> None:
    """An older file may hold one
    (`red_proofs.toml#fact-ledger-sqlite-observation-negative-rowid-blocks-appends`)."""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    SQLiteObservationStore(store).append(seen(5433))
    store._conn.execute("DROP TRIGGER recall_fact_observations_no_update")
    store._conn.execute("UPDATE recall_fact_observations SET rowid = ?", (rowid,))
    table = SQLiteObservationStore(store)
    refused = None
    try:
        for n in range(1, 4):
            table.append(seen(5433 + n, at=NOW + timedelta(minutes=n)))
    except sqlite3.IntegrityError as error:
        refused = str(error)
    rowids = store._conn.execute("SELECT rowid FROM recall_fact_observations ORDER BY rowid").fetchall()
    assert (refused, rowids) == (None, [(rowid + n,) for n in range(4)])


def test_an_older_lite_file_opens_its_observations_while_another_connection_writes(tmp_path: Path) -> None:
    """Opening them needs no write lock (`red_proofs.toml#fact-ledger-sqlite-observation-open-adds-the-trigger`)."""
    path = tmp_path / "lite.db"
    store = LiteStore(path, dim=4, tenant=TENANT)
    first = SQLiteObservationStore(store).append(seen(5433))
    store._conn.execute("DROP TRIGGER IF EXISTS recall_fact_observations_no_replace")
    store._conn.execute("PRAGMA busy_timeout = 100")
    writer = sqlite3.connect(path, isolation_level=None)
    listed, refused = None, None
    try:
        writer.execute("BEGIN IMMEDIATE")
        listed = SQLiteObservationStore(store).rows()
    except sqlite3.OperationalError as error:
        refused = str(error)
    finally:
        writer.close()
    assert (listed, refused) == ((first,), None)


def test_an_older_lite_file_refuses_a_replaced_observation_once_written(tmp_path: Path) -> None:
    """A file made without the trigger gains it with its next observation
    (`red_proofs.toml#fact-ledger-sqlite-observation-replace-is-not-watched`,
    `red_proofs.toml#fact-ledger-sqlite-observation-write-adds-no-trigger`)."""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    SQLiteObservationStore(store).append(seen(5433))
    store._conn.execute("DROP TRIGGER IF EXISTS recall_fact_observations_no_replace")
    assert _replace_first_observation(store, "NULL", "observation_id") == (None, False)
    SQLiteObservationStore(store).append(seen(5434, at=NOW + timedelta(minutes=1)))
    refused = _replace_first_observation(store, "NULL", "observation_id")
    assert refused == ("recall fact observations are append-only", True)
