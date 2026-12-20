"""Observations of a fact key: the fit rule, the write gate, the successor rule, expiry, removal,
and the listing that serves a refuted fact beside the observation that refuted it."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall import fact_observations
from recall.fact_events import FactEvent
from recall.fact_ledger import SQLiteFactLedger
from recall.fact_observations import (
    Observation,
    Provenance,
    SQLiteObservationStore,
    contradiction,
    live,
    misfits,
    new_observation_id,
    refutations,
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
    current_fact_listing,
    listing_payload,
    project_current,
)
from recall.types import AtomicFact, Chunk, FactCardinality
from recall.application import provenance
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.fact_fixtures import evidence_card
from tests.test_fact_current import apply as state_fact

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


#: Two texts that read as one number but name different things, and then one number that no JSON
#: float holds in two spellings: its `number` parser answers text, so it compares as text.
OTHER_TEXTS = [
    ("3.1", "3.10"), ("0042", "42"), ("1e5", "100000"),
    ("12345678901234567890.1", "12345678901234567890.10"),
]


@pytest.mark.parametrize(("claimed", "measured"), OTHER_TEXTS)
def test_two_texts_are_one_value_only_when_they_are_the_same_text(claimed: str, measured: str) -> None:
    """red_proofs.toml#observation-texts-compared-as-numbers"""
    assert not values_equal(claimed, measured)
    assert values_equal(measured, measured)


#: A number written with more digits than a float holds, and the float it rounds to.
LONG_NUMBERS = [
    pytest.param("0.123456789012345678901", 0.123456789012345678901, id="fraction"),
    pytest.param("0.1234567890123456789010", 0.123456789012345678901, id="trailing-zero"),
    pytest.param(12345678901234567890, 12345678901234567890.0, id="integer"),
]


@pytest.mark.parametrize(("exact", "rounded"), LONG_NUMBERS)
def test_a_number_fits_the_float_it_rounds_to(exact: object, rounded: float) -> None:
    """red_proofs.toml#observation-long-number-refuted-by-its-float"""
    assert values_equal(exact, rounded)
    assert values_equal(rounded, exact)


@pytest.mark.parametrize(("exact", "other"), [
    pytest.param("0.123456789012345688901", 0.123456789012345678901, id="next-float"),
    pytest.param("1e-400", 0.0, id="underflow"),
    pytest.param(10**400, 1.7976931348623157e308, id="overflow"),
])
def test_a_number_does_not_fit_another_float(exact: object, other: float) -> None:
    """red_proofs.toml#observation-tiny-number-fits-zero, by the `underflow` case."""
    assert not values_equal(exact, other)
    assert not values_equal(other, exact)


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


def asserted(event_id: str, fact: AtomicFact, at: datetime = NOW) -> FactEvent:
    return FactEvent(
        event_id=event_id, event_type="asserted", tenant_id=TENANT, generation_id=GEN, fact=fact,
        fact_id=f"fact-{event_id}", evidence_cards=(), supersedes_fact_ids=(), request_id=event_id,
        writer="test", decision_code=DecisionCode.APPLIED, policy_version="1", controller_version=1,
        created_at=at,
    )


def test_refutations_hash_keys_once_per_row_not_once_per_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#observation-refutations-hash-every-pair"""
    hashed: list[str] = []
    original = fact_observations.fact_conflict_key

    def counted(fact: AtomicFact) -> str:
        hashed.append(fact.subject)
        return original(fact)

    monkeypatch.setattr(fact_observations, "fact_conflict_key", counted)

    def hashes(size: int) -> int:
        events = [asserted(f"e{n}", replace(port(1), subject=f"service {n}")) for n in range(size)]
        rows = [replace(seen(2), subject=f"service {n}") for n in range(size)]
        hashed.clear()
        assert refutations(events, rows) == {f"e{n}": (rows[n],) for n in range(size)}
        return len(hashed)

    assert hashes(32) <= 2 * hashes(16)


def test_refutations_hash_one_key_once_per_row_not_once_per_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#observation-refutations-hash-each-pair-of-one-key"""
    hashed: list[str] = []
    original = fact_observations.fact_conflict_key

    def counted(fact: AtomicFact) -> str:
        hashed.append(fact.subject)
        return original(fact)

    monkeypatch.setattr(fact_observations, "fact_conflict_key", counted)
    events = [asserted(f"e{n}", port(n)) for n in range(16)]
    rows = [seen(100 + n, at=NOW + timedelta(seconds=n)) for n in range(16)]
    found = refutations(events, rows)
    assert found == {f"e{n}": tuple(rows) for n in range(16)}
    assert len(hashed) <= len(events) + len(rows)


def test_refutations_read_a_facts_cardinality_once_not_once_per_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#observation-refutations-read-cardinality-per-pair"""
    read: list[object] = []
    original = fact_observations.predicate_cardinality

    def counted(fact: AtomicFact) -> str:
        read.append(fact.object)
        return original(fact)

    monkeypatch.setattr(fact_observations, "predicate_cardinality", counted)
    events = [asserted(f"e{n}", port(n)) for n in range(16)]
    rows = [seen(100 + n, at=NOW + timedelta(seconds=n)) for n in range(16)]
    assert refutations(events, rows) == {f"e{n}": tuple(rows) for n in range(16)}
    assert len(read) <= len(events)


def test_refutations_are_every_misfit_of_every_pair_in_observed_order() -> None:
    """red_proofs.toml#observation-refutations-keep-one-row-per-key"""
    minute = timedelta(minutes=1)
    other = {"region": "eu"}
    rows = [
        seen(5435, at=NOW + 3 * minute),
        seen(5433, at=NOW + minute),
        seen(5434, at=NOW + 2 * minute, expires=NOW + 4 * minute),
        seen(5436, at=NOW + minute, provenance="reported"),
        replace(seen(9, at=NOW + 2 * minute), subject="search service"),
        replace(seen(8, at=NOW), subject="search service"),
        replace(seen(7), context=other),
        seen("b@example.test", predicate="email"),
    ]
    gone = seen(5437, at=NOW + 2 * minute)
    rows += [gone, removal(gone, writer="operator", now=NOW + 3 * minute)]
    events = [
        asserted("late", port(5432), NOW + 5 * minute),
        asserted("early", port(5432)),
        asserted("fits one", port(5433)),
        asserted("windowed", port(5432, end=NOW + 2 * minute)),
        asserted("search", replace(port(9), subject="search service")),
        asserted("context", replace(port(5432), context=other)),
        asserted("unmeasured", replace(port(5432), subject="mail service")),
        asserted("email", AtomicFact("ops", "billing service", "email", "a@example.test")),
        replace(asserted("redacted", port(5432)), fact=None),
    ]
    ordered = sorted(live(rows), key=lambda row: (row.observed_at, row.recorded_at))
    pairs = {
        event.event_id: tuple(row for row in ordered if misfits(event.fact, event.created_at, row))
        for event in events if event.fact is not None
    }
    found = refutations(events, rows)
    assert list(found.items()) == [(event_id, refuting) for event_id, refuting in pairs.items() if refuting]
    assert {event_id: [row.value for row in refuting] for event_id, refuting in found.items()} == {
        "late": [5433, 5435], "early": [5433, 5434, 5435], "fits one": [5434, 5435],
        "windowed": [5433], "search": [8], "context": [7],
    }


# -- the controller ---------------------------------------------------------------------------


class Env:
    """A controller over one ledger and a list of observations, with a clock the test moves."""

    def __init__(self, ledger: Any, tenant: str = TENANT) -> None:
        self.ledger = ledger
        self.tenant = tenant
        self.cards = EvidenceCardStore()
        self.clock = NOW
        self.observations: list[Observation] = []
        self.served: Any = None

    def apply(self, fact: AtomicFact, memo: str, rid: str, links: tuple[str, ...] = ()) -> Any:
        card = evidence_card(fact, tenant=self.tenant, generation=GEN, chunk=f"chunk-{memo}", source=memo, links=links)
        self.cards.put([card])
        controller = ProvenanceController(
            tenant_id=self.tenant, generation_id=GEN, cards=self.cards, ledger=self.ledger,
            source_digest_for=lambda _card: "digest", now=lambda: self.clock, writer="observations",
            observations=lambda _fact: tuple(self.observations), served_sources=self.served,
        )
        return controller.apply_fact(FactApplicationRequest(fact, (card.card_id,), rid))

    def listing(self) -> dict[str, Any]:
        events = self.ledger.current(tenant_id=self.tenant, now=self.clock)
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


@pytest.mark.parametrize("cardinality", ["set", "event"])
def test_a_claim_that_declares_itself_multi_valued_is_still_judged(env: Env, cardinality: FactCardinality) -> None:
    """red_proofs.toml#observation-claim-declares-itself-unjudged"""
    claim = replace(port(9999), cardinality=cardinality)
    assert env.apply(claim, "m1.md", "r1").code == DecisionCode.APPLIED
    env.observations.append(seen(5432))
    later = env.apply(replace(claim, object=9998), "m2.md", "r2").code
    listing = env.listing()
    served, refuted = ([row["fact"]["object"] for row in listing[half]] for half in ("facts", "refuted"))
    assert (later, served, refuted) == (DecisionCode.CONTRADICTS_OBSERVATION, [], [9999])


def judged(env: Env, table: Any, claim: AtomicFact, observation: Observation) -> tuple[list[object], list[object], bool]:
    """Apply `claim`, store `observation` in `table`, and answer what the listing serves, what it
    refutes, and whether the same claim, sent again, is refused."""
    assert env.apply(claim, "m1.md", "r1").code == DecisionCode.APPLIED
    table.append(observation)
    env.observations.extend(table.rows())
    listing = env.listing()
    served, refuted = ([row["fact"]["object"] for row in listing[half]] for half in ("facts", "refuted"))
    return served, refuted, env.apply(claim, "m2.md", "r2").code == DecisionCode.CONTRADICTS_OBSERVATION


#: A context and a value holding a float that PostgreSQL's jsonb spells otherwise.
RESPELLED = [
    pytest.param({"n": 1e16}, 5433, id="context-exponent"),
    pytest.param({"n": -0.0}, 5433, id="context-negative-zero"),
    pytest.param({"env": "prod"}, [-0.0], id="value-negative-zero"),
    pytest.param({"env": "prod"}, {"n": 1e16}, id="value-exponent"),
    pytest.param({"env": "prod"}, 1e16, id="value-scalar"),
]


def spelled(rows: tuple[Observation, ...]) -> list[str]:
    """Each row's key, context and value as JSON text: `==` takes -0.0 for 0.0 and 1e16 for an int."""
    return [json.dumps([row.key, row.context, row.value], sort_keys=True) for row in rows]


def lite_env(path: Path) -> tuple[Env, SQLiteObservationStore]:
    store = LiteStore(path, dim=4, tenant=TENANT)
    return Env(LiteFactLedger(store)), SQLiteObservationStore(store)


@pytest.mark.parametrize(("claimed", "measured"), OTHER_TEXTS)
def test_a_text_fact_is_refuted_by_another_measured_text(tmp_path: Path, claimed: str, measured: str) -> None:
    """red_proofs.toml#observation-texts-compared-as-numbers"""
    env, table = lite_env(tmp_path / "lite.db")
    assert judged(env, table, port(claimed), seen(measured)) == ([], [claimed], True)


@pytest.mark.parametrize(("claimed", "measured"), [(5432, "5432"), ("5432", 5432), ("3.10", "3.10")])
def test_a_number_fits_its_text_and_a_text_fits_itself(tmp_path: Path, claimed: object, measured: object) -> None:
    """The control of the test above: neither is refuted nor refused."""
    env, table = lite_env(tmp_path / "lite.db")
    assert judged(env, table, port(claimed), seen(measured)) == ([claimed], [], False)


def test_a_long_number_is_served_beside_the_float_measured_for_it(tmp_path: Path) -> None:
    """red_proofs.toml#observation-long-number-refuted-by-its-float"""
    env, table = lite_env(tmp_path / "lite.db")
    claim = "0.123456789012345678901"
    assert judged(env, table, port(claim), seen(float(claim))) == ([claim], [], False)


def test_a_claim_of_a_multi_valued_predicate_is_not_judged(env: Env) -> None:
    """The control: one observed email refutes no other."""
    env.observations.append(seen("b@example.test", predicate="email"))
    email = AtomicFact("ops", "billing service", "email", "a@example.test")
    assert env.apply(email, "m1.md", "r1").code == DecisionCode.APPLIED
    listing = env.listing()
    assert [f["fact"]["object"] for f in listing["facts"]] == ["a@example.test"] and listing["refuted"] == []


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


HOUR = timedelta(hours=1)


def listed(answer: dict[str, Any]) -> tuple[list[object], list[object]]:
    """The values a listing serves and the ones it refutes."""
    served, refuted = ([row["fact"]["object"] for row in answer[half]] for half in ("facts", "refuted"))
    return served, refuted


def tool_listing(env: Env, monkeypatch: pytest.MonkeyPatch) -> tuple[list[object], list[object]]:
    """What `recall_current_facts` lists over the env's ledger and observations."""
    rows = SimpleNamespace(rows=lambda key=None: tuple(env.observations))
    monkeypatch.setattr(provenance, "_fact_backends", lambda _store: (env.ledger, None, rows))
    store: Any = SimpleNamespace(tenant=env.tenant, generation_id=GEN)
    return listed(provenance.current_facts_memory(store, as_of=env.clock))


def claimed_again_after_expiry(env: Env, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """A port refuted by an observation that expires, claimed again before and after it does."""
    steps: dict[str, object] = {}
    env.apply(port(5432), "m1.md", "r1")
    env.observations.append(seen(5433, at=NOW + HOUR / 2, expires=NOW + HOUR))
    env.clock = NOW + HOUR / 2
    steps["claimed while live"] = env.apply(port(5432), "m2.md", "r2").code
    steps["while live"] = tool_listing(env, monkeypatch)
    env.clock = NOW + 2 * HOUR
    steps["expired"] = tool_listing(env, monkeypatch)
    steps["claimed after"] = env.apply(port(5432), "m3.md", "r3").code
    steps["established"] = tool_listing(env, monkeypatch)
    steps["another value, no link"] = env.apply(port(5434), "m4.md", "r4").code
    env.observations.append(seen(5435, at=env.clock))
    steps["measured again"] = tool_listing(env, monkeypatch)
    return steps


CLAIMED_AGAIN: dict[str, object] = {
    "claimed while live": DecisionCode.CONTRADICTS_OBSERVATION,
    "while live": ([], [5432]),
    "expired": ([], [5432]),
    "claimed after": DecisionCode.DUPLICATE,
    "established": ([5432], []),
    "another value, no link": DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION,
    "measured again": ([], [5432]),
}


def test_a_claim_after_the_expiry_establishes_a_refuted_fact_again(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing and the write gate agree (`red_proofs.toml#observation-listing-judges-the-first-claim`,
    `red_proofs.toml#observation-gate-judges-the-first-claim`)."""
    assert claimed_again_after_expiry(env, monkeypatch) == CLAIMED_AGAIN


def restated_before_the_expiry(env: Env, monkeypatch: pytest.MonkeyPatch) -> tuple[list[object], list[object]]:
    """A port stated twice before the expiry of the observation that refuted it."""
    env.apply(port(5432), "m1.md", "r1")
    env.clock = NOW + HOUR / 4
    assert env.apply(port(5432), "m2.md", "r2").code == DecisionCode.DUPLICATE
    env.observations.append(seen(5433, at=NOW + HOUR / 8, expires=NOW + HOUR))
    env.clock = NOW + 2 * HOUR
    return tool_listing(env, monkeypatch)


def test_a_restatement_before_the_expiry_does_not_escape_the_observation(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#observation-restatement-escapes"""
    assert restated_before_the_expiry(env, monkeypatch) == ([], [5432])


def lost_second_application(env: Env) -> dict[str, object]:
    """A port in force under two applications, the later of which loses its memo.

    m1 states 5432, an observation refutes it and expires, and m2 establishes it again. A memo then
    states 5436 with no link, and m3 takes that back for 5432, which applies 5432 a second time."""
    def served_and_refuted() -> tuple[list[object], list[object]]:
        latest: dict[str, datetime] = {}
        events, evidence = current_fact_listing(env.ledger, env.tenant, env.clock, env.served, latest)
        return listed(listing_payload(events, evidence, None, env.observations, latest))

    env.served = lambda names: names
    codes = [env.apply(port(5432), "m1.md", "r1").code]
    env.observations.append(seen(5433, at=NOW + HOUR / 2, expires=NOW + HOUR))
    env.clock = NOW + 2 * HOUR
    codes.append(env.apply(port(5432), "m2.md", "r2").code)
    other = state_fact(env.ledger, port(5436), "s1", source="m5.md", now=NOW + 3 * HOUR, stated=True, tenant=env.tenant)
    env.clock = NOW + 4 * HOUR
    codes += [other.decision_code, env.apply(port(5432), "m3.md", "r3", links=("m5.md",)).code]
    env.served = lambda names: names - {"m3.md"}
    env.clock = NOW + 5 * HOUR
    return {
        "codes": codes, "listed": served_and_refuted(),
        "another value, no link": env.apply(port(5434), "m4.md", "r4").code,
        "listed after": served_and_refuted(),
    }


LOST_SECOND_APPLICATION: dict[str, object] = {
    "codes": [DecisionCode.APPLIED, DecisionCode.DUPLICATE, DecisionCode.APPLIED, DecisionCode.APPLIED],
    "listed": ([5432], []),
    "another value, no link": DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION,
    "listed after": ([5432], []),
}


def test_the_gate_protects_a_listed_fact_whose_later_application_lost_its_memo(env: Env) -> None:
    """red_proofs.toml#observation-gate-judges-the-last-application"""
    assert lost_second_application(env) == LOST_SECOND_APPLICATION


def lost_claim(
    store: Any, ledger: Any, table: Any, lose: Callable[[Any, str], object]
) -> tuple[tuple[list[object], list[object]], tuple[list[object], list[object]], object]:
    """What a store serves and refutes once m2 establishes the port m1 stated again, and again once
    `lose` takes m2 away; then the answer to another port with no link."""
    env = Env(ledger, store.tenant)
    for memo in ("m1.md", "m2.md", "m3.md"):
        store.upsert([Chunk(f"chunk-{memo}", f"/notes/{memo}", memo, {"file": memo})], [[1.0, 0.0, 0.0, 0.0]])
    env.apply(port(5432), "m1.md", "r1")
    env.observations.append(table.append(replace(
        seen(5433, at=NOW + HOUR / 2, expires=NOW + HOUR), tenant_id=store.tenant)))
    env.clock = NOW + 2 * HOUR
    env.apply(port(5432), "m2.md", "r2")
    before = listed(provenance.current_facts_memory(store, as_of=env.clock))
    lose(store, "m2.md")
    after = listed(provenance.current_facts_memory(store, as_of=env.clock))
    env.served = lambda names: names - {"m2.md"}
    return before, after, env.apply(port(5434), "m3.md", "r3").code


LOSSES: dict[str, Callable[[Any, str], object]] = {
    "forgotten": lambda store, memo: forget_memory(store, [memo]),
    "withdrawn": lambda store, memo: withdraw_memory(store, [memo]),
    "not-served": lambda store, memo: store.delete_sources([f"/notes/{memo}"]),
}
LOST_CLAIM = (([5432], []), ([], [5432]), DecisionCode.APPLIED)


@pytest.mark.parametrize("loss", sorted(LOSSES))
def test_a_claim_whose_memo_is_gone_does_not_establish_the_fact(tmp_path: Path, loss: str) -> None:
    """red_proofs.toml#observation-lost-claim-establishes"""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    assert lost_claim(store, LiteFactLedger(store), SQLiteObservationStore(store), LOSSES[loss]) == LOST_CLAIM


def test_the_gate_checks_the_memos_again_only_for_an_observed_key() -> None:
    """red_proofs.toml#observation-gate-checks-unobserved-keys"""
    env = Env(InMemoryFactLedger())
    env.apply(port(5432), "m1.md", "r1")
    asked: list[frozenset[str]] = []

    def served(names: frozenset[str]) -> frozenset[str]:
        asked.append(names)
        return names

    env.served = served
    env.apply(port(5432), "m2.md", "r2")
    unobserved = len(asked)
    env.observations.append(seen(5432))
    env.apply(port(5432), "m3.md", "r3")
    assert (unobserved, len(asked) - unobserved) == (3, 4)


def test_a_claim_whose_memos_cannot_be_checked_again_is_refused() -> None:
    """red_proofs.toml#observation-gate-check-raises"""
    env = Env(InMemoryFactLedger())
    env.apply(port(5432), "m1.md", "r1")
    env.observations.append(seen(5432))
    asked: list[frozenset[str]] = []

    def served(names: frozenset[str]) -> frozenset[str]:
        asked.append(names)
        if len(asked) == 3:
            raise OSError("store unreachable")
        return names

    env.served = served
    outcome: object = None
    try:
        outcome = env.apply(port(5432), "m2.md", "r2").code
    except OSError as error:
        outcome = error
    assert outcome == DecisionCode.LEDGER_UNAVAILABLE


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


@pytest.mark.parametrize("text", ["active", "2.4.1", pytest.param("", id="empty"), "true", "null", "5432", "3.10"])
def test_a_lite_text_value_reads_back_as_the_same_text(tmp_path: Path, text: str) -> None:
    """red_proofs.toml#observation-text-value-decoded-twice"""
    table = SQLiteObservationStore(LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT))
    first = table.append(seen(text))
    rows: object = None
    try:
        rows = table.rows()
    except ValueError as error:
        rows = error
    assert rows == (first,)


@pytest.mark.parametrize(("context", "value"), RESPELLED)
def test_a_lite_number_reads_back_and_judges_as_it_was_measured(
    tmp_path: Path, context: dict[str, Any], value: object
) -> None:
    """The lite control of the PostgreSQL test of this name: the file keeps JSON text."""
    env, table = lite_env(tmp_path / "lite.db")
    measured = replace(seen(value), context=context)
    assert judged(env, table, replace(port(9999), context=context), measured) == ([], [9999], True)
    assert spelled(table.rows(measured.key)) == spelled((measured,))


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


#: Changes that give an `observed` row a shape migration 0037 refuses.
MISSHAPEN: list[Any] = [
    pytest.param({"observed_at": None}, id="observed-without-an-instant"),
    pytest.param({"target_id": "obs_other"}, id="observed-with-a-target"),
    pytest.param({"row_kind": "removed"}, id="removed-without-a-target"),
    pytest.param({"row_kind": "other"}, id="unknown-kind"),
]


def _insert_raw(store: LiteStore, changes: dict[str, Any]) -> str | None:
    """Why the file refused a copy of its first observation with `changes` (None: it did not)."""
    columns = [row[1] for row in store._conn.execute("PRAGMA table_info(recall_fact_observations)")]
    new = {"observation_id": "obs_misshapen", **changes}
    try:
        store._conn.execute(
            f"INSERT INTO recall_fact_observations ({', '.join(columns)}) "
            f"SELECT {', '.join(f':{name}' if name in new else name for name in columns)} "
            "FROM recall_fact_observations LIMIT 1", new,
        )
    except sqlite3.IntegrityError as error:
        return str(error)
    return None


@pytest.mark.parametrize("changes", MISSHAPEN)
def test_the_lite_table_refuses_the_shapes_postgres_refuses(tmp_path: Path, changes: dict[str, Any]) -> None:
    """red_proofs.toml#observation-lite-table-takes-no-instant"""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    SQLiteObservationStore(store).append(seen(5433))
    assert "CHECK constraint failed" in str(_insert_raw(store, changes))
    assert _insert_raw(store, {}) is None


@pytest.mark.parametrize("changes", MISSHAPEN)
def test_an_observation_of_another_shape_is_not_built(changes: dict[str, Any]) -> None:
    """red_proofs.toml#observation-shape-unchecked"""
    refused = None
    try:
        replace(seen(5433), observation_id="obs_misshapen", **changes)
    except ValueError as error:
        refused = str(error)
    assert str(refused).startswith("observation obs_misshapen is misshapen")


def test_a_misshapen_row_of_an_older_lite_file_is_named_when_read(tmp_path: Path) -> None:
    """An older file keeps its weaker check, so its row is refused by the reader
    (`red_proofs.toml#observation-shape-unchecked`)."""
    store = LiteStore(tmp_path / "lite.db", dim=4, tenant=TENANT)
    table = SQLiteObservationStore(store)
    table.append(seen(5433))
    store._conn.execute("PRAGMA ignore_check_constraints = ON")
    assert _insert_raw(store, {"observed_at": None}) is None
    refused = None
    try:
        table.rows()
    except ValueError as error:
        refused = str(error)
    assert str(refused).startswith("observation obs_misshapen is misshapen")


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
