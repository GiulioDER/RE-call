"""Withdrawing a memo gives back the facts it superseded; forgetting one does not (fact ledger).

Owner decision, 2026-10-22: `recall_forget` keeps retired what a forgotten memo retired, in both
layers (pinned for the ledger by `tests/test_fact_retraction.py::test_r5_...`), and the new
`recall_withdraw` is the explicit operation for "this memo was a mistake". It appends a `withdrawn`
event per assertion the memo alone supported (`recall.fact_ledger.plan_withdrawals`): the
assertion is no longer listed, and `fact_supersession` stops counting it as a successor while still
passing on what hides it, so a chain is spliced rather than opened.

Invariants, on a lite store and on PostgreSQL alike:
- L1 withdrawing the head of a fact's line makes the value it superseded current again, and the
  materialized current-facts tables say so (the read is answered from them, not a replay).
- L2 withdrawing the middle of a chain splices it: the first value comes back only where nothing
  later hides it, and the line never has two current values.
- L3 withdrawing a memo forgotten earlier gives back what the forget kept retired.
- L4 a value another memo still states survives withdrawing one of its memos, supersession and all.
- L5 the two layers agree: after a forget `recall_current_facts` lists neither value; after a
  withdraw it lists the old one, through the document graph's card liveness and the ledger alike.
- L6 PostgreSQL and lite record the same withdrawal events.
- L7 a lite ledger table made before `withdrawn` existed accepts one, keeping its rows.
- L8 a client request id in the form a withdrawal's takes is refused, so no request can take a
  withdrawal's slot.
- L9 a withdrawn assertion whose value was erased (PR 950's shape: no fact, so its `superseded`
  event stands alone) is withdrawn through that event too, and the chain is still spliced.

Red proof: in each docstring; master (`e5d87caba`) has no withdrawal at all, so every red proof
here is a mutation, run on a Linux test host and restored, named with its target and failure line.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest

from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_controller import (
    DecisionCode,
    FactApplicationRequest,
    ProvenanceController,
    project_current,
)
from recall.types import AtomicFact, Chunk
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, _db_available, db_unreachable_reason
from tests.fact_fixtures import NOW, evidence_card

DIM = 8
GEN = "g1"
FEBRUARY = datetime(2026, 2, 1, tzinfo=UTC)
TEA = AtomicFact(namespace="memory", subject="user", predicate="drink", object="tea")
COFFEE = AtomicFact(namespace="memory", subject="user", predicate="drink", object="coffee")
#: Coffee for the first quarter, then juice from March: a successor with a window, so a splice shows.
COFFEE_Q1 = AtomicFact(
    namespace="memory", subject="user", predicate="drink", object="coffee",
    valid_from=datetime(2026, 1, 1, tzinfo=UTC), valid_until=datetime(2026, 4, 1, tzinfo=UTC),
)
JUICE = AtomicFact(
    namespace="memory", subject="user", predicate="drink", object="juice",
    valid_from=datetime(2026, 3, 1, tzinfo=UTC),
)
PARIS = AtomicFact(namespace="memory", subject="user", predicate="home_city", object="Paris")
ROME = AtomicFact(namespace="memory", subject="user", predicate="home_city", object="Rome")


class Ledgered:
    """A store with its fact ledger and card store, the same calls on lite and PostgreSQL."""

    def __init__(self, backend: str, tmp_path: Path, make_store: Callable[[int], Any] | None) -> None:
        self.backend = backend
        if backend == "lite":
            self.store: Any = LiteStore(tmp_path / "memory.db", dim=DIM)
            self.ledger: Any = LiteFactLedger(self.store)
            self.cards: Any = LiteEvidenceCardStore(self.store)
        else:
            from recall.fact_ledger import PostgresFactLedger
            from recall.provenance_cards import PostgresEvidenceCardStore
            from recall.store import PgVectorStore

            assert make_store is not None
            tenant = f"withdraw-{uuid4().hex}"
            self.store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
            self.ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
            self.cards = PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)

    def remember(self, name: str, supersedes: str | None = None) -> None:
        metadata: dict[str, Any] = {"file": name}
        if supersedes:
            metadata["supersedes"] = supersedes
        self.store.upsert(
            [Chunk(f"chunk-{name}", f"/notes/{name}", f"text of {name}", metadata)],
            [[1.0] + [0.0] * (DIM - 1)],
        )

    def apply(self, fact: AtomicFact, name: str, request_id: str, links: tuple[str, ...] = ()) -> str:
        card = evidence_card(fact, tenant=self.store.tenant, generation=GEN, chunk=f"chunk-{name}",
                             source=name, links=links)
        self.cards.put((card,))
        return str(ProvenanceController(
            tenant_id=self.store.tenant, generation_id=GEN, cards=self.cards, ledger=self.ledger,
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="withdrawal-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id)).code)

    def current(self, now: datetime = NOW) -> list[object]:
        return [e.fact.object for e in self.ledger.current(tenant_id=self.store.tenant, now=now) if e.fact]

    def replayed(self, now: datetime = NOW) -> list[object]:
        return [e.fact.object for e in project_current(self.ledger.events, now) if e.fact]


@pytest.fixture(params=["lite", "postgres"])
def ledgered(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Ledgered]:
    make_store = None
    if request.param == "postgres":
        if not _db_available():
            pytest.skip(db_unreachable_reason())
        make_store = request.getfixturevalue("make_store")
    yield Ledgered(request.param, tmp_path, make_store)


def test_l1_withdrawing_the_head_gives_back_what_it_superseded(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l1_withdrawing_the_head_gives_back_what_it_superseded.

    Red, mutation of `fact_supersession` (recall/provenance_controller.py) counting a withdrawn
    successor's window (`if holder is None:` made `if True:`): fails on
    "the withdrawn successor still hides tea", both backends. The read is answered by the
    materialized tables (`last_read`); red, mutation of `project_key` (recall/fact_current.py)
    reading retractions without the withdrawals: the tables keep coffee listed beside tea and it
    fails on the same line, while the replay alone would have answered tea. Since PR 950 the
    withdraw also erases coffee's value: red (2026-10-24), mutation of `derive_tables`
    (recall/fact_current.py) leaving a redacted fact keyless (`named[event.fact_id] = key`
    removed), so its withdrawal is filed under no key: fails on the same line, both backends.
    """
    ledgered.remember("tea.md")
    ledgered.remember("coffee.md")
    assert ledgered.apply(TEA, "tea.md", "r1") == DecisionCode.APPLIED
    assert ledgered.apply(COFFEE, "coffee.md", "r2", links=("tea.md",)) == DecisionCode.APPLIED
    assert ledgered.current() == ["coffee"]

    result = withdraw_memory(ledgered.store, ["coffee.md"])
    assert result.sources_withdrawn == ["coffee.md"] and result.facts_withdrawn == 1, result.message
    assert ledgered.current() == ["tea"], f"the withdrawn successor still hides tea: {ledgered.current()}"
    assert ledgered.ledger.last_read == "table", "the tables did not answer"
    assert ledgered.replayed() == ["tea"]


def test_l2_withdrawing_the_middle_splices_the_chain(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l2_withdrawing_the_middle_splices_the_chain.

    Tea, then coffee for the first quarter superseding it, then juice from March superseding
    coffee. Withdrawing coffee gives tea back for February (nothing else hides it then) and leaves
    juice hiding it from March, so today juice alone is current.
    Red, mutation of `fact_supersession` counting a withdrawn successor's window: fails on "the
    splice did not give tea back for February". Red, mutation of `fact_supersession` not passing
    on what hides a withdrawn successor (`and holder is None` added to its `asserted` branch and
    `and successor.event_type != "asserted"` to the branch after it): fails on "two current
    values after withdrawing the middle".
    """
    for name in ("tea.md", "coffee.md", "juice.md"):
        ledgered.remember(name)
    assert ledgered.apply(TEA, "tea.md", "r1") == DecisionCode.APPLIED
    assert ledgered.apply(COFFEE_Q1, "coffee.md", "r2", links=("tea.md",)) == DecisionCode.APPLIED
    assert ledgered.apply(JUICE, "juice.md", "r3", links=("coffee.md",)) == DecisionCode.APPLIED
    assert ledgered.current(FEBRUARY) == ["coffee"] and ledgered.current() == ["juice"]

    withdraw_memory(ledgered.store, ["coffee.md"])
    assert ledgered.current(FEBRUARY) == ["tea"], (
        f"the splice did not give tea back for February: {ledgered.current(FEBRUARY)}"
    )
    assert ledgered.current() == ["juice"], f"two current values after withdrawing the middle: {ledgered.current()}"


def test_l3_withdrawing_a_forgotten_memo_gives_back_what_the_forget_kept(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l3_withdrawing_a_forgotten_memo_gives_back_what_the_forget_kept.

    The forget keeps tea retired (owner decision); the memo then turns out to have been a mistake.
    Its chunks are gone, so the withdrawal finds it by name, as a forget re-run does.
    Red, mutation of `plan_withdrawals` (recall/fact_ledger.py) skipping retracted applications
    (`and retraction_key(event) not in retracted` added to its collection): fails on
    "withdrawing a forgotten memo did not give tea back".
    Since PR 950 the forget erases coffee's value first: red (2026-10-24), mutation of both
    tables' `named_key` (since replaced by `resolve_key`) answering no key for a redacted fact, so the
    later withdrawal is filed under no key: fails on the same line, both backends.
    """
    ledgered.remember("tea.md")
    ledgered.remember("coffee.md")
    ledgered.apply(TEA, "tea.md", "r1")
    ledgered.apply(COFFEE, "coffee.md", "r2", links=("tea.md",))
    forget_memory(ledgered.store, ["coffee.md"])
    assert ledgered.current() == []

    result = withdraw_memory(ledgered.store, ["coffee.md"])
    assert ledgered.current() == ["tea"], f"withdrawing a forgotten memo did not give tea back: {result.message}"
    assert result.facts_withdrawn == 1


def test_l4_a_value_another_memo_states_survives_withdrawing_one_memo(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l4_a_value_another_memo_states_survives_withdrawing_one_memo.

    Coffee is stated by two memos; withdrawing one leaves coffee current and tea retired.
    The first memo's statement is withdrawn, the DUPLICATE stands in for it (`applications`), and
    no fact is counted as withdrawn.
    Red proof: red_proofs.toml#fact-withdrawal-counts-a-fact-still-stated
    """
    for name in ("tea.md", "coffee.md", "coffee-again.md"):
        ledgered.remember(name)
    ledgered.apply(TEA, "tea.md", "r1")
    ledgered.apply(COFFEE, "coffee.md", "r2", links=("tea.md",))
    assert ledgered.apply(COFFEE, "coffee-again.md", "r3", links=("tea.md",)) == DecisionCode.DUPLICATE

    result = withdraw_memory(ledgered.store, ["coffee.md"])
    assert ledgered.current() == ["coffee"], f"a value another memo states was withdrawn: {ledgered.current()}"
    assert result.facts_withdrawn == 0


@pytest.mark.parametrize("operation", ["forget", "withdraw"])
def test_l5_the_two_layers_agree(ledgered: Ledgered, operation: str) -> None:
    """Node tests/test_fact_withdrawal.py::test_l5_the_two_layers_agree.

    Rome supersedes Paris in the memo (`supersedes:`) and in the fact (its card links Paris's
    memo). After a forget, `recall_current_facts` lists neither city and the document graph keeps
    paris.md retired; after a withdraw it lists Paris and the graph has nothing hiding paris.md.
    (An applied fact's card does not consult the document graph; a stated one does, through
    `ServedState.superseded`, so for stated facts the two answers are one.)
    Red, mutation of `_forget_memory_unlocked` (recall_mcp/lifecycle.py) preparing a retraction
    for a withdrawal (`withdraw` dropped from its `_forget_retractions` call): fails on "the layers
    disagree after withdraw", the ledger keeping Paris hidden. Red, mutation of `record_kind`
    (recall/supersession_records.py) answering FORGOTTEN_RECORD: the document graph keeps
    paris.md retired and it fails on "the document graph disagrees after withdraw".
    """
    from recall.application.provenance import current_facts_memory

    ledgered.remember("paris.md")
    ledgered.remember("rome.md", supersedes="paris.md")
    ledgered.apply(PARIS, "paris.md", "r1")
    ledgered.apply(ROME, "rome.md", "r2", links=("paris.md",))

    remove = withdraw_memory if operation == "withdraw" else forget_memory
    remove(ledgered.store, ["rome.md"])
    listed = sorted(str(item["fact"]["object"]) for item in current_facts_memory(ledgered.store)["facts"])  # type: ignore[index, union-attr]
    expected = ["Paris"] if operation == "withdraw" else []
    assert listed == expected, f"the layers disagree after {operation}: {listed}"
    successor = ledgered.store.supersession_graph().successor("paris.md")
    assert successor == (None if operation == "withdraw" else "rome.md"), (
        f"the document graph disagrees after {operation}: {successor}"
    )


def test_l6_postgres_and_lite_record_the_same_withdrawal(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """Node tests/test_fact_withdrawal.py::test_l6_postgres_and_lite_record_the_same_withdrawal.

    Red, with migrations 0032 and 0033 removed from the package (their SQL files and checksum
    entries): the append function refuses the `withdrawn` envelope, PostgreSQL's withdrawal
    reports -1 and it fails on "PostgreSQL and lite recorded different withdrawals".

    A withdraw erases the values it took back (`recall.fact_redaction`), which re-keys the
    withdrawn fact under a fresh random id on each side, so the ids compared are their count.
    """
    if not _db_available():
        pytest.skip(db_unreachable_reason())
    runs: list[list[tuple[Any, ...]]] = []
    for backend in ("lite", "postgres"):
        make_store = request.getfixturevalue("make_store") if backend == "postgres" else None
        (tmp_path / backend).mkdir(exist_ok=True)
        side = Ledgered(backend, tmp_path / backend, make_store)
        side.remember("tea.md")
        side.remember("coffee.md")
        side.apply(TEA, "tea.md", "r1")
        side.apply(COFFEE, "coffee.md", "r2", links=("tea.md",))
        withdraw_memory(side.store, ["coffee.md"])
        # Event and request ids hash the tenant, which differs between the two stores here.
        runs.append([
            (e.event_type, e.writer, e.decision_code, len(e.supersedes_fact_ids),
             [c.card_id for c in e.evidence_cards], e.request_id.startswith("withdrawal:evt_"))
            for e in side.ledger.events
            if e.event_type == "withdrawn"
        ])
        runs[-1].append(tuple(side.current()))
    assert runs[0] == runs[1] and len(runs[0]) == 2, f"PostgreSQL and lite recorded different withdrawals: {runs}"


#: `recall_fact_ledger_events` as a lite file made after `retracted` (migration 0026) and before
#: `withdrawn` holds it.
_RETRACTION_ERA_DDL = """
CREATE TABLE recall_fact_ledger_events (
    event_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('asserted', 'superseded', 'rejected', 'abstained', 'retracted')),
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
    CHECK ((event_type IN ('asserted', 'rejected') AND fact IS NOT NULL) OR event_type IN ('superseded', 'abstained', 'retracted'))
);
CREATE INDEX recall_fact_ledger_current_idx ON recall_fact_ledger_events (tenant_id, fact_id, created_at);
CREATE TRIGGER recall_fact_ledger_no_update BEFORE UPDATE ON recall_fact_ledger_events
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
CREATE TRIGGER recall_fact_ledger_no_delete BEFORE DELETE ON recall_fact_ledger_events
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
"""


def test_l7_a_ledger_made_before_withdrawal_accepts_one(tmp_path: Path) -> None:
    """Node tests/test_fact_withdrawal.py::test_l7_a_ledger_made_before_withdrawal_accepts_one.

    Red, mutation of `_admits_retraction` (recall/lite/facts.py) still asking for `'retracted'`:
    the old table is not rebuilt, its CHECK refuses the `withdrawn` row, the withdrawal reports
    -1, and it fails on "a ledger made before withdrawal refused it".
    """
    path = tmp_path / "old.db"
    LiteStore(path, dim=DIM).close()
    with sqlite3.connect(path) as conn:
        conn.executescript(_RETRACTION_ERA_DDL)
    side = Ledgered("lite", tmp_path, None)
    side.store.close()
    side.store = LiteStore(path, dim=DIM)
    side.ledger = LiteFactLedger(side.store)
    side.cards = LiteEvidenceCardStore(side.store)
    side.remember("tea.md")
    side.remember("coffee.md")
    side.apply(TEA, "tea.md", "r1")
    side.apply(COFFEE, "coffee.md", "r2", links=("tea.md",))

    result = withdraw_memory(side.store, ["coffee.md"])
    assert result.facts_withdrawn == 1 and side.current() == ["tea"], (
        f"a ledger made before withdrawal refused it: {result.message}"
    )
    with sqlite3.connect(path) as conn:
        triggers = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert {"recall_fact_ledger_no_update", "recall_fact_ledger_no_delete"} <= triggers


def test_l8_a_request_id_shaped_like_a_withdrawal_is_reserved(tmp_path: Path) -> None:
    """Node tests/test_fact_withdrawal.py::test_l8_a_request_id_shaped_like_a_withdrawal_is_reserved.

    `withdrawal:<event id>` is the request id the ledger mints for a withdrawal, unique per
    tenant, so a client sending it would pre-empt that withdrawal. Red, mutation of
    `reserved_request_id` (recall/provenance_controller.py) without `WITHDRAWAL_REQUEST_PREFIX`:
    fails on "a withdrawal's request id was accepted".
    """
    side = Ledgered("lite", tmp_path, None)
    side.remember("tea.md")
    code = side.apply(TEA, "tea.md", "withdrawal:evt_" + "0" * 32)
    assert code == DecisionCode.REQUEST_ID_RESERVED, f"a withdrawal's request id was accepted: {code}"


def test_l9_a_withdrawn_assertion_whose_value_was_erased_is_withdrawn_through_its_superseded_event() -> None:
    """Node tests/test_fact_withdrawal.py::test_l9_a_withdrawn_assertion_whose_value_was_erased_is_withdrawn_through_its_superseded_event.

    PR 950 erases a forgotten fact's value in place: the assertion keeps its event and its fact id
    but no fact, so it no longer pairs with its `superseded` event, which then hides on its own
    with an unknown window. Withdrawing that assertion must void the event too, and pass on what
    hides the assertion: tea, coffee (erased) superseding it, juice from March superseding coffee,
    coffee withdrawn. Hand-built, since the redaction is not on this branch.
    Red, mutation of `fact_supersession`'s `withdrawn_for` (recall/provenance_controller.py)
    without its `_sup` branch: fails on "the erased successor still hides tea in February". Red,
    mutation dropping the `elif holder is not None` splice: fails on "two current values".
    """
    from datetime import timedelta

    from recall.provenance_controller import FactEvent, fact_identity

    def event(event_id: str, kind: str, fact: AtomicFact | None, *, fact_id: str | None,
              supersedes: tuple[str, ...] = (), request: str, day: int) -> FactEvent:
        return FactEvent(
            event_id=event_id, event_type=kind, tenant_id="t", generation_id=GEN, fact=fact,
            fact_id=fact_id, evidence_cards=(), supersedes_fact_ids=supersedes, request_id=request,
            writer="w", decision_code=DecisionCode.WITHDRAWN if kind == "withdrawn" else DecisionCode.APPLIED,
            policy_version="p", controller_version=1,
            created_at=datetime(2025, 12, 1, tzinfo=UTC) + timedelta(days=day),
        )

    tea = fact_identity(TEA)
    events = [
        event("evt_tea", "asserted", TEA, fact_id=tea, request="r1", day=0),
        event("evt_coffee", "asserted", None, fact_id="fact_erased", supersedes=(tea,), request="r2", day=1),
        event("evt_coffee_sup", "superseded", None, fact_id=None, supersedes=(tea,),
              request="r2:supersession", day=1),
        event("evt_juice", "asserted", JUICE, fact_id=fact_identity(JUICE), supersedes=("fact_erased",),
              request="r3", day=2),
    ]
    assert [e.fact.object for e in project_current(events, FEBRUARY) if e.fact] == []
    events.append(event("evt_w", "withdrawn", None, fact_id=None, supersedes=("fact_erased",),
                        request="withdrawal:evt_coffee", day=3))

    february = [e.fact.object for e in project_current(events, FEBRUARY) if e.fact]
    assert february == ["tea"], f"the erased successor still hides tea in February: {february}"
    today = [e.fact.object for e in project_current(events, NOW) if e.fact]
    assert today == ["juice"], f"two current values: {today}"


def test_l10_withdrawing_the_first_memo_keeps_what_a_forgotten_second_memo_retired(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l10_withdrawing_the_first_memo_keeps_what_a_forgotten_second_memo_retired.

    Coffee is stated by two memos, the second recorded DUPLICATE. Forgetting the second keeps
    coffee (the first still supports it); withdrawing the first then leaves the second's
    application, whose memo is forgotten: coffee is no longer listed, and tea stays retired,
    because a forget keeps retired what the forgotten memo retired (owner, 2026-10-22). The other
    order already ended so; this one gave tea back (2026-10-27 audit of #921, STAKES-001).
    Red on master 1ecb50db5 (`applications` absent, DUPLICATEs skipped by every projection):
    fails on "withdrawing the first memo gave back what the forgotten one retired", with tea.
    The withdraw erases coffee's value from both applications (PR 950), so the DUPLICATE stands
    in with no value. Red, mutation of `fact_supersession` (recall/provenance_controller.py)
    without its erased stand-in branch (`elif ... not asserts_fact(event)` made `elif False`):
    same line, tea. Red, mutation of `event_keys` (recall/fact_current_replay.py) without its erased
    DUPLICATE branch, so the tables file it under no key: same line, tea, from the tables.
    """
    for name in ("tea.md", "coffee.md", "coffee-again.md"):
        ledgered.remember(name)
    ledgered.apply(TEA, "tea.md", "r1")
    assert ledgered.apply(COFFEE, "coffee.md", "r2", links=("tea.md",)) == DecisionCode.APPLIED
    assert ledgered.apply(COFFEE, "coffee-again.md", "r3", links=("tea.md",)) == DecisionCode.DUPLICATE
    forget_memory(ledgered.store, ["coffee-again.md"])
    assert ledgered.current() == ["coffee"]

    withdraw_memory(ledgered.store, ["coffee.md"])
    assert ledgered.current() == [], (
        f"withdrawing the first memo gave back what the forgotten one retired: {ledgered.current()}"
    )
    assert ledgered.ledger.last_read == "table", "the tables did not answer"
    assert ledgered.replayed() == []


def test_l11_a_duplicate_stands_in_for_its_withdrawn_application() -> None:
    """Node tests/test_fact_withdrawal.py::test_l11_a_duplicate_stands_in_for_its_withdrawn_application.

    In memory, hand-built: coffee applied superseding tea, then twice more as DUPLICATEs (stored
    with no supersession), then the APPLIED event withdrawn. The first DUPLICATE is counted in its
    place with that application's supersession: coffee is listed once and tea stays hidden, and as a
    candidate it carries that supersession, which is what `repeats_assertion` reads.
    Red on master 1ecb50db5 (`applications` absent): fails on "the DUPLICATE did not stand in",
    with tea listed. Red, mutation of `applications` (recall/provenance_controller.py) not carrying
    the withdrawn application's supersession (`supersedes_fact_ids=repeated.supersedes_fact_ids`
    dropped from its `replace`): tea comes back and it fails on the same line.
    """
    from datetime import timedelta

    from recall.provenance_controller import FactEvent, fact_identity, project_candidates

    def event(event_id: str, kind: str, fact: AtomicFact | None, code: str, *,
              supersedes: tuple[str, ...] = (), request: str, day: int) -> FactEvent:
        # Each application its own memo's card, as the ledger records them: a withdrawal takes
        # back the one it names (`retraction_key`), not every application of the fact.
        cards = () if fact is None else (
            evidence_card(fact, tenant="t", generation=GEN, chunk=f"chunk-{event_id}", source=f"{event_id}.md"),
        )
        return FactEvent(
            event_id=event_id, event_type=kind, tenant_id="t", generation_id=GEN, fact=fact,
            fact_id=fact_identity(fact) if fact is not None else None, evidence_cards=cards,
            supersedes_fact_ids=supersedes, request_id=request, writer="w", decision_code=code,
            policy_version="p", controller_version=1,
            created_at=datetime(2025, 12, 1, tzinfo=UTC) + timedelta(days=day),
        )

    tea = fact_identity(TEA)
    events = [
        event("evt_tea", "asserted", TEA, DecisionCode.APPLIED, request="r1", day=0),
        event("evt_coffee", "asserted", COFFEE, DecisionCode.APPLIED, supersedes=(tea,), request="r2", day=1),
        event("evt_again", "asserted", COFFEE, DecisionCode.DUPLICATE, request="r3", day=2),
        event("evt_third", "asserted", COFFEE, DecisionCode.DUPLICATE, request="r4", day=3),
        event("evt_w", "withdrawn", None, DecisionCode.WITHDRAWN, request="withdrawal:evt_coffee", day=4),
    ]

    listed = [(e.event_id, e.fact.object) for e in project_current(events, NOW) if e.fact]
    assert listed == [("evt_again", "coffee")], f"the DUPLICATE did not stand in: {listed}"
    candidates = {e.event_id: e.supersedes_fact_ids for e in project_candidates(events)}
    assert candidates == {"evt_again": (tea,)}, candidates


@pytest.mark.parametrize("ending", ["retracted", "withdrawn", "withdrawn and erased"])
def test_l12_a_stand_in_hides_only_what_the_withdrawn_application_hid(ending: str) -> None:
    """Node tests/test_fact_withdrawal.py::test_l12_a_stand_in_hides_only_what_the_withdrawn_application_hid.

    Tea for 2024; coffee from 2024 superseding it (APPLIED); tea for 2024 again, superseding
    coffee; coffee from a second memo (DUPLICATE: coffee is still in force from 2025). Then either
    both coffee applications are retracted, or the APPLIED one is withdrawn (its value erased or
    not). The second tea, recorded after the APPLIED coffee, is not hidden by it, so in mid-2024 it
    is current whichever ending: a stand-in hides what the application it replaces hid, from that
    application's point in the ledger, and a retraction needs no stand-in.
    Red, mutation of `applications` (recall/provenance_controller.py) keeping the DUPLICATE's own
    time (`created_at=repeated.created_at` dropped): the stand-in, recorded after the second tea,
    hides it, and the withdrawn endings fail on "a stand-in hid a value recorded after the
    application it replaces". The retracted ending is a control, not a red proof: it is the
    ordinary forget path where the 2026-10-27 differential review of this fix first lost the
    second tea, and it passes on master and here; counting a stand-in for a retracted application
    as well changes nothing it can see, since that stand-in hides only what the retracted
    application still hides.
    """
    from datetime import timedelta

    from recall.provenance_controller import FactEvent, fact_identity

    year = datetime(2024, 1, 1, tzinfo=UTC)
    tea_2024 = AtomicFact(namespace="memory", subject="user", predicate="drink", object="tea",
                          valid_from=year, valid_until=datetime(2025, 1, 1, tzinfo=UTC))
    coffee = AtomicFact(namespace="memory", subject="user", predicate="drink", object="coffee",
                        valid_from=year)
    tea, coffee_id = fact_identity(tea_2024), fact_identity(coffee)
    erased = ending == "withdrawn and erased"

    def card(source: str, fact: AtomicFact) -> Any:
        return evidence_card(fact, tenant="t", generation=GEN, chunk=f"chunk-{source}", source=source)

    def event(event_id: str, kind: str, fact: AtomicFact | None, code: str, *, fact_id: str | None,
              cards: tuple[Any, ...] = (), supersedes: tuple[str, ...] = (), request: str,
              day: int) -> FactEvent:
        return FactEvent(
            event_id=event_id, event_type=kind, tenant_id="t", generation_id=GEN, fact=fact,
            fact_id=fact_id, evidence_cards=cards, supersedes_fact_ids=supersedes, request_id=request,
            writer="w", decision_code=code, policy_version="p", controller_version=1,
            created_at=datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=day),
        )

    coffee_held = "fact_erased" if erased else coffee_id
    a_card, b_card = card("a.md", coffee), card("b.md", coffee)
    events = [
        event("evt_tea", "asserted", tea_2024, DecisionCode.APPLIED, fact_id=tea,
              cards=(card("tea.md", tea_2024),), request="r1", day=0),
        event("evt_coffee", "asserted", None if erased else coffee, DecisionCode.APPLIED,
              fact_id=coffee_held, cards=(a_card,), supersedes=(tea,), request="r2", day=1),
        event("evt_tea2", "asserted", tea_2024, DecisionCode.APPLIED, fact_id=tea,
              cards=(card("tea2.md", tea_2024),), supersedes=(coffee_held,), request="r3", day=2),
        event("evt_again", "asserted", None if erased else coffee, DecisionCode.DUPLICATE,
              fact_id=coffee_held, cards=(b_card,), request="r4", day=3),
    ]
    if erased:  # the erased APPLIED assertion's own `superseded` event, as the redaction leaves it
        events.insert(2, event("evt_coffee_sup", "superseded", None, DecisionCode.APPLIED,
                               fact_id=None, supersedes=(tea,), request="r2:supersession", day=1))
    if ending == "retracted":
        events += [
            event("evt_r1", "retracted", None, DecisionCode.SOURCE_FORGOTTEN, fact_id=None,
                  cards=(a_card,), supersedes=(coffee_id,), request="retraction:evt_coffee", day=4),
            event("evt_r2", "retracted", None, DecisionCode.SOURCE_FORGOTTEN, fact_id=None,
                  cards=(b_card,), supersedes=(coffee_id,), request="retraction:evt_again", day=4),
        ]
    else:
        events.append(event("evt_w", "withdrawn", None, DecisionCode.WITHDRAWN, fact_id=None,
                            supersedes=(coffee_held,), request="withdrawal:evt_coffee", day=4))

    mid_2024 = datetime(2024, 6, 1, tzinfo=UTC)
    listed = [(e.event_id, e.fact.object) for e in project_current(events, mid_2024) if e.fact]
    assert listed == [("evt_tea2", "tea")], (
        f"a stand-in hid a value recorded after the application it replaces ({ending}): {listed}"
    )


#: Juice with no end and no start: it replaces coffee at every instant.
JUICE_ALWAYS = AtomicFact(namespace="memory", subject="user", predicate="drink", object="juice")


def _state(side: Ledgered, *statements: tuple[str, AtomicFact, tuple[str, ...]]) -> list[str]:
    """Remember each memo and apply its fact with its links; the decision codes."""
    codes = []
    for name, fact, links in statements:
        side.remember(name)
        codes.append(side.apply(fact, name, f"r-{name}", links=links))
    return codes


def _listed(side: Ledgered) -> list[str]:
    """What the tables list, once a replay and `recall_current_facts` are seen to agree."""
    from recall.application.provenance import current_facts_memory

    current = sorted(map(str, side.current()))
    assert side.ledger.last_read == "table", "the tables did not answer"
    assert current == sorted(map(str, side.replayed())), "the tables and a replay disagree"
    facts = cast("list[dict[str, dict[str, object]]]", current_facts_memory(side.store)["facts"])
    served = sorted(str(item["fact"]["object"]) for item in facts)
    assert served == current, f"served {served}, ledger {current}"
    return current


@pytest.mark.parametrize("duplicate", [False, True], ids=["one-memo", "and-a-duplicate"])
def test_l13_a_replaced_statement_does_not_keep_the_fact(ledgered: Ledgered, duplicate: bool) -> None:
    """Node tests/test_fact_withdrawal.py::test_l13_a_replaced_statement_does_not_keep_the_fact.

    Paris, Rome replacing it, Paris again replacing Rome, then the last memo withdrawn. Rome had
    replaced the first statement of Paris, with any DUPLICATE of it, so neither keeps the last.
    Red proof: red_proofs.toml#fact-withdrawal-retired-episode-counts-as-support
    """
    again = (("m1b", PARIS, ()),) if duplicate else ()
    codes = _state(ledgered, ("m1", PARIS, ()), *again, ("m2", ROME, ("m1",)), ("m3", PARIS, ("m2",)))
    assert codes == [DecisionCode.APPLIED, *[DecisionCode.DUPLICATE] * duplicate, *[DecisionCode.APPLIED] * 2]

    count = withdraw_memory(ledgered.store, ["m3"]).facts_withdrawn
    assert (ledgered.current(), count) == (["Rome"], 1), "the withdrawn memo still replaces Rome"
    assert _listed(ledgered) == ["Rome"]


@pytest.mark.parametrize("order", [("m2", "m3"), ("m3", "m2")], ids="-".join)
def test_l14_withdrawing_both_later_memos_serves_the_first(ledgered: Ledgered, order: tuple[str, str]) -> None:
    """Node tests/test_fact_withdrawal.py::test_l14_withdrawing_both_later_memos_serves_the_first.

    Paris, Rome, Paris again: once the two later memos are withdrawn, in either order, Paris is
    listed from the first memo.
    Red proof: red_proofs.toml#fact-withdrawal-retired-episode-counts-as-support
    """
    _state(ledgered, ("m1", PARIS, ()), ("m2", ROME, ("m1",)), ("m3", PARIS, ("m2",)))
    for name in order:
        withdraw_memory(ledgered.store, [name])
    supporting = [
        e.evidence_cards[0].source for e in ledgered.ledger.current(tenant_id=ledgered.store.tenant, now=NOW)
    ]
    assert supporting == ["m1"], f"Paris is not listed from the memo that still states it: {supporting}"
    assert _listed(ledgered) == ["Paris"]


@pytest.mark.parametrize("order", [("c1", "c2"), ("c2", "c1")], ids="-".join)
def test_l15_two_separate_withdrawals_give_back_what_the_fact_replaced(
    ledgered: Ledgered, order: tuple[str, str]
) -> None:
    """Node tests/test_fact_withdrawal.py::test_l15_two_separate_withdrawals_give_back_what_the_fact_replaced.

    Two memos state coffee, which replaced tea; each is withdrawn in a call of its own.
    Red proof: red_proofs.toml#fact-withdrawal-unrecorded-while-another-memo-states-it,
    red_proofs.toml#fact-withdrawal-ignores-the-duplicate-that-takes-over
    """
    codes = _state(ledgered, ("tea", TEA, ()), ("c1", COFFEE, ("tea",)), ("c2", COFFEE, ("tea",)))
    assert codes == [DecisionCode.APPLIED, DecisionCode.APPLIED, DecisionCode.DUPLICATE]
    counts = [withdraw_memory(ledgered.store, [order[0]]).facts_withdrawn]
    assert _listed(ledgered) == ["coffee"], "the other memo still states coffee"
    counts.append(withdraw_memory(ledgered.store, [order[1]]).facts_withdrawn)
    assert ledgered.current() == ["tea"], "withdrawing both memos did not give tea back"
    assert _listed(ledgered) == ["tea"] and counts == [0, 1], counts


@pytest.mark.parametrize("order", list(permutations(("b1", "b2", "c"))), ids="-".join)
def test_l16_a_chain_is_undone_in_any_order(ledgered: Ledgered, order: tuple[str, ...]) -> None:
    """Node tests/test_fact_withdrawal.py::test_l16_a_chain_is_undone_in_any_order.

    Tea, coffee stated by two memos, juice: each step lists the last value still stated. Coffee
    is counted unless the other memo still lists it, which it does not while juice replaces it.
    Red proof: red_proofs.toml#fact-withdrawal-unrecorded-while-another-memo-states-it,
    red_proofs.toml#fact-withdrawal-counts-a-fact-still-stated
    """
    codes = _state(ledgered, ("a", TEA, ()), ("b1", COFFEE, ("a",)), ("b2", COFFEE, ("a",)),
                   ("c", JUICE_ALWAYS, ("b1",)))
    assert codes == [DecisionCode.APPLIED, DecisionCode.APPLIED, DecisionCode.DUPLICATE, DecisionCode.APPLIED]
    left = {"b1", "b2", "c"}
    for name in order:
        count = withdraw_memory(ledgered.store, [name]).facts_withdrawn
        left.remove(name)
        expected = "juice" if "c" in left else "coffee" if left else "tea"
        assert ledgered.current() == [expected], f"after {name} of {order}: {ledgered.current()}"
        assert count == int(expected != "coffee" or name == "c"), f"{name} of {order} counted {count}"
    assert _listed(ledgered) == ["tea"]


@pytest.mark.parametrize("first", ["c1", "c2"])
def test_l17_withdrawing_one_memo_and_forgetting_the_other_keeps_tea_retired(
    ledgered: Ledgered, first: str
) -> None:
    """Node tests/test_fact_withdrawal.py::test_l17_withdrawing_one_memo_and_forgetting_the_other_keeps_tea_retired.

    A control, which passes before and after the change. The forget keeps retired
    what coffee replaced, whichever of its two memos is the withdrawn one.
    """
    _state(ledgered, ("tea", TEA, ()), ("c1", COFFEE, ("tea",)), ("c2", COFFEE, ("tea",)))
    withdraw_memory(ledgered.store, [first])
    forget_memory(ledgered.store, ["c2" if first == "c1" else "c1"])
    assert ledgered.current() == [], f"the forget gave back what coffee replaced: {ledgered.current()}"
    assert _listed(ledgered) == []


@pytest.mark.parametrize("replaced", [False, True], ids=["in-force", "since-replaced"])
def test_l18_a_replacement_nothing_inherits_is_kept_for_an_older_memo(ledgered: Ledgered, replaced: bool) -> None:
    """Node tests/test_fact_withdrawal.py::test_l18_a_replacement_nothing_inherits_is_kept_for_an_older_memo.

    Memo a states Paris, b states Rome with no link, c states Paris replacing Rome. Memo a's
    statement is older than Rome and replaces nothing, so taking c's back would list both cities:
    c's is kept, whether or not Berlin has replaced Paris by then, and a's alone is listed.
    Red proof: red_proofs.toml#fact-withdrawal-drops-a-replacement-nothing-inherits
    """
    from tests.test_fact_current import apply

    berlin = AtomicFact(namespace="memory", subject="user", predicate="home_city", object="Berlin")
    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    gone: set[str] = set()

    def withdraw(name: str) -> None:
        gone.add(name)
        ledger.withdraw_forgotten(
            tenant_id=tenant, touched=lambda card: card.source == name, gone=lambda card: card.source in gone
        )

    apply(ledger, PARIS, "r1", source="a", stated=True, tenant=tenant)
    apply(ledger, ROME, "r2", source="b", stated=True, tenant=tenant)
    last = apply(ledger, PARIS, "r3", source="c", supersedes=(ROME,), stated=True, tenant=tenant)
    assert last.decision_code == DecisionCode.APPLIED and ledgered.current() == ["Paris"]
    if replaced:
        apply(ledger, berlin, "r4", source="d", supersedes=(PARIS,), stated=True, tenant=tenant)
    withdraw("c")
    if replaced:
        assert ledgered.current() == ["Berlin"]
        withdraw("d")
    assert ledgered.current() == ["Paris"], f"nothing replaces Rome any more: {ledgered.current()}"
    assert ledgered.replayed() == ["Paris"]


def test_l19_withdrawing_a_replaced_statement_counts_no_fact_still_listed(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l19_withdrawing_a_replaced_statement_counts_no_fact_still_listed.

    Paris, Rome, Paris again: the first memo's statement is taken back while the last one lists
    Paris, so no fact is counted.
    Red proof: red_proofs.toml#fact-withdrawal-counts-a-fact-listed-again
    """
    _state(ledgered, ("m1", PARIS, ()), ("m2", ROME, ("m1",)), ("m3", PARIS, ("m2",)))
    count = withdraw_memory(ledgered.store, ["m1"]).facts_withdrawn
    assert _listed(ledgered) == ["Paris"]
    assert count == 0, f"Paris is still listed and was counted as withdrawn: {count}"


def test_l20_a_replacement_already_withdrawn_ends_no_episode(ledgered: Ledgered) -> None:
    """Node tests/test_fact_withdrawal.py::test_l20_a_replacement_already_withdrawn_ends_no_episode.

    Paris, Berlin replacing it, Berlin withdrawn, then Rome with no link, then Paris replacing
    Rome. Berlin was gone before the last memo spoke, so the first memo's Paris is of the same
    episode and, as in L18, keeps Rome replaced when the last memo is withdrawn.
    Red proof: red_proofs.toml#fact-withdrawal-episode-ignores-a-withdrawal
    """
    from datetime import timedelta

    from tests.test_fact_current import apply

    berlin = AtomicFact(namespace="memory", subject="user", predicate="home_city", object="Berlin")
    ledger, tenant = ledgered.ledger, ledgered.store.tenant

    def withdraw(name: str) -> None:
        ledger.withdraw_forgotten(
            tenant_id=tenant, touched=lambda card: card.source == name, gone=lambda card: card.source == name,
            now=NOW,
        )

    apply(ledger, PARIS, "r1", source="a", stated=True, tenant=tenant)
    apply(ledger, berlin, "r2", source="b", supersedes=(PARIS,), stated=True, tenant=tenant)
    withdraw("b")
    assert ledgered.current() == ["Paris"]
    later = NOW + timedelta(minutes=1)
    apply(ledger, ROME, "r3", source="c", stated=True, tenant=tenant, now=later)
    last = apply(ledger, PARIS, "r4", source="d", supersedes=(ROME,), stated=True, tenant=tenant, now=later)
    assert last.decision_code == DecisionCode.APPLIED
    withdraw("d")
    assert ledgered.current(later) == ["Paris"], f"nothing replaces Rome any more: {ledgered.current(later)}"


def test_l21_withdrawing_a_much_restated_fact_takes_work_in_step_with_its_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Node tests/test_fact_withdrawal.py::test_l21_withdrawing_a_much_restated_fact_takes_work_in_step_with_its_history.

    Paris, then Rome and Paris replacing each other n times, every later Paris from one memo. The
    work of planning that memo's withdrawal is the events classified and the windows merged; four
    times the history may take no more than six times the work.
    Red proof: red_proofs.toml#fact-withdrawal-episodes-read-one-prefix-each
    """
    from datetime import timedelta

    import recall.fact_projection as projection
    from recall.provenance_controller import FactEvent, fact_identity

    def event(place: int, fact: AtomicFact, source: str, replaced: AtomicFact | None) -> FactEvent:
        return FactEvent(
            event_id=f"evt_{place:05}", event_type="asserted", tenant_id="t", generation_id=GEN, fact=fact,
            fact_id=fact_identity(fact),
            evidence_cards=(evidence_card(fact, tenant="t", generation=GEN, chunk=f"c{place}", source=source),),
            supersedes_fact_ids=(fact_identity(replaced),) if replaced else (), request_id=f"r{place}",
            writer="w", decision_code=DecisionCode.APPLIED, policy_version="p", controller_version=1,
            created_at=NOW + timedelta(seconds=place),
        )

    work = 0
    classify, merge = projection.asserts_fact, projection._merge

    def counted_classify(row: FactEvent) -> bool:
        nonlocal work
        work += 1
        return classify(row)

    def counted_merge(intervals: Any) -> Any:
        nonlocal work
        spans = list(intervals)
        work += 1 + len(spans)
        return merge(spans)

    monkeypatch.setattr(projection, "asserts_fact", counted_classify)
    monkeypatch.setattr(projection, "_merge", counted_merge)

    def measured(restatements: int) -> int:
        nonlocal work
        events = [event(0, PARIS, "first", None)]
        for _ in range(restatements):
            events.append(event(len(events), ROME, "rome", PARIS))
            events.append(event(len(events), PARIS, "last", ROME))
        work = 0
        planned = projection.plan_withdrawals(
            events, touched=lambda card: card.source == "last", gone=lambda card: card.source == "last"
        )
        assert len(planned) == restatements, "each later statement replaced Rome and is withdrawn"
        return work

    small, large = measured(16), measured(64)
    assert large <= 6 * small, f"four times the history took {large / small:.1f} times the work: {small}, {large}"


def test_l22_a_recorded_withdrawal_is_counted_without_reading_the_ledger_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Node tests/test_fact_withdrawal.py::test_l22_a_recorded_withdrawal_is_counted_without_reading_the_ledger_again.

    The ledger's history becomes unreadable right after the withdrawal is written: the call still
    answers how many facts it withdrew, not -1, which says that nothing was.
    Red proof: red_proofs.toml#fact-withdrawal-count-reads-the-ledger-again
    """
    side = Ledgered("lite", tmp_path, None)
    _state(side, ("tea", TEA, ()), ("coffee", COFFEE, ("tea",)))
    write = LiteFactLedger.withdraw_forgotten

    def unreadable(_ledger: LiteFactLedger) -> tuple[Any, ...]:
        raise sqlite3.OperationalError("disk I/O error")

    def write_then_fail(ledger: LiteFactLedger, **arguments: Any) -> tuple[Any, ...]:
        written = write(ledger, **arguments)
        monkeypatch.setattr(LiteFactLedger, "events", property(unreadable))
        return written

    with monkeypatch.context() as patched:
        patched.setattr(LiteFactLedger, "withdraw_forgotten", write_then_fail)
        count = withdraw_memory(side.store, ["coffee"]).facts_withdrawn
    monkeypatch.undo()
    assert side.current() == ["tea"]
    assert count == 1, f"a withdrawal that was written answered {count}"
