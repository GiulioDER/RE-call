"""A `superseded` event holds no fact value, and one written with a value is erased with its fact.

`InMemoryFactLedger` and the SQLite ledger that inherits it once wrote the successor's value into
the event and gave it an id of its own, so files with such a row exist.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from recall.fact_ledger import SQLiteFactLedger, supersession_ids
from recall.fact_redaction import LiteFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_controller import (
    EvidenceCardStore,
    FactApplicationRequest,
    FactEvent,
    InMemoryFactLedger,
    ProvenanceController,
    fact_identity,
    project_current,
)
from recall.types import AtomicFact
from tests.fact_fixtures import NOW, TEA, evidence_card

TENANT = "t"
GEN = "g1"
SECRET = "quenchwort"
SUCCESSOR = AtomicFact(namespace="memory", subject="user", predicate="drink", object=SECRET)
OWN_ID = "evt_" + "b" * 32


def _supersede(ledger: InMemoryFactLedger) -> tuple[FactEvent, ...]:
    """TEA from a.md, then SUCCESSOR from b.md, which supersedes a.md."""
    memos: tuple[tuple[AtomicFact, str, tuple[str, ...]], ...] = (
        (TEA, "a.md", ()), (SUCCESSOR, "b.md", ("a.md",)),
    )
    for fact, name, links in memos:
        card = evidence_card(fact, tenant=TENANT, generation=GEN, chunk=name, source=name, links=links)
        cards = EvidenceCardStore()
        cards.put((card,))
        decision = ProvenanceController(
            tenant_id=TENANT, generation_id=GEN, cards=cards, ledger=ledger,
            source_digest_for=lambda _: "digest", now=lambda: NOW, writer="w",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), f"request-{name}"))
        assert decision.code == "APPLIED"
    return ledger.events


def _successor_events(events: tuple[FactEvent, ...]) -> tuple[FactEvent, FactEvent]:
    """The successor's assertion and the `superseded` event that follows it."""
    [assertion] = [e for e in events if e.event_type == "asserted" and e.supersedes_fact_ids]
    [receipt] = [e for e in events if e.event_type == "superseded"]
    return assertion, receipt


def _old_shape(events: tuple[FactEvent, ...], event_id: str | None) -> list[FactEvent]:
    """`events` with the `superseded` event holding the value, under an id of its own
    (`event_id`), or the assertion's with the suffix when None."""
    assertion, receipt = _successor_events(events)
    old = replace(
        receipt, fact=SUCCESSOR, fact_id=fact_identity(SUCCESSOR),
        event_id=event_id or supersession_ids(assertion.event_id, assertion.request_id)[0],
    )
    return [old if e.event_id == receipt.event_id else e for e in events]


class OldFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.store = LiteStore(path, dim=4, tenant=TENANT)
        self.ledger = LiteFactLedger(self.store)

    def write(self, *events: FactEvent) -> None:
        with SQLiteFactLedger(str(self.path), tenant_id=TENANT) as ledger:
            ledger._persist_in_transaction(events)

    def erase(self, *names: str, everything: bool = False) -> int:
        with self.store.erasing():
            report = LiteFactRedactor(self.store).redact(
                erased=lambda name: name in names, everything=everything,
                reason="tenant_erase" if everything else "forget",
            )
        return report.facts_redacted

    def holding(self) -> list[str]:
        """The event types whose stored row holds the value, and the files whose bytes do."""
        conn = sqlite3.connect(self.path)
        try:
            rows = conn.execute("SELECT event_type, * FROM recall_fact_ledger_events").fetchall()
        finally:
            conn.close()
        files = [p for p in self.path.parent.glob(self.path.name + "*") if SECRET.encode() in p.read_bytes()]
        return [row[0] for row in rows if SECRET in json.dumps(row)] + [p.name for p in files]

    def listed(self) -> list[str]:
        """The values listed as current; an erased one is never listed."""
        return [e.fact.object for e in project_current(self.ledger.events, NOW) if e.fact]


@pytest.fixture
def old_file(tmp_path: Path) -> Iterator[OldFile]:
    file = OldFile(tmp_path / "memory.db")
    yield file
    file.store.close()


def test_a_superseded_row_holds_no_value_and_pairs_with_its_assertion(tmp_path: Path) -> None:
    """red_proofs.toml#fact-ledger-superseded-event-holds-the-value"""
    path = str(tmp_path / "ledger.db")
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        _supersede(ledger)
    with SQLiteFactLedger(path, tenant_id=TENANT) as reopened:
        assertion, receipt = _successor_events(reopened.events)

    assert (receipt.event_id, receipt.request_id, receipt.fact_id, receipt.fact) == (
        *supersession_ids(assertion.event_id, assertion.request_id), None, None,
    )
    assert receipt.evidence_cards == assertion.evidence_cards
    assert receipt.supersedes_fact_ids == (fact_identity(TEA),)


@pytest.mark.parametrize("event_id", [OWN_ID, None], ids=["own-id", "paired-id"])
@pytest.mark.parametrize("everything", [False, True], ids=["forget", "tenant-erase"])
def test_a_superseded_row_written_with_the_value_is_erased(
    old_file: OldFile, event_id: str | None, everything: bool
) -> None:
    """red_proofs.toml#fact-ledger-redaction-skips-superseded-values"""
    old_file.write(*_old_shape(_supersede(InMemoryFactLedger()), event_id))
    assert old_file.listed() == [SECRET]

    old_file.erase("b.md", everything=everything)

    assert old_file.holding() == []
    assertion, receipt = _successor_events(old_file.ledger.events)
    assert (receipt.event_id, receipt.request_id) == supersession_ids(
        assertion.event_id, assertion.request_id
    )
    assert receipt.fact_id == assertion.fact_id
    assert old_file.listed() == [], "the erased successor gave back the value it superseded"


def test_a_withdrawn_successor_stays_withdrawn_once_its_old_row_is_erased(old_file: OldFile) -> None:
    """red_proofs.toml#fact-ledger-redaction-unpairs-an-old-superseded-row"""
    old_file.write(*_old_shape(_supersede(InMemoryFactLedger()), OWN_ID))
    old_file.ledger.withdraw_forgotten(
        tenant_id=TENANT, touched=lambda card: card.source == "b.md",
        gone=lambda card: card.source == "b.md", now=NOW,
    )
    assert old_file.listed() == ["tea"]

    old_file.erase("b.md")

    assert old_file.holding() == []
    assert old_file.listed() == ["tea"]


def test_a_value_an_earlier_erase_left_in_a_superseded_row_goes_with_the_next(old_file: OldFile) -> None:
    """red_proofs.toml#fact-ledger-redaction-keeps-a-value-with-erased-cards"""
    events = _old_shape(_supersede(InMemoryFactLedger()), OWN_ID)
    old_file.write(*[e for e in events if e.event_type == "asserted"])
    assert old_file.erase("b.md") == 1
    [left] = [e for e in events if e.event_type == "superseded"]
    [erased] = [e for e in old_file.ledger.events if e.supersedes_fact_ids]
    old_file.write(replace(left, evidence_cards=erased.evidence_cards))
    assert "superseded" in old_file.holding()

    old_file.erase("b.md")

    assert old_file.holding() == []
    assert old_file.listed() == []
