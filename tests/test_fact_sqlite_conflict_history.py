"""A SQLite fact ledger handle judges a conflict on what its file holds, not on what it loaded."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from recall.fact_ledger import SQLiteFactLedger
from recall.provenance_controller import (
    ControllerDecision,
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    ProvenanceController,
)
from recall.types import AtomicFact
from tests.fact_fixtures import COFFEE, NOW, TEA, evidence_card

TENANT = "t"
ELSEWHERE = AtomicFact(namespace="memory", subject="office", predicate="city", object="Turin")


def _apply(
    ledger: SQLiteFactLedger, fact: AtomicFact, source: str, request_id: str, links: tuple[str, ...] = ()
) -> ControllerDecision:
    card = evidence_card(fact, tenant=TENANT, generation="g1", chunk=source, source=source, links=links)
    cards = EvidenceCardStore()
    cards.put((card,))
    return ProvenanceController(
        tenant_id=TENANT, generation_id="g1", cards=cards, ledger=ledger,
        source_digest_for=lambda _: "digest", now=lambda: NOW, writer="w",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))


@pytest.fixture
def handles(tmp_path: Path) -> Iterator[tuple[SQLiteFactLedger, SQLiteFactLedger]]:
    """Two handles opened on one empty file."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as stale, SQLiteFactLedger(path, tenant_id=TENANT) as other:
        yield stale, other


@pytest.mark.parametrize("wrote_before", [False, True])
def test_a_stale_handle_supersedes_a_fact_another_handle_applied(
    handles: tuple[SQLiteFactLedger, SQLiteFactLedger], wrote_before: bool
) -> None:
    """The linked correction applies on the first request, whether or not the handle has written
    (`red_proofs.toml#fact-ledger-sqlite-conflict-check-reads-the-snapshot`)."""
    stale, other = handles
    if wrote_before:
        assert _apply(stale, ELSEWHERE, "office.md", "s0").code == DecisionCode.APPLIED
    old = _apply(other, TEA, "old.md", "o1")
    assert old.code == DecisionCode.APPLIED

    new = _apply(stale, COFFEE, "new.md", "s1", links=("old.md",))

    assert new.code == DecisionCode.APPLIED
    assert new.event is not None and new.event.supersedes_fact_ids == (old.fact_id,)


def test_the_conflict_read_leaves_the_handles_snapshot(
    handles: tuple[SQLiteFactLedger, SQLiteFactLedger]
) -> None:
    """`events` stays as loaded until the handle writes
    (`red_proofs.toml#fact-ledger-sqlite-conflict-read-reloads-the-snapshot`)."""
    stale, other = handles
    _apply(other, TEA, "old.md", "o1")

    history = stale.conflict_history(tenant_id=TENANT, fact=COFFEE)

    assert [event.request_id for event in history] == ["o1"]
    assert stale.events == ()


def test_the_conflict_read_reuses_current_events(handles: tuple[SQLiteFactLedger, SQLiteFactLedger]) -> None:
    """With no commit elsewhere the loaded events answer, not decoded again
    (`red_proofs.toml#fact-ledger-sqlite-conflict-read-always-decodes`)."""
    ledger, _ = handles
    _apply(ledger, TEA, "old.md", "r1")

    history = ledger.conflict_history(tenant_id=TENANT, fact=COFFEE)

    assert [id(event) for event in history] == [id(event) for event in ledger.events]


def test_the_conflict_read_refuses_another_tenant(handles: tuple[SQLiteFactLedger, SQLiteFactLedger]) -> None:
    """As the ledger's other reads do (`red_proofs.toml#fact-ledger-sqlite-conflict-read-any-tenant`)."""
    refusal = None
    try:
        handles[0].conflict_history(tenant_id="another", fact=TEA)
    except ValueError as error:
        refusal = str(error)
    assert refusal == "ledger tenant mismatch"
