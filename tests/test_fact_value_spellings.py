"""A number and the text of that number are one value when two facts compete (owner decision,
2026-12-19), the rule an observation already compares by (`recall.fact_observations.values_equal`).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from recall.declared_keys import key_receipt
from recall.provenance_controller import facts_conflict, project_current, split_contested
from recall.types import AtomicFact
from tests.fact_fixtures import NOW
from tests.test_declared_keys import _listing, _standing
from tests.test_fact_withdrawal import Ledgered
from tests.test_fact_withdrawal import ledgered as ledgered

TEXT = AtomicFact(namespace="memory", subject="db", predicate="port", object="5432")
NUMBER = replace(TEXT, object=5432)
OTHER = replace(TEXT, object=5433)


def test_a_number_and_its_text_are_both_accepted_and_neither_is_contested(ledgered: Ledgered) -> None:
    """Red proof: red_proofs.toml#fact-conflict-reads-a-number-and-its-text-as-two-values"""
    assert ledgered.apply(TEXT, "a.md", "r1") == "APPLIED"
    assert ledgered.apply(NUMBER, "b.md", "r2") == "APPLIED"
    assert ledgered.current() == ledgered.replayed() == ["5432", 5432]
    _standing_events, contested = split_contested(project_current(ledgered.ledger.events, NOW))
    assert contested == ()
    assert ledgered.apply(OTHER, "c.md", "r3") == "CONTRADICTION_WITHOUT_SUPERSESSION"


def test_one_spelling_can_supersede_the_other(ledgered: Ledgered) -> None:
    """Red proof: red_proofs.toml#fact-supersession-between-two-spellings-dropped"""
    assert ledgered.apply(TEXT, "a.md", "r1") == "APPLIED"
    assert ledgered.apply(NUMBER, "b.md", "r2", links=("a.md",)) == "APPLIED"
    assert ledgered.current() == ledgered.replayed() == [5432]


def test_superseding_one_spelling_supersedes_both(ledgered: Ledgered) -> None:
    """Red proof: red_proofs.toml#fact-supersession-leaves-the-other-spelling"""
    assert ledgered.apply(TEXT, "a.md", "r1") == "APPLIED"
    assert ledgered.apply(NUMBER, "b.md", "r2") == "APPLIED"
    assert ledgered.apply(OTHER, "c.md", "r3", links=("b.md",)) == "APPLIED"
    assert ledgered.current() == ledgered.replayed() == [5433]


@pytest.mark.parametrize(("other", "state"), [(NUMBER, "current"), (OTHER, "contested")], ids=["same", "other"])
def test_the_receipt_of_a_key_written_both_ways_is_current(other: AtomicFact, state: str) -> None:
    """Red proof: red_proofs.toml#key-receipt-contests-a-number-and-its-text"""
    listing = _listing([_standing(TEXT, "a.md"), _standing(other, "b.md")])
    assert key_receipt(listing, "b.md", other)["state"] == state


@pytest.mark.parametrize("values", [(7, "007", "7"), ("007", 7, "7"), ("007", "7", 7)])
def test_a_number_between_two_texts_does_not_settle_them(values: tuple[object, ...]) -> None:
    """`7` agrees with each text, and the texts conflict, whatever order the listing gives them in.

    Red proof: red_proofs.toml#key-receipt-compares-with-the-first-value-only
    """
    facts = [replace(TEXT, object=value) for value in values]
    names = ["a.md", "b.md", "c.md"]
    listing = _listing([_standing(fact, name) for fact, name in zip(facts, names, strict=True)])
    assert key_receipt(listing, "c.md", facts[2])["state"] == "contested"


@pytest.mark.parametrize("value", ["5432.5", "5433", "port 5432", True, None, [5432]])
def test_other_values_still_conflict(value: object) -> None:
    """Control: what `values_equal` tells apart still conflicts."""
    assert facts_conflict(NUMBER, replace(TEXT, object=value))
