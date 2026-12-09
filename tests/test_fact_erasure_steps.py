"""The steps of a fact erasure, pinned to what they produced before they were split.

`recall.fact_redaction.plan_redaction` is pure: it is given ledger rows, card table rows and the
erasure's predicates, and answers every rewrite with ids drawn from `token`. These tests fix the
token and compare the whole plan to the plan it produced on the unsplit function, so a split that
draws ids in another order, routes a card through the wrong rule, or renames the wrong event
changes a literal here.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

from recall.fact_redaction import LedgerRow, RedactionPlan, plan_redaction
from recall.types import AtomicFact

TENANT = "t1"
GEN = "g1"
TEA = AtomicFact(namespace="memory", subject="user", predicate="drink", object="tea").to_payload()
COFFEE = AtomicFact(namespace="memory", subject="user", predicate="drink", object="coffee").to_payload()
JUICE = AtomicFact(namespace="memory", subject="user", predicate="drink", object="juice").to_payload()
WATER = AtomicFact(namespace="memory", subject="user", predicate="drink", object="water").to_payload()
MILK = AtomicFact(namespace="memory", subject="user", predicate="drink", object="milk").to_payload()


def _card(card_id: str, source: str, chunk: str) -> dict[str, Any]:
    return {"card_id": card_id, "chunk_id": chunk, "source": source, "generation_id": GEN, "tenant_id": TENANT}


MARKER = {"card_id": "card_old", "generation_id": GEN, "redacted": True, "redaction_id": "red_old", "source": "x.md", "tenant_id": TENANT}


def _row(
    event_id: str, event_type: str, fact: dict[str, Any] | None, cards: list[dict[str, Any]],
    *, request_id: str = "", fact_id: str | None = None, supersedes: list[str] | None = None,
) -> LedgerRow:
    return LedgerRow(
        event_id=event_id, event_type=event_type, generation_id=GEN, fact_id=fact_id, fact=fact,
        evidence_cards=cards, supersedes_fact_ids=supersedes or [], request_id=request_id or "req_" + event_id,
    )


def _tokens() -> Callable[[], str]:
    counter = itertools.count()
    return lambda: f"{next(counter):04d}"


def _summary(plan: RedactionPlan) -> dict[str, Any]:
    return {
        "redaction_id": plan.redaction_id,
        "events": [item.payload() for item in plan.events],
        "cards": [item.payload() for item in plan.cards],
        "facts": plan.facts,
        "needles": list(plan.needles),
    }


TEA_ID = "fact_545608c8e5c445559641c439638385b7"
COFFEE_ID = "fact_72ec0031e0d796fc6d808c2ba7a44b52"
JUICE_ID = "fact_4e25ce4f8428423f786c61cff1e6fd27"
WATER_ID = "fact_758dd08c43ef0cd4534b0f009852920d"
MILK_ID = "fact_2cccd320d73198a52877eebd614b78f3"

#: One row for each path a ledger event can take through a forget's plan.
ROWS = [
    # tea: its only card names an erased memo, so the value goes; its retraction, its
    # supersession and a successor naming it follow the renamed assertion.
    _row("evt_b_tea", "asserted", TEA, [_card("cA", "gone.md", "ch-gone")], fact_id=TEA_ID),
    _row("evt_c_tea_retr", "retracted", None, [_card("cA", "gone.md", "ch-gone")],
         request_id="retraction:evt_b_tea", fact_id=TEA_ID, supersedes=[TEA_ID]),
    _row("evt_b_tea_sup", "superseded", None, [], request_id="req_evt_b_tea_sup", supersedes=[TEA_ID]),
    # coffee: one erased card and one kept card, so the value stays and only the card changes.
    _row("evt_d_coffee", "asserted", COFFEE,
         [_card("cB1", "gone.md", "ch-gone"), _card("cB2", "kept.md", "ch-kept")], fact_id=COFFEE_ID),
    # juice: refused, its card erased by its chunk under a name nothing serves, beside a marker.
    _row("evt_e_juice", "rejected", JUICE, [_card("cC", "other/x.md", "ch-erased"), MARKER], fact_id=JUICE_ID),
    # water: abstained, its card's chunk only pruned, so nothing of it is erased.
    _row("evt_f_water", "abstained", WATER, [_card("cD", "gone.md", "ch-pruned")], fact_id=WATER_ID),
    # milk: erased by its chunk while its name is still served, so its name is no needle; a
    # withdrawal follows it, another names an event nobody renames.
    _row("evt_g_milk", "asserted", MILK, [_card("cE", "ns.md", "ch-erased2")], fact_id=MILK_ID),
    _row("evt_h_milk_wd", "withdrawn", None, [], request_id="withdrawal:evt_g_milk", supersedes=[MILK_ID]),
    _row("evt_i_wd_other", "withdrawn", None, [], request_id="withdrawal:evt_nobody"),
    # a value redacted before is no holder; a supersession of an unknown holder stays.
    _row("evt_j_old", "rejected", {"fact_id": "fact_old", "redacted": True, "redaction_id": "red_old"}, [MARKER]),
    _row("evt_k_sup", "superseded", None, [], supersedes=["fact_unrelated"]),
]

STORED = [
    ("cZ", _card("cZ", "gone.md", "ch-z")),
    ("cA", _card("cA", "gone.md", "ch-gone")),
    ("card_old", MARKER),
    ("cK", _card("cK", "kept.md", "ch-kept")),
    ("cY", _card("cY", "other/x.md", "ch-erased")),
]


def _forget_plan() -> RedactionPlan:
    return plan_redaction(
        TENANT, ROWS, STORED,
        erased=lambda name: name == "gone.md",
        token=_tokens(),
        erased_chunk=lambda chunk: chunk in {"ch-gone", "ch-erased", "ch-erased2", "ch-pruned"},
        kept_chunk=lambda chunk: chunk == "ch-pruned",
        name_gone=lambda name: name == "other/x.md",
        sources=["/abs/gone.md", ""],
    )


def _red(card_id: str, source: str, redaction_id: str = "red_0000") -> dict[str, Any]:
    return {
        "card_id": card_id, "generation_id": GEN, "redacted": True, "redaction_id": redaction_id,
        "source": source, "tenant_id": TENANT,
    }


def _fact(fact_id: str) -> dict[str, Any]:
    return {"fact_id": fact_id, "redacted": True, "redaction_id": "red_0000"}


def _event(
    event_id: str, new_event_id: str, request_id: str, fact_id: str | None, fact: dict[str, Any] | None,
    cards: list[dict[str, Any]], supersedes: list[str],
) -> dict[str, Any]:
    return {
        "event_id": event_id, "new_event_id": new_event_id, "request_id": request_id,
        "fact_id": fact_id, "fact": fact, "evidence_cards": cards, "supersedes_fact_ids": supersedes,
    }


def test_a_forget_plan_takes_every_card_and_event_rule_in_token_order() -> None:
    """Every card rule (erased name, erased chunk, pruned chunk, marker) and every event rename
    (holder, retraction, withdrawal, supersession, untouched) of a forget, with the ids drawn in
    the order the unsplit function drew them. red_proofs.toml#fact-erasure-step-plan-kept-chunk,
    red_proofs.toml#fact-erasure-step-plan-name-needle, red_proofs.toml#fact-erasure-step-plan-follows-withdrawal,
    red_proofs.toml#fact-erasure-step-plan-token-order"""
    summary = _summary(_forget_plan())
    expected_events = [
        _event("evt_b_tea", "evt_0010", "redacted:0011", "fact_0003", _fact("fact_0003"),
               [_red("card_0004", "gone.md")], []),
        _event("evt_c_tea_retr", "evt_7ca351621fa39208da834ed0cc5984b7", "retraction:evt_0010", TEA_ID, None,
               [_red("card_0004", "gone.md")], ["fact_0003"]),
        _event("evt_b_tea_sup", "evt_0010_sup", "redacted:0011:supersession", None, None, [], ["fact_0003"]),
        _event("evt_d_coffee", "evt_d_coffee", "req_evt_d_coffee", COFFEE_ID, COFFEE,
               [_red("card_0005", "gone.md"), _card("cB2", "kept.md", "ch-kept")], []),
        _event("evt_e_juice", "evt_0012", "redacted:0013", "fact_0002", _fact("fact_0002"),
               [_red("card_0006", "other/x.md"), MARKER], []),
        _event("evt_g_milk", "evt_0014", "redacted:0015", "fact_0001", _fact("fact_0001"),
               [_red("card_0007", "ns.md")], []),
        _event("evt_h_milk_wd", "evt_4ab2240b7f37d101d4abb53639f10f43", "withdrawal:evt_0014", None, None,
               [], ["fact_0001"]),
    ]
    assert summary["redaction_id"] == "red_0000"
    assert summary["events"] == expected_events
    assert summary["cards"] == [
        {"card_id": "cA", "new_card_id": "card_0004", "card": _red("card_0004", "gone.md")},
        {"card_id": "cY", "new_card_id": "card_0008", "card": _red("card_0008", "other/x.md")},
        {"card_id": "cZ", "new_card_id": "card_0009", "card": _red("card_0009", "gone.md")},
    ]
    assert summary["facts"] == 3
    assert summary["needles"] == [
        '"/abs/gone.md"', '"gone.md"', '"other/x.md"',
        "cA", "cB1", "cC", "cE", "cY", "cZ",
        "evt_b_tea", "evt_b_tea_sup", "evt_c_tea_retr", "evt_e_juice", "evt_g_milk", "evt_h_milk_wd",
        MILK_ID, JUICE_ID, TEA_ID,
    ]


def test_everything_erases_every_value_and_card_whatever_its_chunk() -> None:
    """`recall provenance erase`: no predicate is asked, a pruned chunk keeps nothing, and every
    name is a needle. red_proofs.toml#fact-erasure-step-plan-everything"""
    summary = _summary(plan_redaction(
        TENANT, ROWS[:6], STORED[:3], erased=None, everything=True, token=_tokens(),
        kept_chunk=lambda chunk: True,
    ))
    assert summary["events"] == [
        _event("evt_b_tea", "evt_0011", "redacted:0012", "fact_0002", _fact("fact_0002"),
               [_red("card_0005", "gone.md")], []),
        _event("evt_c_tea_retr", "evt_c8766a9fc957ab11e91df0ecab6c43bb", "retraction:evt_0011", TEA_ID, None,
               [_red("card_0005", "gone.md")], ["fact_0002"]),
        _event("evt_b_tea_sup", "evt_0011_sup", "redacted:0012:supersession", None, None, [], ["fact_0002"]),
        _event("evt_d_coffee", "evt_0013", "redacted:0014", "fact_0003", _fact("fact_0003"),
               [_red("card_0006", "gone.md"), _red("card_0007", "kept.md")], []),
        _event("evt_e_juice", "evt_0015", "redacted:0016", "fact_0001", _fact("fact_0001"),
               [_red("card_0008", "other/x.md"), MARKER], []),
        _event("evt_f_water", "evt_0017", "redacted:0018", "fact_0004", _fact("fact_0004"),
               [_red("card_0009", "gone.md")], []),
    ]
    assert summary["cards"] == [
        {"card_id": "cA", "new_card_id": "card_0005", "card": _red("card_0005", "gone.md")},
        {"card_id": "cZ", "new_card_id": "card_0010", "card": _red("card_0010", "gone.md")},
    ]
    assert summary["facts"] == 4
    assert summary["needles"] == [
        '"gone.md"', '"kept.md"', '"other/x.md"',
        "cA", "cB1", "cB2", "cC", "cD", "cZ",
        "evt_b_tea", "evt_b_tea_sup", "evt_c_tea_retr", "evt_d_coffee", "evt_e_juice", "evt_f_water",
        JUICE_ID, TEA_ID, COFFEE_ID, WATER_ID,
    ]
