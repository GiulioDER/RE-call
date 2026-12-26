"""The steps of a fact erasure, pinned to what they produced before they were split.

`recall.fact_redaction.plan_redaction` is pure: it is given ledger rows, card table rows and the
erasure's predicates, and answers every rewrite with ids drawn from `token`. These tests fix the
token and compare the whole plan to the plan it produced on the unsplit function, so a split that
draws ids in another order, routes a card through the wrong rule, or renames the wrong event
changes a literal here.

`recall.fact_retraction.prepare_fact_erasure` and `served_sources` are driven through duck-typed
stores that log every call, for the branches the end-to-end erasure tests never reach: a shadow
store, a store without audit records, no redactor, a store that is neither lite nor PostgreSQL,
each lookup failing, and a supersession cycle. The call log pins the order of every read and
audit write, which a forget depends on: what it records must commit before the rows go.
"""

from __future__ import annotations

import ast
import inspect
import itertools
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, get_type_hints

import pytest

from recall import fact_retraction, stating_rule
from recall.fact_redaction import LedgerRow, RedactionPlan, plan_redaction
from recall.fact_retraction import prepare_fact_erasure, served_sources
from recall.generation_store import GenerationStore
from recall.lite import LiteStore
from recall.provenance_listing import ServedState
from recall.store import PgVectorStore
from recall.types import AtomicFact
from tests import fact_fixtures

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
        decision_code="APPLIED",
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


# ------------------------------------------------------------------------------ prepare_fact_erasure


class _Store:
    """A store with only what every erasure target has; every call is logged with its arguments.
    `deleted` switches the answers to what the store holds after the chunks are deleted."""

    tenant = TENANT

    def __init__(
        self, log: list[tuple[Any, ...]], label: str, *, before: dict[str, list[str]],
        after: dict[str, list[str]], chunks: dict[str, list[str]],
    ) -> None:
        self.log, self.label = log, label
        self.before, self.after, self.chunks = before, after, chunks
        self.deleted = False

    def note(self, name: str, *args: Any) -> None:
        self.log.append((self.label, name, *args))

    def sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
        self.note("sources_for_identifiers", tuple(names))
        table = self.after if self.deleted else self.before
        return {name: list(table[name]) for name in names if name in table}

    def chunk_ids_for_sources(self, sources: list[str]) -> dict[str, list[str]]:
        self.note("chunk_ids_for_sources", tuple(sources))
        held = {} if self.deleted else self.chunks
        return {source: list(held[source]) for source in sources if source in held}

    def present_chunk_ids(self, ids: list[str]) -> list[str]:
        self.note("present_chunk_ids", tuple(ids))
        return []


class _AuditedStore(_Store):
    """A primary store that keeps the forget and prune records."""

    def sources_forgotten_as(self, names: list[str]) -> dict[str, list[str]]:
        self.note("sources_forgotten_as", tuple(names))
        return {"a.md": ["/r/old-a.md"]} if "a.md" in names else {}

    def latest_source_records(self, sources: list[str]) -> dict[str, Any]:
        self.note("latest_source_records", tuple(sources))
        return {}

    def forgotten_source_aliases(self, names: list[str]) -> list[str]:
        self.note("forgotten_source_aliases", tuple(names))
        return ["old-alias.md"]

    def latest_chunk_records(self, ids: list[str]) -> dict[str, Any]:
        self.note("latest_chunk_records", tuple(ids))
        return {}

    def append_audit_event(self, kind: str, payload: dict[str, Any], *, source_uri: str, event_id: str | None = None) -> None:
        self.note("append_audit_event", kind, payload, source_uri, event_id)


class _Ledger:
    def __init__(self, log: list[tuple[Any, ...]], cards: list[Any]) -> None:
        self.log, self.cards = log, cards
        self.events = [SimpleNamespace(evidence_cards=cards)]

    def _event(self, name: str, kind: str, fact: AtomicFact | None, retracted: list[str]) -> Any:
        """An event with what the count of a forget reads, of facts named after their assertions."""
        return SimpleNamespace(
            event_id=name, event_type=kind, request_id=name, fact=fact, fact_id=name if fact else None, generation_id=GEN,
            decision_code="", supersedes_fact_ids=retracted, evidence_cards=[], created_at=fact_fixtures.NOW,
        )

    def retract_forgotten(
        self, *, tenant_id: str, touched: Callable[[Any], bool], gone: Callable[[Any], bool], plans: list[Any],
    ) -> list[Any]:
        from recall import fact_projection as projection

        verdicts = tuple((card.source, touched(card), gone(card)) for card in self.cards)
        self.log.append(("ledger", "retract_forgotten", tenant_id, verdicts))
        events = [self._event(name, "asserted", fact_fixtures.TEA, []) for name in ("f1", "f2")]
        plans.append(projection.RetractionPlan(
            (), projection.fact_supersession(events), projection.applications(events),
            projection.retracted_keys(events),
        ))
        return [self._event("retraction", "retracted", None, ["f1", "f2", "f1"])]


CARDS = [
    SimpleNamespace(source="a.md", chunk_id="k1"),
    SimpleNamespace(source="b.md", chunk_id="k2"),
    SimpleNamespace(source="c.md", chunk_id="k3"),
]


def test_prepare_reads_and_records_in_order_with_a_shadow_store() -> None:
    """With a shadow store and every audit lookup: what is read and recorded before the
    deletion, in order, and what the retraction decides after it; no redactor redacts nothing.
    red_proofs.toml#fact-erasure-step-prepare-shadow-resolution,
    red_proofs.toml#fact-erasure-step-prepare-remaining-reads-shadow,
    red_proofs.toml#named-pruned-memo-skips-served-names"""
    log: list[tuple[Any, ...]] = []
    store = _AuditedStore(
        log, "store", before={"a.md": ["/r/a.md"], "b.md": ["/r/b.md"]}, after={"b.md": ["/r/b.md"]},
        chunks={"/r/a.md": ["k1"]},
    )
    shadow = _Store(
        log, "shadow", before={"a.md": ["/r/a.md"], "c.md": ["/s/c.md"]}, after={"c.md": ["/s/c.md"]},
        chunks={"/r/a.md": ["k1s"]},
    )
    erasure = prepare_fact_erasure(_Ledger(log, CARDS), store, shadow, named=["a.md"], erased=["/r/a.md"])
    log.append(("caller", "chunks deleted"))
    store.deleted = shadow.deleted = True
    retracted = erasure.retract()
    redacted = erasure.redact()
    assert (retracted, redacted) == (2, 0)
    assert log == [
        ("store", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("shadow", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("store", "present_chunk_ids", ("k1", "k2", "k3")),
        ("shadow", "present_chunk_ids", ("k1", "k2", "k3")),
        ("store", "latest_chunk_records", ("k1", "k2", "k3")),
        ("store", "sources_forgotten_as", ("a.md",)),
        ("store", "latest_source_records", ("/r/old-a.md",)),
        ("store", "chunk_ids_for_sources", ("/r/old-a.md",)),
        ("shadow", "chunk_ids_for_sources", ("/r/old-a.md",)),
        ("store", "forgotten_source_aliases", ("/r/a.md", "/r/old-a.md", "a.md")),
        ("store", "append_audit_event", "forget_source_aliases", {"aliases": ["a.md"]}, "/r/a.md",
         "forget_alias_a9ded062d5db1df920c8e927b2caa49549f810951349b9fbd0e447bf57cd7ba0"),
        ("store", "chunk_ids_for_sources", ("/r/a.md",)),
        ("shadow", "chunk_ids_for_sources", ("/r/a.md",)),
        ("store", "append_audit_event", "forget_source_chunks", {"chunk_ids": ["k1", "k1s"]}, "/r/a.md", None),
        ("caller", "chunks deleted"),
        ("store", "present_chunk_ids", ("k1", "k1s", "k2", "k3")),
        ("shadow", "present_chunk_ids", ("k1", "k1s", "k2", "k3")),
        ("store", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("shadow", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("ledger", "retract_forgotten", TENANT, (("a.md", True, True), ("b.md", False, False), ("c.md", False, False))),
    ]


def test_prepare_on_a_store_that_keeps_no_records_records_nothing() -> None:
    """A store without audit lookups, no shadow and no redactor: nothing is recorded, a name
    gone after the deletion is gone, and the redaction is a no-op that reads nothing.
    red_proofs.toml#fact-erasure-step-prepare-remaining-after-deletion"""
    log: list[tuple[Any, ...]] = []
    store = _Store(
        log, "store", before={"a.md": ["/r/a.md"], "b.md": ["/r/b.md"], "c.md": ["/r/c.md"]},
        after={"a.md": ["/r/a.md"], "c.md": ["/r/c.md"]}, chunks={"/r/b.md": ["k2"]},
    )
    erasure = prepare_fact_erasure(_Ledger(log, CARDS), store, None, named=["b.md"], erased=["/r/b.md"])
    store.deleted = True
    log.append(("caller", "chunks deleted"))
    assert erasure.retract() == 2
    assert erasure.redact() == 0
    assert log == [
        ("store", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("store", "present_chunk_ids", ("k1", "k2", "k3")),
        ("store", "chunk_ids_for_sources", ("/r/b.md",)),
        ("caller", "chunks deleted"),
        ("store", "present_chunk_ids", ("k1", "k2", "k3")),
        ("store", "sources_for_identifiers", ("a.md", "b.md", "c.md")),
        ("ledger", "retract_forgotten", TENANT, (("a.md", False, False), ("b.md", True, True), ("c.md", False, False))),
    ]


def test_only_a_store_that_keeps_records_calls_a_withdrawn_memo_untraced() -> None:
    """Without records, as on a generation store, nothing says whether a memo left one
    (`red_proofs.toml#withdrawal-untraced-note-on-a-store-with-no-records`)."""
    untraced = [
        prepare_fact_erasure(
            _Ledger([], CARDS), kind([], "store", before={}, after={}, chunks={}), None,
            named=["/r/a.md"], erased=["/r/a.md"], withdraw=True,
        ).untraced
        for kind in (_AuditedStore, _Store)
    ]

    assert untraced == [{"/r/a.md"}, set()]


def test_a_lookup_that_failed_after_the_deletion_is_asked_again() -> None:
    """red_proofs.toml#fact-erasure-failed-remaining-lookup-is-retried"""
    answers: list[Any] = [TimeoutError("timed out"), {"a.md": ["/r/a.md"]}]

    class _Flaky:
        def sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    prepared = fact_retraction._PreparedErasure(
        ledger=None, events=(), store=_Flaky(), shadow_store=None, redactor=None, withdraw=False, names=["a.md"],
        known={"a.md"}, touched_names=set(), redacted_names=set(), latest={}, memo_of={}, decided=set(),
        forgotten=set(), targets=[], present=set, names_left=lambda _chunks: {},
    )
    seen: list[Any] = []
    for _ in range(2):
        try:
            seen.append(prepared.remaining())
        except TimeoutError:
            seen.append("timed out")
    assert seen == ["timed out", {"a.md": ["/r/a.md"]}]


def test_a_source_both_stores_still_serve_is_listed_once_after_the_deletion() -> None:
    """red_proofs.toml#fact-erasure-remaining-lists-a-source-once"""
    log: list[tuple[Any, ...]] = []
    store = _Store(log, "store", before={}, after={"a.md": ["/r/a.md"]}, chunks={})
    shadow = _Store(log, "shadow", before={}, after={"a.md": ["/r/a.md", "/s/a.md"]}, chunks={})
    store.deleted = shadow.deleted = True
    prepared = fact_retraction._PreparedErasure(
        ledger=None, events=(), store=store, shadow_store=shadow, redactor=None, withdraw=False, names=["a.md"],
        known={"a.md"}, touched_names=set(), redacted_names=set(), latest={}, memo_of={}, decided=set(),
        forgotten=set(), targets=[], present=set, names_left=lambda _chunks: {},
    )
    assert log == [], "the lookup ran before it was asked for"
    assert prepared.remaining() == {"a.md": ["/r/a.md", "/s/a.md"]}
    prepared.remaining()
    assert [call[:2] for call in log] == [
        ("store", "sources_for_identifiers"), ("shadow", "sources_for_identifiers"),
    ]


# ------------------------------------------------------------------------------------ served_sources


def test_a_store_without_a_serving_lookup_has_no_served_sources() -> None:
    """red_proofs.toml#fact-erasure-step-served-no-lookup"""
    assert served_sources(object()) is None


def test_a_plain_store_answers_presence_once_and_fails_open() -> None:
    """A store that is neither lite nor PostgreSQL answers presence alone, once per set of
    names, and every name counts as served when its lookup fails.
    red_proofs.toml#fact-erasure-step-served-plain-presence"""
    calls: list[tuple[str, ...]] = []

    def lookup(names: list[str]) -> list[str]:
        calls.append(tuple(names))
        return [name for name in names if name != "gone.md"]

    failures: list[str] = []
    state = served_sources(SimpleNamespace(served_identifiers=lookup), failures=failures)
    assert state is not None and not isinstance(state, ServedState)
    names = frozenset({"a.md", "gone.md"})
    assert set(state(names)) == {"a.md"}
    assert set(state(names)) == {"a.md"}
    assert (calls, failures) == ([("a.md", "gone.md")], [])

    def broken(names: list[str]) -> list[str]:
        raise RuntimeError("lookup down")

    state = served_sources(SimpleNamespace(served_identifiers=broken), failures=failures)
    assert state is not None
    assert set(state(names)) == {"a.md", "gone.md"}
    assert failures == ["presence"]


class _Lite(LiteStore):
    """A lite store's serving surface, without a file: names resolve under `/r/`."""

    def __init__(self, broken: bool = False) -> None:
        self.broken = broken
        self.calls: list[str] = []

    def served_identifiers(self, names: Any) -> Any:
        return list(names)

    def served_sources_for_identifiers(self, names: Any) -> Any:
        self.calls.append("resolve")
        if self.broken:
            raise RuntimeError("resolver down")
        return {name: [f"/r/{name}"] for name in names}

    def source_raw_hashes_for(self, sources: Any) -> Any:
        self.calls.append("hashes")
        held = {f"/r/{name}": f"h-{name}" for name in ("a", "b", "x", "y", "zed")}
        return {source: held[source] for source in sources if source in held}

    def recorded_sources_for_identifiers(self, names: Any) -> Any:
        self.calls.append("recorded")
        return {}


def _rule(monkeypatch: pytest.MonkeyPatch) -> None:
    rule = SimpleNamespace(admits=lambda name, source: not name.startswith("z"))
    monkeypatch.setattr(stating_rule, "stating_rule", lambda store, *, env=None: rule)


def test_every_lookup_failure_is_named_once_and_fails_open_or_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Presence and supersession fail open, content and admission fail closed, each failure is
    named once in the order it happened; `strict` raises the closed ones.
    red_proofs.toml#fact-erasure-step-served-admission-fails-closed"""
    _rule(monkeypatch)

    def no_graph(store: Any) -> Any:
        raise RuntimeError("graph down")

    monkeypatch.setattr(fact_retraction, "store_supersession_graph", no_graph)
    failures: list[str] = []
    state = served_sources(_Lite(broken=True), failures=failures)
    assert isinstance(state, ServedState)
    names = frozenset({"a", "zed"})
    assert set(state(names)) == {"a", "zed"}
    assert state.content_hashes(names) == {}
    assert state.stated_admitted(names) == frozenset()
    assert state.superseded(names) == frozenset()
    assert state.stated_admitted(frozenset()) == frozenset()
    assert failures == ["presence", "content", "admission", "supersession"]

    strict = served_sources(_Lite(broken=True), strict=True)
    assert isinstance(strict, ServedState)
    for ask in (strict.content_hashes, strict.stated_admitted):
        try:
            ask(names)
        except RuntimeError as error:
            caught = str(error)
        else:
            caught = "nothing raised"
        assert caught == "resolver down"


def test_admission_and_content_follow_the_rule_per_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """A working store: content hashes and admission by the rule, each lookup run once.
    red_proofs.toml#fact-erasure-step-served-content-by-rule"""
    _rule(monkeypatch)
    store = _Lite()
    state = served_sources(store)
    assert isinstance(state, ServedState)
    names = frozenset({"a", "zed", "nohash"})
    assert state.content_hashes(names) == {"a": frozenset({"h-a"}), "zed": frozenset(), "nohash": frozenset()}
    assert state.stated_admitted(names) == frozenset({"a", "nohash"})
    assert set(state(names)) == {"a", "zed", "nohash"}
    assert store.calls == ["resolve", "hashes"]


def test_overlapping_name_sets_read_each_hash_once_and_a_failure_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """One listing asks for several name sets: a source is read once, and a failed read is not retried.
    red_proofs.toml#stated-hash-lookup-rereads-a-source
    red_proofs.toml#stated-hash-lookup-retries-a-failure"""
    _rule(monkeypatch)
    asked: list[list[str]] = []

    class _Store(_Lite):
        def source_raw_hashes_for(self, sources: Any) -> Any:
            asked.append(list(sources))
            if self.fail:
                raise TimeoutError("hash lookup timed out")
            return super().source_raw_hashes_for(sources)

        fail = False

    store = _Store()
    state = served_sources(store)
    assert isinstance(state, ServedState)
    assert state.content_hashes(frozenset({"a", "nohash"})) == {"a": frozenset({"h-a"}), "nohash": frozenset()}
    assert state.content_hashes(frozenset({"a"})) == {"a": frozenset({"h-a"})}
    assert state.content_hashes(frozenset({"b", "nohash"})) == {"b": frozenset({"h-b"}), "nohash": frozenset()}
    assert asked == [["/r/a", "/r/nohash"], ["/r/b"]]

    asked.clear()
    store.fail = True
    failures: list[str] = []
    down = served_sources(store, failures=failures)
    assert isinstance(down, ServedState)
    assert down.content_hashes(frozenset({"a", "b"})) == {}
    assert down.content_hashes(frozenset({"a"})) == {}
    assert asked == [["/r/a", "/r/b"]] and failures == ["content"]


class _Graph:
    collided = frozenset()

    def __init__(self) -> None:
        self.windows = {"b": (None, datetime(2026, 1, 1, tzinfo=UTC))}
        self.claims = {"a": ("b",), "b": ("a",), "x": ("y",), "q": ("zed",)}

    def live_claimants(self, key: str) -> tuple[str, ...]:
        return self.claims.get(key, ())


def test_a_supersession_cycle_retires_only_through_an_admitted_claimant_valid_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`b` (expired) claims `a` and `a` claims `b`: the walk passes `b`, meets `a` again and stops,
    so `a` is retired only with no instant. `y` (no window) retires `x`; `zed` is not admitted.
    red_proofs.toml#fact-erasure-step-served-cycle-stops"""
    _rule(monkeypatch)
    monkeypatch.setattr(fact_retraction, "store_supersession_graph", lambda store: _Graph())
    state = served_sources(_Lite())
    assert isinstance(state, ServedState)
    names = frozenset({"a", "x", "q"})
    assert state.superseded(names, datetime(2026, 6, 1, tzinfo=UTC)) == frozenset({"x"})
    assert state.superseded(names) == frozenset({"a", "x"})


def _declared_store_members() -> set[str]:
    """The public names the type of `prepare_fact_erasure`'s `store` declares."""
    hints = get_type_hints(prepare_fact_erasure, localns={"FactRedactor": object})
    return {name for name in vars(hints["store"]) if not name.startswith("_")}


def test_the_erasure_store_type_declares_every_name_looked_up_by_string() -> None:
    """`fact_backend_for` and `served_sources` look up on a store of any kind, not on an erasure's.
    red_proofs.toml#fact-erasure-store-lookup-undeclared"""
    module = ast.parse(inspect.getsource(fact_retraction))
    looked_up = {
        call.args[1].value
        for step in module.body
        if not (isinstance(step, ast.FunctionDef) and step.name in {"fact_backend_for", "served_sources"})
        for call in ast.walk(step)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "getattr"
        and isinstance(call.args[1], ast.Constant)
    }
    assert looked_up, "the erasure looks nothing up by name; this test reads the wrong source"
    assert looked_up - _declared_store_members() == set()


@pytest.mark.parametrize("backend", [LiteStore, PgVectorStore, GenerationStore])
def test_every_backend_defines_every_name_an_erasure_uses(backend: type) -> None:
    """red_proofs.toml#fact-erasure-store-type-names-no-backend-method"""
    declared = _declared_store_members()
    assert declared, "the erasure's store parameter declares no member"
    assert {name for name in declared if not hasattr(backend, name)} == set()
