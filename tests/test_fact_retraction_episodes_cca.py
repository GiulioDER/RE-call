"""What a forget retracts and a withdrawal counts of a value another value has replaced.

CCA run 20261216T125012Z. BUG-003: a memo that only repeated a since replaced statement kept the
value's later statement from being retracted. BUG-002 and STAKES-003: which episode a withdrawn
statement is of, and which facts a withdrawal counts.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from recall.provenance_controller import DecisionCode, FactEvent, fact_identity
from recall.types import AtomicFact
from recall_mcp.lifecycle import forget_memory, withdraw_memory
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_withdrawal import GEN, PARIS, ROME, Ledgered, _listed, _state
from tests.test_fact_withdrawal import ledgered as ledgered  # noqa: F401  # the fixture


def test_a_memo_that_repeated_a_replaced_statement_does_not_keep_the_fact(ledgered: Ledgered) -> None:
    """Paris from two memos, Rome replacing it, Paris again: the last memo is the only one whose
    statement still holds, so forgetting it retracts Paris.
    Red proof: red_proofs.toml#fact-retraction-replaced-duplicate-counts-as-support
    """
    codes = _state(ledgered, ("m1", PARIS, ()), ("m1b", PARIS, ()), ("m2", ROME, ("m1",)), ("m3", PARIS, ("m2",)))
    assert codes == [DecisionCode.APPLIED, DecisionCode.DUPLICATE, DecisionCode.APPLIED, DecisionCode.APPLIED]
    count = forget_memory(ledgered.store, ["m3"]).facts_retracted
    assert (ledgered.current(), count) == ([], 1), "a replaced statement of another memo kept Paris"
    assert _listed(ledgered) == []


def test_forgetting_a_memo_that_spoke_twice_keeps_the_other_memos_statement(ledgered: Ledgered) -> None:
    """One memo states Paris before and after Rome on the same card, and another repeats the second
    statement. Forgetting the first memo keeps what the other states, and forgetting that too
    retracts Paris.
    Red proof: red_proofs.toml#fact-retraction-ignores-a-surviving-statement-in-force
    """
    _state(ledgered, ("m1", PARIS, ("m2",)), ("m2", ROME, ("m1",)))
    assert ledgered.apply(PARIS, "m1", "again", links=("m2",)) == DecisionCode.APPLIED
    assert _state(ledgered, ("d", PARIS, ())) == [DecisionCode.DUPLICATE]
    count = forget_memory(ledgered.store, ["m1"]).facts_retracted
    assert (ledgered.current(), count) == (["Paris"], 0), "a fact another memo states was retracted"
    assert _listed(ledgered) == ["Paris"]
    assert forget_memory(ledgered.store, ["d"]).facts_retracted == 1
    assert _listed(ledgered) == []


def test_a_later_statement_on_a_card_another_memo_repeated_is_kept(ledgered: Ledgered) -> None:
    """Memo a states Paris, d repeats it, b states Rome in its place, and a states Paris again on
    its first card, with no link. Forgetting a and withdrawing b leaves what d states.
    Red proof: red_proofs.toml#fact-retraction-takes-a-kept-statement-of-the-same-card
    """
    from tests.test_fact_current import apply

    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    said = [
        apply(ledger, fact, f"r{place}", source=source, supersedes=replaced, stated=True, tenant=tenant)
        for place, (source, fact, replaced) in enumerate(
            (("a", PARIS, ()), ("d", PARIS, ()), ("b", ROME, (PARIS,)), ("a", PARIS, ()))
        )
    ]
    assert [event.decision_code[0] for event in said] == ["A", "D", "A", "A"]
    ledger.retract_forgotten(
        tenant_id=tenant, touched=lambda card: card.source == "a", gone=lambda card: card.source == "a"
    )
    ledger.withdraw_forgotten(
        tenant_id=tenant, touched=lambda card: card.source == "b", gone=lambda card: card.source in ("a", "b")
    )
    assert ledgered.current() == ["Paris"] == ledgered.replayed(), "the memo that still states Paris was ignored"


def test_forgetting_the_memo_a_statement_was_kept_for_retracts_it(ledgered: Ledgered) -> None:
    """As above, then memo d is forgotten too. It only repeated the replaced Paris, and the later
    Paris was kept for it, so this forget retracts that one.
    Red proof: red_proofs.toml#fact-retraction-forgets-a-statement-kept-for-a-repeat
    """
    from tests.test_fact_current import apply

    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    for place, (source, fact, replaced) in enumerate(
        (("a", PARIS, ()), ("d", PARIS, ()), ("b", ROME, (PARIS,)), ("a", PARIS, ()))
    ):
        apply(ledger, fact, f"r{place}", source=source, supersedes=replaced, stated=True, tenant=tenant)
    gone: set[str] = set()
    for name in ("a", "d"):
        gone.add(name)
        ledger.retract_forgotten(
            tenant_id=tenant, touched=lambda card, name=name: card.source == name,
            gone=lambda card: card.source in gone,
        )
    assert "Paris" not in ledgered.current(), "Paris is listed and every memo that stated it is forgotten"
    assert ledgered.replayed() == ledgered.current()


def test_a_forgotten_repeat_stays_off_the_list_when_its_replacement_is_withdrawn(ledgered: Ledgered) -> None:
    """Memo b states Paris twice, a replaces it with Rome, and e's statement of Paris is refused.
    Forgetting b, then withdrawing a, lists nothing: no remaining memo has Paris accepted.
    Red proof: red_proofs.toml#fact-retraction-leaves-a-forgotten-repeat
    """
    codes = _state(ledgered, ("b", PARIS, ()))
    codes += [ledgered.apply(PARIS, "b", "twice")]
    codes += _state(ledgered, ("a", ROME, ("b",)), ("e", PARIS, ()))
    assert codes == [
        DecisionCode.APPLIED, DecisionCode.DUPLICATE, DecisionCode.APPLIED,
        DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION,
    ]
    count = forget_memory(ledgered.store, ["b"]).facts_retracted
    assert _listed(ledgered) == ["Rome"]
    withdraw_memory(ledgered.store, ["a"])
    assert ledgered.current() == [], f"the forgotten memo's value is listed again: {ledgered.current()}"
    assert (_listed(ledgered), count) == ([], 1)


def test_a_repeat_whose_memo_is_gone_does_not_keep_a_later_statement(ledgered: Ledgered) -> None:
    """The forgotten memo first only repeated Paris, then stated it again after Rome: its last
    statement is retracted, though on the card of a repeat whose episode the first memo keeps.
    Red proof: red_proofs.toml#fact-retraction-keeps-every-statement-of-a-supported-episode
    """
    _state(ledgered, ("m0", PARIS, ()), ("m1", PARIS, ("m2",)), ("m2", ROME, ("m0",)))
    assert ledgered.apply(PARIS, "m1", "again", links=("m2",)) == DecisionCode.APPLIED
    assert forget_memory(ledgered.store, ["m1"]).facts_retracted == 1
    assert ledgered.current() == [], f"no remaining statement holds: {ledgered.current()}"


def test_a_withdrawal_stamped_before_its_assertion_replaces_nothing(ledgered: Ledgered) -> None:
    """Oslo replaced Paris and was withdrawn, then Rome, then Paris replacing Rome. Berlin replaced
    that, and its withdrawal carries an earlier time than Berlin itself, from a writer whose clock is
    behind. The first memo's Paris is of the last one's episode, so withdrawing the last one keeps
    Rome replaced, as it does with the clocks in step.
    Red proof: red_proofs.toml#fact-withdrawal-stamped-early-counts-as-a-successor,
    red_proofs.toml#fact-withdrawal-episode-keeps-a-withdrawn-successor
    """
    from tests.test_fact_current import apply

    oslo, berlin = (
        AtomicFact(namespace="memory", subject="user", predicate="home_city", object=city) for city in ("Oslo", "Berlin")
    )
    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    gone: set[str] = set()

    def at(minute: int) -> datetime:
        return NOW + timedelta(minutes=minute)

    def withdraw(name: str, minute: int) -> None:
        gone.add(name)
        ledger.withdraw_forgotten(
            tenant_id=tenant, touched=lambda card: card.source == name, gone=lambda card: card.source in gone,
            now=at(minute),
        )

    def state(minute: int, source: str, fact: AtomicFact, *replaced: AtomicFact) -> None:
        apply(ledger, fact, f"r{minute}", source=source, supersedes=replaced, stated=True, tenant=tenant, now=at(minute))

    state(1, "a", PARIS)
    state(2, "y", oslo, PARIS)
    withdraw("y", 3)
    state(4, "b", ROME)
    state(6, "c", PARIS, ROME)
    state(8, "x", berlin, PARIS)
    withdraw("x", 5)
    assert ledgered.current(at(30)) == ["Paris"]
    withdraw("c", 9)
    assert ledgered.current(at(30)) == ["Paris"], f"nothing replaces Rome any more: {ledgered.current(at(30))}"


def test_a_replacement_past_a_withdrawn_memo_still_ends_the_episode(ledgered: Ledgered) -> None:
    """Paris, Rome, Oslo, with Rome withdrawn, then Paris again. Oslo replaced the first Paris through
    Rome, so that Paris keeps nothing: with the last memo withdrawn, Oslo is listed.
    Red proof: red_proofs.toml#fact-withdrawal-episode-outlives-what-replaced-it
    """
    from tests.test_fact_current import apply

    oslo = AtomicFact(namespace="memory", subject="user", predicate="home_city", object="Oslo")
    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    gone: set[str] = set()
    said: dict[str, tuple[AtomicFact, tuple[AtomicFact, ...]]] = {
        "m1": (PARIS, ()), "m2": (ROME, (PARIS,)), "m3": (oslo, (ROME,)), "m4": (PARIS, (oslo,)),
    }
    for minute, name in enumerate(("m1", "m2", "m3", "m2", "m4", "m4")):
        now = NOW + timedelta(minutes=minute)
        if name in said:
            fact, replaced = said.pop(name)
            apply(ledger, fact, name, source=name, supersedes=replaced, stated=True, tenant=tenant, now=now)
            continue
        if name == "m4":
            assert ledgered.current(now) == ["Paris"]
        gone.add(name)
        written = ledger.withdraw_forgotten(
            tenant_id=tenant, touched=lambda card, name=name: card.source == name,
            gone=lambda card: card.source in gone, now=now,
        )
    current = ledgered.current(now)
    assert (current, len(written)) == (["Oslo"], 1), "the first Paris kept Oslo replaced"
    assert ledgered.replayed(now) == current


def test_a_statement_whose_value_was_erased_keeps_no_episode(ledgered: Ledgered) -> None:
    """Paris, then Rome in its place, withdrawn; Rome again, then Paris in its place. With the value of
    Paris erased from the history, withdrawing the last memo still takes its statement back.
    Red proof: red_proofs.toml#fact-withdrawal-episode-asks-about-an-erased-value
    """
    from recall.fact_projection import plan_withdrawals
    from tests.test_fact_current import apply

    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    apply(ledger, PARIS, "r1", source="a", stated=True, tenant=tenant)
    apply(ledger, ROME, "r2", source="b", supersedes=(PARIS,), stated=True, tenant=tenant)
    ledger.withdraw_forgotten(
        tenant_id=tenant, touched=lambda card: card.source == "b", gone=lambda card: card.source == "b"
    )
    apply(ledger, ROME, "r3", source="c", stated=True, tenant=tenant)
    last = apply(ledger, PARIS, "r4", source="d", supersedes=(ROME,), stated=True, tenant=tenant)
    assert last.decision_code == DecisionCode.APPLIED
    erased = [replace(event, fact=None) if event.fact == PARIS else event for event in ledger.events]
    planned: list[str] = []
    failure: KeyError | None = None
    try:
        planned = [event.event_id for event in plan_withdrawals(
            erased, touched=lambda card: card.source == "d", gone=lambda card: card.source == "d"
        )]
    except KeyError as error:
        failure = error
    assert (planned, failure) == ([last.event_id], None), "an erased statement was read for its window"


def test_withdrawing_a_repeat_and_a_later_statement_counts_the_fact_it_takes_off(ledgered: Ledgered) -> None:
    """Memo c states Paris, b repeats it, d replaces it with Rome, and b states Paris again. Only b's
    last statement lists Paris, so withdrawing b takes it off and counts it, though c still states
    the Paris that Rome replaced.
    Red proof: red_proofs.toml#fact-withdrawal-count-kept-by-a-replaced-statement
    """
    _state(ledgered, ("c", PARIS, ()), ("b", PARIS, ("d",)), ("d", ROME, ("c",)))
    assert ledgered.apply(PARIS, "b", "again", links=("d",)) == DecisionCode.APPLIED
    assert ledgered.current() == ["Paris"]
    count = withdraw_memory(ledgered.store, ["b"]).facts_withdrawn
    assert _listed(ledgered) == ["Rome"]
    assert count == 1, f"Paris left the listing and was counted {count} times"


@pytest.mark.parametrize(
    "others",
    ["first-again", "each-again-later", "each-again-later-dated", "each-stated-first-dated", "each-stated-first-bounded"],
)
def test_withdrawing_a_long_chain_of_values_takes_work_in_step_with_it(
    monkeypatch: pytest.MonkeyPatch, others: str,
) -> None:
    """One memo states n values of one key, each replacing the last, and another memo states the
    first again at the end, or states them all, later or before. The work is the windows merged: four
    times the values, at most six times the work. In `first-again` the planning merges nothing, so it
    measures the count; `each-again-later` measures the count too, and fails when the planning merges
    for every value. In `each-stated-first-bounded`, where each value holds for one day with a day
    between them, nothing is withdrawn, so it measures the planning. With start dates alone the
    planning may weigh each value against each other one, at most six units of work a pair, and the
    growth measured is that of the count.
    Red proof: red_proofs.toml#fact-withdrawal-walks-every-successor,
    red_proofs.toml#fact-withdrawal-count-walks-the-episodes,
    red_proofs.toml#fact-withdrawal-count-replays-for-each-application,
    red_proofs.toml#fact-withdrawal-merges-windows-that-never-meet,
    red_proofs.toml#fact-withdrawal-merges-at-every-change
    """
    import recall.fact_projection as projection
    from recall.fact_ledger import withdrawal_ids

    work = 0
    merge = projection._merge
    dated, bounded = others.endswith("-dated"), others.endswith("-bounded")

    def counted_merge(intervals: Any) -> Any:
        nonlocal work
        spans = list(intervals)
        work += 1 + len(spans)
        return merge(spans)

    def gone(card: Any) -> bool:
        return bool(card.source == "m")

    def city(value: int) -> AtomicFact:
        return AtomicFact(
            namespace="memory", subject="user", predicate="home_city", object=f"city {value}",
            valid_from=NOW + timedelta(days=2 * value) if dated or bounded else None,
            valid_until=NOW + timedelta(days=2 * value + 1) if bounded else None,
        )

    def measured(values: int) -> int:
        nonlocal work
        first, again = ("kept", "m") if others.startswith("each-stated-first") else ("m", "kept")
        said: list[tuple[int, str, int | None, str]] = [
            (value, first, value - 1 if value else None, DecisionCode.APPLIED) for value in range(values)
        ]
        if others == "first-again":
            said.append((0, again, values - 1, DecisionCode.APPLIED))
        else:
            step = 1 if bounded else -1
            said += [(value, again, (value + step) % values, DecisionCode.APPLIED) for value in range(values)]
        events = [
            FactEvent(
                event_id=f"evt_{place:05}", event_type="asserted", tenant_id="t", generation_id=GEN,
                fact=city(value), fact_id=fact_identity(city(value)),
                evidence_cards=(evidence_card(city(value), tenant="t", generation=GEN, chunk=source, source=source),),
                supersedes_fact_ids=() if old is None else (fact_identity(city(old)),), request_id=f"r{place}",
                writer="w", decision_code=code, policy_version="p", controller_version=1,
                created_at=NOW + timedelta(seconds=place),
            )
            for place, (value, source, old, code) in enumerate(said)
        ]
        work = 0
        planned = projection.plan_withdrawals(events, touched=gone, gone=gone)
        # What is of an episode the kept memo states is left in place: the second memo's first value,
        # and every bounded one, which nothing replaces while it holds.
        assert len(planned) == (0 if bounded else values - (others == "each-stated-first-dated"))
        written = [
            replace(
                taken, event_id=withdrawal_ids("t", taken)[0], event_type="withdrawn", fact=None, fact_id=None,
                evidence_cards=(), supersedes_fact_ids=(str(taken.fact_id),), request_id=withdrawal_ids("t", taken)[1],
                created_at=NOW + timedelta(days=1),
            )
            for taken in planned
        ]
        if dated:
            assert work <= 6 * values**2, f"planning {values} dated values took {work} units of work"
            work = 0
        counted = projection.withdrawn_facts((*events, *written), written, gone=gone)
        listed = bounded or others == "each-again-later-dated"
        assert len(counted) == (0 if listed else values - 1), "a listed fact was counted, or one left out"
        return work

    monkeypatch.setattr(projection, "_merge", counted_merge)
    small, large = measured(16), measured(64)
    assert large <= 6 * small, f"four times the values took {large / small:.1f} times the work: {small}, {large}"
