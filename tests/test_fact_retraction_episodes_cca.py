"""What a forget retracts and a withdrawal counts of a value another value has replaced.

CCA run 20261216T125012Z. BUG-003: a memo that only repeated a since replaced statement kept the
value's later statement from being retracted. BUG-002 and STAKES-003: which episode a withdrawn
statement is of, and which facts a withdrawal counts.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from recall.provenance_controller import DecisionCode, FactEvent, fact_identity
from recall.types import AtomicFact
from recall.memory_lifecycle import forget_memory, withdraw_memory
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
    assert (_listed(ledgered), count) == ([], 0)


@pytest.mark.parametrize("forgotten", [("m1",), ("m1", "d"), ("d", "m1")], ids="-".join)
def test_a_forgotten_replaced_value_stays_off_the_list_when_its_replacement_is_withdrawn(
    ledgered: Ledgered, forgotten: tuple[str, ...]
) -> None:
    """Memo m1 states Paris, and d may repeat it; a replaces it with Rome, and e's statement of Paris
    is refused, which keeps the value in the history. Once each memo that had Paris accepted is
    forgotten, in a call of its own, withdrawing a lists nothing.
    Red proof: red_proofs.toml#fact-retraction-leaves-a-replaced-application,
    red_proofs.toml#fact-retraction-counts-a-value-never-in-force
    """
    repeated = (("d", PARIS, ()),) if "d" in forgotten else ()
    codes = _state(ledgered, ("m1", PARIS, ()), *repeated, ("a", ROME, ("m1",)), ("e", PARIS, ()))
    assert codes == [
        DecisionCode.APPLIED, *[DecisionCode.DUPLICATE] * len(repeated), DecisionCode.APPLIED,
        DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION,
    ]
    counts = []
    for name in forgotten:
        counts.append(forget_memory(ledgered.store, [name]).facts_retracted)
        assert _listed(ledgered) == ["Rome"]
    withdraw_memory(ledgered.store, ["a"])
    assert ledgered.current() == [], f"a value no remaining memo has accepted is listed: {ledgered.current()}"
    assert _listed(ledgered) == [] and counts == [0] * len(forgotten), counts


def test_a_replaced_value_another_memo_repeated_outlives_the_first_memo(ledgered: Ledgered) -> None:
    """Memo m1 states Paris, d repeats it, a replaces it with Rome. Forgetting m1 takes no fact off the
    list, and withdrawing a lists the Paris that d still states.
    Red proof: red_proofs.toml#fact-retraction-takes-a-kept-statement-of-the-same-card
    """
    _state(ledgered, ("m1", PARIS, ()), ("d", PARIS, ()), ("a", ROME, ("m1",)))
    count = forget_memory(ledgered.store, ["m1"]).facts_retracted
    assert (_listed(ledgered), count) == (["Rome"], 0)
    withdraw_memory(ledgered.store, ["a"])
    assert ledgered.current() == ["Paris"], "the statement memo d repeats was retracted"
    assert _listed(ledgered) == ["Paris"]


@pytest.mark.parametrize("returned", [2, 1], ids=["both-retractions", "the-replaced-ones-alone"])
def test_forgetting_a_memo_whose_card_holds_a_replaced_and_a_standing_statement(
    ledgered: Ledgered, monkeypatch: pytest.MonkeyPatch, returned: int
) -> None:
    """Memo m1 states Paris before and after Rome on one card; e's statement in between is refused.
    Forgetting m1 takes Paris off the list, and withdrawing Rome's memo lists nothing. A retraction
    takes back every statement on its card, so the one written for the replaced statement counts
    Paris on its own.
    Red proof: red_proofs.toml#fact-retraction-count-reads-only-the-named-statement
    """
    _state(ledgered, ("m1", PARIS, ("m2",)), ("m2", ROME, ("m1",)), ("e", PARIS, ()))
    assert ledgered.apply(PARIS, "m1", "again", links=("m2",)) == DecisionCode.APPLIED
    kind = type(ledgered.ledger)
    retract = kind.retract_forgotten

    def last_of(ledger: Any, **arguments: Any) -> tuple[FactEvent, ...]:
        return tuple(retract(ledger, **arguments)[-returned:])

    with monkeypatch.context() as patched:
        patched.setattr(kind, "retract_forgotten", last_of)
        count = forget_memory(ledgered.store, ["m1"]).facts_retracted
    assert (_listed(ledgered), count) == ([], 1)
    withdraw_memory(ledgered.store, ["m2"])
    assert _listed(ledgered) == []


def test_forgetting_a_memo_that_repeated_a_replaced_value_counts_no_fact(ledgered: Ledgered) -> None:
    """Memos m1 and d state Paris and a replaces it with Rome: forgetting d changes no listing.
    Red proof: red_proofs.toml#fact-retraction-counts-a-replaced-value
    """
    _state(ledgered, ("m1", PARIS, ()), ("d", PARIS, ()), ("a", ROME, ("m1",)))
    count = forget_memory(ledgered.store, ["d"]).facts_retracted
    assert _listed(ledgered) == ["Rome"]
    assert count == 0, f"no fact left the listing and {count} were counted"


def test_a_fact_kept_for_a_repeat_on_its_card_is_not_counted(ledgered: Ledgered) -> None:
    """Memo a states Paris, d repeats it, b states Rome in its place, a states Paris again on its first
    card, and c repeats that. Forgetting a and c takes back c's statement alone: d's keeps the card of
    memo a, so Paris stays listed and is not counted.
    Red proof: red_proofs.toml#fact-retraction-counts-a-fact-still-listed
    """
    from tests.test_fact_current import apply

    ledger, tenant = ledgered.ledger, ledgered.store.tenant
    for name in "abcd":
        ledgered.remember(name)
    said = (("a", PARIS, ()), ("d", PARIS, ()), ("b", ROME, (PARIS,)), ("a", PARIS, ()), ("c", PARIS, (ROME,)))
    for place, (source, fact, replaced) in enumerate(said):
        apply(ledger, fact, f"r{place}", source=source, supersedes=replaced, stated=True, tenant=tenant)
    assert ledgered.current() == ["Paris"]
    count = forget_memory(ledgered.store, ["a", "c"]).facts_retracted
    assert [event.event_type for event in ledger.events].count("retracted") == 1
    assert ledgered.current() == ["Paris"] == ledgered.replayed()
    assert count == 0, f"Paris is still listed and was counted as retracted: {count}"


def test_a_statement_retracted_earlier_does_not_keep_its_fact_listed(ledgered: Ledgered) -> None:
    """Memo m1 states Paris, a replaces it with Rome, and e's Paris is refused, which keeps the value in
    the history. Forgetting m1 counts nothing. Once a is withdrawn m3 states Paris, and forgetting m3
    takes it off the list: the statement retracted with m1 does not count as one left.
    Red proof: red_proofs.toml#fact-retraction-count-reads-a-retracted-statement
    """
    _state(ledgered, ("m1", PARIS, ()), ("a", ROME, ("m1",)), ("e", PARIS, ()))
    assert forget_memory(ledgered.store, ["m1"]).facts_retracted == 0
    withdraw_memory(ledgered.store, ["a"])
    assert _state(ledgered, ("m3", PARIS, ())) == [DecisionCode.APPLIED]
    assert _listed(ledgered) == ["Paris"]
    count = forget_memory(ledgered.store, ["m3"]).facts_retracted
    assert (_listed(ledgered), count) == ([], 1)


def test_forgetting_the_repeat_of_a_withdrawn_statement_counts_its_fact(ledgered: Ledgered) -> None:
    """Memo m1 states Paris and d repeats it. Withdrawing m1 leaves Paris listed for d, whose statement
    takes the withdrawn one's place, so forgetting d takes Paris off the list.
    Red proof: red_proofs.toml#fact-retraction-count-leaves-out-a-stand-in
    """
    assert _state(ledgered, ("m1", PARIS, ()), ("d", PARIS, ())) == [DecisionCode.APPLIED, DecisionCode.DUPLICATE]
    withdraw_memory(ledgered.store, ["m1"])
    assert _listed(ledgered) == ["Paris"]
    count = forget_memory(ledgered.store, ["d"]).facts_retracted
    assert (_listed(ledgered), count) == ([], 1)


def test_a_value_replaced_while_the_forget_was_prepared_is_not_counted(ledgered: Ledgered) -> None:
    """The forget of Paris's memo is prepared, then Rome replaces Paris, then the retraction is written.
    It takes back a replaced value, so it counts no fact: the count reads the history the retraction
    was planned from.
    Red proof: red_proofs.toml#fact-retraction-count-reads-an-earlier-history
    """
    from recall.fact_retraction import prepare_fact_erasure

    _state(ledgered, ("m1", PARIS, ()), ("d", PARIS, ()))
    erasure = prepare_fact_erasure(
        ledgered.ledger, ledgered.store, None, named=["m1", "d"], erased=["/notes/m1", "/notes/d"]
    )
    assert _state(ledgered, ("a", ROME, ("m1",))) == [DecisionCode.APPLIED]
    ledgered.store.delete_sources(["/notes/m1", "/notes/d"])
    count = erasure.retract()
    assert ledgered.current() == ["Rome"] == ledgered.replayed()
    assert "retracted" in [event.event_type for event in ledgered.ledger.events]
    assert count == 0, f"Paris was replaced before the retraction and was counted: {count}"


def test_forgetting_a_memo_of_many_dated_values_takes_work_in_step_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One memo states n values of one key, each with a later start and replacing the last; another memo
    states them all again and is forgotten, which takes every value off the list. The work of the plan
    is the windows merged, and that of the count the statements it judges and the retractions it reads:
    twice the values, at most two and a half times the work, for each.
    Red proof: red_proofs.toml#fact-retraction-count-reads-the-retractions-per-statement
    """
    import recall.fact_projection as projection
    from recall.fact_ledger import retraction_ids

    work = 0
    merge, in_force = projection._merge, projection.FactSupersession.in_force

    def counted_merge(intervals: Any) -> Any:
        nonlocal work
        spans = list(intervals)
        work += 1 + len(spans)
        return merge(spans)

    def counted_in_force(index: Any, event: Any) -> Any:
        nonlocal work
        work += 1
        return in_force(index, event)

    class Read(list[FactEvent]):
        """The written retractions, counting each one read."""

        def __iter__(self) -> Iterator[FactEvent]:
            nonlocal work
            for event in super().__iter__():
                work += 1
                yield event

    def gone(card: Any) -> bool:
        return bool(card.source == "m")

    def measured(values: int) -> tuple[int, int]:
        nonlocal work
        facts = [
            AtomicFact(
                namespace="memory", subject="user", predicate="home_city", object=f"city {value}",
                valid_from=NOW + timedelta(days=value),
            )
            for value in range(values)
        ]
        ids = [fact_identity(fact) for fact in facts]
        events = [
            FactEvent(
                event_id=f"evt_{place:05}", event_type="asserted", tenant_id="t", generation_id=GEN,
                fact=facts[value], fact_id=ids[value],
                evidence_cards=(evidence_card(facts[value], tenant="t", generation=GEN, chunk=source, source=source),),
                supersedes_fact_ids=(ids[value - 1],) if place else (), request_id=f"r{place}", writer="w",
                decision_code=DecisionCode.APPLIED, policy_version="p", controller_version=1,
                created_at=NOW + timedelta(seconds=place),
            )
            for place, (source, value) in enumerate((s, v) for s in ("kept", "m") for v in range(values))
        ]
        work = 0
        plan = projection.plan_retractions(events, touched=gone, gone=gone)
        planning, work = work, 0
        written = Read(
            replace(
                taken, event_id=retraction_ids("t", taken)[0], event_type="retracted", fact=None, fact_id=None,
                supersedes_fact_ids=(str(taken.fact_id),), request_id=retraction_ids("t", taken)[1],
            )
            for taken in plan.assertions
        )
        work = 0
        assert projection.retracted_facts(plan, written) == set(ids)
        assert work, "the count judged no statement and read no retraction"
        return planning, work

    monkeypatch.setattr(projection, "_merge", counted_merge)
    monkeypatch.setattr(projection.FactSupersession, "in_force", counted_in_force)
    small, large = measured(200), measured(400)
    assert all(b <= 2.5 * a for a, b in zip(small, large, strict=True)), f"the work grew from {small} to {large}"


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


def test_withdrawal_prepares_each_episode_question_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-withdrawal-rescans-each-episode-question"""
    from recall import fact_projection as projection
    from tests.test_fact_supersession_unknown_targets import _assertion

    paris_id = fact_identity(PARIS)
    bounded_rome = replace(ROME, valid_until=NOW + timedelta(days=1))
    events = [
        _assertion("first-paris", PARIS, (), NOW),
        _assertion("bounded-rome", bounded_rome, (paris_id,), NOW + timedelta(seconds=1)),
        _assertion("later-paris", PARIS, (), NOW + timedelta(seconds=2)),
    ]
    reads = 0

    class CountedQuestion(tuple[int, tuple[str, int]]):
        def __iter__(self) -> Iterator[int | tuple[str, int]]:
            nonlocal reads
            reads += 1
            return super().__iter__()

    settle = projection._settled_statements

    def counted(*args: Any) -> Any:
        kept, asked = settle(*args)
        return kept, {place: [CountedQuestion(question) for question in group] for place, group in asked.items()}

    monkeypatch.setattr(projection, "_settled_statements", counted)
    assert projection._episode_survives(events, [(paris_id, 0)], [2]) == {(paris_id, 0)}
    assert reads == 2, "one read to prepare the question and one to answer it"


def test_withdrawal_keeps_settled_and_walked_episodes_in_one_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-withdrawal-copies-kept-episodes"""
    from recall import fact_projection as projection
    from tests.test_fact_supersession_unknown_targets import _assertion

    bounded_rome = replace(ROME, valid_until=NOW + timedelta(days=1))
    paris_id, rome_id = fact_identity(PARIS), fact_identity(bounded_rome)
    events = [
        _assertion("first-paris", PARIS, (), NOW),
        _assertion("bounded-rome", bounded_rome, (paris_id,), NOW + timedelta(seconds=1)),
        _assertion("later-paris", PARIS, (), NOW + timedelta(seconds=2)),
        _assertion("later-rome", bounded_rome, (), NOW + timedelta(seconds=3)),
    ]
    paris_statement, rome_statement = (paris_id, 0), (rome_id, 1)
    settle = projection._settled_statements
    settled: set[tuple[str, int]] | None = None

    def track_set(
        history: projection._StatementHistory, statements: Collection[tuple[str, int]], surviving: Sequence[int]
    ) -> tuple[set[tuple[str, int]], projection._Questions]:
        nonlocal settled
        kept, asked = settle(history, statements, surviving)
        assert kept == {rome_statement}
        assert asked
        settled = kept
        return kept, asked

    monkeypatch.setattr(projection, "_settled_statements", track_set)
    kept = projection._episode_survives(events, [paris_statement, rome_statement], [2, 3])
    assert kept == {paris_statement, rome_statement}
    assert kept is settled, "the withdrawal walk copied the set of kept episodes"


def test_withdrawal_sorts_each_bucket_when_building_its_window_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-withdrawal-rescans-successor-buckets-to-sort"""
    from recall import fact_projection as projection
    from tests.test_fact_supersession_unknown_targets import _assertion

    paris_id, rome_id = fact_identity(PARIS), fact_identity(ROME)
    bounded_oslo = replace(ROME, object="Oslo", valid_until=NOW + timedelta(days=1))
    events = [
        _assertion("first-paris", PARIS, (), NOW),
        _assertion("first-rome", ROME, (), NOW + timedelta(seconds=1)),
        _assertion("bounded-oslo", bounded_oslo, (paris_id, rome_id), NOW + timedelta(seconds=2)),
        _assertion("later-paris", PARIS, (), NOW + timedelta(seconds=3)),
        _assertion("later-rome", ROME, (), NOW + timedelta(seconds=4)),
    ]
    phases: list[str] = []
    successor = tuple[int, int, projection.Interval]
    hide = projection._hiding_successors
    tree = projection._WindowTree

    class TrackedBucket(list[successor]):
        def sort(self, **kwargs: Any) -> None:
            phases.append("sort")
            super().sort(**kwargs)

    def track_buckets(
        events: Sequence[FactEvent],
        buckets: dict[str, list[successor]],
        held: dict[str, projection.Interval],
    ) -> dict[int, int]:
        buckets.update((fact_id, TrackedBucket(bucket)) for fact_id, bucket in buckets.items())
        return hide(events, buckets, held)

    def track_tree(windows: Sequence[tuple[projection.Interval, ...]]) -> projection._WindowTree:
        phases.append("build")
        return tree(windows)

    monkeypatch.setattr(projection, "_hiding_successors", track_buckets)
    monkeypatch.setattr(projection, "_WindowTree", track_tree)
    statements = [(paris_id, 0), (rome_id, 1)]
    assert projection._episode_survives(events, statements, [3, 4]) == set(statements)
    assert phases == ["sort", "build", "sort", "build"], "bucket sorting should share the tree setup pass"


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
