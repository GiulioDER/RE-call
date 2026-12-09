"""Characterization of `ProvenanceController.apply_fact`, one application per decision branch.

Each case pins the decision (code, allowed, retried, the event it rests on) and the exact
sequence of ledger calls, each marked with whether the erasure lock was held when it ran. The
write path is split into decision steps (`_answer_from_prior`, `_pass_cards`,
`_superseded_or_refused`, `_append`); this test holds that split to the behaviour before it.
Red proof: red_proofs.toml#apply-fact-reused-request-id-is-not-refused and
red_proofs.toml#apply-fact-fresh-cards-are-not-marked-retried.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from datetime import UTC, datetime, timedelta

import pytest

from recall import (
    AtomicFact,
    DecisionCode,
    EvidenceCard,
    EvidenceCardStore,
    FactApplicationRequest,
    InMemoryFactLedger,
    ProvenanceController,
)

NOW = datetime(2026, 9, 4, 12, tzinfo=UTC)


def _fact(value: str, subject: str = "service:api") -> AtomicFact:
    return AtomicFact(namespace="memory", subject=subject, predicate="owner", object=value, context={})


def _card(source_fact: AtomicFact, source: str, *, links: tuple[str, ...] = (), trust_state: str = "trusted") -> EvidenceCard:
    return EvidenceCard(
        card_id="",
        chunk_id=source,
        source=source,
        source_digest="digest",
        valid_from=None,
        valid_until=None,
        first_indexed_at=NOW - timedelta(days=1),
        indexed_at=NOW,
        tenant_id="tenant-a",
        generation_id="gen-a",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
        calibration_id="cal-a",
        calibration_status="certified",
        trust_state=trust_state,
        verdict="ok",
        confidence=0.99,
        rank=1,
        supersession_links=links,
        structured_facts=(source_fact,),
    )


class _RecordingLedger(InMemoryFactLedger):
    """The in-memory ledger, logging each call with whether the erasure lock was held."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, bool]] = []
        self.locked = False
        self.lock_fails = False
        self.request_event_fails = False
        self.assertion_refusal: str | None = None

    @contextmanager
    def erasure_lock(self, *, shared: bool) -> Iterator[None]:
        assert shared
        if self.lock_fails:
            raise TimeoutError("lock")
        assert not self.locked
        self.calls.append(("lock", True))
        self.locked = True
        try:
            yield
        finally:
            self.locked = False
            self.calls.append(("unlock", False))

    def request_event(self, **kwargs: Any) -> Any:
        self.calls.append(("request_event", self.locked))
        if self.request_event_fails:
            raise ConnectionError("down")
        return super().request_event(**kwargs)

    def current(self, **kwargs: Any) -> Any:
        self.calls.append(("current", self.locked))
        return super().current(**kwargs)

    def apply_assertion(self, **kwargs: Any) -> Any:
        self.calls.append(("apply_assertion", self.locked))
        if self.assertion_refusal is not None:
            raise ValueError(self.assertion_refusal)
        return super().apply_assertion(**kwargs)

    def record_decision(self, **kwargs: Any) -> Any:
        self.calls.append(("record_decision", self.locked))
        return super().record_decision(**kwargs)


OLD = _fact("team:platform")
NEW = _fact("team:security")
OTHER = _fact("team:data", "service:web")
OLD_CARD = _card(OLD, "old.md")
NEW_CARD = _card(NEW, "new.md")
SUPERSEDING_CARD = _card(NEW, "new-authoritative.md", links=(OLD_CARD.card_id,))
UNTRUSTED_CARD = _card(OTHER, "untrusted.md", trust_state="untrusted")
OTHER_CARD = _card(OTHER, "other.md")

LOCKED_READ = [("lock", True), ("request_event", True)]
UNLOCK = [("unlock", False)]


def _controller(ledger: _RecordingLedger, *, fresh_ids: tuple[str, ...] | None = None) -> ProvenanceController:
    store = EvidenceCardStore()
    store.put([OLD_CARD, NEW_CARD, SUPERSEDING_CARD, UNTRUSTED_CARD, OTHER_CARD])

    def search(_claim: AtomicFact, _request: FactApplicationRequest) -> tuple[str, ...]:
        assert not ledger.locked, "the fresh search runs outside the erasure lock"
        ledger.calls.append(("fresh_search", ledger.locked))
        assert fresh_ids is not None
        return fresh_ids

    return ProvenanceController(
        tenant_id="tenant-a",
        generation_id="gen-a",
        cards=store,
        ledger=ledger,
        source_digest_for=lambda _card: "digest",
        fresh_search=None if fresh_ids is None else search,
        now=lambda: NOW,
        writer="test",
    )


def _apply(ledger: _RecordingLedger, claim: AtomicFact, card_ids: tuple[str, ...], request_id: str, **kwargs: Any) -> Any:
    ledger.calls.clear()
    before = len(ledger.events)
    decision = _controller(ledger, **kwargs).apply_fact(FactApplicationRequest(claim, card_ids, request_id))
    appended = [(event.event_type, event.decision_code) for event in ledger.events[before:]]
    return decision, list(ledger.calls), appended


@pytest.fixture
def ledger() -> _RecordingLedger:
    recording = _RecordingLedger()
    decision, _, _ = _apply(recording, OLD, (OLD_CARD.card_id,), "old")
    assert decision.code == DecisionCode.APPLIED
    return recording


def test_accepted_and_replayed(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, OTHER, (OTHER_CARD.card_id,), "other")
    assert (decision.code, decision.allowed, decision.retried) == (DecisionCode.APPLIED, True, False)
    assert calls == [*LOCKED_READ, ("current", True), ("apply_assertion", True), *UNLOCK]
    assert appended == [("asserted", "APPLIED")]
    assert decision.event == ledger.events[-1]

    replay, calls, appended = _apply(ledger, OTHER, (OTHER_CARD.card_id,), "other")
    assert (replay.code, replay.allowed, replay.event) == (DecisionCode.DUPLICATE, True, decision.event)
    assert calls == [*LOCKED_READ, *UNLOCK]
    assert appended == []


def test_reserved_request_id_reads_and_records_nothing(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, NEW, (NEW_CARD.card_id,), "old:supersession")
    assert (decision.code, decision.allowed, decision.event) == (DecisionCode.REQUEST_ID_RESERVED, False, None)
    assert calls == [("lock", True), *UNLOCK]
    assert appended == []


def test_reused_request_id_names_the_prior_event(ledger: _RecordingLedger) -> None:
    prior = ledger.events[-1]
    decision, calls, appended = _apply(ledger, NEW, (SUPERSEDING_CARD.card_id,), "old")
    assert (decision.code, decision.allowed, decision.event) == (DecisionCode.REQUEST_ID_REUSED, False, prior)
    assert decision.detail == "request_id already names another fact"
    assert calls == [*LOCKED_READ, *UNLOCK]
    assert appended == []


def test_refused_card_is_recorded_and_its_replay_repeats_the_refusal(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, OTHER, (UNTRUSTED_CARD.card_id,), "untrusted")
    assert (decision.code, decision.allowed, decision.retried) == (DecisionCode.TRUST_UNAVAILABLE, False, False)
    assert calls == [*LOCKED_READ, ("record_decision", True), *UNLOCK]
    assert appended == [("rejected", "TRUST_UNAVAILABLE")]

    replay, calls, appended = _apply(ledger, OTHER, (UNTRUSTED_CARD.card_id,), "untrusted")
    assert (replay.code, replay.event) == (DecisionCode.TRUST_UNAVAILABLE, decision.event)
    assert calls == [*LOCKED_READ, *UNLOCK]
    assert appended == []


def test_contradiction_without_a_link_is_refused_after_the_conflict_read(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, NEW, (NEW_CARD.card_id,), "new")
    assert (decision.code, decision.allowed) == (DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION, False)
    assert decision.cards == (NEW_CARD,)
    assert calls == [*LOCKED_READ, ("current", True), ("record_decision", True), *UNLOCK]
    assert appended == [("rejected", "CONTRADICTION_WITHOUT_SUPERSESSION")]


def test_superseding_claim_is_appended_with_its_supersession(ledger: _RecordingLedger) -> None:
    old_id = ledger.events[-1].fact_id
    decision, calls, appended = _apply(ledger, NEW, (SUPERSEDING_CARD.card_id,), "new")
    assert (decision.code, decision.allowed) == (DecisionCode.APPLIED, True)
    assert calls == [*LOCKED_READ, ("current", True), ("apply_assertion", True), *UNLOCK]
    assert appended == [("asserted", "APPLIED"), ("superseded", "APPLIED")]
    assert ledger.events[-2].supersedes_fact_ids == (old_id,)


def test_ledger_refusal_is_recorded_under_its_own_code(ledger: _RecordingLedger) -> None:
    ledger.assertion_refusal = DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION.value
    decision, calls, appended = _apply(ledger, OTHER, (OTHER_CARD.card_id,), "other")
    assert (decision.code, decision.detail) == (
        DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION,
        DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION.value,
    )
    assert calls == [*LOCKED_READ, ("current", True), ("apply_assertion", True), ("record_decision", True), *UNLOCK]
    assert appended == [("rejected", "CONTRADICTION_WITHOUT_SUPERSESSION")]


def test_request_read_outage_is_refused_without_reading_the_cards(ledger: _RecordingLedger) -> None:
    ledger.request_event_fails = True
    decision, calls, appended = _apply(ledger, OTHER, (OTHER_CARD.card_id,), "other")
    assert (decision.code, decision.detail, decision.cards) == (DecisionCode.LEDGER_UNAVAILABLE, "ConnectionError", ())
    assert calls == [*LOCKED_READ, ("record_decision", True), *UNLOCK]
    assert appended == [("rejected", "LEDGER_UNAVAILABLE")]


def test_fresh_search_runs_between_two_locked_passes(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, OTHER, ("missing",), "fresh", fresh_ids=(OTHER_CARD.card_id,))
    assert (decision.code, decision.allowed, decision.retried) == (DecisionCode.APPLIED, True, True)
    assert decision.cards == (OTHER_CARD,)
    assert calls == [
        *LOCKED_READ, *UNLOCK,
        ("fresh_search", False),
        *LOCKED_READ, ("current", True), ("apply_assertion", True), *UNLOCK,
    ]
    assert appended == [("asserted", "APPLIED")]


def test_fresh_search_finding_nothing_is_recorded_as_insufficient(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, OTHER, ("missing",), "fresh", fresh_ids=())
    assert (decision.code, decision.retried) == (DecisionCode.FRESH_SEARCH_INSUFFICIENT, True)
    assert calls == [*LOCKED_READ, *UNLOCK, ("fresh_search", False), ("lock", True), ("record_decision", True), *UNLOCK]
    assert appended == [("abstained", "FRESH_SEARCH_INSUFFICIENT")]


def test_fresh_cards_that_fail_keep_their_own_code(ledger: _RecordingLedger) -> None:
    decision, calls, appended = _apply(ledger, OTHER, ("missing",), "fresh", fresh_ids=(UNTRUSTED_CARD.card_id,))
    assert (decision.code, decision.retried) == (DecisionCode.TRUST_UNAVAILABLE, True)
    assert calls == [*LOCKED_READ, *UNLOCK, ("fresh_search", False), *LOCKED_READ, ("record_decision", True), *UNLOCK]
    assert appended == [("rejected", "TRUST_UNAVAILABLE")]


def test_an_erasure_lock_that_cannot_be_taken_raises_and_records_nothing(ledger: _RecordingLedger) -> None:
    ledger.lock_fails = True
    before = len(ledger.events)
    ledger.calls.clear()
    with pytest.raises(TimeoutError):
        _controller(ledger).apply_fact(FactApplicationRequest(OTHER, (OTHER_CARD.card_id,), "other"))
    assert ledger.calls == []
    assert len(ledger.events) == before
