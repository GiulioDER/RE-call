"""Characterisation of `recall.fact_projection.fact_supersession` for a successor that names one
fact twice and a fact no assertion in the ledger carries.

The repeated target counts once, and the fact with no assertion has no successor index, so
entering and publishing the successor skip it. The outcome is recorded as a value or an error
string rather than letting an exception escape, so a mutation that indexes the unknown fact fails
in the test's own assertion.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from recall import fact_projection
from recall.fact_projection import fact_supersession
from recall.provenance_controller import (
    CONTROLLER_SCHEMA_VERSION,
    DecisionCode,
    FactEvent,
    fact_identity,
)
from recall.types import AtomicFact

NOW = datetime(2026, 12, 10, 12, tzinfo=UTC)
EARLIEST = datetime.min.replace(tzinfo=UTC)
LATEST = datetime.max.replace(tzinfo=UTC)


def _fact(value: str) -> AtomicFact:
    return AtomicFact(namespace="memory", subject="person:alice", predicate="city", object=value)


def _assertion(event_id: str, fact: AtomicFact, supersedes: tuple[str, ...], written: datetime) -> FactEvent:
    return FactEvent(
        event_id=event_id,
        event_type="asserted",
        tenant_id="unknown-targets",
        generation_id="generation",
        fact=fact,
        fact_id=fact_identity(fact),
        evidence_cards=(),
        supersedes_fact_ids=supersedes,
        request_id="request-" + event_id,
        writer="fixture",
        decision_code=DecisionCode.APPLIED,
        policy_version="fixture",
        controller_version=CONTROLLER_SCHEMA_VERSION,
        created_at=written,
    )


def test_a_repeated_and_an_unknown_target_leave_the_known_one_hidden() -> None:
    """red_proofs.toml#fact-supersession-enters-an-unindexed-target"""
    paris = _fact("Paris")
    events = [
        _assertion("paris", paris, (), NOW),
        _assertion(
            "rome",
            _fact("Rome"),
            (fact_identity(paris), fact_identity(paris), "fact-with-no-assertion"),
            NOW + timedelta(seconds=1),
        ),
    ]

    try:
        observed: object = dict(fact_supersession(events).hidden)
    except Exception as exc:
        observed = f"{type(exc).__name__}: {exc}"

    assert observed == {"rome": (), "paris": ((EARLIEST, LATEST),)}


def test_a_withdrawal_pairs_a_superseded_event_by_the_named_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-ledger-withdrawal-hard-codes-the-event-suffix"""
    monkeypatch.setattr(fact_projection, "SUPERSESSION_EVENT_SUFFIX", "_renamed", raising=False)
    paris = _fact("Paris")
    erased = replace(
        _assertion("rome", _fact("Rome"), (fact_identity(paris),), NOW + timedelta(seconds=1)), fact=None
    )
    events = [
        _assertion("paris", paris, (), NOW),
        erased,
        replace(erased, event_id="rome_renamed", event_type="superseded", fact_id=None,
                request_id=erased.request_id + fact_projection.SUPERSESSION_REQUEST_SUFFIX),
        replace(erased, event_id="withdrawn-rome", event_type="withdrawn", fact_id=None,
                request_id=fact_projection.WITHDRAWAL_REQUEST_PREFIX + "rome",
                decision_code=DecisionCode.WITHDRAWN, created_at=NOW + timedelta(seconds=2)),
    ]

    assert fact_supersession(events).hidden.get("paris") == ()
