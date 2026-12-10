"""Characterisation of `recall.fact_projection.fact_supersession` for a successor that names one
fact twice and a fact no assertion in the ledger carries.

The repeated target counts once, and the fact with no assertion has no successor index, so
entering and publishing the successor skip it. The outcome is recorded as a value or an error
string rather than letting an exception escape, so a mutation that indexes the unknown fact fails
in the test's own assertion.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
