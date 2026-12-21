"""Two PostgreSQL writers of one request id take turns, so the second is answered from the first's event."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Event
from time import monotonic
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from recall import fact_ledger
from recall.fact_events import FactEvent
from recall.fact_ledger import PostgresFactLedger
from recall.provenance_controller import (
    ControllerDecision,
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    ProvenanceController,
    fact_conflict_key,
)
from recall.types import AtomicFact
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, TEA, evidence_card

pytestmark = requires_db
GEN = "generation-requests"
CITY = AtomicFact(namespace="memory", subject="user", predicate="city", object="Turin")
REQUEST = "one-request"
Write = Callable[[PostgresFactLedger], Any]


class _HeldLedger(PostgresFactLedger):
    """A writer that stops between its append and its commit until it is released."""

    def __init__(self, tenant: str) -> None:
        super().__init__(TEST_DSN, tenant_id=tenant)
        self.appended, self.release = Event(), Event()
        self.pid = 0

    def _materialized(self, conn: psycopg.Connection, events: Any) -> None:
        self.pid = conn.info.backend_pid
        self.appended.set()
        assert self.release.wait(30), "the test did not release the first writer"
        super()._materialized(conn, events)


def _apply(fact: AtomicFact) -> Write:
    def write(ledger: PostgresFactLedger) -> ControllerDecision:
        card = evidence_card(
            fact, tenant=ledger.tenant_id, generation=GEN, chunk=f"chunk-{fact.predicate}", source="a.md"
        )
        cards = EvidenceCardStore()
        cards.put((card,))
        return ProvenanceController(
            tenant_id=ledger.tenant_id, generation_id=GEN, cards=cards, ledger=ledger,
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="requests-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), REQUEST))

    return write


def _refuse(code: DecisionCode) -> Write:
    def write(ledger: PostgresFactLedger) -> FactEvent | str:
        try:
            return ledger.record_decision(
                tenant_id=ledger.tenant_id, generation_id=GEN, request_id=REQUEST, writer="requests-test",
                decision_code=code, fact=TEA, now=NOW,
            )
        except psycopg.Error as error:
            return type(error).__name__

    return write


def _wait_until_blocked(observer: psycopg.Connection, pid: int, waiting: Future[Any]) -> None:
    """Return once `waiting` waits for a lock session `pid` holds, or has finished."""
    deadline = monotonic() + 10
    while not waiting.done() and observer.execute(
        "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (pid,)
    ).fetchone() is None:
        assert monotonic() < deadline, "the second writer neither finished nor waited for the first"
        wait([waiting], timeout=0.02)


def _race(first: Write, second: Write) -> tuple[Any, Any, tuple[FactEvent, ...]]:
    """What each writer answered when the second started before the first committed, and the events."""
    held = _HeldLedger(f"requests-{uuid4().hex}")
    other = PostgresFactLedger(TEST_DSN, tenant_id=held.tenant_id)
    with ThreadPoolExecutor(2) as pool, psycopg.connect(TEST_DSN, autocommit=True) as observer:
        try:
            leading = pool.submit(first, held)
            assert held.appended.wait(20), "the first writer did not append"
            following = pool.submit(second, other)
            _wait_until_blocked(observer, held.pid, following)
        finally:
            held.release.set()
        return leading.result(30), following.result(30), other.events


def test_a_concurrent_application_of_another_fact_is_refused_as_a_reused_request() -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-application-ignores-its-request`."""
    first, second, events = _race(_apply(TEA), _apply(CITY))

    assert first.code == DecisionCode.APPLIED
    assert (second.allowed, second.code) == (False, DecisionCode.REQUEST_ID_REUSED)
    assert events == (first.event,)


def test_a_concurrent_application_of_the_same_request_gets_the_recorded_event() -> None:
    """Control: both writers also wait for the fact's conflict key, so no request lock is needed here."""
    first, second, events = _race(_apply(TEA), _apply(TEA))

    assert (second.code, second.event) == (DecisionCode.DUPLICATE, first.event)
    assert events == (first.event,)


def test_an_application_during_a_refusal_of_its_request_is_answered_from_the_refusal() -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-application-ignores-its-request`."""
    first, second, events = _race(_refuse(DecisionCode.CARD_NOT_FOUND), _apply(TEA))

    assert (second.allowed, second.code) == (False, DecisionCode.REQUEST_ID_REUSED)
    assert events == (first,)


@pytest.mark.parametrize("first_write", [
    pytest.param(_refuse(DecisionCode.CARD_NOT_FOUND), id="refusal"),
    pytest.param(_apply(TEA), id="application"),
])
def test_a_concurrent_refusal_gets_the_event_the_request_already_has(first_write: Write) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-refusal-ignores-its-request`."""
    first, second, events = _race(first_write, _refuse(DecisionCode.FRESH_SEARCH_INSUFFICIENT))

    recorded = first.event if isinstance(first, ControllerDecision) else first
    assert second == recorded
    assert events == (recorded,)


def test_an_application_holds_its_request_while_it_waits_for_its_conflict_key() -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-application-locks-its-key-first`."""
    tenant = f"requests-{uuid4().hex}"
    with ThreadPoolExecutor(1) as pool, psycopg.connect(TEST_DSN, autocommit=True) as observer:
        with psycopg.connect(TEST_DSN) as holder:
            fact_ledger.lock_fact_keys(holder, tenant, (fact_conflict_key(TEA),))
            applied = pool.submit(_apply(TEA), PostgresFactLedger(TEST_DSN, tenant_id=tenant))
            _wait_until_blocked(observer, holder.info.backend_pid, applied)
            row = observer.execute(
                "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
                (fact_ledger.fact_request_lock(tenant, REQUEST),),
            ).fetchone()
        assert row == (False,), "the application waits for its key without its request"
        assert applied.result(30).code == DecisionCode.APPLIED


def test_a_request_lock_that_is_not_released_ends_the_wait_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ERASURE_LOCK_WAIT_S` bounds the wait, as it does for a conflict key.

    Red proof: `red_proofs.toml#fact-ledger-postgres-application-ignores-its-request` and
    `red_proofs.toml#fact-ledger-postgres-refusal-ignores-its-request`."""
    monkeypatch.setattr("recall.fact_pg.ERASURE_LOCK_WAIT_S", 0.5)
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=f"requests-{uuid4().hex}")
    with psycopg.connect(TEST_DSN) as holder:
        fact_ledger.lock_fact_request(holder, ledger.tenant_id, REQUEST)
        applied = _apply(TEA)(ledger)
        refused = _refuse(DecisionCode.CARD_NOT_FOUND)(ledger)
        assert (applied.code, applied.detail, applied.event) == (
            DecisionCode.LEDGER_UNAVAILABLE, "LockNotAvailable", None,
        )
        assert refused == "LockNotAvailable"
        assert ledger.events == ()

    assert _apply(TEA)(ledger).code == DecisionCode.APPLIED
