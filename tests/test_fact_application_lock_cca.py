"""ENV-001 of the 2026-12-15 CCA hunt: a fact application that arrives during a rebuild of the
tenant's current facts, on PostgreSQL."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from recall import stated_facts
from recall.fact_ledger import PostgresFactLedger, fact_current_lock, fact_erasure_lock
from recall.fact_retraction import FACT_WRITE_DSN_ENV
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import (
    ControllerDecision,
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    ProvenanceController,
)
from recall.store import PgVectorStore
from recall.types import Chunk
from recall.application import provenance, trusted_retrieval as retrieval
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_current import PARIS
from tests.test_stated_facts_postgres import MEMOS, manager as manager, promote, served, uri

pytestmark = requires_db

STATEMENT_TIMEOUT_MS = 500
#: How long a lock is held once the call under test waits for it: longer than one ledger statement.
HELD_S = 0.7

Lock = Callable[[psycopg.Connection, str], None]


def _rebuild_lock(conn: psycopg.Connection, name: str) -> None:
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (fact_current_lock(name),))


def _erasure_lock(conn: psycopg.Connection, name: str) -> None:
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (fact_erasure_lock(name),))


@contextmanager
def _held(lock: Lock, name: str) -> Iterator[psycopg.Connection]:
    """Tenant `name`'s `lock`, held exclusively by a session of its own, in one transaction."""
    with psycopg.connect(TEST_DSN, autocommit=True) as holder, holder.transaction():
        lock(holder, name)
        yield holder


def _free(lock: Lock, name: str) -> bool:
    """Whether another session gets tenant `name`'s `lock` exclusively within 100 ms."""
    with psycopg.connect(TEST_DSN, options="-c lock_timeout=100") as other:
        try:
            lock(other, name)
        except psycopg.errors.LockNotAvailable:
            return False
    return True


def _run_while_held(
    lock: Lock, name: str, act: Callable[[], object], probe: Callable[[], bool] = lambda: True,
    held_s: float = HELD_S,
) -> tuple[bool, object]:
    """Run `act` on a thread while `lock` is held, and release it `held_s` after `act` starts to
    wait for it. Returns `probe()`, read while `act` waits, and what `act` returned."""
    ended: list[object] = []
    actor = threading.Thread(target=lambda: ended.append(act()))
    with _held(lock, name) as holder, psycopg.connect(TEST_DSN, autocommit=True) as watcher:
        actor.start()
        deadline = time.monotonic() + 20
        while not watcher.execute(
            "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))",
            (holder.info.backend_pid,),
        ).fetchone():
            assert actor.is_alive() and time.monotonic() < deadline, f"control: nothing waited: {ended}"
            time.sleep(0.01)
        release_at = time.monotonic() + held_s
        seen = probe()
        time.sleep(max(0.0, release_at - time.monotonic()))
    actor.join()
    assert ended, "control: the waiting call raised"
    return seen, ended[0]


def _ledger(tenant_id: str | None = None) -> PostgresFactLedger:
    """The ledger of a call under test, whose statements run under `STATEMENT_TIMEOUT_MS`."""
    return PostgresFactLedger(
        TEST_DSN, tenant_id=tenant_id or f"current-{uuid4().hex}", statement_timeout_ms=STATEMENT_TIMEOUT_MS
    )


def _apply_paris(ledger: PostgresFactLedger, request_id: str) -> ControllerDecision:
    name = ledger.tenant_id
    card = evidence_card(PARIS, tenant=name, generation="gen", chunk=f"{request_id}#0", source=f"{request_id}.md")
    cards = EvidenceCardStore()
    cards.put((card,))
    return ProvenanceController(
        tenant_id=name, generation_id="gen", cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="hunt-test",
    ).apply_fact(FactApplicationRequest(PARIS, (card.card_id,), request_id))


def _ledger_with_paris() -> PostgresFactLedger:
    """A tenant set up with PARIS applied as request r1. Its ledger keeps the default statement
    timeout: under `STATEMENT_TIMEOUT_MS` a loaded host could refuse the setup's own write."""
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=f"current-{uuid4().hex}")
    decision = _apply_paris(ledger, "r1")
    assert decision.code == DecisionCode.APPLIED, f"setup: {decision.code}, {decision.detail}"
    return ledger


def test_env001_an_application_waits_for_a_rebuild_longer_than_the_statement_timeout() -> None:
    """An application arrives while the rebuild's lock is held, and the lock is released after more
    than one ledger statement timeout: the application is applied.

    Red proof: red_proofs.toml#fact-application-without-the-rebuild-wait.
    """
    ledger = _ledger()
    _seen, decision = _run_while_held(_rebuild_lock, ledger.tenant_id, lambda: _apply_paris(ledger, "r1"))
    assert isinstance(decision, ControllerDecision) and decision.code == DecisionCode.APPLIED, decision
    assert [event.event_type for event in ledger.events] == ["asserted"]


@pytest.mark.parametrize(
    ("awaited", "other"),
    [(_rebuild_lock, _erasure_lock), (_erasure_lock, _rebuild_lock)],
    ids=["rebuild", "erasure"],
)
def test_env001_an_application_holds_neither_lock_while_it_waits_for_the_other(awaited: Lock, other: Lock) -> None:
    """While an application waits for the rebuild's lock another session can take the erasure lock,
    and while it waits for the erasure lock another session can take the rebuild's.

    Red proof: red_proofs.toml#fact-application-rebuild-wait-inside-the-erasure-lock,
    red_proofs.toml#fact-application-rebuild-lock-kept, and
    red_proofs.toml#fact-application-without-the-rebuild-wait.
    """
    ledger = _ledger()
    name = ledger.tenant_id
    free, decision = _run_while_held(
        awaited, name, lambda: _apply_paris(ledger, "r1"), lambda: _free(other, name)
    )
    assert free, "the application waits for one lock holding the other"
    assert isinstance(decision, ControllerDecision) and decision.code == DecisionCode.APPLIED, decision


def test_env001_a_lock_never_released_refuses_the_application_and_leaves_both_locks_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rebuild's lock is held past `ERASURE_LOCK_WAIT_S` and one ledger statement timeout: the
    application is refused LEDGER_UNAVAILABLE and the erasure lock is free. Once the rebuild's lock
    is released it is free too, and a second request is applied.

    Red proof: red_proofs.toml#fact-application-rebuild-wait-timeout-raised.
    """
    monkeypatch.setattr("recall.fact_ledger.ERASURE_LOCK_WAIT_S", 0.4)
    ledger = _ledger()
    name = ledger.tenant_id
    outcome: object
    with _held(_rebuild_lock, name):
        try:
            decision = _apply_paris(ledger, "r1")
            outcome = (decision.code, decision.detail)
        except psycopg.Error as exc:
            outcome = type(exc).__name__
        assert outcome == (DecisionCode.LEDGER_UNAVAILABLE, "QueryCanceled")
        assert _free(_erasure_lock, name)
    assert _free(_rebuild_lock, name)
    assert _apply_paris(ledger, "r2").code == DecisionCode.APPLIED


@pytest.fixture
def stating(manager: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A tenant whose served memo states one fact the ledger lacks; the reconcile's ledger runs its
    statements under `STATEMENT_TIMEOUT_MS`."""
    monkeypatch.delenv(FACT_WRITE_DSN_ENV, raising=False)
    monkeypatch.delenv(stated_facts.STATED_FACT_SOURCES_ENV, raising=False)
    promote(manager, MEMOS, "corpus-v1")
    monkeypatch.setenv(stated_facts.STATED_FACT_SOURCES_ENV, uri(manager, "memory"))
    real = stated_facts._fact_stores

    def short(*args: Any) -> tuple[Any, Any]:
        ledger, cards = real(*args)
        ledger.statement_timeout_ms = STATEMENT_TIMEOUT_MS
        return ledger, cards

    monkeypatch.setattr(stated_facts, "_fact_stores", short)
    return manager


def test_env001_a_stated_reconcile_waits_for_a_rebuild_outside_the_erasure_lock(stating: Any) -> None:
    """A stated reconcile arrives while the rebuild's lock is held, which is released after more than
    one ledger statement timeout: another session can take the erasure lock meanwhile, and the
    statement is recorded.

    Red proof: red_proofs.toml#stated-reconcile-without-the-rebuild-wait, and
    red_proofs.toml#fact-application-rebuild-wait-inside-the-erasure-lock.
    """
    name = stating.tenant_id
    with served(stating) as store:
        free, report = _run_while_held(
            _rebuild_lock, name, lambda: stated_facts.reconcile_stated_facts(store),
            lambda: _free(_erasure_lock, name),
        )
    assert free, "the reconcile waits for the rebuild holding the erasure lock"
    assert isinstance(report, stated_facts.StatedFactsReport) and report.facts_stated == 1, report


@pytest.fixture
def idle_limited_dsn() -> Iterator[str]:
    """`TEST_DSN` as a role of its own, whose sessions PostgreSQL ends after one idle second."""
    role = f"recall_idle_probe_{uuid4().hex[:12]}"
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {role} LOGIN SUPERUSER PASSWORD 'probe'")
    try:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"ALTER ROLE {role} SET idle_session_timeout = '1s'")
        yield make_conninfo(**{**conninfo_to_dict(TEST_DSN), "user": role, "password": "probe"})
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"DROP ROLE IF EXISTS {role}")


def test_env001_the_evidence_card_connection_outlives_an_idle_session_timeout(
    idle_limited_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`recall_apply_fact` waits for a rebuild longer than the role's `idle_session_timeout`: the
    fact is applied on the card it cites, without the fresh search, although PostgreSQL ended an
    idle session of the same role meanwhile. The store reads on a connection of its own, which
    reconnects; a store on the server's shared pool is not covered here.

    Red proof: red_proofs.toml#evidence-card-connection-keeps-the-idle-timeout.
    """
    monkeypatch.delenv(FACT_WRITE_DSN_ENV, raising=False)
    name = f"idle-{uuid4().hex}"
    with PgVectorStore(idle_limited_dsn, 64, tenant=name) as store:
        card = evidence_card(
            PARIS, tenant=name, generation=store.generation_id, chunk="paris.md#0", source="paris.md"
        )
        chunk = Chunk(
            card.chunk_id, card.source, "The user lives in Paris.",
            {"recall_graph": {"facts": [PARIS.to_payload()]}, "source_digest": card.source_digest},
        )
        store.upsert([chunk], [[1.0] + [0.0] * 63])
        PostgresEvidenceCardStore(TEST_DSN, tenant_id=name).put((card,))
        monkeypatch.setattr(retrieval, "_retrieve_trusted", lambda *_a, **_k: SimpleNamespace(result=None))
        monkeypatch.setattr(provenance, "cards_from_trusted_result", lambda _result: (card,))
        idle = psycopg.connect(idle_limited_dsn, autocommit=True)
        _seen, decision = _run_while_held(
            _rebuild_lock, name,
            lambda: provenance.apply_fact_memory(
                store, object(), claim=PARIS.to_payload(),  # type: ignore[arg-type]  # the search is replaced
                evidence_card_ids=[card.card_id], request_id="r1", writer="hunt-test",
            ),
            held_s=2.5,
        )
        with pytest.raises(psycopg.OperationalError, match="idle-session timeout"):
            idle.execute("SELECT 1")
        idle.close()
    assert isinstance(decision, dict)
    assert (decision["decision_code"], decision["retried"]) == (DecisionCode.APPLIED, False), decision
