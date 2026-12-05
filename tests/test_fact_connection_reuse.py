"""The PostgreSQL fact stores reuse a connection across operations instead of opening one each.

Each opened and closed TCP connection holds a client port in TIME_WAIT for two minutes, so a
ledger that connected per call ran Windows out of ephemeral ports under the parallel suite
(WinError 10048 in `test_postgres_tables_answer_as_the_replay_on_any_ledger[4]`, 2026-12-05).
Proved by `red_proofs.toml#fact-ledger-connects-per-operation`,
`red_proofs.toml#fact-connections-reuse-a-dead-session` and
`red_proofs.toml#fact-connections-share-a-busy-session`.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import psycopg
import pytest

from recall.fact_current import PostgresCurrentFacts
from recall.fact_ledger import PostgresFactLedger, PostgresMaterializationOutbox
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW

pytestmark = requires_db


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every connection psycopg opens while the test runs."""
    real = psycopg.connect
    seen: list[Any] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        conn = real(*args, **kwargs)
        seen.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", counting)
    return seen


def _tenant() -> str:
    return f"reuse-{uuid4().hex}"


def test_one_ledger_answers_many_operations_on_one_connection(opened: list[Any]) -> None:
    """Five reads on one ledger, outbox and current-facts store open one connection each."""
    tenant = _tenant()
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
    outbox = PostgresMaterializationOutbox(TEST_DSN, tenant_id=tenant)
    current = PostgresCurrentFacts(TEST_DSN, tenant_id=tenant)
    for _ in range(5):
        assert ledger.events == ()
        ledger.current(tenant_id=tenant, now=NOW)
        assert outbox.status("absent") is None
        current.verify()
    assert len(opened) == 3


def test_a_session_the_server_ended_is_replaced_not_served(opened: list[Any]) -> None:
    """An idle connection whose backend was terminated is discarded, and the read succeeds."""
    tenant = _tenant()
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
    assert ledger.events == ()
    (idle,) = opened
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s)", (idle.info.backend_pid,))
    try:
        events: object = ledger.events
    except psycopg.OperationalError as exc:
        events = exc
    assert events == (), f"the ledger served the session the server ended: {events}"
    assert len(opened) == 3  # the first, the admin's, and the replacement


def test_two_operations_at_once_never_share_a_session() -> None:
    """A borrow while another is open gets its own connection, not the busy one, even when an
    idle connection is waiting to be reused."""
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=_tenant())
    assert ledger.events == ()
    with ledger._connections.borrow() as first, ledger._connections.borrow() as second:
        assert first is not second
        assert first.info.backend_pid != second.info.backend_pid
