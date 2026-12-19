"""On PostgreSQL, a fact writer that waits for another writer's lock is bounded by the lock wait
limit, not by the statement timeout of its own connection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import psycopg
import pytest

from recall.fact_ledger import (
    PostgresFactLedger,
    connect_tenant,
    fact_conflict_key,
    fact_key_lock,
    lock_fact_keys,
    lock_fact_request,
)
from recall.fact_redaction import PostgresFactRedactor
from recall.provenance_controller import ControllerDecision, DecisionCode
from tests.conftest import TEST_DSN, requires_db
from tests.test_fact_application_lock_cca import (
    STATEMENT_TIMEOUT_MS,
    _apply_paris,
    _ledger,
    _ledger_with_paris,
    _rebuild_lock,
    _run_while_held,
)
from tests.test_fact_current import PARIS

pytestmark = requires_db


def _key_lock(conn: psycopg.Connection, name: str) -> None:
    lock_fact_keys(conn, name, (fact_conflict_key(PARIS),))


def _request_lock(conn: psycopg.Connection, name: str) -> None:
    lock_fact_request(conn, name, "r1")


def _or_error(act: Callable[[], object]) -> Callable[[], object]:
    def run() -> object:
        try:
            return act()
        except psycopg.Error as exc:
            return type(exc).__name__

    return run


def _retract(ledger: PostgresFactLedger) -> int:
    return len(ledger.retract_forgotten(
        tenant_id=ledger.tenant_id, touched=lambda _card: True, gone=lambda _card: True
    ))


@pytest.mark.parametrize("lock", [_key_lock, _request_lock], ids=["conflict-key", "request"])
def test_an_application_waits_for_another_writer_longer_than_its_statement_timeout(
    lock: Callable[[psycopg.Connection, str], None],
) -> None:
    """Red proof: red_proofs.toml#fact-writer-lock-wait-under-the-statement-timeout."""
    ledger = _ledger()
    _seen, decision = _run_while_held(lock, ledger.tenant_id, lambda: _apply_paris(ledger, "r1"))
    assert isinstance(decision, ControllerDecision) and decision.code == DecisionCode.APPLIED, decision


def test_a_forget_waits_for_another_writer_longer_than_its_statement_timeout() -> None:
    """The retraction is written once the writer holding the fact's key has finished.

    Red proof: red_proofs.toml#fact-writer-lock-wait-under-the-statement-timeout."""
    ledger = _ledger(_ledger_with_paris().tenant_id)

    written = _run_while_held(_key_lock, ledger.tenant_id, _or_error(lambda: _retract(ledger)))[1]
    assert written == 1


def test_an_erase_waits_for_a_rebuild_longer_than_its_statement_timeout() -> None:
    """A rebuild of the tenant's current facts outlasts the redactor's statement timeout: the value is
    erased once the rebuild ends. The forget used to keep it and report `facts_redacted: -1`.

    Red proof: red_proofs.toml#fact-erase-rebuild-wait-under-the-statement-timeout and
    red_proofs.toml#fact-writer-lock-wait-under-the-statement-timeout."""
    ledger = _ledger_with_paris()
    assert _retract(ledger) == 1, "setup: the assertion is retracted"
    redactor = PostgresFactRedactor(
        TEST_DSN, tenant_id=ledger.tenant_id, statement_timeout_ms=STATEMENT_TIMEOUT_MS
    )

    erased = _run_while_held(_rebuild_lock, ledger.tenant_id, _or_error(
        lambda: redactor.redact(erased=lambda _name: True, names=["r1.md"]).facts_redacted
    ))[1]
    assert erased == 1
    assert [event.fact for event in ledger.events if event.event_type == "asserted"] == [None]


def test_a_writer_that_waited_works_under_its_own_limits_again() -> None:
    """Red proof: red_proofs.toml#fact-writer-lock-wait-limits-kept."""
    name = _ledger().tenant_id

    def limits() -> Any:
        with connect_tenant(TEST_DSN, name, STATEMENT_TIMEOUT_MS) as conn, conn.transaction():
            shown = "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')"
            before = conn.execute(shown).fetchone()
            _key_lock(conn, name)
            return before, conn.execute(shown).fetchone()

    _seen, read = _run_while_held(_key_lock, name, limits)
    assert read == (("0", "500ms"), ("0", "500ms"))


def test_a_writer_batches_free_keys_and_waits_in_key_order() -> None:
    """Acquire free keys in one exchange and stop at the first occupied key.

    Red proof: red_proofs.toml#fact-writer-locks-batched.
    """
    tenant = _ledger().tenant_id
    keys = ("a", "m", "z")
    statements = 0

    class Counted(psycopg.Cursor[Any]):
        def execute(self, *args: Any, **kwargs: Any) -> Counted:
            nonlocal statements
            statements += 1
            return super().execute(*args, **kwargs)

    def available() -> list[str]:
        sql = "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))"
        with psycopg.connect(TEST_DSN) as probe:
            return [
                key for key in keys
                if probe.execute(sql, (fact_key_lock(tenant, key),)).fetchone() == (True,)
            ]

    def hold_middle(conn: psycopg.Connection, name: str) -> None:
        lock_fact_keys(conn, name, ("m",))

    def acquire() -> int:
        with connect_tenant(TEST_DSN, tenant, STATEMENT_TIMEOUT_MS) as conn, conn.transaction():
            limits_sql = "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')"
            before = conn.execute(limits_sql).fetchone()
            conn.cursor_factory = Counted
            start = statements
            lock_fact_keys(conn, tenant, ("z", "m", "a", "m"))
            exchanges = statements - start
            assert available() == []
            assert conn.execute(limits_sql).fetchone() == before
            return exchanges

    exchanges = acquire()
    assert available() == list(keys)
    stopped_in_order, _ = _run_while_held(hold_middle, tenant, acquire, lambda: available() == ["z"])
    assert stopped_in_order
    assert exchanges == 1, f"three free keys took {exchanges} PostgreSQL exchanges"
