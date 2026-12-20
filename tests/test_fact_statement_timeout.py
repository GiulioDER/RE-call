"""The fact family's PostgreSQL backends opened for a store send that store's statement timeout."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import psycopg
import pytest

from recall.fact_redaction import fact_redactor_for
from recall.fact_retraction import fact_ledger_for
from recall.stated_facts import _fact_stores
from recall.store import PgVectorStore
from recall.application import provenance

Opener = Callable[[PgVectorStore], Any]

OPENERS: dict[str, Opener] = {
    "server-ledger": lambda store: provenance._fact_backends(store)[0]._connect(),
    "server-cards": lambda store: provenance._fact_backends(store)[1]._connect(),
    "server-observations": lambda store: provenance._fact_backends(store)[2]._connection().__enter__(),
    "retraction-ledger": lambda store: fact_ledger_for(store, {})._connect(),
    "stated-facts-ledger": lambda store: _fact_stores(store, {})[0]._connect(),
    "stated-facts-cards": lambda store: _fact_stores(store, {})[1]._connect(),
}


class _Connection:
    def __init__(self, statements: list[str]) -> None:
        self.statements = statements

    def execute(self, sql: str, params: Any = None) -> None:
        self.statements.extend(part.strip() for part in sql.split(";"))

    def close(self) -> None:
        pass


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Callable[[Opener, int | None], list[str]]:
    """The `SET statement_timeout` statements a backend sends for a store with the given timeout."""

    def timeouts(opener: Opener, configured: int | None) -> list[str]:
        statements: list[str] = []
        monkeypatch.setattr(psycopg, "connect", lambda *_a, **_k: _Connection(statements))
        monkeypatch.setattr(provenance, "runtime_environment", dict)
        store = PgVectorStore(
            "postgresql://unused", 3, tenant="t1", statement_timeout_ms=configured,
            shared_pool=object(),  # type: ignore[arg-type]  # the store never borrows from it here
        )
        opener(store)
        return [sql for sql in statements if sql.startswith("SET statement_timeout")]

    return timeouts


@pytest.mark.parametrize("name", OPENERS)
def test_a_fact_backend_sends_the_timeout_of_its_store(name: str, sent: Any) -> None:
    """red_proofs.toml#fact-ledger-ignores-store-statement-timeout"""
    assert sent(OPENERS[name], 2500) == ["SET statement_timeout = 2500"]


@pytest.mark.parametrize("name", OPENERS)
def test_a_store_without_a_timeout_keeps_the_backend_default(name: str, sent: Any) -> None:
    """Control: an unset store timeout changes nothing."""
    assert sent(OPENERS[name], None) == ["SET statement_timeout = 15000"]


def test_a_store_with_its_timeout_disabled_keeps_the_backend_default(sent: Any) -> None:
    """red_proofs.toml#fact-ledger-refuses-store-with-disabled-timeout"""
    timeouts: list[str] = []
    refusal: str | None = None
    try:
        timeouts = sent(OPENERS["retraction-ledger"], 0)
    except ValueError as exc:
        refusal = str(exc)
    assert refusal is None, f"a store with no statement limit lost its fact ledger: {refusal}"
    assert timeouts == ["SET statement_timeout = 15000"]


def test_the_redactor_keeps_its_own_longer_timeout(sent: Any) -> None:
    """Control: an erasure follows a committed retraction, so a short store timeout must not stop it."""
    assert sent(
        lambda store: fact_redactor_for(store, {})._connect("postgresql://unused"), 2500
    ) == ["SET statement_timeout = 60000"]
