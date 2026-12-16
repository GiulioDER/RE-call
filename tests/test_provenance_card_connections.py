from __future__ import annotations

from recall import provenance_cards
from recall.provenance_cards import PostgresEvidenceCardStore


class _Connection:
    def __init__(self, log: list[str]) -> None:
        self._log = log

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._log.append("close")

    def execute(self, *_args: object) -> _Connection:
        return self

    def fetchone(self) -> None:
        return None


def _counting_connect(monkeypatch) -> list[str]:
    log: list[str] = []

    def connect(*_args: object, **_kwargs: object) -> _Connection:
        log.append("open")
        return _Connection(log)

    monkeypatch.setattr(provenance_cards.psycopg, "connect", connect)
    return log


def test_cards_resolved_under_one_connection_open_it_once(monkeypatch) -> None:
    """red_proofs.toml#evidence-card-resolve-connects-per-card"""
    log = _counting_connect(monkeypatch)
    store = PostgresEvidenceCardStore("postgresql://x", tenant_id="t")

    with store.one_connection():
        resolved = [store.resolve(card_id) for card_id in ("c1", "c2", "c3")]

    assert resolved == [None, None, None]
    assert log == ["open", "close"]


def test_a_card_resolved_alone_opens_and_closes_its_own_connection(monkeypatch) -> None:
    log = _counting_connect(monkeypatch)
    store = PostgresEvidenceCardStore("postgresql://x", tenant_id="t")

    store.resolve("c1")
    store.resolve("c2")

    assert log == ["open", "close", "open", "close"]


def test_a_card_connection_comes_from_the_shared_tenant_binding(monkeypatch) -> None:
    """red_proofs.toml#fact-ledger-card-store-binds-its-own-tenant"""
    _counting_connect(monkeypatch)
    bound: list[tuple[object, ...]] = []

    def connect_tenant(*args: object) -> _Connection:
        bound.append(args)
        return _Connection([])

    monkeypatch.setattr(provenance_cards, "connect_tenant", connect_tenant, raising=False)

    PostgresEvidenceCardStore("postgresql://x", tenant_id="t", statement_timeout_ms=1234).resolve("c1")

    assert bound == [("postgresql://x", "t", 1234)]
