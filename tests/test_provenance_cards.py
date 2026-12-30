import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.provenance_cards import SQLiteEvidenceCardStore, _put_cards
from recall.types import AtomicFact, EvidenceCard
from tests.fact_fixtures import evidence_card


NOW = datetime(2026, 9, 4, 12, tzinfo=UTC)


def _card(chunk_id: str) -> EvidenceCard:
    return EvidenceCard(
        card_id="",
        chunk_id=chunk_id,
        source="owner.md",
        source_digest="digest",
        valid_from=None,
        valid_until=None,
        first_indexed_at=NOW,
        indexed_at=NOW,
        tenant_id="tenant-a",
        generation_id="generation-a",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
        calibration_id="calibration-a",
        calibration_status="certified",
        trust_state="trusted",
        verdict="ok",
        confidence=0.99,
        rank=1,
    )


class _Cursor:
    def __init__(self, rows=()):
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _RecordingConnection:
    def __init__(self, existing=None):
        self.calls = []
        self.existing = existing or {}
        self.rejected_parameter_count = None

    def execute(self, query, params):
        if len(params) > 65_535:
            self.rejected_parameter_count = len(params)
            raise ValueError("too many PostgreSQL bind parameters")
        self.calls.append((query, params))
        if query.startswith("INSERT"):
            inserted = [(card_id,) for card_id in params[::7] if card_id not in self.existing]
            return _Cursor(inserted)
        if query.startswith("SELECT card"):
            ids = params[0] if isinstance(params[0], (list, tuple, set)) else (params[0],)
            return _Cursor(
                (card_id, self.existing[card_id].to_payload())
                for card_id in ids
                if card_id in self.existing
            )
        raise AssertionError(f"unexpected SQL: {query}")


def test_put_cards_batches_inserts_and_preserves_identity_checks():
    """red_proofs.toml#provenance-cards-use-batched-insert"""
    cards = (_card("chunk-a"), _card("chunk-b"), _card("chunk-c"))
    connection = _RecordingConnection()

    _put_cards(connection, "tenant-a", cards)

    assert len(connection.calls) == 1
    assert connection.calls[0][0].startswith("INSERT")
    assert "RETURNING card_id" in connection.calls[0][0]

    duplicate_connection = _RecordingConnection()
    _put_cards(duplicate_connection, "tenant-a", (cards[0], cards[0]))
    assert len(duplicate_connection.calls) == 1

    existing_connection = _RecordingConnection({cards[0].card_id: cards[0]})
    _put_cards(existing_connection, "tenant-a", (cards[0],))
    assert len(existing_connection.calls) == 2
    assert existing_connection.calls[1][0].startswith("SELECT card")

    mixed_connection = _RecordingConnection({cards[0].card_id: cards[0]})
    _put_cards(mixed_connection, "tenant-a", cards)
    assert len(mixed_connection.calls) == 2
    assert mixed_connection.calls[0][0].startswith("INSERT")
    assert mixed_connection.calls[1][0].startswith("SELECT card")

    corrupted = _card("chunk-d")
    object.__setattr__(corrupted, "card_id", cards[0].card_id)
    before_calls = len(connection.calls)
    with pytest.raises(ValueError, match="identity collision"):
        _put_cards(connection, "tenant-a", (cards[0], corrupted))
    assert len(connection.calls) == before_calls

    conflicting_connection = _RecordingConnection({cards[0].card_id: cards[1]})
    with pytest.raises(ValueError, match="identity collision"):
        _put_cards(conflicting_connection, "tenant-a", (cards[0],))
    assert len(conflicting_connection.calls) == 2


def test_put_cards_chunks_large_batches_below_postgres_parameter_limit():
    """red_proofs.toml#provenance-cards-bounds-bind-parameters"""
    cards = tuple(_card(f"chunk-{index}") for index in range(9_363))
    connection = _RecordingConnection()
    error = None

    try:
        _put_cards(connection, "tenant-a", cards)
    except ValueError as exc:
        error = str(exc)

    assert error is None, "card batches must stay under PostgreSQL's bind parameter limit"
    inserts = [call for call in connection.calls if call[0].startswith("INSERT")]
    assert len(inserts) == 2
    assert all(len(params) <= 65_535 for _, params in inserts)


def test_sqlite_card_store_preserves_original_error_when_commit_has_rolled_back(tmp_path):
    """A failure after SQLite rolls back must preserve the write error.

    See red_proofs.toml#sqlite-card-store-preserves-write-error.
    """
    import sqlite3

    from recall.provenance_cards import SQLiteEvidenceCardStore

    class _RollbackAtCommit:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, sql, *args):
            if sql == "COMMIT":
                self._connection.execute("ROLLBACK")
                raise sqlite3.OperationalError("disk full")
            return self._connection.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    evidence = _card("chunk-a")
    with SQLiteEvidenceCardStore(str(tmp_path / "cards.db"), tenant_id="tenant-a") as store:
        connection = store._conn
        object.__setattr__(store, "_conn", _RollbackAtCommit(connection))
        try:
            with pytest.raises(sqlite3.OperationalError, match="disk full"):
                store.put((evidence,))
        finally:
            object.__setattr__(store, "_conn", connection)

        assert store.resolve(evidence.card_id) is None


def _fact_card(value: object) -> EvidenceCard:
    claim = AtomicFact(namespace="memory", subject="service:api", predicate="owner", object=value)
    return evidence_card(claim, tenant="tenant-a", generation="generation-a", chunk="chunk-a", source="owner.md")


def _refusal(put: Any, *args: Any) -> str | None:
    """The error a put raised, or None, so a test fails in its own assertion."""
    try:
        put(*args)
    except (TypeError, ValueError) as error:
        return repr(error)
    return None


@contextmanager
def _local_store(kind: str, path: Path) -> Iterator[SQLiteEvidenceCardStore | LiteEvidenceCardStore]:
    if kind == "sqlite":
        with SQLiteEvidenceCardStore(str(path), tenant_id="tenant-a") as cards:
            yield cards
        return
    store = LiteStore(path, dim=3, tenant="tenant-a")
    try:
        yield LiteEvidenceCardStore(store)
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["sqlite", "lite"])
@pytest.mark.parametrize(
    "value",
    [{1: "x", "a": 2}, {1: "x"}, ("a", "b")],
    ids=["mixed-keys", "integer-key", "tuple"],
)
def test_a_local_store_keeps_a_card_whose_fact_json_spells_differently(
    tmp_path: Path, kind: str, value: object
) -> None:
    """The card id covers the JSON form, so the store takes the card, and takes it again.

    red_proofs.toml#evidence-card-json-sorts-raw-keys,
    red_proofs.toml#evidence-card-sqlite-compares-raw-cards
    """
    card = _fact_card(value)
    with _local_store(kind, tmp_path / "cards.sqlite") as cards:
        assert [_refusal(cards.put, (card,)) for _ in range(2)] == [None, None]
        stored = cards.resolve(card.card_id)
    assert stored is not None
    assert stored.structured_facts[0].object == json.loads(json.dumps(value))


@pytest.mark.parametrize("kind", ["sqlite", "lite"])
def test_a_local_store_refuses_a_card_with_a_non_finite_number(tmp_path: Path, kind: str) -> None:
    """JSON has no such number, and PostgreSQL refuses it too.

    red_proofs.toml#evidence-card-json-admits-non-finite-numbers,
    red_proofs.toml#evidence-card-json-reports-unrelated-nonfinite-error
    """
    card = _fact_card(float("nan"))
    with _local_store(kind, tmp_path / "cards.sqlite") as cards:
        error = _refusal(cards.put, (card,))
        assert error is not None
        assert error.startswith("ValueError("), error
        assert "Out of range float values are not JSON compliant" in error, error
        assert cards.resolve(card.card_id) is None


def test_put_cards_accepts_one_card_given_in_its_python_and_its_json_form() -> None:
    """Both carry one id and one content.

    red_proofs.toml#evidence-card-batch-binds-duplicate-row,
    red_proofs.toml#evidence-card-batch-compares-raw-cards
    """
    connection = _RecordingConnection()
    card = _fact_card({1: "x", "a": 2})
    pair = (card, _fact_card({"1": "x", "a": 2}))
    assert _refusal(_put_cards, connection, "tenant-a", pair) is None
    assert len(connection.calls) == 1

    statement, params = connection.calls[0]
    assert statement.startswith("INSERT")
    assert len(params) == 7
    assert params[:5] == (
        card.card_id,
        card.tenant_id,
        card.generation_id,
        card.chunk_id,
        card.source_digest,
    )
    assert json.loads(json.dumps(params[5].obj)) == json.loads(json.dumps(card.to_payload()))
    assert params[6] == card.indexed_at
