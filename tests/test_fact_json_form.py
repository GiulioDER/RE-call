"""Provenance writes use the same JSON form as retries and reads."""

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path

import pytest

from recall.fact_ledger import PostgresFactLedger
from recall.fact_ledger_local import SQLiteFactLedger, SQLiteMaterializationOutbox
from recall.jsonb_values import storage_json
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_cards import PostgresEvidenceCardStore, SQLiteEvidenceCardStore
from recall.provenance_controller import (
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    InMemoryFactLedger,
    ProvenanceController,
    evidence_card_from_payload,
    fact_identity,
)
from recall.types import redacted_card_marker
from recall_mcp.server_common import _mutation_fingerprint
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, TEA, evidence_card


TENANT = "fact-json"
GENERATION = "generation"
MIXED = {10: ("café",), "2": {3: "nested", "other": 4}}


def _card(claim, *, tenant=TENANT):
    return evidence_card(claim, tenant=tenant, generation=GENERATION, chunk="chunk", source="owner.md")


def _controller(ledger, cards, *, tenant=TENANT):
    return ProvenanceController(
        tenant_id=tenant, generation_id=GENERATION, cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="test",
    )


@contextmanager
def _local_stores(tmp_path, backend):
    if backend == "sqlite":
        with (
            SQLiteFactLedger(str(tmp_path / "ledger.sqlite"), tenant_id=TENANT) as ledger,
            SQLiteEvidenceCardStore(str(tmp_path / "cards.sqlite"), tenant_id=TENANT) as cards,
        ):
            yield ledger, cards
    else:
        with LiteStore(tmp_path / "lite.sqlite", dim=3, tenant=TENANT) as store:
            yield LiteFactLedger(store), LiteEvidenceCardStore(store)


def _error(action, *args):
    try:
        action(*args)
    except (ValueError, TypeError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def _apply_mixed_keys(ledger, cards, *, tenant=TENANT):
    claim = replace(TEA, object=MIXED)
    card = _card(claim, tenant=tenant)
    cards.put((card,))
    request = FactApplicationRequest(claim, (card.card_id,), "mixed")
    controller = _controller(ledger, cards, tenant=tenant)
    applied = controller.apply_fact(request)
    assert applied.code == DecisionCode.APPLIED, applied
    stored = ledger.request_event(tenant_id=tenant, request_id=request.request_id)
    assert stored is not None and stored.fact is not None
    assert stored.fact.object == json.loads(json.dumps(MIXED))
    retry = replace(request, claim=stored.fact)
    replayed = controller.apply_fact(retry)
    assert replayed.code == DecisionCode.DUPLICATE and replayed.event is not None
    assert replayed.event.event_id == stored.event_id


@pytest.mark.parametrize("backend", ["sqlite", "lite"])
def test_local_ledger_writes_and_replays_mixed_keys(tmp_path, backend):
    """red_proofs.toml#fact-json-lite-raw-keys, red_proofs.toml#fact-json-sqlite-raw-keys"""
    with _local_stores(tmp_path, backend) as (ledger, cards):
        _apply_mixed_keys(ledger, cards)


@requires_db
def test_postgres_ledger_writes_and_replays_mixed_keys():
    tenant = "fact-json-mixed"
    _apply_mixed_keys(
        PostgresFactLedger(TEST_DSN, tenant_id=tenant),
        PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant),
        tenant=tenant,
    )


def test_sqlite_outbox_writes_and_replays_mixed_keys(tmp_path):
    """red_proofs.toml#fact-json-outbox-raw-keys"""
    claim = replace(TEA, object=MIXED)
    card = _card(claim)
    cards = EvidenceCardStore()
    cards.put((card,))
    decision = _controller(InMemoryFactLedger(), cards).apply_fact(
        FactApplicationRequest(claim, (card.card_id,), "outbox")
    )
    assert decision.event is not None
    with SQLiteMaterializationOutbox(str(tmp_path / "outbox.sqlite"), tenant_id=TENANT) as outbox:
        assert _error(outbox.enqueue, decision.event) is None
        stored = outbox.claim(tenant_id=TENANT, now=NOW + timedelta(days=1), limit=1)
        assert len(stored) == 1 and stored[0].fact is not None
        assert stored[0].fact.object == json.loads(json.dumps(MIXED))
        outbox.enqueue(stored[0])


def test_memory_card_store_accepts_the_same_card_in_json_form():
    """red_proofs.toml#fact-json-memory-card-raw-comparison"""
    card = _card(replace(TEA, object=MIXED))
    round_tripped = evidence_card_from_payload(json.loads(json.dumps(card.to_payload())))
    assert round_tripped.card_id == card.card_id
    store = EvidenceCardStore()
    store.put((card,))
    assert _error(store.put, (round_tripped,)) is None
    assert store.resolve(card.card_id) == round_tripped


def test_memory_registration_preserves_offsetless_fact_validity():
    """red_proofs.toml#fact-json-memory-offsetless-validity"""

    class OffsetlessZone(tzinfo):
        def utcoffset(self, dt):
            return None

    bound = datetime(2026, 10, 25, 2, 15, tzinfo=OffsetlessZone())
    card = _card(replace(TEA, object=MIXED, context={"nested": MIXED}, valid_from=bound))
    store = EvidenceCardStore()
    assert _error(store.put, (card,)) is None
    stored = store.resolve(card.card_id)
    assert stored is not None
    payload = stored.structured_facts[0].to_payload()
    assert payload["valid_from"] == bound.isoformat()
    assert payload["object"] == json.loads(json.dumps(MIXED))
    assert payload["context"] == {"nested": json.loads(json.dumps(MIXED))}


def test_memory_registration_accepts_redacted_cards_in_a_batch():
    """red_proofs.toml#fact-json-memory-redacted-card"""
    ordinary = _card(TEA)
    marker = redacted_card_marker(
        "card_redacted_fixture", "redaction", generation_id=GENERATION,
        source="erased.md", tenant_id=TENANT,
    )
    redacted = evidence_card_from_payload(marker)
    store = EvidenceCardStore()
    try:
        error = _error(store.put, (ordinary, redacted))
    except KeyError as exc:
        error = f"KeyError: {exc}"
    assert error is None, error
    assert store.resolve(ordinary.card_id) == ordinary
    assert store.resolve(redacted.card_id) == redacted


def _check_datetime_refusal(cards):
    date_card = _card(replace(TEA, object={"nested": (datetime(2026, 9, 4, tzinfo=UTC),)}))
    ordinary = _card(TEA)
    assert date_card.card_id.startswith("card_")
    error = _error(cards.put, (ordinary, date_card))
    assert error == "TypeError: datetime is not a JSON value in provenance data", error
    assert cards.resolve(ordinary.card_id) is None
    assert cards.resolve(date_card.card_id) is None


@pytest.mark.parametrize("backend", ["memory", "sqlite", "lite"])
def test_local_card_stores_refuse_datetime_before_publishing(tmp_path, backend):
    """red_proofs.toml#fact-json-card-datetime"""
    if backend == "memory":
        _check_datetime_refusal(EvidenceCardStore())
    else:
        with _local_stores(tmp_path, backend) as (_, cards):
            _check_datetime_refusal(cards)


@requires_db
def test_postgres_cards_refuse_datetime_before_publishing():
    """red_proofs.toml#fact-json-card-datetime"""
    _check_datetime_refusal(PostgresEvidenceCardStore(TEST_DSN, tenant_id=TENANT))


def test_python_fact_request_refuses_a_datetime_value():
    """red_proofs.toml#fact-json-request-datetime"""
    claim = replace(TEA, context={"moment": datetime(2026, 9, 4, tzinfo=UTC)})
    error = _error(FactApplicationRequest, claim, (_card(TEA).card_id,), "datetime")
    assert error == "TypeError: datetime is not a JSON value in provenance data", error


@pytest.mark.parametrize("key", [1, 1.5], ids=["integer", "decimal-float"])
def test_colliding_mapping_keys_are_refused(key):
    value = {key: "number", str(key): "string"}
    colliding = replace(TEA, object=value)
    assert _error(fact_identity, colliding) == "ValueError: provenance mapping keys collide as NFC strings"
    assert _error(_card, colliding) == "ValueError: provenance mapping keys collide as NFC strings"
    assert _error(storage_json, value) == "ValueError: provenance mapping keys collide as NFC strings"


@pytest.mark.parametrize(
    ("key", "alias", "error"),
    [(True, "true", ValueError), (None, "null", ValueError), (Decimal("1.5"), "1.5", TypeError)],
    ids=["true", "null", "decimal-object"],
)
def test_unsupported_mapping_keys_cannot_replace_json_members(key, alias, error):
    """Keep the refusals in master's identity rules at the storage boundary."""
    for value in ({key: "number"}, {key: "number", alias: "string"}):
        claim = replace(TEA, object=value)
        with pytest.raises(error):
            fact_identity(claim)
        with pytest.raises(error):
            _card(claim)
        with pytest.raises(error):
            storage_json(value)


def test_finite_decimal_float_key_keeps_its_json_spelling():
    value = {1.5: "number", "1.50": "different string key"}
    stored = {"1.5": "number", "1.50": "different string key"}
    assert json.loads(storage_json(value)) == stored
    raw_fact = replace(TEA, object=value)
    stored_fact = replace(TEA, object=stored)
    assert fact_identity(raw_fact) == fact_identity(stored_fact)
    assert _card(raw_fact).card_id == _card(stored_fact).card_id


@pytest.fixture
def master_rows():
    return json.loads((Path(__file__).with_name("fixtures") / "fact_json_master.json").read_text(
        encoding="utf-8"
    ))


def _ordinary_request():
    claim = replace(TEA, object={"color": "café", "parts": ["leaf", 2]}, context={"order": [2, 1]})
    card = _card(claim)
    return card, FactApplicationRequest(claim, (card.card_id,), "ordinary")


@pytest.mark.parametrize("backend", ["sqlite", "lite"])
@pytest.mark.parametrize("from_master", [False, True], ids=["new-write", "master-retry"])
def test_local_bytes_and_replay_match_master(tmp_path, backend, from_master, master_rows):
    """Control against rows written by master, including a retry of the original request."""
    digest, ledger_row, card_bytes = master_rows[backend]
    card, request = _ordinary_request()
    arguments = dict(request.claim.to_payload(), evidence_card_ids=list(request.evidence_card_ids))
    assert _mutation_fingerprint("recall_apply_fact", arguments) == digest
    with _local_stores(tmp_path, backend) as (ledger, cards):
        conn = ledger._conn if isinstance(ledger, SQLiteFactLedger) else ledger._store._conn
        card_conn = cards._conn if isinstance(cards, SQLiteEvidenceCardStore) else conn
        if from_master:
            held = json.loads(card_bytes)
            card_conn.execute(
                "INSERT INTO recall_evidence_cards "
                "(card_id, tenant_id, generation_id, chunk_id, source_digest, card, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (held["card_id"], held["tenant_id"], held["generation_id"], held["chunk_id"],
                 held["source_digest"], card_bytes, held["indexed_at"]),
            )
            conn.execute(
                "INSERT INTO recall_fact_ledger_events "
                "(event_id, tenant_id, generation_id, event_type, fact_id, fact, evidence_cards, "
                "supersedes_fact_ids, request_id, writer, decision_code, policy_version, "
                "controller_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ledger_row,
            )
        else:
            cards.put((card,))
        assert cards.resolve(card.card_id) == card
        decision = _controller(ledger, cards).apply_fact(request)
        assert decision.code == (DecisionCode.DUPLICATE if from_master else DecisionCode.APPLIED)
        assert decision.fact_id == ledger_row[4] and decision.event is not None
        assert decision.event.event_id == ledger_row[0]
        rows = conn.execute(
            "SELECT event_id, tenant_id, generation_id, event_type, fact_id, fact, evidence_cards, "
            "supersedes_fact_ids, request_id, writer, decision_code, policy_version, "
            "controller_version, created_at FROM recall_fact_ledger_events",
        ).fetchall()
        assert [list(row) for row in rows] == [ledger_row]
        assert card_conn.execute("SELECT card FROM recall_evidence_cards").fetchone()[0] == card_bytes
        if backend == "sqlite":
            with SQLiteMaterializationOutbox(str(tmp_path / "ordinary-outbox.sqlite"), tenant_id=TENANT) as outbox:
                outbox.enqueue(decision.event)
                queued = outbox._conn.execute("SELECT event FROM recall_fact_materialization_outbox").fetchone()[0]
                assert queued == master_rows["outbox"]


@requires_db
def test_postgres_bytes_match_master(master_rows):
    """Control against the PostgreSQL JSON text written by master."""
    digest, ledger_row, card_bytes = master_rows["postgres"]
    card, request = _ordinary_request()
    arguments = dict(request.claim.to_payload(), evidence_card_ids=list(request.evidence_card_ids))
    assert _mutation_fingerprint("recall_apply_fact", arguments) == digest
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=TENANT)
    cards = PostgresEvidenceCardStore(TEST_DSN, tenant_id=TENANT)
    cards.put((card,))
    controller = _controller(ledger, cards)
    decision = controller.apply_fact(request)
    assert decision.code == DecisionCode.APPLIED and decision.event is not None
    with ledger._connections.borrow() as conn:
        rows = conn.execute(
            "SELECT fact::text, evidence_cards::text FROM public.recall_fact_ledger_events "
            "WHERE tenant_id = %s AND request_id = %s", (TENANT, request.request_id),
        ).fetchall()
        stored = conn.execute(
            "SELECT card::text FROM public.recall_evidence_cards WHERE tenant_id = %s AND card_id = %s",
            (TENANT, card.card_id),
        ).fetchone()
    assert [list(row) for row in rows] == [ledger_row]
    assert stored == (card_bytes,)
    assert decision.event.event_id == master_rows["lite"][1][0]
    assert decision.fact_id == master_rows["lite"][1][4]
    assert controller.apply_fact(request).code == DecisionCode.DUPLICATE
