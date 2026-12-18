"""Fact and evidence card identities: a mapping key keeps its identity through JSON storage."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from enum import Enum

import pytest

from recall import fact_current_replay, fact_events, fact_redaction
from recall.provenance_card_hash import card_id_for_payload
from recall.provenance_controller import (
    FactApplicationRequest,
    FactEvent,
    canonical_json,
    evidence_card_from_payload,
    fact_identity,
)
from recall.types import AtomicFact, EvidenceCard
from tests.fact_fixtures import evidence_card

CLAIM = AtomicFact(namespace="memory", subject="alice", predicate="city", object="Paris")


def _card(claim: AtomicFact) -> EvidenceCard:
    return evidence_card(claim, tenant="t", generation="g", chunk="c", source="a.md")


@pytest.mark.parametrize("key", [True, False, None, float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["context", "object"])
def test_num003_a_key_json_spells_differently_is_refused(field: str, key: object) -> None:
    """A claim whose stored payload would hash to another fact id is refused when the request is
    built, before any ledger is written, and the message does not repeat the fact's value.

    Red proof: red_proofs.toml#fact-canonical-key-json-spelling
    """
    claim = replace(CLAIM, **{field: {"nested": {key: "private value"}}})
    with pytest.raises(ValueError, match="mapping key") as refused:
        FactApplicationRequest(claim, ("card",), "request")
    assert "private value" not in str(refused.value)


@pytest.mark.parametrize("keys", [(1, "1"), ("1", 1), (1.5, "1.5")])
def test_num003_keys_that_share_one_json_spelling_are_refused(keys: tuple[object, object]) -> None:
    """Two values under one spelling would leave one out of the identity, so two different facts
    would share an id.

    Red proof: red_proofs.toml#fact-canonical-key-collision
    """
    first, second = keys
    with pytest.raises(ValueError, match="mapping keys collide") as refused:
        canonical_json({first: "private value", second: "b"})
    assert "private value" not in str(refused.value)


@pytest.mark.parametrize("key", ["ok", "true", "", 1, -7, 1.5, -0.0, 1e16, 1e-07])
def test_num003_an_accepted_key_keeps_the_fact_id_through_storage(key: object) -> None:
    """Control, green before and after the fix, so no ledger row applies."""
    claim = replace(CLAIM, object={key: "a", "other": "b"}, context={key: "x"})
    stored = AtomicFact.from_payload(json.loads(json.dumps(claim.to_payload())))
    assert fact_identity(stored) == fact_identity(claim)
    assert canonical_json({key: "a"}) == json.dumps({str(key): "a"}, separators=(",", ":"))


@pytest.mark.parametrize("key", [True, False, None, float("nan"), float("inf")])
def test_num003_a_card_with_a_key_json_spells_differently_is_refused(key: object) -> None:
    """A card states its id over its facts, so one whose stored facts would hash to another id is
    refused when it is built: stored, it would fail its own id check on every read.

    Red proof: red_proofs.toml#fact-canonical-key-json-spelling
    """
    claim = replace(CLAIM, context={"nested": {key: "private value"}})
    with pytest.raises(ValueError, match="mapping key") as refused:
        _card(claim)
    assert "private value" not in str(refused.value)


def test_num003_a_card_with_keys_that_share_one_json_spelling_is_refused() -> None:
    """Two cards whose facts differ would share an id.

    Red proof: red_proofs.toml#fact-canonical-key-collision
    """
    with pytest.raises(ValueError, match="mapping keys collide"):
        _card(replace(CLAIM, object={1: "a", "1": "b"}))


class _Spelling(str, Enum):
    A = "stored"


def test_num003_a_string_enum_key_hashes_as_json_stores_it() -> None:
    """A string key whose `str()` is not the string JSON writes hashes to its stored identity.

    Red proof: red_proofs.toml#fact-canonical-key-string-subclass
    """
    payload = {"nested": {_Spelling.A: "x"}}
    stored = json.loads(json.dumps(payload))
    assert canonical_json(payload) == canonical_json(stored)


def test_num003_a_card_payload_with_a_string_enum_key_hashes_as_json_stores_it() -> None:
    """The card hasher spells the key by the same rule.

    Red proof: red_proofs.toml#fact-canonical-key-string-subclass
    """
    payload = {"nested": {_Spelling.A: "x"}}
    stored = json.loads(json.dumps(payload))
    assert card_id_for_payload(payload) == card_id_for_payload(stored)


def test_num003_a_card_with_number_and_string_keys_reads_back() -> None:
    """Control, green before and after the fix, so no ledger row applies."""
    card = _card(replace(CLAIM, object={2: "b", "1": "a", 1.5: {"true": None}}))
    stored = evidence_card_from_payload(json.loads(json.dumps(card.to_payload())))
    assert stored.card_id == card.card_id


def test_num003_a_card_id_stored_before_the_key_rule_is_unchanged() -> None:
    """Control, green before and after the fix, so no ledger row applies. The id was computed by the
    hasher as it stood before the key rule, so a card stored then still passes its id check."""
    payload = {
        "structured_facts": [
            {
                "object": {2: "b", "1": ["e\u0301", {1.5: None, "cafe\u0301": True}], -0.0: 1e20},
                "context": {10: "x", "9": "y"},
            }
        ],
        "indexed_at": datetime(2026, 1, 2, tzinfo=UTC),
        "rank": 1,
    }
    assert card_id_for_payload(payload) == "card_012a75431d4dd8c57f18d963edaa9e73"


def test_env004_the_replay_and_the_redactor_read_one_set_of_value_holding_event_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both modules hold the event vocabulary's set, and both follow it when a type joins it: the
    redactor erases that event's value, and the replay knows the fact id its marker holds.

    Red proof: red_proofs.toml#fact-value-event-types-one-owner-replay and
    red_proofs.toml#fact-value-event-types-one-owner-redaction
    """
    name = "FACT_VALUE_EVENT_TYPES"
    readers = (fact_current_replay, fact_redaction)
    shared = getattr(fact_events, name, None)
    assert shared is not None and all(getattr(reader, name, None) is shared for reader in readers)
    for reader in readers:
        monkeypatch.setattr(reader, name, shared | {"noted"})

    row = fact_redaction.LedgerRow(
        event_id="noted", event_type="noted", generation_id="g", fact_id=fact_identity(CLAIM),
        fact=CLAIM.to_payload(), evidence_cards=[], supersedes_fact_ids=[], request_id="noted",
        decision_code="APPLIED",
    )
    assert fact_redaction.plan_redaction("t", [row], [], erased=None, everything=True).facts == 1

    marker = FactEvent(
        event_id="noted", event_type="noted", tenant_id="t", generation_id="g", fact=None,
        fact_id="fact_erased", evidence_cards=(), supersedes_fact_ids=(), request_id="noted",
        writer="w", decision_code="APPLIED", policy_version="1", controller_version=1,
        created_at=datetime(2026, 1, 2, tzinfo=UTC), redaction_id="red_1",
    )
    naming = replace(
        marker, event_id="naming", event_type="retracted", fact_id=None,
        supersedes_fact_ids=("fact_erased",), request_id="naming", redaction_id=None,
    )
    assert fact_current_replay.derive_tables([marker, naming]).reasons == ()
