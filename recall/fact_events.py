"""The fact ledger's event vocabulary: decision codes, canonical identity and the event row.

Moved verbatim out of `recall.provenance_controller`, which re-exports every moved name, so both
import paths give the same objects; `FACT_VALUE_EVENT_TYPES` was added here. It imports nothing
from the controller or the projections.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from recall.provenance_card_hash import canonical_mapping
from recall.types import AtomicFact, EvidenceCard


class DecisionCode(StrEnum):
    APPLIED = "APPLIED"
    DUPLICATE = "DUPLICATE"
    CARD_NOT_FOUND = "CARD_NOT_FOUND"
    CARD_TAMPERED = "CARD_TAMPERED"
    SOURCE_CHANGED = "SOURCE_CHANGED"
    VALIDITY_EXPIRED = "VALIDITY_EXPIRED"
    VALIDITY_NOT_STARTED = "VALIDITY_NOT_STARTED"
    GENERATION_MISMATCH = "GENERATION_MISMATCH"
    LINEAGE_MISMATCH = "LINEAGE_MISMATCH"
    TRUST_UNAVAILABLE = "TRUST_UNAVAILABLE"
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    CONTRADICTION_WITHOUT_SUPERSESSION = "CONTRADICTION_WITHOUT_SUPERSESSION"
    FRESH_SEARCH_UNAVAILABLE = "FRESH_SEARCH_UNAVAILABLE"
    FRESH_SEARCH_INSUFFICIENT = "FRESH_SEARCH_INSUFFICIENT"
    LEDGER_UNAVAILABLE = "LEDGER_UNAVAILABLE"
    MATERIALIZATION_UNAVAILABLE = "MATERIALIZATION_UNAVAILABLE"
    SOURCE_FORGOTTEN = "SOURCE_FORGOTTEN"
    SOURCE_REMOVED = "SOURCE_REMOVED"
    #: A `withdrawn` event: the memo behind an assertion was withdrawn as a mistake
    #: (`recall_withdraw`), so the assertion is no longer listed and supersedes nothing.
    WITHDRAWN = "WITHDRAWN"
    #: Two refusals no ledger ever records: the request id already names another application, or
    #: has a form the ledger mints for its own events (`reserved_request_id`). Recording either
    #: under that id is impossible or would take the server's slot, so neither is written.
    REQUEST_ID_REUSED = "REQUEST_ID_REUSED"
    REQUEST_ID_RESERVED = "REQUEST_ID_RESERVED"
    #: A claim that contradicts a live captured observation of its key
    #: (`recall.fact_observations.contradiction`). Not recorded: the observation, not the
    #: request, is the record, and the ledger's decision codes stay those its migrations admit.
    CONTRADICTS_OBSERVATION = "CONTRADICTS_OBSERVATION"


def _canonical(value: object) -> object:
    """Return JSON-compatible data with deterministic Unicode and mapping order."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, datetime):
        instant = _as_utc(value)
        return instant.isoformat().replace("+00:00", "Z")
    if isinstance(value, Mapping):
        return canonical_mapping(value, _canonical)
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite numbers are not valid provenance data")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported value in canonical provenance data: {type(value).__name__}")


def canonical_json(value: object) -> str:
    return json.dumps(_canonical(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def fact_identity(fact: AtomicFact) -> str:
    digest = hashlib.sha256(canonical_json(fact.to_payload()).encode("utf-8")).hexdigest()
    return f"fact_{digest[:32]}"


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


#: The event types whose fact value a redaction erases, leaving its marker in the value's place: an
#: application, a refusal, an abstention, and the `superseded` event, which `SQLiteFactLedger` wrote
#: with its successor's value until 2026-12-15.
FACT_VALUE_EVENT_TYPES = frozenset({"asserted", "rejected", "abstained", "superseded"})


@dataclass(frozen=True)
class FactEvent:
    """One immutable ledger row.

    `event_type` is one of `asserted` (an application; its `decision_code` is APPLIED, or
    DUPLICATE for a new application of a fact already in force), `superseded` (the receipt of
    a successor retiring `supersedes_fact_ids`), `retracted` (a forget or gc took every memo that
    assertion cites), `withdrawn` (the memo behind an assertion was withdrawn as a mistake,
    so that assertion is taken back), `rejected` and `abstained` (refusals, coded by
    `decision_code`). `lease_token` is set only on an event an outbox `claim` handed out, and
    names that lease.
    """

    event_id: str
    event_type: str
    tenant_id: str
    generation_id: str
    fact: AtomicFact | None
    fact_id: str | None
    evidence_cards: tuple[EvidenceCard, ...]
    #: On `asserted` and `superseded`, the facts the successor retires; on `retracted` and
    #: `withdrawn`, the fact taken back.
    supersedes_fact_ids: tuple[str, ...]
    request_id: str
    writer: str
    decision_code: str
    policy_version: str
    controller_version: int
    created_at: datetime
    lease_token: str | None = None
    #: Set when a redaction (`recall_forget`, `recall_withdraw` or `recall provenance erase`) erased
    #: this event's fact value (`recall.fact_redaction`): `fact` is then None and `fact_id` the fresh
    #: id the redaction gave it, so its retraction still pairs.
    redaction_id: str | None = None


def refuse_foreign_cards(
    event_type: str, tenant_id: str, generation_id: str, cards: Iterable[EvidenceCard]
) -> None:
    """Refuse an event that brings a card of another tenant or generation into a ledger.

    PostgreSQL's `recall_append_fact_ledger_event` refuses a `retracted` event's too. That event only
    copies its assertion's cards, and a SQLite file written before this check may hold a foreign one:
    refused here, its memo could never be forgotten."""
    if event_type != "retracted" and any(
        card.tenant_id != tenant_id or card.generation_id != generation_id for card in cards
    ):
        raise ValueError("evidence card tenant or generation mismatch")
