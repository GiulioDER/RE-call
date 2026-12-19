"""The fact ledger's event vocabulary: decision codes, canonical identity and the event row.

Moved out of `recall.provenance_controller`, which re-exports every moved name, so both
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
from typing import Any

from recall.provenance_card_hash import canonical_mapping
from recall.types import AtomicFact, EvidenceCard, parse_iso_time


def fact_erasure_lock(tenant_id: str) -> str:
    """The advisory lock string that orders a tenant's fact applications against its erasures
    (`PostgresFactLedger.erasure_lock`)."""
    return f"fact-erasure\x1f{tenant_id}"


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
    #: A claim that contradicts a live, unexpired captured observation of its key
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

#: The validity keys the marker of a successor a forget erased keeps, each only when the fact had a
#: value for it: the window bounds what the fact hides (owner decision 2026-12-18). Migration 0043 and
#: the lite file's trigger admit a marker with none of them or with every one the fact had, each
#: equal to the fact's own value.
REDACTED_WINDOW_KEYS = ("valid_from", "valid_until")

#: A fact's validity as the ledger reads it: half-open, ``[valid_from, valid_until)``, either end
#: None when open. A successor's window decides when it hides what it supersedes.
FactWindow = tuple[datetime | None, datetime | None]


def kept_window(fact: Mapping[str, Any]) -> dict[str, Any]:
    """The window keys of a stored fact payload that its redaction marker keeps, as the payload spells them."""
    return {key: fact[key] for key in REDACTED_WINDOW_KEYS if fact.get(key) is not None}


def marker_window(marker: Mapping[str, Any]) -> FactWindow | None:
    """The window a redaction marker kept, or None when it kept none: an open ended fact, every
    marker but a forget's of a successor whose window is read (`recall.fact_redaction`), and one
    written before migration 0043, whose window is unknown."""
    if not any(key in marker for key in REDACTED_WINDOW_KEYS):
        return None
    start, end = (parse_iso_time(marker.get(key)) for key in REDACTED_WINDOW_KEYS)
    return (None if start is None else _as_utc(start)), (None if end is None else _as_utc(end))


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
    #: The window the redaction marker kept (`marker_window`), so an erased successor still hides
    #: only inside it; None when `fact` is set or the marker kept none.
    redacted_window: FactWindow | None = None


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
