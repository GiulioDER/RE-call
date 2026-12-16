"""Shared column layout and event serialization for SQL fact ledgers and outboxes."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from recall.fact_events import FactEvent, _as_utc, canonical_json, fact_identity
from recall.provenance_controller import evidence_card_from_payload
from recall.types import AtomicFact, EvidenceCard, is_redaction_marker

if TYPE_CHECKING:
    import sqlite3


FACT_LEDGER_TABLE = "recall_fact_ledger_events"
FACT_REDACTIONS_TABLE = "recall_fact_redactions"

#: The triggers of a `SQLiteMaterializationOutbox`, one statement each, so a redaction can run them
#: inside its transaction. They read the table `recall_redaction_session`. The last statement takes
#: away the trigger of a file made by 0.18.0 or earlier, which refused a redaction's DELETE too.
SQLITE_OUTBOX_TRIGGERS = (
    """CREATE TRIGGER IF NOT EXISTS recall_fact_materialization_delete_in_redaction
    BEFORE DELETE ON recall_fact_materialization_outbox
    WHEN NOT EXISTS (SELECT 1 FROM recall_redaction_session)
    BEGIN SELECT RAISE(ABORT, 'recall materialization outbox is append-only history'); END""",
    """CREATE TRIGGER IF NOT EXISTS recall_fact_materialization_immutable_event
    BEFORE UPDATE OF event_id, tenant_id, event ON recall_fact_materialization_outbox
    BEGIN SELECT RAISE(ABORT, 'recall materialization event is immutable'); END""",
    "DROP TRIGGER IF EXISTS recall_fact_materialization_no_delete",
)


def _decode_fact(payload: object) -> tuple[AtomicFact | None, str | None, str | None]:
    """`(fact, fact_id, redaction_id)` for a stored fact payload.

    A payload a redaction erased (`recall.fact_redaction`) has no fact; its id is the fresh one
    the redaction recorded, which every event naming it was given too: the `retracted`,
    `withdrawn` and `superseded` events, and every `supersedes_fact_ids` naming the fact, a
    successor's assertion included.
    """
    if isinstance(payload, Mapping):
        if is_redaction_marker(payload):
            return None, str(payload["fact_id"]), str(payload["redaction_id"])
        fact = AtomicFact.from_payload(payload) if payload else None
        return fact, (fact_identity(fact) if fact else None), None
    if payload:
        raise ValueError("a ledger fact payload must be a JSON object")
    return None, None, None


def _parse_time(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("ledger timestamp must be an ISO string")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _event_from_row(row: tuple[Any, ...]) -> FactEvent:
    (
        event_id, event_type, tenant_id, generation_id, fact_json, cards_json, supersedes_json,
        request_id, writer, decision_code, policy_version, controller_version, created_at,
    ) = row
    fact, fact_id, redaction_id = _decode_fact(fact_json)
    cards = tuple(evidence_card_from_payload(item) for item in (cards_json or ()))
    created = _parse_time(created_at) if isinstance(created_at, str) else created_at
    if not isinstance(created, datetime):
        raise ValueError("ledger event timestamp is invalid")
    return FactEvent(
        event_id=str(event_id),
        event_type=str(event_type),
        tenant_id=str(tenant_id),
        generation_id=str(generation_id),
        fact=fact,
        fact_id=fact_id,
        evidence_cards=cards,
        supersedes_fact_ids=tuple(supersedes_json or ()),
        request_id=str(request_id),
        writer=str(writer),
        decision_code=str(decision_code),
        policy_version=str(policy_version),
        controller_version=int(controller_version),
        created_at=_as_utc(created),
        redaction_id=redaction_id,
    )


def _fact_payload(event: FactEvent) -> dict[str, Any] | None:
    if event.redaction_id is not None and event.fact is None and event.fact_id is not None:
        return {"fact_id": event.fact_id, "redacted": True, "redaction_id": event.redaction_id}
    return event.fact.to_payload() if event.fact else None


def _event_to_payload(event: FactEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "event_type": event.event_type,
        "tenant_id": event.tenant_id,
        "generation_id": event.generation_id,
        "fact": _fact_payload(event),
        "evidence_cards": [card.to_payload() for card in event.evidence_cards],
        "supersedes_fact_ids": list(event.supersedes_fact_ids),
        "request_id": event.request_id,
        "writer": event.writer,
        "decision_code": event.decision_code,
        "policy_version": event.policy_version,
        "controller_version": event.controller_version,
        "created_at": _as_utc(event.created_at).astimezone(UTC).isoformat(),
    }


def _event_from_payload(payload: dict[str, Any]) -> FactEvent:
    fact, fact_id, redaction_id = _decode_fact(payload.get("fact"))
    cards = tuple(evidence_card_from_payload(item) for item in payload.get("evidence_cards", ()))
    created = _parse_time(payload.get("created_at"))
    if created is None:
        raise ValueError("materialization event timestamp is invalid")
    return FactEvent(
        event_id=str(payload["event_id"]),
        event_type=str(payload["event_type"]),
        tenant_id=str(payload["tenant_id"]),
        generation_id=str(payload["generation_id"]),
        fact=fact,
        fact_id=fact_id,
        redaction_id=redaction_id,
        evidence_cards=cards,
        supersedes_fact_ids=tuple(payload.get("supersedes_fact_ids", ())),
        request_id=str(payload["request_id"]),
        writer=str(payload["writer"]),
        decision_code=str(payload["decision_code"]),
        policy_version=str(payload["policy_version"]),
        controller_version=int(payload["controller_version"]),
        created_at=_as_utc(created),
    )


def _is_stored_event(stored: dict[str, Any], event: FactEvent) -> bool:
    """Whether a stored outbox payload holds `event`, whatever offset its `created_at` was written with."""
    return canonical_json(_event_to_payload(_event_from_payload(stored))) == canonical_json(_event_to_payload(event))


def refuse_foreign_cards(
    event_type: str, tenant_id: str, generation_id: str, cards: Iterable[EvidenceCard]
) -> None:
    """Refuse an event that brings a card of another tenant or generation into a SQLite ledger.

    PostgreSQL's `recall_append_fact_ledger_event` refuses a `retracted` event's too. That event only
    copies its assertion's cards, and a SQLite file written before this check may hold a foreign one:
    refused here, its memo could never be forgotten."""
    if event_type != "retracted" and any(
        card.tenant_id != tenant_id or card.generation_id != generation_id for card in cards
    ):
        raise ValueError("evidence card tenant or generation mismatch")


def refuse_erased_event(stored: FactEvent | None, event: FactEvent) -> None:
    """Refuse to queue `event` when a ledger that had a redaction does not hold it as given.

    `stored` is the ledger's event under that id now, or None. An event read before the erase
    would put the value back in the outbox. The message names no id, since the old one hashes it."""
    if stored is None or not _is_stored_event(_event_to_payload(stored), event):
        raise ValueError("the ledger does not hold this event since a redaction; read it from the ledger again")


LEDGER_COLUMN_NAMES = (
    "event_id", "event_type", "tenant_id", "generation_id", "fact", "evidence_cards",
    "supersedes_fact_ids", "request_id", "writer", "decision_code", "policy_version",
    "controller_version", "created_at",
)
LEDGER_COLUMNS = ", ".join(LEDGER_COLUMN_NAMES)
# Positions read by index, named so a column added before them cannot silently shift the reads.
_FACT_AT = LEDGER_COLUMN_NAMES.index("fact")
_EVIDENCE_CARDS_AT = LEDGER_COLUMN_NAMES.index("evidence_cards")
_SUPERSEDES_AT = LEDGER_COLUMN_NAMES.index("supersedes_fact_ids")
CREATED_AT_COLUMN = LEDGER_COLUMN_NAMES.index("created_at")


def decode_ledger_row(row: Sequence[Any]) -> FactEvent:
    """A ledger row whose JSON columns are TEXT (SQLite) rather than decoded JSONB."""
    values = list(row)
    values[_FACT_AT] = json.loads(values[_FACT_AT]) if values[_FACT_AT] else None
    values[_EVIDENCE_CARDS_AT] = json.loads(values[_EVIDENCE_CARDS_AT])
    values[_SUPERSEDES_AT] = json.loads(values[_SUPERSEDES_AT])
    return _event_from_row(tuple(values))


def sqlite_ledger_event(conn: sqlite3.Connection, tenant_id: str, event_id: str) -> FactEvent | None:
    """The event a SQLite ledger holds under this id, or None, also for a row that does not decode."""
    row = conn.execute(
        f"SELECT {LEDGER_COLUMNS} FROM {FACT_LEDGER_TABLE} "  # noqa: S608 (fixed column and table names)
        "WHERE tenant_id = ? AND event_id = ?", (tenant_id, event_id),
    ).fetchone()
    try:
        return decode_ledger_row(row) if row else None
    except Exception:  # BROAD-CATCH: fail-closed, an event that cannot be read is not held
        return None


def queued_json(event: FactEvent) -> str:
    """The snapshot of `event` a `SQLiteMaterializationOutbox` stores."""
    return json.dumps(_event_to_payload(event), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def is_queued_as_held(queued: bytes, stored: FactEvent | None) -> bool:
    """Whether a queued payload is the ledger's event `stored`; one that does not decode is not."""
    try:
        # The text is compared first: decoding each payload made an erase of a long queue slow.
        return stored is not None and (
            queued == queued_json(stored).encode() or _is_stored_event(json.loads(queued), stored)
        )
    except Exception:  # BROAD-CATCH: fail-closed, a damaged payload must not stop an erase
        return False
