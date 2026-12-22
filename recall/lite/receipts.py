"""Idempotency receipts on a lite store, with `PgVectorStore`'s semantics.

A completed mutation's response is kept for `IDEMPOTENCY_RECEIPT_RETENTION_SECONDS`, under the
same key hash PostgreSQL uses, so a retried request replays the identical bytes and a key reused
for another operation or other arguments is refused rather than run again.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from recall.chunk_records import FORGET_SOURCE_ALIASES
from recall.constants import IDEMPOTENCY_RECEIPT_RETENTION_SECONDS
from recall.idempotency_receipts import (
    ANY_OPERATION,
    check_receipt_matches,
    check_result_size,
    receipt_key_hash,
)

if TYPE_CHECKING:
    from recall.lite.store import LiteStore

_ERASURE_OPERATIONS = frozenset({"recall_forget", "recall_withdraw"})
_ORDINARY_ERASURE_PREFIX = "ordinary-erasure-v1:"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recall_idempotency_receipts (
    tenant_id TEXT NOT NULL,
    idempotency_key_hash TEXT NOT NULL,
    operation TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    result TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, idempotency_key_hash)
);
CREATE INDEX IF NOT EXISTS recall_idempotency_receipts_expiry_idx
    ON recall_idempotency_receipts (tenant_id, expires_at);
"""


def _stamp(moment: datetime) -> str:
    """Fixed width and UTC, so text order is time order; a naive moment is read as UTC, as the
    fact ledger's `_stamp` reads it."""
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone(UTC).isoformat(timespec="microseconds")


def _ensure(store: LiteStore) -> None:
    store.ensure_schema(_SCHEMA)


def get_receipt(
    store: LiteStore,
    idempotency_key: str,
    *,
    operation: str = ANY_OPERATION,
    request_fingerprint: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """The stored response for `idempotency_key`, None when absent or expired."""
    key_hash = receipt_key_hash(idempotency_key, operation)
    _ensure(store)
    rows = store._metadata_values(
        "SELECT result, operation, request_fingerprint FROM recall_idempotency_receipts "
        "WHERE tenant_id = ? AND idempotency_key_hash = ? AND expires_at > ?",
        (store.tenant, key_hash, _stamp(now or datetime.now(UTC))),
    )
    if not rows or rows[0][0] is None:
        return None
    result, stored_operation, stored_fingerprint = rows[0]
    if (
        operation in _ERASURE_OPERATIONS
        and stored_operation == operation
        and isinstance(stored_fingerprint, str)
        and stored_fingerprint.startswith(_ORDINARY_ERASURE_PREFIX)
    ):
        pair = stored_fingerprint.removeprefix(_ORDINARY_ERASURE_PREFIX)
        scoped, _, ordinary = pair.partition(":")
        if scoped and ordinary:
            stored_fingerprint = ordinary if request_fingerprint == ordinary else scoped
    check_receipt_matches(
        stored_operation, stored_fingerprint, operation=operation, request_fingerprint=request_fingerprint
    )
    return str(result)


def record_receipt(
    store: LiteStore,
    idempotency_key: str,
    result: str,
    *,
    operation: str = ANY_OPERATION,
    request_fingerprint: str | None = None,
    ordinary_erasure_fingerprint: str | None = None,
    now: datetime | None = None,
    held_ids: Sequence[str] = (),
    held_sources: Sequence[str] = (),
) -> bool:
    """Persist a completed response; the first writer of a key wins until it expires.

    `held_ids` and `held_sources` are `PgVectorStore.record_operation_receipt`'s: nothing is stored,
    and this returns False, when the file lacks one of the ids, or when a forget recorded one of the
    sources and the file does not hold it now. The write transaction orders the check against an
    erasure, so it needs no lock."""
    if ordinary_erasure_fingerprint is not None:
        if (
            operation not in _ERASURE_OPERATIONS
            or not request_fingerprint
            or not ordinary_erasure_fingerprint
        ):
            raise ValueError("ordinary erasure compatibility requires a scoped erasure fingerprint")
        request_fingerprint = (
            f"{_ORDINARY_ERASURE_PREFIX}{request_fingerprint}:{ordinary_erasure_fingerprint}"
        )
    if request_fingerprint is None:
        request_fingerprint = ""
    check_result_size(result)
    key_hash = receipt_key_hash(idempotency_key, operation)
    moment = now or datetime.now(UTC)
    _ensure(store)
    with store._write():
        if held_ids and store._conn.execute(
            "SELECT 1 FROM json_each(?) AS held WHERE NOT EXISTS ("
            "SELECT 1 FROM recall_fact_ledger_events WHERE tenant_id = ? AND event_id = held.value) "
            "AND NOT EXISTS (SELECT 1 FROM recall_evidence_cards WHERE tenant_id = ? AND card_id = held.value) "
            "LIMIT 1",
            (json.dumps(list(held_ids)), store.tenant, store.tenant),
        ).fetchone():
            return False
        if held_sources and store._conn.execute(
            "SELECT 1 FROM json_each(?) AS held WHERE EXISTS ("
            "SELECT 1 FROM audit_events WHERE event_type = ? AND source_uri = held.value) "
            "AND NOT EXISTS (SELECT 1 FROM chunks WHERE source = held.value) LIMIT 1",
            (json.dumps(list(held_sources)), FORGET_SOURCE_ALIASES),
        ).fetchone():
            return False
        store._conn.execute(
            "DELETE FROM recall_idempotency_receipts WHERE tenant_id = ? AND expires_at <= ?",
            (store.tenant, _stamp(moment)),
        )
        store._conn.execute(
            "INSERT OR IGNORE INTO recall_idempotency_receipts "
            "(tenant_id, idempotency_key_hash, operation, request_fingerprint, result, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                store.tenant, key_hash, operation, request_fingerprint, result,
                _stamp(moment + timedelta(seconds=IDEMPOTENCY_RECEIPT_RETENTION_SECONDS)),
            ),
        )
    return True
