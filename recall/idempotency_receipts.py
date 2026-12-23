"""Shared helpers for PostgreSQL and lite idempotency receipts.

Both stores use these helpers to derive the receipt key identity, apply operation and
request fingerprint checks when applicable, and enforce the replay response size limit.
A store can adapt its stored receipt format before calling the shared matcher.
"""

from __future__ import annotations

from recall.constants import MAX_IDEMPOTENCY_RESULT_BYTES
from recall.errors import IdempotencyConflict
from recall.identity_json import canonical_sha256

RESULT_TOO_LARGE_MESSAGE = (
    f"idempotent mutation result exceeds the {MAX_IDEMPOTENCY_RESULT_BYTES // 1024} KiB replay limit"
)


#: A lookup that asks for this skips the operation check; a request fingerprint it gives must still
#: match. A receipt stored under it is refused as a conflict to a lookup that names an operation.
ANY_OPERATION = "legacy"


def receipt_key_hash(idempotency_key: str, operation: str = ANY_OPERATION) -> str:
    """Derive one bounded, nonrevealing audit identity from the request key.

    ``operation`` remains an accepted compatibility argument for callers that used the old
    operation-scoped identity. New receipts deliberately ignore it so one idempotency key
    cannot be reused for a different mutation operation.
    """
    if not isinstance(idempotency_key, str) or not idempotency_key:
        raise ValueError("idempotency_key must be a non-empty str")
    if not isinstance(operation, str) or not operation:
        raise ValueError("operation must be a non-empty str")
    return "idem_" + canonical_sha256({"idempotency_key": idempotency_key})


def check_receipt_matches(
    stored_operation: object,
    stored_fingerprint: object,
    *,
    operation: str,
    request_fingerprint: str | None,
) -> None:
    """Refuse a stored receipt when an applicable operation or request fingerprint differs."""
    if operation != ANY_OPERATION and stored_operation != operation:
        raise IdempotencyConflict()
    if request_fingerprint is not None and stored_fingerprint != request_fingerprint:
        raise IdempotencyConflict()


def check_result_size(result: str) -> None:
    """Refuse a response too large to replay."""
    if len(result.encode("utf-8")) > MAX_IDEMPOTENCY_RESULT_BYTES:
        raise ValueError(RESULT_TOO_LARGE_MESSAGE)
