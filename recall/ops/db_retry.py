"""Bounded retry helpers for Aurora failover without replaying unsafe writes.

These are opt-in helpers for callers that wrap their own reads or idempotent writes. Nothing in
the server or the stores calls them, so the serving path does not retry on failover.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from math import inf
from typing import TypeVar

from recall.observability import METRICS, get_logger

_log = get_logger("ops.db_retry")
_T = TypeVar("_T")


def _is_transient(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in {
        "OperationalError",
        "InterfaceError",
        "AdminShutdown",
        "ConnectionFailure",
        "SerializationFailure",
        "DeadlockDetected",
        "ReadOnlySqlTransaction",
    }


def run_read(operation: Callable[[], _T], *, attempts: int = 3, backoff_seconds: float = 0.1) -> _T:
    """Retry only a caller supplied read operation after a transient connection failure."""
    if attempts < 1 or not 0 <= backoff_seconds < inf:
        raise ValueError("attempts must be positive and backoff_seconds must be finite and nonnegative")
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:  # BROAD-CATCH: error-translation
            if not _is_transient(exc) or attempt + 1 >= attempts:
                raise
            METRICS.increment("recall_db_retry_total", operation="read")
            _log.warning("retrying transient read failure", extra={"error_type": type(exc).__name__})
            time.sleep(backoff_seconds * (2**attempt))
    raise AssertionError("unreachable")


def run_write(
    operation: Callable[[], _T],
    *,
    idempotency_key: str | None,
    attempts: int = 2,
    backoff_seconds: float = 0.1,
) -> _T:
    """Retry a write whose caller implements durable idempotency.

    Bind the key in the operation itself before calling this wrapper. A nonempty
    key asserts that replay is safe after an uncertain result.
    """
    if not idempotency_key:
        raise ValueError("idempotency_key is required before retrying a write")
    return run_read(operation, attempts=attempts, backoff_seconds=backoff_seconds)
