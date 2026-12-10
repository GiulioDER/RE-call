from __future__ import annotations

import pytest

from recall.ops.db_retry import run_read, run_write


class OperationalError(Exception):
    pass


def test_read_retries_transient_failover() -> None:
    calls = 0

    def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise OperationalError("failover")
        return "ok"

    assert run_read(operation, backoff_seconds=0) == "ok"
    assert calls == 3


def test_write_refuses_retry_without_idempotency() -> None:
    with pytest.raises(ValueError):
        run_write(lambda: "never", idempotency_key=None, backoff_seconds=0)


@pytest.mark.parametrize(
    "backoff_seconds",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
@pytest.mark.parametrize("attempts", [1, 3])
@pytest.mark.parametrize("write", [False, True], ids=["read", "write"])
def test_retry_refuses_nonfinite_backoff_before_running_operation(
    backoff_seconds: float, attempts: int, write: bool,
) -> None:
    """Cites red_proofs.toml#db-retry-rejects-nonfinite-backoff."""
    calls = 0

    def operation() -> str:
        nonlocal calls
        calls += 1
        return "unexpected"

    with pytest.raises(ValueError, match="backoff_seconds"):
        if write:
            run_write(operation, idempotency_key="key", attempts=attempts, backoff_seconds=backoff_seconds)
        else:
            run_read(operation, attempts=attempts, backoff_seconds=backoff_seconds)
    assert calls == 0
