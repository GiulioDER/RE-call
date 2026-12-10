"""Characterisation of `RedisRateLimiter.check`, pinned before it was split into steps.

Each test drives one branch no other test reached with a scripted Redis double, and asserts the
literal outcome observed on the unsplit method: the Redis commands sent, the exception and its
message, and the limiter metrics recorded.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from recall_mcp.limits import (
    IdempotencyReplay,
    Rate,
    RateLimited,
    RateLimiterUnavailable,
    RedisRateLimiter,
)


class NoScriptError(Exception):
    """Named as redis-py names the error for a script the server no longer holds."""


class _Redis:
    def __init__(self, results: list[Any], stored: list[Any] | None = None) -> None:
        self.results = list(results)
        self.stored = stored
        self.calls: list[str] = []

    async def script_load(self, _script: str) -> str:
        self.calls.append("script_load")
        return "sha"

    async def evalsha(self, _sha: str, _keys: int, *_args: object) -> list[int]:
        self.calls.append("evalsha")
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def mget(self, _keys: list[str]) -> list[Any]:
        self.calls.append("mget")
        return list(self.stored or [None, None])


class _Broken:
    async def script_load(self, _script: str) -> str:
        raise OSError("redis unavailable")


def _limiter(client: Any, **kwargs: Any) -> tuple[RedisRateLimiter, list[tuple[str, dict[str, object]]]]:
    limiter = RedisRateLimiter(
        "redis://unused", {"write": Rate(4, 1), "read": Rate(4, 1)}, redis_client=client, **kwargs
    )
    recorded: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **labels: object) -> None:
        labels.pop("value", None)
        recorded.append((name, labels))

    limiter._metric = record  # type: ignore[method-assign]  # records metrics instead of exporting them
    return limiter, recorded


def _outcome(limiter: RedisRateLimiter, *args: Any, **kwargs: Any) -> str:
    try:
        asyncio.run(limiter.check(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001 (the test reports whichever exception the check raised)
        return f"{type(exc).__name__}: {exc}"
    return "admitted"


def test_unlimited_budget_and_free_request_never_reach_redis() -> None:
    """A budget with no rate and a zero cost return before any Redis command or metric.

    red_proofs.toml#redis-check-free-request-reaches-redis
    """
    limiter, recorded = _limiter(_Broken())
    assert _outcome(limiter, "tenant", "admin") == "admitted"
    assert _outcome(limiter, "tenant", "write", 0) == "admitted"
    assert recorded == []


def test_a_forgotten_script_is_loaded_again_once() -> None:
    """NoScriptError reloads the script and repeats the reservation.

    red_proofs.toml#redis-check-forgotten-script-is-fatal
    """
    client = _Redis([NoScriptError("NOSCRIPT"), [1, 0, 0]])
    limiter, recorded = _limiter(client)
    assert _outcome(limiter, "tenant", "write") == "admitted"
    assert client.calls == ["script_load", "evalsha", "script_load", "evalsha"]
    assert recorded == [
        ("limiter_requests", {"budget": "write", "result": "reserved"}),
        ("limiter_latency_ms", {"budget": "write"}),
    ]


def test_used_key_with_unreadable_reservation_replays_the_stored_result() -> None:
    """Reservation metadata that is not JSON is ignored, and the stored result replays.

    red_proofs.toml#redis-check-unreadable-reservation-conflicts
    """
    envelope = json.dumps(
        {"_recall_idempotency_result": 1, "request_fingerprint": "fp", "result": "done"}
    ).encode()
    client = _Redis([[0, 0, 2]], stored=[b"not json", envelope])
    limiter, recorded = _limiter(client)
    try:
        asyncio.run(
            limiter.check(
                "tenant",
                "write",
                idempotency_key="request-1",
                idempotency_operation="recall_index",
                idempotency_fingerprint="fp",
            )
        )
    except Exception as exc:  # noqa: BLE001 (the replay is asserted below, any other outcome fails)
        outcome: object = exc
    else:
        outcome = "admitted"
    assert isinstance(outcome, IdempotencyReplay), outcome
    assert outcome.result == "done"
    assert client.calls == ["script_load", "evalsha", "mget"]
    assert recorded == [("limiter_latency_ms", {"budget": "write"})]


def test_used_reservation_without_a_key_is_refused_with_no_delay() -> None:
    """A duplicate reported for a request without an idempotency key is a permanent refusal.

    red_proofs.toml#redis-check-keyless-duplicate-delay
    """
    limiter, _recorded = _limiter(_Redis([[0, 0, 2]]))
    try:
        asyncio.run(limiter.check("tenant", "write"))
    except RateLimited as exc:
        assert str(exc) == (
            "idempotency key for 'write' was already used; replay the original result "
            "instead of executing the mutation again"
        )
        assert exc.retry_after_seconds == 0.0
    else:
        pytest.fail("a keyless duplicate was admitted")


def test_negative_wait_is_the_permanent_oversized_refusal() -> None:
    """An old script's -1 wait is reported as the oversized cost refusal, with no retry delay.

    red_proofs.toml#redis-check-negative-wait-retries
    """
    limiter, recorded = _limiter(_Redis([[0, -1, 0]]))
    try:
        asyncio.run(limiter.check("tenant", "write", 3))
    except RateLimited as exc:
        assert str(exc) == (
            "request costs 3 but the budget holds at most 4; it can never succeed; raise the limit"
        )
        assert exc.retry_after_seconds == 0.0
    else:
        pytest.fail("a negative wait was admitted")
    assert recorded == [("limiter_latency_ms", {"budget": "write"})]


def test_admitted_replay_is_counted_as_idempotent_replay() -> None:
    """An admitted reservation that Redis marks as a duplicate is counted as a replay.

    red_proofs.toml#redis-check-replay-counted-as-reserved
    """
    limiter, recorded = _limiter(_Redis([[1, 0, 1]]))
    assert _outcome(limiter, "tenant", "write", idempotency_key="request-1") == "admitted"
    assert recorded[0] == ("limiter_requests", {"budget": "write", "result": "idempotent_replay"})


def test_unavailable_redis_falls_back_for_a_read_until_the_fallback_is_spent() -> None:
    """A read falls back to the bounded local budget, then is refused once it is spent.

    red_proofs.toml#redis-check-fallback-never-spent
    """
    limiter, recorded = _limiter(_Broken(), fallback_read_budget=1)
    assert _outcome(limiter, "tenant", "read", read_only=True) == "admitted"
    assert _outcome(limiter, "tenant", "read", read_only=True) == (
        "RateLimiterUnavailable: centralized rate limiter is unavailable and the bounded read "
        "fallback is exhausted"
    )
    assert [name for name, _labels in recorded] == [
        "limiter_errors",
        "limiter_fallback",
        "limiter_latency_ms",
        "limiter_errors",
        "limiter_refused",
        "limiter_latency_ms",
    ]
    assert recorded[4] == ("limiter_refused", {"budget": "read", "result": "fallback_exhausted"})


def test_unavailable_redis_refuses_a_mutation_naming_the_error_type() -> None:
    """A mutation never falls back: it is refused, naming only the error's type.

    red_proofs.toml#redis-check-mutation-falls-back
    """
    limiter, _recorded = _limiter(_Broken(), fallback_read_budget=1)
    try:
        asyncio.run(limiter.check("tenant", "write"))
    except RateLimiterUnavailable as exc:
        assert str(exc) == "centralized rate limiter is unavailable (OSError)"
        assert exc.retry_after_seconds == 1.0
    else:
        pytest.fail("a mutation was admitted without the centralized limiter")
