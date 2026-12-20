"""Wall-clock measurements for synchronous operations."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar


_T = TypeVar("_T")


@dataclass
class TimingStats:
    """Accumulated wall-clock latency for one wrapped operation.

    Cost is reported as latency + call count, NOT a modeled dollar figure: provider pricing
    lives outside this codebase and drifts, whereas wall time and call count are measured facts.
    ``calls`` counts invocations of the wrapped operation. Internal provider batches, retries,
    token usage and billing are not counted.
    """

    calls: int = 0
    total_ms: float = 0.0
    last_ms: float = 0.0

    def record(self, elapsed_ms: float) -> None:
        self.calls += 1
        self.total_ms += elapsed_ms
        self.last_ms = elapsed_ms

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.calls if self.calls else 0.0


def timed_call(stats: TimingStats, fn: Callable[[], _T]) -> _T:
    """Run ``fn()``, recording its wall time into ``stats``; returns the result unchanged.

    Records even when ``fn`` raises (the call still cost time), then lets the exception propagate.
    """
    t0 = time.perf_counter()
    try:
        return fn()
    finally:
        stats.record((time.perf_counter() - t0) * 1000.0)
