"""Logging and metrics — the difference between "it works" and "someone can operate it".

Every diagnostic in this library used to be a `print()` to stderr. That is unusable in a service:
it cannot be levelled, filtered, routed, correlated or turned off, and under systemd it lands in
a journal beside everything else. Worse, nothing was *counted*, so the questions an operator
actually asks — how often does it abstain? what fraction of hits are superseded? is p99 latency
drifting? — had no answer short of reading logs by hand.

Three deliberately small pieces:

- **`get_logger`** — a standard `logging.Logger` under the `recall` namespace. The library never
  configures handlers itself (that is the application's job, and a library that calls
  `basicConfig` hijacks the host's logging); `configure_logging` is opt-in for the CLI and the
  MCP server, and can emit JSON for log shipping.
- **`METRICS`** — an in-process counter/histogram registry with no dependencies. Not a
  replacement for Prometheus: it is the source those exporters read from, and it makes the
  numbers available in-process (the MCP server surfaces them) without forcing a scrape endpoint
  or a client library on someone who only wants a CLI.
- **`PerformanceTrace`** — request-local spans and database payload counters (statements,
  parameter, result and transferred bytes), bound to the current request with
  `performance_trace_scope` and read back with `current_performance_trace`.

Metrics are deliberately cheap and bounded: counters are ints, and each histogram keeps a capped
ring of recent samples so a long-running process cannot grow without limit.
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import TextIO
import logging
import math
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any

LOGGER_NAME = "recall"
#: Samples kept per histogram. Enough for a stable p99, small enough to be free.
HISTOGRAM_CAPACITY = 1024


def get_logger(name: str | None = None) -> logging.Logger:
    """A logger under the `recall` namespace. Handlers are the application's business."""
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


class _JsonFormatter(logging.Formatter):
    """One JSON object per line, with any structured fields passed via `extra=`."""

    _RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
        "message", "asctime", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


#: Fallback when `RECALL_LOG_LEVEL` is unset or unrecognised.
_DEFAULT_LEVEL = "INFO"
#: The formats `configure_logging` understands; anything else warns and renders as text.
_LOG_FORMATS = frozenset({"text", "json"})


_PERFORMANCE_SPANS = (
    "baseline_retrieval_ms",
    "graph_readiness_check_ms",
    "projection_load_ms",
    "adjacency_construction_ms",
    "query_embedding_ms",
    "candidate_fetch_ms",
    "cosine_rescoring_ms",
    "trust_reevaluation_ms",
    "planner_execution_ms",
    "total_server_ms",
)
_PERFORMANCE_COUNTERS = (
    "projection_cache_hits",
    "projection_cache_misses",
    "projection_single_flight_owners",
    "projection_single_flight_waiters",
    "adjacency_cache_hits",
    "adjacency_cache_misses",
    "candidate_count",
    "candidate_fetched_count",
    "candidate_payload_bytes",
    "candidate_scored_count",
    "trust_reevaluated_count",
    "planner_operation_count",
    "db_statement_count",
    "db_parameter_bytes",
    "db_result_bytes",
    "db_transferred_bytes",
)


def _payload_bytes(value: Any) -> int:
    """Count observable application payload bytes without serializing arbitrary objects."""
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, Mapping):
        return sum(_payload_bytes(key) + _payload_bytes(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return sum(_payload_bytes(item) for item in value)
    if isinstance(value, (int, float, datetime)):
        return 8
    # pgvector's parameter types, recognised by shape so this module stays free of pgvector. They
    # are the largest parameter of every vector query, so counting them as 0 hid most of it.
    # Sizes are pgvector's binary forms: 4 bytes a dimension, or 8 (index and value) an element.
    if callable(getattr(value, "indices", None)) and callable(getattr(value, "dimensions", None)):
        return 8 * len(value.indices())
    if callable(getattr(value, "to_list", None)) and callable(getattr(value, "dimensions", None)):
        return 4 * int(value.dimensions())
    nbytes = getattr(value, "nbytes", None)  # a numpy array passed straight through
    if isinstance(nbytes, int) and not isinstance(nbytes, bool):
        return nbytes
    return 0


class PerformanceTrace:
    """Mutable, request-local timing and accounting trace.

    Byte counts are application payload counts observed at the store boundary. Psycopg does not
    expose wire byte counts for every execution path, so callers must report that scope explicitly.
    """

    def __init__(self) -> None:
        self._spans = {name: 0.0 for name in _PERFORMANCE_SPANS}
        self._counters = {name: 0 for name in _PERFORMANCE_COUNTERS}
        self._values: dict[str, Any] = {
            "graph_readiness": "not_requested",
            "query_embedding_reused": False,
            "wire_bytes_available": False,
            "db_bytes_scope": "application_payload",
            "planner_budget_result": "not_run",
        }

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self._spans[name] = self._spans.get(name, 0.0) + (
                time.perf_counter() - started
            ) * 1000.0

    def add(self, name: str, value: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + value

    def set(self, name: str, value: Any) -> None:
        self._values[name] = value

    def set_span(self, name: str, value: float) -> None:
        self._spans[name] = float(value)

    def snapshot(self) -> dict[str, Any]:
        counters = dict(self._counters)
        counters["db_transferred_bytes"] = (
            counters.get("db_parameter_bytes", 0) + counters.get("db_result_bytes", 0)
        )
        return {
            "spans_ms": {key: round(value, 3) for key, value in self._spans.items()},
            "counters": counters,
            "values": dict(self._values),
        }


_ACTIVE_PERFORMANCE_TRACE: ContextVar[PerformanceTrace | None] = ContextVar(
    "recall_active_performance_trace", default=None
)


def current_performance_trace() -> PerformanceTrace | None:
    return _ACTIVE_PERFORMANCE_TRACE.get()


@contextmanager
def performance_trace_scope(trace: PerformanceTrace) -> Iterator[None]:
    token = _ACTIVE_PERFORMANCE_TRACE.set(trace)
    try:
        yield
    finally:
        _ACTIVE_PERFORMANCE_TRACE.reset(token)


def configure_logging(
    level: str | None = None, fmt: str | None = None, stream: TextIO | None = None
) -> None:
    """Attach ONE handler to the `recall` logger. Opt-in, for entry points only.

    Reads `RECALL_LOG_LEVEL` (default INFO) and `RECALL_LOG_FORMAT` (`text` or `json`).

    Writes to **stderr** by default and sets `propagate = False`. Both matter for the MCP server:
    stdout carries JSON-RPC, so a log line written there corrupts the protocol, and propagation
    would let a root handler installed by the host re-emit the same record onto stdout.
    """
    import sys

    logger = get_logger()
    # Stripped like every other RECALL_* read: an EnvironmentFile value with trailing whitespace
    # otherwise reads as an unknown format and falls back to text under a JSON collector. An
    # argument is stripped too, since a caller may pass a raw setting through it.
    level = (
        (level or "").strip() or os.environ.get("RECALL_LOG_LEVEL", "").strip() or "INFO"
    ).upper()
    fmt = ((fmt or "").strip() or os.environ.get("RECALL_LOG_FORMAT", "").strip() or "text").lower()
    for handler in list(logger.handlers):  # idempotent: re-configuring must not double-log
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(
        _JsonFormatter() if fmt == "json"
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False

    # Validate AFTER the handler is attached, and never let a bad value be fatal. `setLevel`
    # raises on an unknown name, and this is the first call an entry point makes — so a typo in
    # RECALL_LOG_LEVEL took down the whole process at the one moment nothing could report why.
    # Warning about an unrecognised format for the same reason: silently falling back to text on
    # a host whose collector expects JSON turns a typo into unparseable logs.
    if level not in logging.getLevelNamesMapping():
        logger.setLevel(_DEFAULT_LEVEL)
        logger.warning(
            "RECALL_LOG_LEVEL=%r is not a known level; falling back to %s", level, _DEFAULT_LEVEL
        )
    else:
        logger.setLevel(level)
    if fmt not in _LOG_FORMATS:
        logger.warning("RECALL_LOG_FORMAT=%r is not one of %s; using text",
                       fmt, sorted(_LOG_FORMATS))


class Metrics:
    """Thread-safe counters and histograms.

    Thread-safe because the MCP server runs tool bodies in a worker-thread pool, so every
    increment here is genuinely concurrent; `+=` on a dict entry is not atomic under a
    read-modify-write.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._histograms: dict[str, deque[float]] = {}
        #: Total observations per series, INCLUDING samples the ring has already evicted. The
        #: ring alone cannot tell "1024 calls" from "9000 calls, 7976 forgotten", so a mean over
        #: a silently truncated suffix would be a different statistic wearing the same name.
        self._histogram_totals: dict[str, int] = {}

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        inner = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{inner}}}"

    def increment(self, name: str, value: int = 1, **labels: str) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = self._key(name, labels)
        with self._lock:
            samples = self._histograms.get(key)
            if samples is None:
                samples = self._histograms[key] = deque(maxlen=HISTOGRAM_CAPACITY)
            samples.append(value)
            self._histogram_totals[key] = self._histogram_totals.get(key, 0) + 1

    def drain_histogram(self, name: str, **labels: str) -> tuple[list[float], int]:
        """Take and clear one series, as ``(retained_samples, total_observed)``.

        For a caller that measures one CONFIGURATION at a time against the process-wide
        ``METRICS``: without draining between configurations, series accumulate and the second
        configuration's statistics are computed over the first one's samples too.

        ``total_observed`` is returned separately, and is larger than ``len(samples)`` exactly
        when the ring evicted something. Callers must compare the two rather than assume they
        agree: a mean over the retained suffix is not a mean over the run, and reporting the
        truncated figure under the untruncated name is the whole failure this pair exists to
        make visible.
        """
        key = self._key(name, labels)
        with self._lock:
            samples = list(self._histograms.pop(key, ()))
            total = self._histogram_totals.pop(key, 0)
        return samples, total

    @contextmanager
    def timer(self, name: str, **labels: str) -> "Iterator[None]":
        """Record wall time in ms, INCLUDING when the body raises.

        A timer that only records on success hides exactly the slow path worth finding: the one
        that times out.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - start) * 1000.0, **labels)

    def snapshot(self) -> dict[str, Any]:
        """Current values: counters as ints, histograms summarised as count/p50/p95/p99.

        `count` is the RETAINED sample count and `observed` is every observation ever made, so
        `observed > count` means the ring evicted and the percentiles describe a suffix rather
        than the run. Both are reported because this is the operator-facing reader (the MCP
        server surfaces it): publishing the retained count alone under the name `count` is the
        same silent truncation `drain_histogram` returns its pair to expose, and a reader asking
        "is p99 drifting?" needs to know whether p99 covers the window they think it does.
        """
        with self._lock:
            counters = dict(self._counters)
            histograms = {k: tuple(v) for k, v in self._histograms.items()}
            totals = dict(self._histogram_totals)
        summary: dict[str, Any] = {}
        for key, retained in histograms.items():
            if not retained:
                continue
            samples = sorted(retained)
            observed = totals.get(key, len(samples))
            summary[key] = {
                "count": len(samples),
                "observed": observed,
                "truncated": observed > len(samples),
                "p50": _percentile(samples, 0.50),
                "p95": _percentile(samples, 0.95),
                "p99": _percentile(samples, 0.99),
            }
        return {"counters": counters, "histograms": summary}

    def reset(self) -> None:
        """Drop all state. For tests — a process should not need this."""
        with self._lock:
            self._counters.clear()
            self._histograms.clear()
            self._histogram_totals.clear()


def percentile(sorted_samples: list[float], q: float, *, ndigits: int | None = 3) -> float:
    """Nearest-rank percentile: the smallest sample with at least `q` of the data at or below it.

    The index is `ceil(q*n) - 1`, NOT `int(q*n)`. `int(q*n)` IS the 1-based nearest rank, so
    using it as a 0-based index reports the next sample up — one whole rank too high, every
    time. On 100 samples that returns the maximum for p99 and the 96th value for p95, which
    reads as a worse tail than the data contains and makes p99 indistinguishable from max.

    `ndigits=None` returns the selected sample unrounded. A caller that rounds again for
    publication needs that: rounding twice is not rounding once (`round(round(1402.6496, 3), 1)`
    is 1402.7, `round(1402.6496, 1)` is 1402.6), so a publisher that quantises to 0.1 ms and
    reads through the 3-dp default disagrees with its own stated precision on about one value in
    two hundred. Rounding is a presentation concern and belongs at exactly one edge of the chain.
    The 3-dp default is kept because `Metrics.snapshot` and `recall.eval.scale` publish it.
    """
    if not sorted_samples:
        return float("nan")
    n = len(sorted_samples)
    idx = min(n - 1, max(0, math.ceil(q * n) - 1))
    value = sorted_samples[idx]
    return value if ndigits is None else round(value, ndigits)


#: Was private until the off-by-one fix made it worth sharing with `recall.eval.scale`, which
#: carried a second copy of the same formula and therefore the same defect.
_percentile = percentile


#: Process-wide registry. A module-level singleton because the alternative — threading a registry
#: through every constructor — is the reason libraries end up with no metrics at all.
METRICS = Metrics()
