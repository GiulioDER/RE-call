"""Bounded rank based retrieval across physically isolated specialist tenants.

Federation is a logical request plan. Each leg remains responsible for its own store, embedding
profile, generation, calibration, and trust evaluation. This module only combines independently
ranked, trusted candidates; it never compares cosine values from different tenants.

The route planner is intentionally an adapter supplied by the caller. Workstream 1 can provide
that adapter without moving routing policy into this module or changing the single tenant control
path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
import hashlib
import os
from threading import BoundedSemaphore
import time
from typing import Literal

from recall.errors import RecallError
from recall.observability import METRICS
from recall.trust import is_trusted
from recall.types import TrustedHit, TrustedResult


FederationMode = Literal["off", "shadow", "active"]
InvalidLegPolicy = Literal["omit", "fail_closed"]
RetrieveLeg = Callable[[str, int], TrustedResult]

MAX_FEDERATION_LEGS = 8
MAX_FEDERATION_CONCURRENCY = 8
MAX_FEDERATION_CANDIDATE_K = 50
MAX_FEDERATION_RESULT_K = 50
MAX_FEDERATION_RRF_K = 1_000_000
MAX_FEDERATION_LATENCY_BUDGET_MS = 120_000
#: Every federation leg runs on this one process-wide pool. A leg that overruns its latency budget
#: cannot be interrupted once it is running, so a pool per request left one more runaway thread
#: (holding its admission slot and connection) behind on every request to a slow tenant. Here the
#: runaway work is capped at the pool size, and a leg still queued when its budget expires is
#: cancelled before it starts. A leg already running still holds its slot until it finishes.
FEDERATION_LEG_WORKERS = 2 * MAX_FEDERATION_CONCURRENCY
_LEG_EXECUTOR = ThreadPoolExecutor(
    max_workers=FEDERATION_LEG_WORKERS, thread_name_prefix="recall-federation-leg"
)
_LEG_WORK_SLOTS = BoundedSemaphore(FEDERATION_LEG_WORKERS)


class FederationConfigurationError(ValueError, RecallError):
    """Raised when a federation request would exceed a configured safety bound."""


class FederationLegRejected(RuntimeError, RecallError):
    """Raised when the explicit fail closed policy rejects a tenant leg."""


@dataclass(frozen=True)
class FederationConfig:
    """Bound the work and define how a federation result may be served.

    ``off`` executes only the first leg, preserving the single tenant control path. ``shadow``
    executes the bounded plan and returns diagnostics while callers continue serving control
    results. ``active`` permits callers to serve the merged candidates.
    """

    mode: FederationMode = "off"
    max_legs: int = 2
    max_concurrency: int = 2
    candidate_k: int = 20
    result_k: int = 5
    primary_prefix: int = 3
    rescue_slots: int = 1
    rrf_k: int = 60
    invalid_leg_policy: InvalidLegPolicy = "omit"

    def __post_init__(self) -> None:
        if self.mode not in {"off", "shadow", "active"}:
            raise FederationConfigurationError("mode must be off, shadow, or active")
        for name in (
            "max_legs",
            "max_concurrency",
            "candidate_k",
            "result_k",
            "primary_prefix",
        ):
            if getattr(self, name) < 1:
                raise FederationConfigurationError(f"{name} must be >= 1")
        if self.max_concurrency > self.max_legs:
            raise FederationConfigurationError("max_concurrency must be <= max_legs")
        for name, maximum in (
            ("max_legs", MAX_FEDERATION_LEGS),
            ("max_concurrency", MAX_FEDERATION_CONCURRENCY),
            ("candidate_k", MAX_FEDERATION_CANDIDATE_K),
            ("result_k", MAX_FEDERATION_RESULT_K),
            ("primary_prefix", MAX_FEDERATION_RESULT_K),
            ("rrf_k", MAX_FEDERATION_RRF_K),
        ):
            if getattr(self, name) > maximum:
                raise FederationConfigurationError(f"{name} must be <= {maximum}")
        if self.rrf_k < 0:
            raise FederationConfigurationError("rrf_k must be >= 0")
        if self.rescue_slots < 0:
            raise FederationConfigurationError("rescue_slots must be >= 0")
        if self.rescue_slots > self.result_k:
            raise FederationConfigurationError("rescue_slots must be <= result_k")
        if self.primary_prefix + self.rescue_slots > self.result_k:
            raise FederationConfigurationError(
                "primary_prefix plus rescue_slots must be <= result_k"
            )
        if self.invalid_leg_policy not in {"omit", "fail_closed"}:
            raise FederationConfigurationError(
                "invalid_leg_policy must be omit or fail_closed"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "FederationConfig":
        """Resolve the opt in configuration without selecting tenants.

        Tenant selection remains the route planner's responsibility. Invalid values refuse
        startup or request construction instead of silently widening the fanout.
        """

        values = os.environ if env is None else env

        def integer(name: str, default: int, *, minimum: int = 0) -> int:
            raw = values.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                value = int(raw)
            except ValueError as exc:
                raise FederationConfigurationError(f"{name} must be an integer") from exc
            if value < minimum:
                raise FederationConfigurationError(f"{name} must be >= {minimum}")
            return value

        # The field defaults are the single source; the environment schema reads them too.
        defaults = cls()
        mode = values.get("RECALL_FEDERATION_MODE", defaults.mode).strip().lower()
        return cls(
            mode=mode,  # type: ignore[arg-type]
            max_legs=integer("RECALL_FEDERATION_MAX_LEGS", defaults.max_legs, minimum=1),
            max_concurrency=integer(
                "RECALL_FEDERATION_MAX_CONCURRENCY", defaults.max_concurrency, minimum=1
            ),
            candidate_k=integer("RECALL_FEDERATION_CANDIDATE_K", defaults.candidate_k, minimum=1),
            result_k=integer("RECALL_FEDERATION_RESULT_K", defaults.result_k, minimum=1),
            primary_prefix=integer(
                "RECALL_FEDERATION_PRIMARY_PREFIX", defaults.primary_prefix, minimum=1
            ),
            rescue_slots=integer("RECALL_FEDERATION_RESCUE_SLOTS", defaults.rescue_slots),
            rrf_k=integer("RECALL_FEDERATION_RRF_K", defaults.rrf_k),
            invalid_leg_policy=values.get(  # type: ignore[arg-type]
                "RECALL_FEDERATION_INVALID_LEG", defaults.invalid_leg_policy
            ).strip().lower(),
        )


@dataclass(frozen=True)
class FederationLeg:
    """One independently routed tenant retrieval operation.

    The first leg supplied to :func:`federate` is the primary control leg. The callback must
    return a ``TrustedResult`` produced by that tenant's own calibrated trust path.
    """

    tenant_id: str
    generation_id: str
    embedding_profile: str
    calibration_id: str | None
    calibration_status: str
    route: str
    retrieve: RetrieveLeg
    candidate_k: int | None = None
    pipeline_fingerprint: str | None = None
    corpus_fingerprint: str | None = None
    query_set_digest: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "tenant_id",
            "generation_id",
            "embedding_profile",
            "calibration_status",
            "route",
        ):
            if not getattr(self, name).strip():
                raise FederationConfigurationError(f"{name} must be non empty")
        if not callable(self.retrieve):
            raise FederationConfigurationError("retrieve must be callable")
        if self.candidate_k is not None and not 1 <= self.candidate_k <= MAX_FEDERATION_CANDIDATE_K:
            raise FederationConfigurationError(
                f"candidate_k must be between 1 and {MAX_FEDERATION_CANDIDATE_K}"
            )


@dataclass(frozen=True)
class FederatedCandidate:
    """A merged item with its complete tenant and rank lineage."""

    hit: TrustedHit
    tenant_id: str
    generation_id: str
    embedding_profile: str
    calibration_id: str
    calibration_status: str
    route: str
    leg_rank: int
    fused_rank: int
    fused_score: float
    pipeline_fingerprint: str | None = None
    corpus_fingerprint: str | None = None
    query_set_digest: str | None = None

    def lineage(self) -> dict[str, object]:
        """Return safe additive metadata for API and diagnostic adapters."""

        return {
            "tenant": self.tenant_id,
            "generation": self.generation_id,
            "embedding_profile": self.embedding_profile,
            "calibration": self.calibration_id,
            "calibration_status": self.calibration_status,
            "route": self.route,
            "leg_rank": self.leg_rank,
            "fused_rank": self.fused_rank,
            "fused_score": self.fused_score,
            "pipeline_fingerprint": self.pipeline_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "query_set_digest": self.query_set_digest,
        }


@dataclass(frozen=True)
class FederationLegDiagnostics:
    tenant_id: str
    route: str
    embedding_profile: str
    generation_id: str
    candidate_count: int
    trusted_candidate_count: int
    rejected_candidate_count: int
    latency_ms: float
    accepted: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class FederationDiagnostics:
    mode: FederationMode
    fanout_count: int
    executed_leg_count: int
    candidate_count: int
    fused_candidate_count: int
    primary_prefix_count: int
    rescue_count: int
    rejected_leg_count: int
    rejected_candidate_count: int
    latency_ms: float
    max_concurrency: int
    legs: tuple[FederationLegDiagnostics, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FederationResult:
    """The bounded merge and its operator facing diagnostics.

    ``served`` is the control safe projection. A caller must check ``active`` before replacing
    its control result with it. In shadow mode the merge is computed, but ``active`` is false.
    """

    candidates: tuple[FederatedCandidate, ...]
    served: tuple[FederatedCandidate, ...]
    diagnostics: FederationDiagnostics
    active: bool


def _rrf(
    rankings: Sequence[Sequence[tuple[str, str]]], constant: int
) -> dict[tuple[str, str], float]:
    """Fuse independent best first ID rankings, never candidate scores."""

    scores: dict[tuple[str, str], float] = {}
    for ranking in rankings:
        for rank, candidate_id in enumerate(ranking, start=1):
            scores[candidate_id] = scores.get(candidate_id, 0.0) + 1.0 / (constant + rank)
    return scores


def _candidate_keys(hit: TrustedHit) -> tuple[str, tuple[str, str]]:
    """Return an ID key and a content key for cross tenant novelty checks."""

    digest = hashlib.sha256(hit.chunk.text.encode("utf-8")).hexdigest()
    return hit.chunk.id, (hit.chunk.source, digest)


def _leg_rejection(leg: FederationLeg, result: TrustedResult) -> str | None:
    """Check the result of one leg before it can contribute to the logical corpus."""

    if result.tenant_id != leg.tenant_id:
        return "tenant_lineage_mismatch"
    if result.generation_id != leg.generation_id:
        return "generation_lineage_mismatch"
    profile = result.diagnostics.embedding_profile
    if profile != leg.embedding_profile:
        return "embedding_lineage_mismatch"
    if result.trust_state != "trusted":
        return "trust_not_certified"
    if not result.calibrated:
        return "calibration_not_certified"
    if result.calibration_id != leg.calibration_id:
        return "calibration_lineage_mismatch"
    if result.calibration_status != leg.calibration_status:
        return "calibration_status_mismatch"
    if result.gap_warning:
        return "tenant_gap_warning"
    return None


def _run_leg(leg: FederationLeg, query: str, candidate_k: int) -> tuple[TrustedResult, float]:
    started = time.perf_counter()
    result = leg.retrieve(query, leg.candidate_k or candidate_k)
    return result, (time.perf_counter() - started) * 1000.0


def _submit_leg(
    leg: FederationLeg, query: str, candidate_k: int, deadline: float | None, *, wait_for_slot: bool,
) -> Future[tuple[TrustedResult, float]] | None:
    """Reserve a worker slot until the submitted item has retired, even if its caller cancels."""
    slots = _LEG_WORK_SLOTS
    remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
    acquired = slots.acquire(timeout=remaining) if wait_for_slot else slots.acquire(blocking=False)
    if not acquired:
        return None
    if deadline is not None and time.perf_counter() >= deadline:
        slots.release()
        return None

    result: Future[tuple[TrustedResult, float]] = Future()

    def run() -> None:
        try:
            if result.set_running_or_notify_cancel():
                try:
                    outcome = _run_leg(leg, query, candidate_k)
                except BaseException as exc:
                    result.set_exception(exc)
                else:
                    result.set_result(outcome)
        finally:
            slots.release()

    submitted = False
    try:
        _LEG_EXECUTOR.submit(run)
        submitted = True
    finally:
        if not submitted:
            slots.release()
    return result


def _leg_failed(leg: FederationLeg, exc: Exception, settings: FederationConfig) -> None:
    """Apply the invalid leg policy to a leg that raised: omit it, or fail the request closed."""
    if settings.invalid_leg_policy == "fail_closed":
        raise FederationLegRejected(
            f"tenant leg {leg.tenant_id!r} failed: {type(exc).__name__}"
        ) from exc


def _check_request(
    selected: tuple[FederationLeg, ...],
    settings: FederationConfig,
    latency_budget_ms: int | None,
) -> None:
    """Refuse a request whose latency budget or fanout is outside the configured bounds."""

    if latency_budget_ms is not None and not 1 <= latency_budget_ms <= MAX_FEDERATION_LATENCY_BUDGET_MS:
        raise FederationConfigurationError(
            f"latency_budget_ms must be between 1 and {MAX_FEDERATION_LATENCY_BUDGET_MS}"
        )
    if not selected:
        raise FederationConfigurationError("at least one federation leg is required")
    if len(selected) > settings.max_legs:
        raise FederationConfigurationError(
            f"federation selected {len(selected)} legs, over max_legs={settings.max_legs}"
        )


#: Each executed leg's result and latency by leg index, and the indexes that ran out of budget.
_LegOutcomes = tuple[dict[int, tuple[TrustedResult, float]], set[int]]


def _run_only_leg_within(
    leg: FederationLeg, query: str, settings: FederationConfig, latency_budget_ms: int
) -> _LegOutcomes:
    """Run a single leg on the shared pool and stop waiting for it when the budget expires."""

    results: dict[int, tuple[TrustedResult, float]] = {}
    timed_out: set[int] = set()
    deadline = time.perf_counter() + latency_budget_ms / 1000.0
    future = _submit_leg(leg, query, settings.candidate_k, deadline, wait_for_slot=True)
    if future is None:
        return results, {0}
    try:
        done, _ = wait((future,), timeout=max(0.0, deadline - time.perf_counter()))
        if future in done:
            try:
                results[0] = future.result()
            except Exception as exc:  # BROAD-CATCH: fail-open
                _leg_failed(leg, exc, settings)
        else:
            timed_out = {0}
    finally:
        future.cancel()
    return results, timed_out


def _run_only_leg(leg: FederationLeg, query: str, settings: FederationConfig) -> _LegOutcomes:
    """Run a single leg with no budget on the calling thread."""

    results: dict[int, tuple[TrustedResult, float]] = {}
    try:
        results[0] = _run_leg(leg, query, settings.candidate_k)
    except Exception as exc:  # BROAD-CATCH: fail-open
        _leg_failed(leg, exc, settings)
    return results, set()


def _run_legs_concurrently(
    legs: tuple[FederationLeg, ...],
    query: str,
    settings: FederationConfig,
    latency_budget_ms: int | None,
    started: float,
) -> _LegOutcomes:
    """Run several legs on the shared pool, at most ``max_concurrency`` at a time."""

    results: dict[int, tuple[TrustedResult, float]] = {}
    timed_out: set[int] = set()
    # Legs are handed to the shared pool from this thread, at most max_concurrency at a
    # time, so a leg that has not started is never submitted and can never run after the
    # request has returned. Only legs already running can outlive the budget.
    waiting = list(enumerate(legs))
    running: dict[Future[tuple[TrustedResult, float]], int] = {}
    deadline = None if latency_budget_ms is None else started + latency_budget_ms / 1000.0

    def submit_ready() -> None:
        if deadline is not None and time.perf_counter() >= deadline:
            return
        while waiting and len(running) < settings.max_concurrency:
            index, leg = waiting[0]
            future = _submit_leg(leg, query, settings.candidate_k, deadline, wait_for_slot=not running)
            if future is None:
                return
            waiting.pop(0)
            running[future] = index

    try:
        submit_ready()
        while running:
            timeout = None if deadline is None else max(0.0, deadline - time.perf_counter())
            done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                timed_out = set(running.values()) | {index for index, _ in waiting}
                break
            for future in done:
                index = running.pop(future)
                try:
                    results[index] = future.result()
                except Exception as exc:  # BROAD-CATCH: fail-open
                    _leg_failed(legs[index], exc, settings)
            submit_ready()
        # A leg still waiting here was never submitted because the budget had passed.
        timed_out |= {index for index, _ in waiting}
    finally:
        # A future that is still running keeps its pool worker until it returns, which is
        # what bounds the runaway work; cancel() is a no-op on it and on a finished one.
        for future in running:
            future.cancel()
    return results, timed_out


def _execute_legs(
    legs: tuple[FederationLeg, ...],
    query: str,
    settings: FederationConfig,
    latency_budget_ms: int | None,
    started: float,
) -> _LegOutcomes:
    """Run the effective legs on the single leg path or the concurrent one."""

    if len(legs) == 1 and latency_budget_ms is not None:
        return _run_only_leg_within(legs[0], query, settings, latency_budget_ms)
    if len(legs) == 1:
        return _run_only_leg(legs[0], query, settings)
    return _run_legs_concurrently(legs, query, settings, latency_budget_ms, started)


@dataclass
class _Screening:
    """The trusted hits of each accepted leg, and the diagnostics of every effective leg."""

    leg_diagnostics: list[FederationLegDiagnostics] = field(default_factory=list)
    valid_hits: dict[int, list[TrustedHit]] = field(default_factory=dict)
    rejected_legs: int = 0
    rejected_candidates: int = 0


def _unanswered_leg(
    leg: FederationLeg, index: int, timed_out: set[int], settings: FederationConfig
) -> FederationLegDiagnostics:
    """Describe a leg that produced no result, or fail the request closed on it."""

    if settings.invalid_leg_policy == "fail_closed":
        timeout_reason = "latency_budget_exceeded" if index in timed_out else "leg_failed"
        raise FederationLegRejected(
            f"tenant leg {leg.tenant_id!r} rejected: {timeout_reason}"
        )
    return FederationLegDiagnostics(
        tenant_id=leg.tenant_id,
        route=leg.route,
        embedding_profile=leg.embedding_profile,
        generation_id=leg.generation_id,
        candidate_count=0,
        trusted_candidate_count=0,
        rejected_candidate_count=0,
        latency_ms=0.0,
        accepted=False,
        rejection_reason=(
            "latency_budget_exceeded" if index in timed_out else "leg_failed"
        ),
    )


def _screen_answered_leg(
    screening: _Screening,
    index: int,
    leg: FederationLeg,
    result: TrustedResult,
    latency: float,
    settings: FederationConfig,
) -> None:
    """Admit a leg's trusted hits to the merge, or record why the whole leg is rejected."""

    request_k = leg.candidate_k or settings.candidate_k
    if len(result.hits) > request_k:
        result = replace(result, hits=result.hits[:request_k])
    reason = _leg_rejection(leg, result)
    trusted_hits = [hit for hit in result.hits if is_trusted(hit)]
    rejected_count = len(result.hits) - len(trusted_hits)
    if reason is not None:
        screening.rejected_legs += 1
        rejected_count = len(result.hits)
        trusted_hits = []
    else:
        screening.valid_hits[index] = trusted_hits
    screening.rejected_candidates += rejected_count
    screening.leg_diagnostics.append(
        FederationLegDiagnostics(
            tenant_id=leg.tenant_id,
            route=leg.route,
            embedding_profile=leg.embedding_profile,
            generation_id=leg.generation_id,
            candidate_count=len(result.hits),
            trusted_candidate_count=len(trusted_hits),
            rejected_candidate_count=rejected_count,
            latency_ms=round(latency, 3),
            accepted=reason is None,
            rejection_reason=reason,
        )
    )
    if settings.invalid_leg_policy == "fail_closed" and reason is not None:
        raise FederationLegRejected(
            f"tenant leg {leg.tenant_id!r} rejected: {reason}"
        )


def _screen_legs(
    legs: tuple[FederationLeg, ...],
    results: Mapping[int, tuple[TrustedResult, float]],
    timed_out: set[int],
    settings: FederationConfig,
) -> _Screening:
    """Apply the invalid leg policy to every effective leg, in leg order."""

    screening = _Screening()
    for index, leg in enumerate(legs):
        result_and_latency = results.get(index)
        if result_and_latency is None:
            screening.rejected_legs += 1
            screening.leg_diagnostics.append(_unanswered_leg(leg, index, timed_out, settings))
            continue
        result, latency = result_and_latency
        _screen_answered_leg(screening, index, leg, result, latency, settings)
    return screening


def _fuse(
    legs: tuple[FederationLeg, ...], valid_hits: Mapping[int, list[TrustedHit]], rrf_k: int
) -> tuple[dict[tuple[str, str], float], list[tuple[str, str]]]:
    """Fuse the accepted legs' rankings, and order the fused candidates best first."""

    all_rankings: list[list[tuple[str, str]]] = []
    for index in sorted(valid_hits):
        tenant_id = legs[index].tenant_id
        all_rankings.append([(tenant_id, hit.chunk.id) for hit in valid_hits[index]])
    fused_scores = _rrf(all_rankings, rrf_k)
    fused_order = sorted(
        fused_scores,
        key=lambda candidate_id: (-fused_scores[candidate_id], candidate_id),
    )
    return fused_scores, fused_order


def _leg_candidate(
    leg: FederationLeg,
    hit: TrustedHit,
    leg_rank: int,
    id_key: str,
    fused_scores: Mapping[tuple[str, str], float],
    fused_rank: Mapping[tuple[str, str], int],
) -> FederatedCandidate:
    """Carry one accepted hit with its leg's complete lineage and its fused rank."""

    fused_key = (leg.tenant_id, id_key)
    return FederatedCandidate(
        hit=hit,
        tenant_id=leg.tenant_id,
        generation_id=leg.generation_id,
        embedding_profile=leg.embedding_profile,
        calibration_id=leg.calibration_id or "",
        calibration_status=leg.calibration_status,
        route=leg.route,
        leg_rank=leg_rank,
        fused_rank=fused_rank[fused_key],
        fused_score=fused_scores[fused_key],
        pipeline_fingerprint=leg.pipeline_fingerprint,
        corpus_fingerprint=leg.corpus_fingerprint,
        query_set_digest=leg.query_set_digest,
    )


@dataclass(frozen=True)
class _Merge:
    """Every merged candidate, the primary leg's in its own order, and the novel secondaries."""

    by_key: dict[tuple[str, tuple[str, str]], FederatedCandidate]
    primary_candidates: list[FederatedCandidate]
    secondary_candidates: list[FederatedCandidate]
    fused_count: int


def _rescue_order(candidate: FederatedCandidate) -> tuple[int, int, str, str]:
    return candidate.fused_rank, candidate.leg_rank, candidate.tenant_id, candidate.hit.chunk.id


def _merge_by_rank(
    legs: tuple[FederationLeg, ...],
    valid_hits: Mapping[int, list[TrustedHit]],
    settings: FederationConfig,
) -> _Merge:
    """Merge the accepted legs by fused rank, keeping only secondaries novel to the primary."""

    fused_scores, fused_order = _fuse(legs, valid_hits, settings.rrf_k)
    fused_rank = {candidate_id: rank for rank, candidate_id in enumerate(fused_order, start=1)}

    by_key: dict[tuple[str, tuple[str, str]], FederatedCandidate] = {}
    primary_by_key: dict[tuple[str, tuple[str, str]], FederatedCandidate] = {}
    primary_keys: list[tuple[str, tuple[str, str]]] = []
    primary_content: set[tuple[str, str]] = set()
    secondary_by_key: dict[tuple[str, str, str], FederatedCandidate] = {}
    for index in sorted(valid_hits):
        leg = legs[index]
        for leg_rank, hit in enumerate(valid_hits[index], start=1):
            id_key, content_key = _candidate_keys(hit)
            candidate = _leg_candidate(
                leg, hit, leg_rank, id_key, fused_scores, fused_rank
            )
            key = (id_key, content_key)
            previous = by_key.get(key)
            if previous is None or (candidate.fused_rank, candidate.tenant_id) < (
                previous.fused_rank,
                previous.tenant_id,
            ):
                by_key[key] = candidate
            if index == 0:
                # Sorted leg indices put the primary before every novelty check.
                primary_keys.append(key)
                primary_content.add(content_key)
                primary_by_key[key] = candidate
            if (
                index != 0
                and 0 in valid_hits
                and content_key not in primary_content
            ):
                secondary_key = (hit.chunk.id, hit.chunk.source, hit.chunk.text)
                previous_secondary = secondary_by_key.get(secondary_key)
                if previous_secondary is None or _rescue_order(candidate) < _rescue_order(previous_secondary):
                    secondary_by_key[secondary_key] = candidate

    secondary_candidates = sorted(secondary_by_key.values(), key=_rescue_order)
    primary_candidates = [primary_by_key[key] for key in primary_keys]
    return _Merge(by_key, primary_candidates, secondary_candidates, len(fused_order))


def _serve(
    merge: _Merge, settings: FederationConfig
) -> tuple[tuple[FederatedCandidate, ...], int, int]:
    """Return the served window, the protected prefix count and the rescue count."""

    result_limit = settings.result_k
    rescue_limit = min(settings.rescue_slots, result_limit)
    primary_prefix_count = min(settings.primary_prefix, len(merge.primary_candidates), result_limit)
    rescue = merge.secondary_candidates[:rescue_limit]
    # A rescue slot no secondary candidate fills goes back to the primary leg, so an empty or
    # failed specialist never serves fewer results than the primary alone could.
    primary_served = merge.primary_candidates[: result_limit - len(rescue)]
    # Keep the primary segment contiguous, then append the bounded secondary rescue tail. The
    # prefix is therefore protected even when a caller asks for fewer primary slots than hits.
    served_raw = [*primary_served, *rescue][:result_limit]
    return tuple(served_raw), primary_prefix_count, len(rescue)


def _record_metrics(diagnostics: FederationDiagnostics, mode: FederationMode) -> None:
    METRICS.observe("recall_federation_total_ms", diagnostics.latency_ms, mode=mode)
    METRICS.increment("recall_federation_fanout_total", diagnostics.fanout_count)
    METRICS.increment("recall_federation_rejected_legs_total", diagnostics.rejected_leg_count)
    METRICS.increment(
        "recall_federation_rejected_candidates_total", diagnostics.rejected_candidate_count
    )
    for metric_leg in diagnostics.legs:
        METRICS.observe(
            "recall_federation_leg_ms", metric_leg.latency_ms, tenant=metric_leg.tenant_id
        )
        METRICS.increment(
            "recall_federation_leg_candidates_total",
            metric_leg.candidate_count,
            tenant=metric_leg.tenant_id,
        )


def federate(
    query: str,
    legs: Sequence[FederationLeg],
    config: FederationConfig | None = None,
    *,
    latency_budget_ms: int | None = None,
) -> FederationResult:
    """Retrieve independently in bounded legs and merge by rank.

    The first leg is primary. It contributes the protected prefix and the control safe remainder.
    Secondary legs may contribute only independently trusted, calibrated, non gap, novel hits to
    the bounded rescue tail. A leg is never scored against another leg's cosine space.
    """

    selected = tuple(legs)
    settings = config or FederationConfig()
    _check_request(selected, settings, latency_budget_ms)
    effective_legs = selected if settings.mode != "off" else selected[:1]
    started = time.perf_counter()
    results, timed_out = _execute_legs(
        effective_legs, query, settings, latency_budget_ms, started
    )
    screening = _screen_legs(effective_legs, results, timed_out, settings)
    merge = _merge_by_rank(effective_legs, screening.valid_hits, settings)
    served, primary_prefix_count, rescue_count = _serve(merge, settings)
    diagnostics = FederationDiagnostics(
        mode=settings.mode,
        fanout_count=len(effective_legs),
        executed_leg_count=len(results),
        candidate_count=sum(len(hits) for hits in screening.valid_hits.values()),
        fused_candidate_count=merge.fused_count,
        primary_prefix_count=primary_prefix_count,
        rescue_count=rescue_count,
        rejected_leg_count=screening.rejected_legs,
        rejected_candidate_count=screening.rejected_candidates,
        latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        max_concurrency=min(settings.max_concurrency, len(effective_legs)),
        legs=tuple(screening.leg_diagnostics),
    )
    _record_metrics(diagnostics, settings.mode)
    return FederationResult(
        candidates=tuple(merge.by_key.values()),
        served=served,
        diagnostics=diagnostics,
        active=settings.mode == "active",
    )


__all__ = [
    "FederationConfig",
    "FederationConfigurationError",
    "FederationLeg",
    "FederationLegDiagnostics",
    "FederationLegRejected",
    "FederationResult",
    "FederatedCandidate",
    "federate",
]
