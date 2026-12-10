"""Focused proofs for bounded, rank only federation across isolated tenants."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from datetime import datetime, timezone
import threading
import time

import pytest

from recall import federation
from recall.federation import (
    FederationConfig,
    FederationConfigurationError,
    FederationLeg,
    FederationResult,
    InvalidLegPolicy,
    federate,
)
from recall.observability import METRICS
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)


NOW = datetime.now(timezone.utc)


def _result(
    tenant: str,
    generation: str,
    profile: str,
    calibration: str,
    hits: list[TrustedHit],
    *,
    trust_state: str = "trusted",
    calibration_status: str = "certified",
    gap_warning: bool = False,
) -> TrustedResult:
    return TrustedResult(
        query="query",
        hits=hits,
        abstained=not hits,
        reason="" if hits else "no memory retrieved at all",
        gap_warning=gap_warning,
        staleness=StalenessReport(False, NOW, None, __import__("datetime").timedelta(days=2)),
        diagnostics=RetrievalDiagnostics(embedding_profile=profile),
        calibration_id=calibration,
        calibration_status=calibration_status,
        tenant_id=tenant,
        generation_id=generation,
        trust_state=trust_state,
    )


def _hit(chunk_id: str, source: str, text: str, cosine: float, *, verdict: str = "ok") -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(chunk_id, source, text),
        cosine=cosine,
        confidence=0.9,
        verdict=verdict,  # type: ignore[arg-type]
        provenance=Provenance(source, source, 1, NOW),
        validity=Validity(None, None, None),
    )


def _leg(
    tenant: str,
    profile: str,
    result: TrustedResult,
    *,
    route: str,
) -> FederationLeg:
    return FederationLeg(
        tenant_id=tenant,
        generation_id=f"{tenant}-generation",
        embedding_profile=profile,
        calibration_id=f"{tenant}-calibration",
        calibration_status="certified",
        route=route,
        retrieve=lambda _query, _k: result,
        pipeline_fingerprint=f"{tenant}-pipeline",
    )


def test_off_mode_preserves_single_tenant_control_and_never_fans_out() -> None:
    """The default control is one leg, even when a plan contains specialists.

    Red proof mutation: changing ``effective_legs`` from ``selected[:1]`` to ``selected`` makes
    the assertion on the uncalled secondary leg fail. The targeted production symbol is
    ``recall.federation.federate`` and the failure is a behavioral fanout assertion, not setup.
    """
    calls: list[str] = []
    primary = _result(
        "memory", "memory-generation", "memory-profile", "memory-calibration", [_hit("p", "p.md", "primary", 0.1)]
    )
    secondary = _result(
        "re-call-code-gen", "code-generation", "code-profile", "code-calibration", [_hit("s", "s.md", "secondary", 0.99)]
    )
    first = _leg("memory", "memory-profile", primary, route="primary")
    second = _leg("re-call-code-gen", "code-profile", secondary, route="code")
    first = FederationLeg(**{**first.__dict__, "retrieve": lambda _q, _k: (calls.append("primary") or primary)})
    second = FederationLeg(**{**second.__dict__, "retrieve": lambda _q, _k: (calls.append("secondary") or secondary)})

    result = federate("query", [first, second])

    assert calls == ["primary"]
    assert result.active is False
    assert result.diagnostics.fanout_count == 1
    assert [candidate.hit.chunk.id for candidate in result.served] == ["p"]


def test_single_leg_latency_budget_is_enforced() -> None:
    primary = _result(
        "memory", "memory-generation", "memory-profile", "memory-calibration", [_hit("p", "p.md", "primary", 0.1)]
    )

    def slow(_query: str, _k: int) -> TrustedResult:
        time.sleep(0.2)
        return primary

    leg = FederationLeg(
        tenant_id="memory",
        generation_id="memory-generation",
        embedding_profile="memory-profile",
        calibration_id="memory-calibration",
        calibration_status="certified",
        route="primary",
        retrieve=slow,
        pipeline_fingerprint="memory-pipeline",
    )
    result = federate(
        "query", [leg], FederationConfig(mode="active"), latency_budget_ms=10
    )

    assert result.served == ()
    assert result.diagnostics.legs[0].rejection_reason == "latency_budget_exceeded"


def test_from_env_default_matches_the_bounded_route_contract() -> None:
    config = FederationConfig.from_env({})

    assert config.mode == "off"
    assert config.max_legs == 2
    assert config.max_legs == FederationConfig().max_legs


def test_active_merge_uses_ranks_protects_prefix_and_keeps_lineage() -> None:
    """Different tenant cosine magnitudes cannot reorder the protected primary prefix.

    Red proof mutation: replacing the secondary selection with a cosine sort lets ``s1`` displace
    the primary prefix. This targets ``recall.federation.federate``'s rank merge and fails in the
    assertion on the served order.
    """
    primary_hits = [
        _hit("p1", "primary.md", "one", 0.10),
        _hit("p2", "primary.md", "two", 0.09),
        _hit("p3", "primary.md", "three", 0.08),
        _hit("p4", "primary.md", "four", 0.07),
    ]
    secondary_hits = [
        _hit("s1", "specialist.md", "specialist one", 0.99),
        _hit("s2", "specialist.md", "specialist two", 0.98),
    ]
    primary = _leg(
        "memory",
        "memory-profile",
        _result("memory", "memory-generation", "memory-profile", "memory-calibration", primary_hits),
        route="primary",
    )
    secondary = _leg(
        "re-call-code-gen",
        "code-profile",
        _result("re-call-code-gen", "re-call-code-gen-generation", "code-profile", "re-call-code-gen-calibration", secondary_hits),
        route="code",
    )
    METRICS.reset()

    result = federate(
        "query",
        [primary, secondary],
        FederationConfig(mode="active", result_k=5, primary_prefix=3, rescue_slots=1),
    )

    assert [candidate.hit.chunk.id for candidate in result.served] == ["p1", "p2", "p3", "p4", "s1"]
    rescued = result.served[-1]
    assert rescued.tenant_id == "re-call-code-gen"
    assert rescued.generation_id == "re-call-code-gen-generation"
    assert rescued.embedding_profile == "code-profile"
    assert rescued.calibration_id == "re-call-code-gen-calibration"
    assert rescued.route == "code"
    assert rescued.leg_rank == 1
    assert rescued.fused_rank >= 1
    assert result.diagnostics.rescue_count == 1
    assert result.diagnostics.fanout_count == 2
    assert "recall_federation_total_ms{mode=active}" in METRICS.snapshot()["histograms"]


def test_untrusted_secondary_is_rejected_before_rescue() -> None:
    """A low confidence specialist candidate cannot enter the evidence tail.

    Red proof mutation: replacing the ``is_trusted`` filter with ``list(result.hits)`` admits
    ``s1`` and fails the exact tail assertion. The test therefore observes the candidate trust
    gate rather than merely checking that a result object exists.
    """
    primary = _leg(
        "memory",
        "memory-profile",
        _result("memory", "memory-generation", "memory-profile", "memory-calibration", [_hit("p", "p.md", "primary", 0.5)]),
        route="primary",
    )
    secondary_result = _result(
        "re-call-code-gen",
        "re-call-code-gen-generation",
        "code-profile",
        "re-call-code-gen-calibration",
        [_hit("s1", "s.md", "untrusted", 0.99, verdict="low_confidence")],
    )
    secondary = _leg("re-call-code-gen", "code-profile", secondary_result, route="code")

    result = federate(
        "query",
        [primary, secondary],
        FederationConfig(mode="active", result_k=2, primary_prefix=1, rescue_slots=1),
    )

    assert [candidate.hit.chunk.id for candidate in result.served] == ["p"]
    assert result.diagnostics.rejected_candidate_count == 1
    assert result.diagnostics.legs[1].rejected_candidate_count == 1


def test_secondary_duplicate_is_not_novel_and_fanout_is_bounded() -> None:
    """Copied primary content cannot consume a rescue slot, and leg count is bounded."""
    primary = _leg(
        "memory",
        "memory-profile",
        _result("memory", "memory-generation", "memory-profile", "memory-calibration", [_hit("same", "same.md", "same text", 0.5)]),
        route="primary",
    )
    duplicate = _leg(
        "re-call-docs",
        "docs-profile",
        _result("re-call-docs", "re-call-docs-generation", "docs-profile", "re-call-docs-calibration", [_hit("same", "same.md", "same text", 0.99)]),
        route="docs",
    )
    result = federate(
        "query",
        [primary, duplicate],
        FederationConfig(mode="active", result_k=2, primary_prefix=1, rescue_slots=1),
    )
    assert [candidate.hit.chunk.id for candidate in result.served] == ["same"]
    assert result.diagnostics.rescue_count == 0
    with pytest.raises(FederationConfigurationError, match="over max_legs"):
        federate("query", [primary, duplicate, duplicate, duplicate], FederationConfig(max_legs=3))


def test_secondary_same_chunk_id_is_scoped_to_its_tenant() -> None:
    """Red proof: bare cross tenant IDs must not collapse distinct specialist candidates."""
    primary = _leg(
        "memory",
        "primary-generation",
        _result(
            "memory",
            "memory-generation",
            "primary-generation",
            "memory-calibration",
            [_hit("same", "memory.md", "primary text", 0.9)],
        ),
        route="primary",
    )
    secondary = _leg(
        "re-call-code-gen",
        "code-generation",
        _result(
            "re-call-code-gen",
            "re-call-code-gen-generation",
            "code-generation",
            "re-call-code-gen-calibration",
            [_hit("same", "code.md", "secondary text", 0.8)],
        ),
        route="code",
    )

    result = federate(
        "query",
        [primary, secondary],
        FederationConfig(mode="active", result_k=2, primary_prefix=1, rescue_slots=1),
    )

    assert [(candidate.tenant_id, candidate.hit.chunk.id) for candidate in result.served] == [
        ("memory", "same"),
        ("re-call-code-gen", "same"),
    ]
    assert result.diagnostics.fused_candidate_count == 2


def test_secondary_rescue_retains_best_ranked_duplicate_lineage() -> None:
    """Cites red_proofs.toml#federation-secondary-duplicate-loses-best-lineage."""
    primary = _leg(
        "memory", "primary-profile",
        _result(
            "memory", "memory-generation", "primary-profile", "memory-calibration",
            [_hit("p", "primary.md", "primary text", 0.9), _hit("q", "other.md", "other text", 0.8)],
        ),
        route="primary",
    )
    higher_ranked = _hit("shared", "shared.md", "specialist answer", 0.7)
    docs = _leg(
        "docs", "docs-profile",
        _result("docs", "docs-generation", "docs-profile", "docs-calibration", [higher_ranked]),
        route="docs",
    )
    filler = _hit("extra", "extra.md", "another specialist answer", 0.8)
    lower_ranked = _hit("shared", "shared.md", "specialist answer", 0.99)
    specialist = _leg(
        "specialist", "specialist-profile",
        _result(
            "specialist", "specialist-generation", "specialist-profile", "specialist-calibration",
            [filler, lower_ranked],
        ),
        route="specialist",
    )

    result = federate(
        "query", [primary, docs, specialist],
        FederationConfig(mode="active", max_legs=3, result_k=3, primary_prefix=1, rescue_slots=2),
    )

    assert [candidate.hit.chunk.id for candidate in result.served] == ["p", "shared", "extra"]
    rescued_duplicate = result.served[1]
    assert rescued_duplicate.hit == higher_ranked
    assert rescued_duplicate.tenant_id == "docs"
    assert rescued_duplicate.generation_id == "docs-generation"
    assert rescued_duplicate.route == "docs"
    assert rescued_duplicate.pipeline_fingerprint == "docs-pipeline"
    assert result.diagnostics.rescue_count == 2


def test_federation_hashes_each_accepted_hit_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#federation-primary-content-key-recomputed."""
    primary_hits = [
        _hit("p", "primary.md", "repeated primary text", 0.9),
        _hit("q", "primary.md", "other primary text", 0.8),
        _hit("p", "primary.md", "repeated primary text", 0.7),
    ]
    specialist_hit = _hit("s", "specialist.md", "specialist text", 0.9)
    primary = _leg(
        "memory", "primary-profile",
        _result("memory", "memory-generation", "primary-profile", "memory-calibration", primary_hits),
        route="primary",
    )
    specialist = _leg(
        "docs", "docs-profile",
        _result("docs", "docs-generation", "docs-profile", "docs-calibration", [specialist_hit]),
        route="docs",
    )
    hashed_texts: list[str] = []
    candidate_keys = federation._candidate_keys

    def record_hash(hit: TrustedHit) -> tuple[str, tuple[str, str]]:
        hashed_texts.append(hit.chunk.text)
        return candidate_keys(hit)

    monkeypatch.setattr(federation, "_candidate_keys", record_hash)
    result = federate(
        "query", [primary, specialist],
        FederationConfig(mode="active", result_k=4, primary_prefix=2, rescue_slots=1),
    )

    assert [candidate.hit for candidate in result.served] == [
        primary_hits[2], primary_hits[1], primary_hits[2], specialist_hit,
    ]
    assert sorted(hashed_texts) == sorted(hit.chunk.text for hit in [*primary_hits, specialist_hit])


def test_concurrency_is_bounded_by_configuration() -> None:
    """Federation never starts more worker legs than its configured bound."""
    active = 0
    maximum = 0
    lock = threading.Lock()

    def retrieve(_query: str, _k: int) -> TrustedResult:
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        tenant = "memory"
        return _result(tenant, "memory-generation", "memory-profile", "memory-calibration", [_hit("p", "p.md", "p", 0.5)])

    leg = FederationLeg(
        tenant_id="memory",
        generation_id="memory-generation",
        embedding_profile="memory-profile",
        calibration_id="memory-calibration",
        calibration_status="certified",
        route="primary",
        retrieve=retrieve,
    )
    result = federate(
        "query",
        [leg, leg],
        FederationConfig(mode="shadow", max_legs=2, max_concurrency=1),
    )
    assert maximum == 1
    assert result.diagnostics.max_concurrency == 1


def _refusal(call: Callable[[], object]) -> str | None:
    """The refusal a federation call raised, as ``Type: message``, or None when it returned."""
    try:
        call()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _memory_leg(retrieve: Callable[[str, int], TrustedResult], *, candidate_k: int | None = None) -> FederationLeg:
    return FederationLeg(
        tenant_id="memory",
        generation_id="memory-generation",
        embedding_profile="memory-profile",
        calibration_id="memory-calibration",
        calibration_status="certified",
        route="primary",
        retrieve=retrieve,
        candidate_k=candidate_k,
    )


def _memory_result(*hits: TrustedHit) -> TrustedResult:
    return _result("memory", "memory-generation", "memory-profile", "memory-calibration", list(hits))


@pytest.mark.parametrize(
    ("budget", "legs", "expected"),
    [
        (0, 1, "FederationConfigurationError: latency_budget_ms must be between 1 and 120000"),
        (120_001, 1, "FederationConfigurationError: latency_budget_ms must be between 1 and 120000"),
        (None, 0, "FederationConfigurationError: at least one federation leg is required"),
    ],
    ids=["budget-zero", "budget-over", "no-legs"],
)
def test_a_request_outside_the_federation_bounds_is_refused(
    budget: int | None, legs: int, expected: str
) -> None:
    """Cites red_proofs.toml#federation-split-budget-bounds and red_proofs.toml#federation-split-no-legs."""
    leg = _memory_leg(lambda _q, _k: _memory_result(_hit("p", "p.md", "primary", 0.5)))

    refusal = _refusal(lambda: federate("query", [leg] * legs, latency_budget_ms=budget))

    assert refusal == expected


@pytest.mark.parametrize("policy", ["omit", "fail_closed"])
@pytest.mark.parametrize("budget", [None, 1_000], ids=["unbudgeted", "budget"])
def test_a_failing_only_leg_follows_the_invalid_leg_policy(
    budget: int | None, policy: InvalidLegPolicy
) -> None:
    """Cites red_proofs.toml#federation-split-only-leg-budget-failure,
    red_proofs.toml#federation-split-only-leg-failure and
    red_proofs.toml#federation-split-unanswered-leg-reason.
    """

    def broken(_query: str, _k: int) -> TrustedResult:
        raise RuntimeError("tenant unavailable")

    config = FederationConfig(mode="active", invalid_leg_policy=policy)
    outcome: list[FederationResult] = []
    refusal = _refusal(
        lambda: outcome.append(federate("query", [_memory_leg(broken)], config, latency_budget_ms=budget))
    )

    if policy == "fail_closed":
        assert refusal == "FederationLegRejected: tenant leg 'memory' failed: RuntimeError"
        return
    assert refusal is None
    result = outcome[0]
    assert result.served == ()
    assert result.diagnostics.executed_leg_count == 0
    assert result.diagnostics.rejected_leg_count == 1
    assert result.diagnostics.legs[0].rejection_reason == "leg_failed"


class _QueuedLegExecutor:
    def __init__(self) -> None:
        self.jobs: list[tuple[Future[object], Callable[[], object]]] = []

    def submit(self, run: Callable[..., object], *args: object) -> Future[object]:
        future: Future[object] = Future()
        self.jobs.append((future, lambda: run(*args)))
        return future

    def retire_one(self) -> None:
        future, run = self.jobs.pop(0)
        if future.set_running_or_notify_cancel():
            future.set_result(run())


def test_timed_out_legs_keep_admission_until_the_executor_retires_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cites red_proofs.toml#federation-cancelled-queue-admission."""
    executor = _QueuedLegExecutor()
    monkeypatch.setattr(federation, "_LEG_EXECUTOR", executor)
    calls: list[str] = []
    first = _memory_leg(lambda query, _k: (calls.append(query) or _memory_result()))
    second = _leg(
        "other",
        "other-profile",
        _result("other", "other-generation", "other-profile", "other-calibration", []),
        route="other",
    )
    config = FederationConfig(mode="active")
    monkeypatch.setattr(federation, "_LEG_WORK_SLOTS", threading.BoundedSemaphore(1), raising=False)
    monkeypatch.setattr(federation, "wait", lambda *_args, **_kwargs: (set(), set()))

    try:
        federate("first", [first], config, latency_budget_ms=10)
        pair = federate("next", [first, second], config, latency_budget_ms=10)
        assert len(executor.jobs) == 1
        assert all(leg.rejection_reason == "latency_budget_exceeded" for leg in pair.diagnostics.legs)

        executor.retire_one()
        assert calls == []
        federate("after retirement", [first], config, latency_budget_ms=10)
        assert len(executor.jobs) == 1
    finally:
        while executor.jobs:
            executor.retire_one()
    assert calls == []


def test_a_leg_that_overruns_its_budget_fails_the_request_closed() -> None:
    """Cites red_proofs.toml#federation-split-timeout-fails-closed."""

    def slow(_query: str, _k: int) -> TrustedResult:
        time.sleep(0.2)
        return _memory_result(_hit("p", "p.md", "primary", 0.5))

    config = FederationConfig(mode="active", invalid_leg_policy="fail_closed")

    refusal = _refusal(lambda: federate("query", [_memory_leg(slow)], config, latency_budget_ms=10))

    assert refusal == "FederationLegRejected: tenant leg 'memory' rejected: latency_budget_exceeded"


def test_a_leg_that_answers_past_its_candidate_k_is_cut_to_it() -> None:
    """Cites red_proofs.toml#federation-split-leg-hits-cut-to-k."""
    answer = _memory_result(
        _hit("a", "a.md", "first", 0.9), _hit("b", "b.md", "second", 0.8), _hit("c", "c.md", "third", 0.7)
    )

    result = federate("query", [_memory_leg(lambda _q, _k: answer, candidate_k=2)])

    assert result.diagnostics.legs[0].candidate_count == 2
    assert [candidate.hit.chunk.id for candidate in result.served] == ["a", "b"]


def test_a_rejected_secondary_fails_the_request_closed() -> None:
    """Cites red_proofs.toml#federation-split-rejected-leg-fails-closed."""
    primary = _memory_leg(lambda _q, _k: _memory_result(_hit("p", "p.md", "primary", 0.5)))
    untrusted = _result(
        "re-call-code-gen",
        "re-call-code-gen-generation",
        "code-profile",
        "re-call-code-gen-calibration",
        [_hit("s", "s.md", "secondary", 0.9)],
        trust_state="untrusted",
    )
    secondary = _leg("re-call-code-gen", "code-profile", untrusted, route="code")
    config = FederationConfig(mode="active", invalid_leg_policy="fail_closed")

    refusal = _refusal(lambda: federate("query", [primary, secondary], config))

    assert refusal == "FederationLegRejected: tenant leg 're-call-code-gen' rejected: trust_not_certified"
