"""Regression tests for the 2026-12-09 CCA deferred pass over the reasoning engine and diagnostics.

Each test names its finding and cites its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from recall.observability import PerformanceTrace
from recall.trust_policy import TrustPolicy
from recall.types import RetrievalDiagnostics, StalenessReport, TrustedResult
from recall.application import reasoning_diagnostics, reasoning_engine
from recall_mcp import service
from recall.application import retrieval as retrieval_module
from recall_mcp.settings import ENVIRONMENT_SCHEMA, render_env_example

NOW = datetime(2026, 12, 9, tzinfo=UTC)


def _result(generation: str | None) -> TrustedResult:
    return TrustedResult(
        query="q",
        hits=[],
        abstained=True,
        reason="",
        gap_warning=False,
        staleness=StalenessReport(False, NOW, timedelta(0), timedelta(days=1)),
        diagnostics=RetrievalDiagnostics(
            embedding_profile="embed-a",
            retrieval_profile="quality",
            index_generation=generation or "legacy",
            stage_ms={},
        ),
        tenant_id="acme",
        generation_id=generation,
    )


def _served(monkeypatch: Any, store: object, result: TrustedResult) -> TrustedResult:
    """Run one reasoning query whose retrieval returns `result`; return what `retrieve` served."""
    executed = SimpleNamespace(
        result=result,
        profile=SimpleNamespace(name="quality"),
        candidate_trace=None,
        query_vector=[0.1],
    )
    monkeypatch.setattr(retrieval_module, "_retrieve_trusted", lambda *_a, **_k: executed)
    monkeypatch.setattr(
        reasoning_engine, "reason", lambda request: request.providers.retriever(request)
    )
    return service.reasoning_query(
        store, object(), "q", graph_expansion="off", policy=TrustPolicy.development()
    )


def test_atomic_rescue_active_mode_is_not_sampled_as_a_shadow() -> None:
    """CODE-008: `active` is a documented mode that runs no shadow, so the sampler answers False
    for it rather than refusing it as unknown. red_proofs.toml#atomic-sampler-refuses-active-mode.
    """
    env = {"RECALL_ATOMIC_RESCUE_MODE": "active", "RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE": "1"}
    try:
        outcome: object = reasoning_diagnostics._atomic_rescue_shadow_sampled("q", env)
    except ValueError as exc:
        outcome = exc
    assert outcome is False


def test_primary_retrieval_stamps_the_bound_generation(monkeypatch) -> None:
    """CODE-009: a result without a generation is stamped with the generation the request is
    bound to, as the expansion retriever does, not with a `generation_id` attribute the store may
    lack. red_proofs.toml#primary-retrieval-generation-from-store-attribute.
    """
    store = SimpleNamespace(
        tenant="acme",
        generation_binding=lambda: {"generation_id": "gen_bound"},
    )
    served = _served(monkeypatch, store, _result(None))
    assert served.generation_id == "gen_bound"


def test_unsampled_atomic_shadow_does_not_copy_the_result(monkeypatch) -> None:
    """PERF-004: with the benchmark pin on, a query the atomic rescue shadow does not sample
    makes no deep copy of the result. red_proofs.toml#atomic-shadow-copies-unsampled-result.
    """
    monkeypatch.setenv("RECALL_BENCHMARK_PIN", "1")
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "shadow")
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE", "0")
    copies: list[object] = []

    def counting_deepcopy(value: object) -> object:
        copies.append(value)
        return copy.deepcopy(value)

    monkeypatch.setattr(reasoning_engine, "copy", SimpleNamespace(deepcopy=counting_deepcopy))
    traces: list[PerformanceTrace] = []
    executed = SimpleNamespace(
        result=_result("gen_1"),
        profile=SimpleNamespace(name="quality"),
        candidate_trace=None,
        query_vector=[0.1],
    )

    def retrieve_and_keep_trace(request: Any) -> TrustedResult:
        traces.append(request._context.performance)
        return request.providers.retriever(request)

    monkeypatch.setattr(retrieval_module, "_retrieve_trusted", lambda *_a, **_k: executed)
    monkeypatch.setattr(reasoning_engine, "reason", retrieve_and_keep_trace)
    store = SimpleNamespace(tenant="acme", generation_id="gen_1")
    service.reasoning_query(
        store, object(), "q", graph_expansion="off", policy=TrustPolicy.development()
    )
    assert traces[0].snapshot()["values"]["atomic_rescue_shadow"] == {"status": "not_sampled"}
    assert copies == []


def test_benchmark_atomic_rescue_expected_is_declared() -> None:
    """ENV-001: the reasoning engine reads `RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED`, so the
    schema that generates the operator reference declares it.

    Red proof, kept as prose because the ledger anchors a mutation inside a function and this
    declaration is an entry of the module level `ENVIRONMENT_SCHEMA` tuple: renaming the entry in
    `recall_mcp/settings.py` to `RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED_UNDECLARED` failed the first
    assertion (the name is not in the schema); restored, it passes. Run 2026-12-10.
    """
    name = "RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED"
    assert name in {spec.name for spec in ENVIRONMENT_SCHEMA}
    assert f"# {name}=" in render_env_example()
