"""Characterisation tests for branches of `recall_mcp/reasoning_engine.py` no other test reached.

Each test pins the observed outcome of one branch of `_execute_reasoning_query` and its provider
ports (the primary retrieval, its benchmark audits, the source conditioning and atomic rescue
shadows, the graph first transform and the expansion retriever), so splitting that function into
steps cannot change what it does unnoticed. The retrieval itself and `reason` are replaced, so no
database, model or network is involved. Each test cites its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from recall.atomic_rescue import (
    AtomicRescueLineageError,
)
from recall.observability import METRICS
from recall.reasoning import ReasoningPolicy
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import AccessContext
from recall.trust_policy import TrustFailureCode, TrustPolicy, TrustRefusal
from recall.types import RetrievalDiagnostics, StalenessReport, TrustedResult
from recall.application import reasoning_diagnostics, reasoning_engine
from recall.application import retrieval as retrieval_module

NOW = datetime(2026, 12, 10, tzinfo=UTC)

_SHADOW_ENVIRONMENT = (
    "RECALL_SOURCE_CONDITIONING_MODE",
    "RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE",
    "RECALL_SOURCE_CONDITIONING_SHADOW_POLICY",
    "RECALL_SOURCE_CONDITIONING_ARTIFACT",
    "RECALL_ATOMIC_RESCUE_MODE",
    "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT",
    "RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE",
    "RECALL_ATOMIC_RESCUE_ARTIFACT",
    "RECALL_BENCHMARK_PIN",
    "RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED",
    "RECALL_BENCHMARK_RETRIEVAL_LEG_AUDIT",
    "RECALL_BENCHMARK_DOCUMENT_EXPANSION_AUDIT",
    "RECALL_BENCHMARK_SOURCE_ADMISSION_AUDIT",
    "RECALL_BENCHMARK_SOURCE_CONDITIONING_REUSE_AUDIT",
)


@pytest.fixture(autouse=True)
def _no_shadow_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SHADOW_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


def _result(*, tenant: str | None = "acme", generation: str | None = "gen_1") -> TrustedResult:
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
        tenant_id=tenant,
        generation_id=generation,
    )


_TRACE = (None, SimpleNamespace(diagnostics=SimpleNamespace(stage_ms={})))


def _executed(
    *, query_vector: list[float] | None = None, candidate_trace: object = None
) -> SimpleNamespace:
    return SimpleNamespace(
        result=_result(),
        profile=SimpleNamespace(name="quality"),
        candidate_trace=candidate_trace,
        query_vector=query_vector,
    )


@dataclass
class _Run:
    """What one call of `_execute_reasoning_query` handed to `reason`, and what it returned."""

    request: Any = None
    retrieval: Any = None
    calls: list[dict[str, Any]] | None = None
    outcome: Any = None

    @property
    def values(self) -> dict[str, Any]:
        return dict(self.request._context.performance.snapshot()["values"])

    @property
    def spans(self) -> dict[str, float]:
        return dict(self.request._context.performance.snapshot()["spans_ms"])


def _run(
    monkeypatch: pytest.MonkeyPatch,
    executed: object,
    *,
    source: str | None = None,
    access_context: AccessContext | None = None,
    graph_expansion: str = "off",
    retrieve: Any = None,
    then: Any = None,
) -> _Run:
    """Run one reasoning query whose `reason` only calls the retriever (and then `then`)."""
    run = _Run(calls=[])

    def fake_retrieve(*args: Any, **kwargs: Any) -> object:
        assert run.calls is not None
        run.calls.append({"args": args, **kwargs})
        if retrieve is not None:
            return retrieve(*args, **kwargs)
        return executed

    def fake_reason(request: Any) -> object:
        run.request = request
        run.retrieval = request.providers.retriever(request)
        if then is not None:
            return then(request, run.retrieval)
        return "reasoned"

    monkeypatch.setattr(retrieval_module, "_retrieve_trusted", fake_retrieve)
    monkeypatch.setattr(reasoning_engine, "reason", fake_reason)
    run.outcome = reasoning_engine._execute_reasoning_query(
        SimpleNamespace(tenant="acme", generation_id="gen_1"),
        object(),
        "q",
        source=source,
        k=5,
        calibration=None,
        policy=TrustPolicy.development(),
        security_policy=None,
        access_context=access_context,
        graph_expansion=graph_expansion,
        expand_retrieval=False,
        answer_provider=None,
        reasoning_policy=ReasoningPolicy(),
        budget=ReasoningBudget(),
        as_of=None,
    )
    return run


def test_every_parameter_after_the_query_is_keyword_only() -> None:
    """`query` and `graph_expansion` are both strings, so a positional call that swaps them
    passes the type checker and turns graph first retrieval off; only `store`, `embedder` and
    `query` may bind by position.
    red_proofs.toml#reasoning-engine-query-arguments-positional
    """
    parameters = inspect.signature(reasoning_engine._execute_reasoning_query).parameters
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY
    ]
    assert positional == ["store", "embedder", "query"]


def _counter(name: str) -> int:
    return int(METRICS.snapshot()["counters"].get(name, 0))


_SECURITY = AccessContext(principal="analyst", tenant="acme")


@dataclass(frozen=True)
class _Raw:
    """The raw retrieval the graph first transform receives; it only reads and cuts `hits`."""

    hits: list[object]


# The primary retrieval and the graph first transform.


def test_graph_first_capture_writes_the_bound_request(monkeypatch) -> None:
    """The graph first query vector callback writes the vector onto the request being served.
    red_proofs.toml#reasoning-engine-capture-skips-the-request.
    """
    seen: list[object] = []
    holder: dict[str, Any] = {}

    def retrieve(*_args: Any, **kwargs: Any) -> object:
        kwargs["query_vector_callback"]([0.25, 0.5])
        seen.append(holder["run"].request._context.query_vector)
        return _executed(query_vector=[0.75])

    def fake_reason_capture(request: Any) -> object:
        holder["run"] = SimpleNamespace(request=request)
        return request.providers.retriever(request)

    monkeypatch.setattr(retrieval_module, "_retrieve_trusted", retrieve)
    monkeypatch.setattr(reasoning_engine, "reason", fake_reason_capture)
    reasoning_engine._execute_reasoning_query(
        SimpleNamespace(tenant="acme", generation_id="gen_1"),
        object(),
        "q",
        source=None,
        k=5,
        calibration=None,
        policy=TrustPolicy.development(),
        security_policy=None,
        access_context=None,
        graph_expansion="one_hop",
        expand_retrieval=False,
        answer_provider=None,
        reasoning_policy=ReasoningPolicy(),
        budget=ReasoningBudget(),
        as_of=None,
    )
    assert seen == [[0.25, 0.5]]
    assert holder["run"].request._context.query_vector == [0.75]


def test_graph_first_transform_lets_a_trust_refusal_through(monkeypatch) -> None:
    """A trust refusal raised inside the graph first transform ends the query as a strict
    refusal, rather than being kept as a graph failure.
    red_proofs.toml#reasoning-engine-graph-first-swallows-refusal.
    """

    def refusing_expansion(*_args: Any, **_kwargs: Any) -> object:
        raise TrustRefusal(
            code=TrustFailureCode.CALIBRATION_MISSING,
            calibration_status="missing",
            tenant_id="acme",
            generation_id="gen_1",
        )

    monkeypatch.setattr(reasoning_engine, "_provisional_graph_seed_result", lambda raw, *_: raw)
    monkeypatch.setattr(reasoning_engine, "_expand_semantic_graph", refusing_expansion)

    def retrieve(*_args: Any, **kwargs: Any) -> object:
        kwargs["pre_trust_transform"](_Raw(hits=[]))
        return _executed()

    run = _run(monkeypatch, None, graph_expansion="one_hop", retrieve=retrieve)
    assert [
        getattr(run.outcome, name, None) for name in ("outcome", "trust_state", "refusal_reason")
    ] == ["abstained", "refused", "CALIBRATION_MISSING"]


@dataclass(frozen=True)
class _Expansion:
    scored_candidates: tuple[object, ...]
    retrieval: object = None


def test_graph_first_success_is_served_to_the_graph_expansion_provider(monkeypatch) -> None:
    """A graph first expansion that succeeded is served by the graph expansion provider, bound to
    the retrieval it is asked about, without expanding again.
    red_proofs.toml#reasoning-engine-graph-first-drops-the-expansion.
    """
    expansions: list[object] = []
    prepared = _Expansion(scored_candidates=("neighbour",))

    def expansion(*args: Any, **_kwargs: Any) -> _Expansion:
        expansions.append(args[2])
        return prepared

    monkeypatch.setattr(reasoning_engine, "_provisional_graph_seed_result", lambda raw, *_: raw)
    monkeypatch.setattr(reasoning_engine, "_expand_semantic_graph", expansion)
    monkeypatch.setattr(reasoning_engine, "_resolve_graph_calibration", lambda *_: None)
    monkeypatch.setattr(reasoning_engine, "_graph_tail_replacement_margin", lambda: 0.0)
    monkeypatch.setattr(
        reasoning_engine, "_assemble_graph_first_context", lambda raw, *_a, **_k: "context"
    )
    contexts: list[object] = []

    def retrieve(*_args: Any, **kwargs: Any) -> object:
        contexts.append(kwargs["pre_trust_transform"](_Raw(hits=[])))
        return _executed()

    run = _run(
        monkeypatch,
        None,
        graph_expansion="one_hop",
        retrieve=retrieve,
        then=lambda request, retrieval: request.providers.graph_expansion_provider(
            request, "the retrieval"
        ),
    )
    assert contexts == ["context"]
    assert len(expansions) == 1
    assert run.outcome == _Expansion(scored_candidates=("neighbour",), retrieval="the retrieval")


def test_retrieve_serves_its_cache_on_a_second_call(monkeypatch) -> None:
    """The primary retrieval runs once per query; a second call is served from the cache with
    the same query vector. red_proofs.toml#reasoning-engine-retrieve-ignores-its-cache.
    """

    def retrieve_twice(request: Any, first: Any) -> object:
        request._context.query_vector = None
        second = request.providers.retriever(request)
        return first, second, request._context.query_vector

    run = _run(monkeypatch, _executed(query_vector=[0.5]), then=retrieve_twice)
    first, second, vector = run.outcome
    assert run.calls is not None and len(run.calls) == 1
    assert second is first
    assert vector == [0.5]
    assert (first.tenant_id, first.generation_id) == ("acme", "gen_1")


def test_expansion_retriever_stamps_the_request_lineage(monkeypatch) -> None:
    """The expansion retriever searches the proposal's query and stamps a result that names no
    tenant or generation with the store's tenant and the bound generation.
    red_proofs.toml#reasoning-engine-expansion-retriever-drops-the-tenant.
    """
    unstamped = SimpleNamespace(result=_result(tenant=None, generation=None))

    def expand(request: Any, retrieval: Any) -> object:
        return request.providers.expansion_retriever(
            request, SimpleNamespace(query="expanded query"), retrieval
        )

    def retrieve(*args: Any, **_kwargs: Any) -> object:
        return _executed() if args[2] == "q" else unstamped

    run = _run(monkeypatch, None, retrieve=retrieve, then=expand)
    assert run.calls is not None
    assert [call["args"][2] for call in run.calls] == ["q", "expanded query"]
    assert (run.outcome.tenant_id, run.outcome.generation_id) == ("acme", "gen_1")


# The benchmark audits.

_AUDITS = {
    "retrieval-leg": (
        "_retrieval_leg_benchmark_audit_enabled",
        "_retrieval_leg_benchmark_audit_payload",
        "retrieval_leg_benchmark_audit",
        "retrieval leg benchmark audit",
    ),
    "document-expansion": (
        "_document_expansion_benchmark_audit_enabled",
        "_document_expansion_benchmark_audit_payload",
        "document_expansion_benchmark_audit",
        "document expansion benchmark audit",
    ),
    "source-admission": (
        "_source_admission_benchmark_audit_enabled",
        "_source_admission_benchmark_audit_payload",
        "source_admission_benchmark_audit",
        "source admission benchmark audit",
    ),
}


def _enable_audit(monkeypatch: pytest.MonkeyPatch, audit: str) -> tuple[str, str]:
    enabled, payload, value, label = _AUDITS[audit]
    monkeypatch.setattr(reasoning_engine, enabled, lambda: True)
    monkeypatch.setattr(
        reasoning_diagnostics, payload, lambda *args: {"audit": audit, "arguments": len(args)}
    )
    return value, label


@pytest.mark.parametrize("audit", sorted(_AUDITS))
def test_benchmark_audit_records_its_payload(monkeypatch, audit: str) -> None:
    """An enabled benchmark audit records its payload and its span on the request's trace.
    red_proofs.toml#reasoning-engine-leg-audit-not-recorded,
    red_proofs.toml#reasoning-engine-document-audit-not-recorded,
    red_proofs.toml#reasoning-engine-admission-audit-not-recorded.
    """
    value, _label = _enable_audit(monkeypatch, audit)
    run = _run(monkeypatch, _executed(query_vector=[0.1]))
    arguments = {"retrieval-leg": 4, "document-expansion": 9, "source-admission": 8}[audit]
    assert run.values.get(value) == {"audit": audit, "arguments": arguments}
    assert f"{value}_ms" in run.spans


@pytest.mark.parametrize("audit", sorted(_AUDITS))
def test_benchmark_audit_refuses_a_security_scope(monkeypatch, audit: str) -> None:
    """An enabled benchmark audit refuses a query under a source security scope.
    red_proofs.toml#reasoning-engine-leg-audit-ignores-security,
    red_proofs.toml#reasoning-engine-document-audit-ignores-security,
    red_proofs.toml#reasoning-engine-admission-audit-ignores-security.
    """
    _value, label = _enable_audit(monkeypatch, audit)
    try:
        _run(monkeypatch, _executed(query_vector=[0.1]), access_context=_SECURITY)
        outcome = "no refusal"
    except ValueError as exc:
        outcome = str(exc)
    assert outcome == f"{label} is unavailable with source security policy"


@pytest.mark.parametrize("audit", sorted(_AUDITS))
def test_benchmark_audit_refuses_without_a_query_vector(monkeypatch, audit: str) -> None:
    """An enabled benchmark audit refuses a retrieval that captured no query vector.
    red_proofs.toml#reasoning-engine-leg-audit-without-vector,
    red_proofs.toml#reasoning-engine-document-audit-without-vector,
    red_proofs.toml#reasoning-engine-admission-audit-without-vector.
    """
    _value, label = _enable_audit(monkeypatch, audit)
    try:
        _run(monkeypatch, _executed(query_vector=None))
        outcome = "no refusal"
    except RuntimeError as exc:
        outcome = str(exc)
    assert outcome == f"{label} did not capture a query vector"


# The source conditioning shadow.

_SOURCE_TOTAL = "recall_source_conditioning_shadow_total{{status={}}}"


def _source_shadow(
    monkeypatch: pytest.MonkeyPatch, *, rate: str = "1", artifact: str = "/artifact.json"
) -> None:
    monkeypatch.setenv("RECALL_SOURCE_CONDITIONING_MODE", "shadow")
    monkeypatch.setenv("RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE", rate)
    if artifact:
        monkeypatch.setenv("RECALL_SOURCE_CONDITIONING_ARTIFACT", artifact)
    monkeypatch.setattr(
        reasoning_engine, "_source_conditioning_reused_audits", lambda *_a: ({}, {})
    )


def test_a_refused_source_conditioning_mode_is_a_configuration_error(monkeypatch) -> None:
    """A source conditioning mode the parser refuses is reported as the shadow's configuration
    error. red_proofs.toml#reasoning-engine-refused-source-mode-read-as-off.
    """
    monkeypatch.setenv("RECALL_SOURCE_CONDITIONING_MODE", "active")
    before = _counter(_SOURCE_TOTAL.format("configuration_error"))
    run = _run(monkeypatch, _executed())
    assert run.values.get("source_conditioning_shadow") == {
        "status": "error",
        "error_code": "configuration_error",
    }
    assert _counter(_SOURCE_TOTAL.format("configuration_error")) == before + 1


def test_an_unreadable_source_sample_rate_is_a_configuration_error(monkeypatch) -> None:
    """A source conditioning sample rate the sampler refuses is a configuration error, not an
    unsampled query. red_proofs.toml#reasoning-engine-source-rate-error-read-as-unsampled.
    """
    _source_shadow(monkeypatch, rate="often")
    run = _run(monkeypatch, _executed())
    assert run.values.get("source_conditioning_shadow") == {
        "status": "error",
        "error_code": "configuration_error",
    }


def test_an_unsampled_source_shadow_is_reported(monkeypatch) -> None:
    """A query the source conditioning shadow does not sample is reported and counted as such.
    red_proofs.toml#reasoning-engine-unsampled-source-shadow-miscounted.
    """
    _source_shadow(monkeypatch, rate="0")
    before = _counter(_SOURCE_TOTAL.format("not_sampled"))
    run = _run(monkeypatch, _executed())
    assert run.values.get("source_conditioning_shadow") == {"status": "not_sampled"}
    assert _counter(_SOURCE_TOTAL.format("not_sampled")) == before + 1


def test_a_security_scoped_source_shadow_is_skipped(monkeypatch) -> None:
    """A sampled query under a source security scope skips the source conditioning shadow.
    red_proofs.toml#reasoning-engine-source-shadow-ignores-security.
    """
    _source_shadow(monkeypatch)
    before = _counter(_SOURCE_TOTAL.format("security_skipped"))
    run = _run(monkeypatch, _executed(), access_context=_SECURITY)
    assert run.values.get("source_conditioning_shadow") == {
        "status": "skipped",
        "reason_code": "source_security",
    }
    assert _counter(_SOURCE_TOTAL.format("security_skipped")) == before + 1


def test_a_source_shadow_without_a_candidate_trace_is_a_computation_error(monkeypatch) -> None:
    """A sampled shadow whose retrieval kept no candidate trace fails open as a computation
    error, and its span is still recorded.
    red_proofs.toml#reasoning-engine-source-computation-error-mislabelled.
    """
    _source_shadow(monkeypatch)
    before = _counter(_SOURCE_TOTAL.format("computation_error"))
    run = _run(monkeypatch, _executed(candidate_trace=None))
    assert run.values.get("source_conditioning_shadow") == {
        "status": "error",
        "error_code": "computation_error",
    }
    assert _counter(_SOURCE_TOTAL.format("computation_error")) == before + 1
    assert "source_conditioning_shadow_ms" in run.spans


def test_a_source_shadow_without_an_artifact_is_an_artifact_error(monkeypatch) -> None:
    """A sampled shadow with no artifact path configured is an artifact error.
    red_proofs.toml#reasoning-engine-source-artifact-error-uncaught.
    """
    _source_shadow(monkeypatch, artifact="")
    before = _counter(_SOURCE_TOTAL.format("artifact_error"))
    run = _run(monkeypatch, _executed(candidate_trace=_TRACE))
    assert run.values.get("source_conditioning_shadow") == {
        "status": "error",
        "error_code": "artifact_error",
    }
    assert _counter(_SOURCE_TOTAL.format("artifact_error")) == before + 1


def test_a_source_shadow_counts_only_integer_lanes(monkeypatch) -> None:
    """A computed shadow counts its added items and each lane whose count is an integer; a
    boolean count is not one. red_proofs.toml#reasoning-engine-source-lane-counts-booleans.
    """
    _source_shadow(monkeypatch)
    payload = {"added_count": 3, "lane_counts": {"dense": 2, "flag": True}}
    monkeypatch.setattr(
        reasoning_engine, "_source_conditioning_shadow_payload", lambda **_k: payload
    )
    lane = "recall_source_conditioning_shadow_lane_total{{lane={}}}"
    added = "recall_source_conditioning_shadow_added_items_total"
    before = {
        "ok": _counter(_SOURCE_TOTAL.format("ok")),
        "added": _counter(added),
        "dense": _counter(lane.format("dense")),
        "flag": _counter(lane.format("flag")),
    }
    run = _run(monkeypatch, _executed(candidate_trace=_TRACE))
    assert run.values.get("source_conditioning_shadow") == payload
    assert {
        "ok": _counter(_SOURCE_TOTAL.format("ok")) - before["ok"],
        "added": _counter(added) - before["added"],
        "dense": _counter(lane.format("dense")) - before["dense"],
        "flag": _counter(lane.format("flag")) - before["flag"],
    } == {"ok": 1, "added": 3, "dense": 2, "flag": 0}


def _reuse_audit(monkeypatch: pytest.MonkeyPatch, duplicate_hashes: list[str]) -> None:
    _source_shadow(monkeypatch)
    payloads = iter(
        [{"selected_chunk_hashes": ["h1", "h2"]}, {"selected_chunk_hashes": duplicate_hashes}]
    )
    monkeypatch.setattr(
        reasoning_engine, "_source_conditioning_shadow_payload", lambda **_k: next(payloads)
    )
    monkeypatch.setattr(
        reasoning_engine, "_source_conditioning_reuse_benchmark_audit_enabled", lambda: True
    )
    monkeypatch.setattr(
        reasoning_diagnostics, "_retrieval_leg_benchmark_audit_payload", lambda *_a: {}
    )
    monkeypatch.setattr(
        reasoning_diagnostics, "_source_admission_benchmark_audit_payload", lambda *_a: {}
    )


def test_a_reuse_audit_without_a_query_vector_reports_an_error(monkeypatch) -> None:
    """The source conditioning reuse audit fails open when the retrieval captured no query
    vector. red_proofs.toml#reasoning-engine-reuse-audit-without-vector.
    """
    _reuse_audit(monkeypatch, ["h1", "h2"])
    run = _run(monkeypatch, _executed(candidate_trace=_TRACE, query_vector=None))
    assert run.values.get("source_conditioning_trace_reuse_audit") == {"status": "error"}


@pytest.mark.parametrize(
    ("duplicate", "parity"), [(["h1", "h2"], True), (["h1", "h3"], False)], ids=["same", "differ"]
)
def test_a_reuse_audit_records_hash_parity(monkeypatch, duplicate: list[str], parity: bool) -> None:
    """The reuse audit records whether the reused and the duplicate shadow selected the same
    chunks, with both selections and both timings.
    red_proofs.toml#reasoning-engine-reuse-audit-parity-inverted.
    """
    _reuse_audit(monkeypatch, duplicate)
    run = _run(monkeypatch, _executed(candidate_trace=_TRACE, query_vector=[0.1]))
    audit = dict(run.values.get("source_conditioning_trace_reuse_audit"))
    timings = (audit.pop("reuse_ms"), audit.pop("duplicate_ms"))
    assert audit == {
        "status": "ok",
        "selected_hash_parity": parity,
        "reused_selected_chunk_hashes": ["h1", "h2"],
        "duplicate_selected_chunk_hashes": duplicate,
    }
    assert all(isinstance(timing, float) for timing in timings)
    assert "source_conditioning_duplicate_audit_ms" in run.spans


# The atomic rescue shadow.

_ATOMIC_TOTAL = "recall_atomic_rescue_shadow_total{{status={}}}"


def _atomic_shadow(
    monkeypatch: pytest.MonkeyPatch, *, rate: str = "1", artifact: str = "/artifact.json"
) -> None:
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "shadow")
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE", rate)
    if artifact:
        monkeypatch.setenv("RECALL_ATOMIC_RESCUE_ARTIFACT", artifact)


def test_an_unreadable_atomic_sample_rate_is_a_configuration_error(monkeypatch) -> None:
    """An atomic rescue sample rate the sampler refuses is reported and counted as the shadow's
    configuration error. red_proofs.toml#reasoning-engine-atomic-rate-error-read-as-unsampled.
    """
    _atomic_shadow(monkeypatch, rate="often")
    before = _counter(_ATOMIC_TOTAL.format("configuration_error"))
    run = _run(monkeypatch, _executed())
    assert run.values.get("atomic_rescue_shadow") == {
        "status": "error",
        "error_code": "configuration_error",
    }
    assert _counter(_ATOMIC_TOTAL.format("configuration_error")) == before + 1


def test_a_security_scoped_atomic_shadow_is_skipped(monkeypatch) -> None:
    """A sampled query under a source security scope skips the atomic rescue shadow.
    red_proofs.toml#reasoning-engine-atomic-security-scope-mislabelled.
    """
    _atomic_shadow(monkeypatch)
    before = _counter(_ATOMIC_TOTAL.format("security_scope"))
    run = _run(monkeypatch, _executed(), access_context=_SECURITY)
    assert run.values.get("atomic_rescue_shadow") == {
        "status": "skipped",
        "reason_code": "security_scope",
    }
    assert _counter(_ATOMIC_TOTAL.format("security_scope")) == before + 1


class _Unexpected(Exception):
    """A failure no atomic rescue handler names."""


_ATOMIC_FAILURES: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {
    "no-artifact": ({"artifact": ""}, {"query_vector": [0.1], "candidate_trace": _TRACE}, ""),
    "os-error": ({}, {"query_vector": [0.1], "candidate_trace": _TRACE}, "os"),
    "no-query-vector": ({}, {"query_vector": None, "candidate_trace": _TRACE}, ""),
    "no-candidate-trace": ({}, {"query_vector": [0.1], "candidate_trace": None}, ""),
    "lineage": ({}, {"query_vector": [0.1], "candidate_trace": _TRACE}, "lineage"),
    "unexpected": ({}, {"query_vector": [0.1], "candidate_trace": _TRACE}, "unexpected"),
}
_ATOMIC_ERROR_CODES = {
    "no-artifact": "artifact_error",
    "os-error": "artifact_error",
    "no-query-vector": "computation_error",
    "no-candidate-trace": "computation_error",
    "lineage": "lineage_error",
    "unexpected": "computation_error",
}


@pytest.mark.parametrize("failure", list(_ATOMIC_FAILURES))
def test_an_atomic_shadow_failure_is_reported_by_its_error_code(
    monkeypatch, failure: str
) -> None:
    """Each way a sampled atomic rescue shadow fails is reported and counted under its own error
    code, and the query still completes.
    red_proofs.toml#reasoning-engine-atomic-artifact-error-uncaught,
    red_proofs.toml#reasoning-engine-atomic-os-error-uncaught,
    red_proofs.toml#reasoning-engine-atomic-runs-without-vector,
    red_proofs.toml#reasoning-engine-atomic-runs-without-trace,
    red_proofs.toml#reasoning-engine-atomic-lineage-error-mislabelled,
    red_proofs.toml#reasoning-engine-atomic-unexpected-error-mislabelled.
    """
    environment, executed, raised = _ATOMIC_FAILURES[failure]
    _atomic_shadow(monkeypatch, **environment)
    failures: dict[str, BaseException] = {
        "os": OSError("unreadable"),
        "lineage": AtomicRescueLineageError("another generation"),
        "unexpected": _Unexpected("boom"),
    }

    def payload(**_kwargs: Any) -> dict[str, object]:
        if raised:
            raise failures[raised]
        return {"status": "ok"}

    monkeypatch.setattr(reasoning_engine, "_atomic_rescue_shadow_payload", payload)
    code = _ATOMIC_ERROR_CODES[failure]
    before = _counter(_ATOMIC_TOTAL.format(code))
    run = _run(monkeypatch, _executed(**executed))
    assert run.outcome == "reasoned"
    assert run.values.get("atomic_rescue_shadow") == {"status": "error", "error_code": code}
    assert _counter(_ATOMIC_TOTAL.format(code)) == before + 1
