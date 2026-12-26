"""Characterization of `recall.trust._trusted_search`, stage by stage.

Each case drives the function through one branch with a fake store, a fake retriever and recorded
expanders, then asserts the whole decision (abstention and reason, the verdict of every hit, the
decision state, the trust identity, the stage timing keys, the diagnostics the stages set) and
the order of every call into a collaborator. No database, network or paid API.

Red proof: `red_proofs.toml#trusted-search-degradation-keeps-verdicts`,
`#trusted-search-expansions-swapped`, `#trusted-search-stemmer-drift-is-not-lineage`,
`#trusted-search-late-edges-skipped` and `#trusted-search-graph-note-read-before-search`.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from recall import trust
from recall.atomic_rescue import AtomicRescueArtifactError
from recall.calibration import Calibration
from recall.calibration_v2 import CalibrationStatus
from recall.compiled_graph import serving_search as graph_search
from recall.compiled_graph.search import GraphOutcome
from recall.retriever import (
    DocumentExpansionPolicy,
    RetrievalCandidateTrace,
    StructuralExpansionPolicy,
    SuccessorExpansionPolicy,
)
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy, TrustRefusal
from recall.types import Chunk, RetrievalResult, ScoredChunk, StalenessReport, TrustedResult

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
FRESH = StalenessReport(
    stale=False, newest_indexed_at=NOW, age=timedelta(0), max_age=timedelta(days=2)
)
CAL = Calibration(embedder="test", threshold=0.5, scale=0.05)
DEV = TrustPolicy.development()
BINDING = {
    "tenant_id": "tenant-a",
    "generation_id": "g1",
    "pipeline_fingerprint": "p" * 8,
    "corpus_fingerprint": "c" * 8,
    "embedder_model": "test",
    "embedder_dimension": "3",
}


def _hit(cid: str, file: str, score: float) -> ScoredChunk:
    chunk = Chunk(id=cid, source=file, text=f"text of {file}", metadata={"file": file, "ord": 0})
    return ScoredChunk(chunk=chunk, score=score, indexed_at=NOW)


def _result(hits: list[ScoredChunk]) -> RetrievalResult:
    return RetrievalResult(query="q", hits=list(hits), gap_warning=False, staleness=FRESH)


class _Embedder:
    name = "test"
    dim = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class _Store:
    """A generation store that logs every call the trust path makes into it, in order."""

    def __init__(
        self,
        calls: _Recorder,
        *,
        tenant: str = "tenant-a",
        binding: dict[str, str] | None = None,
        status: CalibrationStatus = CalibrationStatus.CERTIFIED,
        supersession: dict[str, str] | None = None,
        dependency_mode: str | None = None,
        projection_raises: bool = False,
        binding_raises: bool = False,
        unknown: tuple[str, ...] = (),
    ) -> None:
        self.calls = calls
        self.tenant = tenant
        self._binding = dict(BINDING if binding is None else binding)
        self._status = status
        self._supersession = supersession or {}
        self._dependency_mode = dependency_mode
        self._projection_raises = projection_raises
        self._binding_raises = binding_raises
        self._unknown = unknown

    @contextmanager
    def snapshot(self):
        self.calls.append(("snapshot",))
        yield

    def generation_binding(self) -> dict[str, str]:
        self.calls.append(("generation_binding",))
        if self._binding_raises:
            raise OSError("control plane unreachable")
        return dict(self._binding)

    def resolve_calibration(self):
        self.calls.append(("resolve_calibration",))
        artifact = None
        if self._status is CalibrationStatus.CERTIFIED:
            artifact = SimpleNamespace(runtime=CAL, calibration_id="cal-1", query_set_digest="qs")
        return SimpleNamespace(status=self._status, artifact=artifact)

    def dependency_invalidation_mode(self) -> str | None:
        self.calls.append(("dependency_invalidation_mode",))
        return self._dependency_mode

    def dependency_projection(self, *, as_of, known_as_of):
        self.calls.append(("dependency_projection",))
        if self._projection_raises:
            raise OSError("projection read failed")
        return None

    def supersession(self):
        self.calls.append(("supersession",))
        return dict(self._supersession), frozenset()

    def near_miss_coverage(self, calibration_id: str):
        self.calls.append(("near_miss_coverage", calibration_id))
        return None

    def unknown_terms(self, tokens):
        self.calls.append(("unknown_terms", tuple(tokens)))
        return self._unknown


class _Recorder:
    """The call log every fake writes into, and the pools the fake retriever answers from."""

    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []
        self.pools: dict[str, list[ScoredChunk]] = {"main": [], "source": [], "successor": []}
        #: The note the fake compiled graph step writes while the retriever runs, as the real one
        #: does; None turns the step off.
        self.graph_note: str | None = None
        #: The dense transform the fake rescue returns, and the reordering the fake graph applies.
        self.rescue: Any = None
        self.promote: Any = lambda ranked: ranked

    def append(self, call: tuple[Any, ...]) -> None:
        self.log.append(call)

    def taken(self) -> list[tuple[Any, ...]]:
        return list(self.log)


@pytest.fixture
def calls(monkeypatch) -> _Recorder:
    """A recorder, with the retriever, expanders, rescue and graph step logging into it."""
    recorder = _Recorder()

    class _Retriever:
        def __init__(self, store, embedder, **kwargs):
            del store
            self._dense_transform = kwargs["dense_transform"]
            self._graph_transform = kwargs["graph_transform"]
            recorder.append(
                (
                    "retriever",
                    type(embedder).__name__,
                    kwargs["gap_threshold"],
                    kwargs["dense_transform"],
                    self._graph_transform is not None,
                )
            )

        def search(self, query, k, source=None, scope=None, **kwargs):
            recorder.append(("search", query, k, source, scope is not None, sorted(kwargs)))
            hits = recorder.pools["source" if source else "main"]
            if self._dense_transform is not None:
                hits = self._dense_transform([1.0, 0.0, 0.0], hits)
            if self._graph_transform is not None:
                hits = self._graph_transform([1.0, 0.0, 0.0], hits)
            result = _result(hits)
            callback = kwargs.get("candidate_trace_callback")
            if callback is not None:
                callback(RetrievalCandidateTrace(result=result, dense=(), sparse=(), learned=()))
            return result

    def _by_source(result, search, policy):
        recorder.append(("expand_source",))
        return result

    def _by_structure(result, search, policy):
        recorder.append(("expand_structure",))
        return result

    def _by_successor(result, search, resolve, policy):
        resolved = [resolve(h.chunk.metadata["file"]) for h in result.hits]
        recorder.append(("expand_successor", tuple(resolved)))
        return _result(result.hits + recorder.pools["successor"])

    def _rescue(store, embedder, env, **kwargs):
        recorder.append(("atomic_rescue", kwargs["calibration_is_certified"], kwargs["placement"]))
        return recorder.rescue, None, "missing" if recorder.rescue is None else ""

    def _graph_step(store, embedder, env, *, scope_is_empty):
        recorder.append(("compiled_graph", scope_is_empty))
        outcome = GraphOutcome()
        if recorder.graph_note is None:
            return None, outcome
        if not scope_is_empty:
            outcome.note = "skipped:scoped"
            return None, outcome

        def transform(query_vector, ranked):
            outcome.note = recorder.graph_note
            return recorder.promote(ranked)

        return transform, outcome


    monkeypatch.setattr(trust, "HybridRetriever", _Retriever)
    monkeypatch.setattr(trust, "expand_retrieval_by_source", _by_source)
    monkeypatch.setattr(trust, "expand_retrieval_by_structure", _by_structure)
    monkeypatch.setattr(trust, "expand_retrieval_by_successor", _by_successor)
    monkeypatch.setattr(trust, "prepare_atomic_rescue", _rescue)
    monkeypatch.setattr(graph_search, "compiled_graph_step", _graph_step)
    return recorder


def _summary(trusted: TrustedResult) -> dict[str, Any]:
    diagnostics = trusted.diagnostics
    return {
        "abstained": trusted.abstained,
        "reason": trusted.reason,
        "decision_state": trusted.decision_state,
        "trust_state": trusted.trust_state,
        "failure_code": trusted.failure_code,
        "calibration_status": trusted.calibration_status,
        "calibration_id": trusted.calibration_id,
        "calibrated": trusted.calibrated,
        "identity": (trusted.tenant_id, trusted.generation_id, trusted.query_set_digest),
        "hits": [(h.chunk.id, h.verdict, h.validity.superseded_by) for h in trusted.hits],
        "stage_ms": sorted(diagnostics.stage_ms),
        "unknown_term": (diagnostics.unknown_term_check, diagnostics.unknown_terms),
        "atomic_rescue_skipped": diagnostics.atomic_rescue_skipped,
        "compiled_graph": diagnostics.compiled_graph,
        "coverage": trusted.calibration_coverage.status,
    }


def _search(store: _Store, query: str = "what is the policy", **kwargs: Any) -> TrustedResult:
    kwargs.setdefault("env", {})
    kwargs.setdefault("now", NOW)
    return trust._trusted_search(store, _Embedder(), query, k=3, **kwargs)


_RETRIEVER = ("retriever", "_RequestQueryMemo", 0.5, None, False)
_UNCALIBRATED_RETRIEVER = ("retriever", "_RequestQueryMemo", trust._UNCALIBRATED.threshold, None, False)
_GATE_CALLS = [
    ("snapshot",),
    ("dependency_invalidation_mode",),
    ("generation_binding",),
    ("resolve_calibration",),
]


def test_a_certified_search_runs_every_stage_in_order(calls):
    calls.pools["main"] = [
        _hit("a", "a.md", 0.9),
        _hit("b", "b.md", 0.8),
        _hit("d", "d.md", 0.1),
    ]
    calls.pools["successor"] = [_hit("c", "c.md", 0.7)]
    calls.graph_note = "shadow:would_promote=2"
    store = _Store(calls, supersession={"b.md": "c.md"})
    env = {"RECALL_ATOMIC_RESCUE_MODE": "active"}

    result = _search(
        store,
        "Where is ZX81Box kept",
        env=env,
        document_expansion=DocumentExpansionPolicy(enabled=True),
        structural_expansion=StructuralExpansionPolicy(enabled=True),
        successor_expansion=SuccessorExpansionPolicy(enabled=True, ordering="promoted_first"),
    )

    assert _summary(result) == {
        "abstained": False,
        "reason": "",
        "decision_state": "supported",
        "trust_state": "trusted",
        "failure_code": None,
        "calibration_status": "certified",
        "calibration_id": "cal-1",
        "calibrated": True,
        "identity": ("tenant-a", "g1", "qs"),
        "hits": [
            ("c", "ok", None),
            ("a", "ok", None),
            ("b", "superseded", "c.md"),
            ("d", "low_confidence", None),
        ],
        "stage_ms": ["trust_evaluation"],
        "unknown_term": ("checked", ()),
        "atomic_rescue_skipped": "missing",
        "compiled_graph": "shadow:would_promote=2",
        "coverage": "unmeasured",
    }
    assert calls.taken() == [
        *_GATE_CALLS,
        ("atomic_rescue", True, "dense"),
        ("compiled_graph", True),
        ("retriever", "_RequestQueryMemo", 0.5, None, True),
        ("search", "Where is ZX81Box kept", 3, None, False, []),
        ("expand_source",),
        ("expand_structure",),
        ("supersession",),
        ("expand_successor", (None, "c.md", None)),
        ("near_miss_coverage", "cal-1"),
        ("unknown_terms", ("ZX81Box",)),
    ]


def test_hits_below_the_threshold_abstain(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.2), _hit("b", "b.md", 0.1)]

    result = _search(_Store(calls))

    summary = _summary(result)
    assert summary["abstained"] is True
    assert summary["reason"] == (
        "no hit above the calibrated confidence threshold (probable corpus gap)"
    )
    del summary["reason"]
    assert summary == {
        "abstained": True,
        "decision_state": "no_supporting_evidence",
        "trust_state": "trusted",
        "failure_code": None,
        "calibration_status": "certified",
        "calibration_id": "cal-1",
        "calibrated": True,
        "identity": ("tenant-a", "g1", "qs"),
        "hits": [("a", "low_confidence", None), ("b", "low_confidence", None)],
        "stage_ms": ["trust_evaluation"],
        "unknown_term": ("checked", ()),
        "atomic_rescue_skipped": "",
        "compiled_graph": "",
        "coverage": "unmeasured",
    }
    assert calls.taken() == [
        *_GATE_CALLS,
        ("compiled_graph", True),
        _RETRIEVER,
        ("search", "what is the policy", 3, None, False, []),
        ("supersession",),
        ("near_miss_coverage", "cal-1"),
    ]


def test_a_term_the_memory_never_held_abstains_after_the_verdicts(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9)]

    result = _search(_Store(calls, unknown=("ZX81Box",)), "Where is ZX81Box kept")

    summary = _summary(result)
    assert "'ZX81Box'" in summary.pop("reason")
    assert summary["abstained"] is True
    assert summary["hits"] == [("a", "unknown_term", None)]
    assert summary["unknown_term"] == ("checked", ("ZX81Box",))
    assert summary["trust_state"] == "trusted"
    assert calls.taken()[-1] == ("unknown_terms", ("ZX81Box",))


def test_strict_refuses_a_missing_calibration_before_retrieval(calls):
    store = _Store(calls, status=CalibrationStatus.MISSING)

    with pytest.raises(TrustRefusal) as excinfo:
        _search(store)

    wire = excinfo.value.to_dict()
    assert wire.pop("advice")
    assert wire == {
        "code": "CALIBRATION_MISSING",
        "trust_state": "refused",
        "calibration_status": "missing",
        "calibrated": False,
        "tenant_id": "tenant-a",
        "generation_id": "g1",
        "calibration_id": None,
        "pipeline_fingerprint": "p" * 8,
        "corpus_fingerprint": "c" * 8,
        "query_set_digest": None,
    }
    assert calls.taken() == _GATE_CALLS


def test_no_active_generation_outranks_the_calibration_verdict(calls):
    binding = {k: v for k, v in BINDING.items() if k != "generation_id"}

    with pytest.raises(TrustRefusal) as excinfo:
        _search(_Store(calls, binding=binding, status=CalibrationStatus.MISSING))

    assert excinfo.value.code.value == "INDEX_NOT_READY"


def test_development_without_a_calibration_voids_every_verdict(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9), _hit("b", "b.md", 0.1)]

    result = _search(_Store(calls, status=CalibrationStatus.MISSING), policy=DEV)

    assert _summary(result) == {
        "abstained": False,
        "reason": "",
        "decision_state": "no_supporting_evidence",
        "trust_state": "degraded",
        "failure_code": "CALIBRATION_MISSING",
        "calibration_status": "missing",
        "calibration_id": None,
        "calibrated": False,
        "identity": ("tenant-a", "g1", None),
        "hits": [("a", "unverified", None), ("b", "unverified", None)],
        "stage_ms": ["trust_evaluation"],
        "unknown_term": ("checked", ()),
        "atomic_rescue_skipped": "",
        "compiled_graph": "",
        "coverage": "unmeasured",
    }
    assert calls.taken() == [
        *_GATE_CALLS,
        ("compiled_graph", True),
        _UNCALIBRATED_RETRIEVER,
        ("search", "what is the policy", 3, None, False, []),
        ("supersession",),
    ]


def test_development_with_an_explicit_calibration_keeps_its_verdicts(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9), _hit("b", "b.md", 0.1)]
    store = _Store(calls, status=CalibrationStatus.MISSING)

    result = _search(store, policy=DEV, calibration=CAL)

    summary = _summary(result)
    assert summary["hits"] == [("a", "ok", None), ("b", "low_confidence", None)]
    assert (summary["trust_state"], summary["failure_code"], summary["calibration_status"]) == (
        "degraded",
        "CALIBRATION_UNCERTIFIED",
        "legacy_unbound",
    )
    assert summary["calibrated"] is False
    assert ("resolve_calibration",) not in calls.taken()


def test_a_different_model_drops_the_certified_threshold(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9)]
    store = _Store(calls, binding={**BINDING, "embedder_model": "another-model"})

    result = _search(store, policy=DEV)

    summary = _summary(result)
    assert summary["hits"] == [("a", "unverified", None)]
    assert (summary["failure_code"], summary["calibration_status"], summary["calibration_id"]) == (
        "LINEAGE_MISMATCH",
        "certified",
        None,
    )
    assert summary["coverage"] == "unmeasured"
    assert ("near_miss_coverage", "cal-1") not in calls.taken()
    assert _UNCALIBRATED_RETRIEVER in calls.taken()


def test_a_stemmer_drift_is_a_lineage_mismatch(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9)]
    binding = {**BINDING, "fts_stemmer_probe": "x", "fts_server_stemmer_probe": "y"}

    result = _search(_Store(calls, binding=binding), policy=DEV)

    summary = _summary(result)
    assert (summary["failure_code"], summary["calibration_id"]) == ("LINEAGE_MISMATCH", None)
    assert summary["hits"] == [("a", "unverified", None)]


def test_a_dependency_graph_not_built_refuses_under_strict(calls):
    store = _Store(calls, dependency_mode="enforce")

    with pytest.raises(TrustRefusal) as excinfo:
        _search(store)

    assert excinfo.value.code.value == "DEPENDENCY_GRAPH_NOT_READY"
    assert calls.taken() == [*_GATE_CALLS, ("dependency_projection",)]


def test_a_dependency_graph_not_built_degrades_under_development(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9)]

    result = _search(_Store(calls, dependency_mode="enforce"), policy=DEV)

    summary = _summary(result)
    assert (summary["trust_state"], summary["failure_code"]) == (
        "degraded",
        "DEPENDENCY_GRAPH_NOT_READY",
    )
    assert summary["hits"] == [("a", "ok", None)]


@pytest.mark.parametrize("where", ["binding", "projection"])
def test_an_unreadable_control_plane_refuses_under_every_policy(calls, where):
    store = _Store(
        calls,
        dependency_mode="enforce",
        binding_raises=where == "binding",
        projection_raises=where == "projection",
    )

    with pytest.raises(TrustRefusal) as excinfo:
        _search(store, policy=DEV)

    assert excinfo.value.code.value == "DEPENDENCY_UNAVAILABLE"
    assert ("search", "what is the policy", 3, None, False, []) not in calls.taken()


def _policy() -> SourceSecurityPolicy:
    return SourceSecurityPolicy((SourceRule("a"), SourceRule("b", principals=frozenset({"hr"}))))


def _context(tenant: str = "tenant-a") -> AccessContext:
    return AccessContext("analyst", tenant)


def test_a_security_policy_scopes_retrieval_and_withholds_successors(calls):
    """Red proof: `red_proofs.toml#trusted-search-policy-keeps-structural-expansion`."""
    calls.pools["main"] = [_hit("a", "a/x.md", 0.9), _hit("b", "a/old.md", 0.8)]
    store = _Store(calls, supersession={"a/old.md": "b/new.md"})

    result = _search(
        store,
        security_policy=_policy(),
        access_context=_context(),
        document_expansion=DocumentExpansionPolicy(enabled=True),
        structural_expansion=StructuralExpansionPolicy(enabled=True),
        successor_expansion=SuccessorExpansionPolicy(enabled=True),
    )

    summary = _summary(result)
    assert summary["hits"] == [("a", "ok", None), ("b", "superseded", "<withheld>")]
    assert summary["unknown_term"] == ("unavailable", ())
    assert calls.taken() == [
        *_GATE_CALLS,
        ("compiled_graph", False),
        _RETRIEVER,
        ("search", "what is the policy", 3, None, True, []),
        ("supersession",),
        ("near_miss_coverage", "cal-1"),
    ]


def _activate_steps(calls: _Recorder, rescued: ScoredChunk, promoted: ScoredChunk) -> dict[str, str]:
    """Make both steps put a hit of their own first; the environment that turns them on."""
    calls.rescue = lambda query_vector, dense: [rescued, *dense]
    calls.promote = lambda ranked: [promoted, *ranked]
    calls.graph_note = "active:promoted=1"
    return {"RECALL_ATOMIC_RESCUE_MODE": "active", "RECALL_COMPILED_GRAPH_MODE": "active"}


def test_a_context_without_a_policy_changes_nothing(calls):
    """Red proof: `red_proofs.toml#trusted-search-caller-without-policy-is-scoped`."""
    calls.pools["main"] = [_hit("a", "a.md", 0.9)]
    env = _activate_steps(calls, _hit("r", "r.md", 0.8), _hit("g", "g.md", 0.7))

    without_context = _search(_Store(calls), env=env)
    calls_without_context = calls.taken()
    calls.log.clear()
    with_context = _search(_Store(calls), env=env, access_context=_context())

    assert [h.chunk.id for h in without_context.hits] == ["g", "r", "a"]
    assert ("atomic_rescue", True, "dense") in calls_without_context
    assert ("compiled_graph", True) in calls_without_context
    assert _summary(with_context) == _summary(without_context)
    assert calls.taken() == calls_without_context


def test_a_policy_keeps_both_steps_off(calls):
    """Red proof: `red_proofs.toml#trusted-search-policy-scope-reported-empty`."""
    calls.pools["main"] = [_hit("a", "a/x.md", 0.9)]
    env = _activate_steps(calls, _hit("r", "b/r.md", 0.8), _hit("g", "b/g.md", 0.7))

    result = _search(
        _Store(calls), env=env, security_policy=_policy(), access_context=_context()
    )

    assert [h.chunk.id for h in result.hits] == ["a"]
    assert "atomic_rescue" not in [call[0] for call in calls.taken()]
    assert ("compiled_graph", False) in calls.taken()
    assert _summary(result)["compiled_graph"] == "skipped:scoped"


def test_a_security_policy_needs_a_context_for_the_serving_tenant(calls):
    with pytest.raises(ValueError, match="access_context is required"):
        _search(_Store(calls), security_policy=_policy())
    with pytest.raises(PermissionError):
        _search(_Store(calls), security_policy=_policy(), access_context=_context("tenant-b"))
    assert calls.taken() == []


def test_a_transform_that_fills_an_empty_pool_reads_the_edges_after_it(calls):
    store = _Store(calls, supersession={"b.md": "c.md"})

    def _fill(result: RetrievalResult) -> RetrievalResult:
        calls.append(("pre_trust_transform", len(result.hits)))
        return _result([_hit("b", "b.md", 0.9), _hit("n", "n.md", float("nan"))])

    result = _search(store, pre_trust_transform=_fill)

    assert _summary(result)["hits"] == [("b", "superseded", "c.md")]
    assert calls.taken()[-4:] == [
        ("search", "what is the policy", 3, None, False, []),
        ("pre_trust_transform", 0),
        ("supersession",),
        ("near_miss_coverage", "cal-1"),
    ]


def test_the_candidate_trace_is_judged_by_the_same_gate(calls):
    calls.pools["main"] = [_hit("a", "a.md", 0.9), _hit("n", "n.md", float("nan"))]
    seen: list[tuple[RetrievalCandidateTrace, TrustedResult, Calibration]] = []

    result = _search(
        _Store(calls, status=CalibrationStatus.MISSING),
        policy=DEV,
        candidate_trace_callback=lambda trace, judged, cal: seen.append((trace, judged, cal)),
    )

    [(trace, judged, cal)] = seen
    assert [h.chunk.id for h in trace.result.hits] == ["a"]
    assert _summary(judged)["hits"] == [("a", "unverified", None)]
    assert sorted(judged.diagnostics.stage_ms) == ["source_conditioning_trace_trust"]
    assert (judged.trust_state, judged.failure_code) == ("degraded", "CALIBRATION_MISSING")
    assert cal is trust._UNCALIBRATED
    assert _summary(result)["hits"] == [("a", "unverified", None)]
    assert ("search", "what is the policy", 3, None, False, ["candidate_trace_callback"]) in (
        calls.taken()
    )


def test_a_candidate_trace_that_was_never_captured_is_an_error(calls, monkeypatch):
    class _Silent:
        def __init__(self, *args, **kwargs):
            pass

        def search(self, query, k, **kwargs):
            return _result([])

    monkeypatch.setattr(trust, "HybridRetriever", _Silent)

    with pytest.raises(RuntimeError, match="exactly one trace"):
        _search(_Store(calls), candidate_trace_callback=lambda *args: None)


@pytest.mark.parametrize(
    "env",
    [{"RECALL_ATOMIC_RESCUE_MODE": "sometimes"}, {"RECALL_ATOMIC_RESCUE_PLACEMENT": "nowhere"}],
)
def test_an_invalid_atomic_rescue_setting_is_refused_before_retrieval(calls, env):
    with pytest.raises(AtomicRescueArtifactError):
        _search(_Store(calls), env=env)
    assert calls.taken() == _GATE_CALLS


def test_an_unknown_dependency_mode_is_refused(calls):
    with pytest.raises(ValueError, match="dependency_mode"):
        _search(_Store(calls), dependency_mode="sometimes")
