"""Characterization of ``recall.application.graph_expansion.expand_semantic_graph``, one case per branch.

Invariant: every exit of the expansion (the readiness, seed and selective gates, a graph that is
missing, from another tenant, generation, pipeline or corpus, or unavailable under the security
scope, no eligible relation (also reached when no candidate loads), the deferred graph first return, its metadata
first variant, and the trusted assembly) returns exactly the result it returned before the
expansion was split into steps: the hits and their trust fields in order, the scored candidates,
the counts, the rejection and refusal reasons, the gate reason, the metrics it emits and the
performance spans it opens, in order. The graph is the fixed one of ``test_graph_lazy_loading``;
the stores are fakes, so no database, network or paid API is touched.

Red proof: ``red_proofs.toml#graph-expansion-candidate-budget-off-by-one``,
``red_proofs.toml#graph-expansion-excludes-direct-before-budget``,
``red_proofs.toml#graph-expansion-pipeline-binding-unchecked``,
``red_proofs.toml#graph-expansion-selective-gate-needs-three-seeds`` and
``red_proofs.toml#graph-expansion-untrusted-hit-seeds-the-graph``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Iterator, cast

import pytest

from recall.calibration import Calibration
from recall.calibration_v2_artifact import CalibrationStatus
from recall.compiled_graph.admission import LABEL_KEY
from recall.observability import PerformanceTrace
from recall.reasoning import GenerationSelection, ReasoningPolicy, ReasoningProviderPorts, ReasoningRequest
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.index_graph import SemanticGraphProjection
from recall.types import Chunk, RetrievalResult, ScoredChunk, TrustedHit, TrustedResult
from recall.application import graph_expansion, semantic_graph_cache
from recall_mcp import service
from tests.test_graph_lazy_loading import (
    CORPUS,
    GENERATION,
    PIPELINE,
    TEXT,
    _MetadataFirstStore,
    _retrieval,
    _semantic_graph,
    _Store,
)


class _Metrics:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def increment(self, name: str, value: int = 1, **labels: str) -> None:
        self.calls.append(("increment", name, value, tuple(sorted(labels.items()))))

    def observe(self, name: str, value: float, **labels: str) -> None:
        del value
        self.calls.append(("observe", name, tuple(sorted(labels.items()))))


class _Trace(PerformanceTrace):
    def __init__(self) -> None:
        super().__init__()
        self.opened: list[str] = []

    def span(self, name: str):  # type: ignore[no-untyped-def]  # the parent's context manager
        self.opened.append(name)
        return super().span(name)


class _ExpiringStore(_Store):
    """Serves ``candidate-000001`` with a validity window that closed a year ago."""

    def chunks_by_ids(self, ids):  # type: ignore[no-untyped-def]  # mirrors the store double
        chunks = super().chunks_by_ids(ids)
        if "candidate-000001" in chunks:
            chunks["candidate-000001"] = Chunk(
                "candidate-000001",
                "candidate-000001.md",
                TEXT,
                {"file": "candidate-000001.md", "valid_until": "2000-01-01"},
            )
        return chunks


class _EmptyLoadStore(_Store):
    def chunks_by_ids(self, ids):  # type: ignore[no-untyped-def]  # mirrors the store double
        self.operations.append("chunks_by_ids")
        self.batch_ids = tuple(ids)
        return {}


class _NotReadyStore(_Store):
    def graph_readiness(self):  # type: ignore[no-untyped-def]  # mirrors the store double
        self.operations.append("graph_readiness")
        return SimpleNamespace(ready=False)


class _MissingGraphStore(_Store):
    def load_semantic_graph(self, generation_id=None):  # type: ignore[no-untyped-def]  # mirrors the store double
        self.operations.append("load_semantic_graph")
        return None


class _Embedder:
    name = "fake-1"
    dim = 1

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0]


def _trusted(chunk_id: str) -> TrustedHit:
    retrieval, _ = _retrieval()
    (seed,) = retrieval.hits
    return replace(seed, chunk=Chunk(chunk_id, f"{chunk_id}.md", chunk_id, {"file": f"{chunk_id}.md"}))


def _hit(hit: Any) -> tuple[Any, ...]:
    if isinstance(hit, TrustedHit):
        return (
            hit.chunk.id,
            hit.verdict,
            round(hit.cosine, 6),
            round(hit.confidence, 6),
            hit.authority,
            hit.invalidation,
            hit.score_kind,
            hit.chunk.metadata.get(LABEL_KEY),
            len(hit.chunk.text),
        )
    return (hit.chunk.id, round(hit.score, 6), hit.score_kind, len(hit.chunk.text))


def _snapshot(result: Any, metrics: _Metrics, trace: _Trace, store: _Store) -> dict[str, Any]:
    retrieval: TrustedResult = result.retrieval
    performance = trace.snapshot()
    return {
        "readiness": result.readiness,
        "gate_reason": result.gate_reason,
        "entities": result.entities_inspected,
        "relations": result.relations_inspected,
        "discovered": result.candidates_discovered,
        "rejected": result.candidates_rejected,
        "rejections": result.admission_rejections,
        "refusals": result.expansion_refusals,
        "seed_activations": {k: v for k, v in result.relation_seed_activations.items() if v},
        "accepted": {k: v for k, v in result.relation_candidates_accepted.items() if v},
        "new_trusted": {k: v for k, v in result.relation_new_trusted_evidence.items() if v},
        "diagnostics": result.diagnostics_encountered,
        "policy": len(result.policy_fingerprint or ""),
        "scored": [_hit(hit) for hit in result.scored_candidates],
        "hits": [_hit(hit) for hit in retrieval.hits],
        "result": (
            retrieval.abstained,
            retrieval.reason,
            retrieval.gap_warning,
            retrieval.calibration_status,
            retrieval.tenant_id,
            retrieval.generation_id,
            (retrieval.pipeline_fingerprint or "")[:1],
            (retrieval.corpus_fingerprint or "")[:1],
        ),
        "metrics": metrics.calls,
        "spans": trace.opened,
        "counters": {k: v for k, v in performance["counters"].items() if v},
        "values": {k: v for k, v in performance["values"].items() if k == "graph_readiness"},
        "store": store.operations,
    }


def _run(
    store: _Store,
    *,
    retrieval: TrustedResult | None = None,
    generation: GenerationSelection | None = None,
    max_nodes: int = 7,
    defer: bool = False,
    excluded: frozenset[str] = frozenset(),
    scoped_unavailable: bool = False,
) -> dict[str, Any]:
    service._reset_graph_projection_cache()
    if retrieval is None:
        retrieval, _ = _retrieval()
    request = ReasoningRequest(
        query="q",
        tenant_id="tenant-a",
        generation=generation or GenerationSelection(GENERATION, PIPELINE, CORPUS),
        providers=ReasoningProviderPorts(retriever=lambda _: retrieval),
        policy=ReasoningPolicy(graph_expansion="one_hop"),
        budget=ReasoningBudget(max_graph_nodes=max_nodes, max_graph_hops=1),
    )
    trace = _Trace()
    request._context.performance = trace
    metrics = _Metrics()
    dependencies = replace(semantic_graph_cache._graph_expansion_dependencies(), metrics=metrics)
    security: dict[str, Any] = {}
    if scoped_unavailable:
        dependencies = replace(
            dependencies,
            validate_security_context=lambda *_: None,
            scoped_semantic_graph=lambda *_: None,
        )
        security = {"security_policy": object(), "access_context": object()}
    result = graph_expansion.expand_semantic_graph(
        cast(Any, store),
        request,
        retrieval,
        None,
        cast(Any, _Embedder()),
        dependencies,
        defer_trust_evaluation=defer,
        excluded_chunk_ids=excluded,
        **security,
    )
    return _snapshot(result, metrics, trace, store)


@pytest.fixture(autouse=True)
def _default_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (
        "RECALL_GRAPH_PRECISION_VARIANT",
        "RECALL_GRAPH_RELATION_CONTROL",
        "RECALL_GRAPH_RELATION_CONTROL_SEED",
        "RECALL_GRAPH_HUB_THRESHOLD",
        "RECALL_GRAPH_COSINE_MARGIN",
        "RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("recall.application.semantic_graph_cache.runtime_environment", lambda: {})
    yield
    service._reset_graph_projection_cache()


def _semantic(candidates: int, **changes: Any) -> SemanticGraphProjection:
    return replace(_semantic_graph(candidates), **changes)


def _gated(refusal: str, gate: str, readiness: str = "GRAPH_NOT_READY") -> dict[str, Any]:
    """The fields every whole-expansion refusal shares."""
    return {
        "readiness": readiness,
        "gate_reason": gate,
        "refusals": ((refusal, 1),),
        "hits": [("seed", "ok", 1.0, 1.0, "unknown", None, None, None, 4)],
        "discovered": 0,
        "scored": [],
    }


def _assert_subset(snapshot: dict[str, Any], expected: dict[str, Any]) -> None:
    assert {key: snapshot[key] for key in expected} == expected


def _gate_metrics(gate: str, refusal: str) -> list[tuple[Any, ...]]:
    return [
        ("increment", "recall_graph_query_total", 1, ()),
        ("increment", "recall_graph_expansion_total", 1, ()),
        ("increment", "recall_graph_candidates_total", 0, ()),
        ("increment", "recall_graph_rejected_candidates_total", 0, ()),
        ("increment", "recall_graph_diagnostics_total", 0, ()),
        ("increment", "recall_graph_policy_total", 1, (("policy", POLICY_PREFIX),)),
        ("increment", "recall_graph_gate_refused_total", 1, (("reason", gate),)),
        ("increment", "recall_graph_expansion_refused_total", 1, (("reason", refusal),)),
        ("observe", "recall_graph_latency_ms", ()),
    ]


POLICY_PREFIX = semantic_graph_cache._graph_precision_policy_fingerprint(
    semantic_graph_cache._graph_precision_settings({})
)[:16]


def test_oversized_scope_reuses_the_refusal_until_the_corpus_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#graph-scoped-cap-refusal-not-cached"""
    policy = SourceSecurityPolicy((SourceRule("public", classification="public"),))
    access = AccessContext("reader", "tenant-a")
    store = _Store(_semantic(3))

    def scoped_chunks(_scope: object) -> Iterator[Chunk]:
        store.operations.append("iter_scoped_chunks")
        yield Chunk("public", "public/note.md", "memo text", {"security_policy_digest": policy.digest})

    monkeypatch.setattr(store, "_serving_identity", lambda _: (PIPELINE, store.semantic.corpus_fingerprint), raising=False)
    monkeypatch.setattr(store, "iter_scoped_chunks", scoped_chunks, raising=False)
    monkeypatch.setattr(semantic_graph_cache, "_MAX_SCOPED_GRAPH_TEXT_BYTES", 1)

    assert semantic_graph_cache._scoped_semantic_graph(cast(Any, store), store.semantic, policy, access) is None
    assert semantic_graph_cache._scoped_semantic_graph(cast(Any, store), store.semantic, policy, access) is None
    assert store.operations == ["iter_scoped_chunks"]

    store.semantic = replace(store.semantic, corpus_fingerprint="new-corpus")
    assert semantic_graph_cache._scoped_semantic_graph(cast(Any, store), store.semantic, policy, access) is None
    assert store.operations == ["iter_scoped_chunks", "iter_scoped_chunks"]


def test_a_graph_that_is_not_ready_refuses_before_loading() -> None:
    snapshot = _run(_NotReadyStore(_semantic(3)))
    _assert_subset(snapshot, _gated("graph_not_ready", "graph_not_ready"))
    assert snapshot["metrics"] == _gate_metrics("graph_not_ready", "graph_not_ready")
    assert snapshot["spans"] == ["graph_readiness_check_ms"]
    assert snapshot["store"] == ["graph_readiness"]
    assert snapshot["values"] == {"graph_readiness": "GRAPH_NOT_READY"}


def test_no_trusted_seed_refuses_with_the_retrieval_unchanged() -> None:
    retrieval, _ = _retrieval()
    untrusted = replace(retrieval, hits=[replace(retrieval.hits[0], verdict="low_confidence")])
    snapshot = _run(_Store(_semantic(3)), retrieval=untrusted)
    expected = _gated("no_trusted_seed", "no_trusted_seed", readiness="ready")
    expected["hits"] = [("seed", "low_confidence", 1.0, 1.0, "unknown", None, None, None, 4)]
    _assert_subset(snapshot, expected)
    assert snapshot["spans"] == ["graph_readiness_check_ms"]
    assert snapshot["store"] == ["graph_readiness"]


def test_two_trusted_seeds_without_a_gap_meet_no_selective_gate() -> None:
    retrieval, _ = _retrieval()
    confident = replace(retrieval, hits=[*retrieval.hits, _trusted("other")], gap_warning=False)
    snapshot = _run(_Store(_semantic(3)), retrieval=confident)
    expected = _gated("selective_gate", "graph_gate_not_met", readiness="ready")
    expected["hits"] = [
        ("seed", "ok", 1.0, 1.0, "unknown", None, None, None, 4),
        ("other", "ok", 1.0, 1.0, "unknown", None, None, None, 5),
    ]
    _assert_subset(snapshot, expected)
    assert snapshot["metrics"] == _gate_metrics("graph_gate_not_met", "selective_gate")
    assert snapshot["store"] == ["graph_readiness"]


def test_two_trusted_seeds_with_deferred_trust_pass_the_selective_gate() -> None:
    retrieval, _ = _retrieval()
    confident = replace(retrieval, hits=[*retrieval.hits, _trusted("other")], gap_warning=False)
    snapshot = _run(_Store(_semantic(3)), retrieval=confident, defer=True)
    assert snapshot["refusals"] == ()
    assert [hit[0] for hit in snapshot["scored"]] == [
        "candidate-000000",
        "candidate-000001",
        "candidate-000002",
    ]


def test_a_missing_graph_refuses_after_the_projection_load() -> None:
    snapshot = _run(_MissingGraphStore(_semantic(3)))
    _assert_subset(snapshot, _gated("graph_not_ready", "graph_not_ready"))
    assert snapshot["spans"] == ["graph_readiness_check_ms", "projection_load_ms"]
    assert snapshot["store"] == ["graph_readiness", "load_semantic_graph"]


@pytest.mark.parametrize(
    ("semantic_changes", "retrieval_changes", "generation", "refusal"),
    [
        ({"tenant_id": "tenant-b"}, {}, None, "tenant_mismatch"),
        ({}, {"generation_id": "generation-b"}, None, "generation_mismatch"),
        ({}, {}, GenerationSelection(GENERATION, "q" * 64, CORPUS), "pipeline_mismatch"),
        ({}, {}, GenerationSelection(GENERATION, PIPELINE, "d" * 64), "corpus_mismatch"),
    ],
    ids=["tenant", "generation", "pipeline", "corpus"],
)
def test_a_graph_bound_to_another_lineage_refuses(
    semantic_changes: dict[str, str],
    retrieval_changes: dict[str, str],
    generation: GenerationSelection | None,
    refusal: str,
) -> None:
    retrieval, _ = _retrieval()
    snapshot = _run(
        _Store(_semantic(3, **semantic_changes)),
        retrieval=replace(retrieval, **retrieval_changes),
        generation=generation,
    )
    _assert_subset(snapshot, _gated(refusal, refusal))
    assert snapshot["metrics"] == _gate_metrics(refusal, refusal)
    assert snapshot["spans"] == ["graph_readiness_check_ms", "projection_load_ms"]
    assert snapshot["store"] == ["graph_readiness", "load_semantic_graph"]


def test_a_graph_the_security_scope_cannot_project_refuses() -> None:
    snapshot = _run(_Store(_semantic(3)), scoped_unavailable=True)
    _assert_subset(snapshot, _gated("scoped_graph_unavailable", "scoped_graph_unavailable"))
    assert snapshot["store"] == ["graph_readiness", "load_semantic_graph"]


def test_no_eligible_relation_rejects_with_the_seed_entity_counted() -> None:
    snapshot = _run(_Store(_semantic(0)))
    assert snapshot == {
        "readiness": "ready",
        "gate_reason": "graph_gate_not_met",
        "entities": 1,
        "relations": 1,
        "discovered": 0,
        "rejected": 0,
        "rejections": (("no_eligible_relation", 1),),
        "refusals": (),
        "seed_activations": {"supports": 1},
        "accepted": {},
        "new_trusted": {},
        "diagnostics": 0,
        "policy": 64,
        "scored": [],
        "hits": [("seed", "ok", 1.0, 1.0, "unknown", None, None, None, 4)],
        "result": (False, "", True, "certified", "tenant-a", GENERATION, "p", "c"),
        "metrics": [
            ("increment", "recall_graph_query_total", 1, ()),
            ("increment", "recall_graph_expansion_total", 1, ()),
            ("increment", "recall_graph_candidates_total", 0, ()),
            ("increment", "recall_graph_rejected_candidates_total", 0, ()),
            ("increment", "recall_graph_diagnostics_total", 0, ()),
            ("increment", "recall_graph_policy_total", 1, (("policy", POLICY_PREFIX),)),
            ("increment", "recall_graph_gate_refused_total", 1, (("reason", "graph_gate_not_met"),)),
            ("observe", "recall_graph_latency_ms", ()),
        ],
        "spans": ["graph_readiness_check_ms", "projection_load_ms"],
        "counters": {"query_clauses": 1},
        "values": {"graph_readiness": "ready"},
        "store": ["graph_readiness", "load_semantic_graph", "supersession"],
    }


def test_candidates_the_store_cannot_load_leave_no_eligible_relation() -> None:
    snapshot = _run(_EmptyLoadStore(_semantic(3)))
    _assert_subset(
        snapshot,
        {
            "readiness": "ready",
            "gate_reason": "graph_gate_not_met",
            "entities": 1,
            "relations": 1,
            "discovered": 0,
            "rejections": (("missing_chunk", 3), ("no_eligible_relation", 1)),
            "refusals": (),
            "hits": [("seed", "ok", 1.0, 1.0, "unknown", None, None, None, 4)],
            "scored": [],
            "store": ["graph_readiness", "load_semantic_graph", "supersession", "chunks_by_ids"],
        },
    )


def test_the_trusted_expansion_adds_budgeted_neighbours_and_drops_the_expired_one() -> None:
    snapshot = _run(_ExpiringStore(_semantic(4)), max_nodes=4)
    assert snapshot == EXPECTED_TRUSTED


def test_trusted_expansion_keeps_seed_calibration_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#graph-expansion-keeps-seed-calibration-binding."""
    retrieval, seed = _retrieval()
    query_set_digest = "a" * 64
    retrieval = replace(retrieval, calibration_id="calibration-a", query_set_digest=query_set_digest)
    store = _Store(_semantic(1))
    binding = {
        "generation_id": GENERATION,
        "corpus_fingerprint": CORPUS,
        "query_set_digest": query_set_digest,
    }
    artifact = SimpleNamespace(
        calibration_id="calibration-a",
        runtime=Calibration(_Embedder.name, threshold=0.85),
        **binding,
    )
    resolution = SimpleNamespace(status=CalibrationStatus.CERTIFIED, artifact=artifact)
    monkeypatch.setattr(store, "resolve_calibration", lambda: resolution, raising=False)

    matched = _run(store, retrieval=retrieval)
    assert [hit[0] for hit in matched["hits"]] == [seed.id, "candidate-000000"]

    resolution.artifact = SimpleNamespace(
        calibration_id="calibration-b",
        runtime=Calibration(_Embedder.name, threshold=0.8),
        **binding,
    )
    recalibrated = _run(store, retrieval=retrieval)

    assert recalibrated["hits"] == [_hit(hit) for hit in retrieval.hits]
    assert recalibrated["new_trusted"] == {}


def test_the_deferred_expansion_returns_scored_untrusted_candidates() -> None:
    snapshot = _run(_Store(_semantic(4)), defer=True, excluded=frozenset({"candidate-000002"}))
    assert snapshot == EXPECTED_DEFERRED


def test_the_metadata_first_expansion_fetches_text_only_for_ranked_unexcluded_ids() -> None:
    store = _MetadataFirstStore(_semantic(14))
    snapshot = _run(store, max_nodes=16, defer=True, excluded=frozenset({"candidate-000003"}))
    assert snapshot == EXPECTED_METADATA_FIRST
    assert "candidate-000003" not in store.batch_ids


def test_graph_first_keeps_finite_context_when_a_neighbor_cosine_is_undefined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#graph-ranking-rejects-nonfinite-cosines."""
    store = _MetadataFirstStore(_semantic(2))
    zero_vector_id = "candidate-000000"
    finite_neighbor_id = "candidate-000001"
    cosines = {zero_vector_id: float("nan"), finite_neighbor_id: 0.9}
    monkeypatch.setattr(store, "cosines_for", lambda ids, _vec: {chunk_id: cosines[chunk_id] for chunk_id in ids})
    retrieval, seed = _retrieval()
    request = ReasoningRequest(
        query="q",
        tenant_id="tenant-a",
        generation=GenerationSelection(GENERATION, PIPELINE, CORPUS),
        providers=ReasoningProviderPorts(retriever=lambda _: retrieval),
        policy=ReasoningPolicy(graph_expansion="one_hop"),
        budget=ReasoningBudget(max_graph_nodes=3, max_graph_hops=1),
    )
    direct = [ScoredChunk(seed, 1.0)]
    direct.extend(ScoredChunk(_trusted(f"direct-{index}").chunk, 0.8) for index in range(9))
    raw = RetrievalResult("q", direct, retrieval.gap_warning, retrieval.staleness)

    expansion = service._expand_semantic_graph(
        cast(Any, store), request, retrieval, None, _Embedder(), defer_trust_evaluation=True,
    )
    context = graph_expansion.assemble_graph_first_context(raw, expansion.scored_candidates)

    assert [hit.chunk.id for hit in context.hits] == [
        *(hit.chunk.id for hit in direct[:8]), finite_neighbor_id, "direct-7",
    ]


def test_a_request_without_a_generation_projects_the_store_graph() -> None:
    retrieval, _ = _retrieval()
    snapshot = _run(
        _Store(_semantic(2)),
        retrieval=replace(retrieval, generation_id=None),
        generation=GenerationSelection(None, None, None),
    )
    assert snapshot == EXPECTED_STORE_PROJECTION


EXPECTED_TRUSTED: dict[str, Any] = {'readiness': 'ready',
 'gate_reason': None,
 'entities': 1,
 'relations': 1,
 'discovered': 2,
 'rejected': 2,
 'rejections': (('budget', 1), ('temporal_expired', 1)),
 'refusals': (),
 'seed_activations': {'supports': 1},
 'accepted': {'supports': 2},
 'new_trusted': {'supports': 2},
 'diagnostics': 0,
 'policy': 64,
 'scored': [],
 'hits': [('seed', 'ok', 1.0, 1.0, 'unknown', None, None, None, 4),
          ('candidate-000000', 'ok', 0.9, 0.999665, 'unknown', None, 'dense_cosine', None, 300),
          ('candidate-000002', 'ok', 0.9, 0.999665, 'unknown', None, 'dense_cosine', None, 300)],
 'result': (False, '', True, 'certified', 'tenant-a', GENERATION, 'p', 'c'),
 'metrics': [('increment', 'recall_graph_query_total', 1, ()),
             ('increment', 'recall_graph_expansion_total', 1, ()),
             ('increment', 'recall_graph_candidates_total', 2, ()),
             ('increment', 'recall_graph_rejected_candidates_total', 2, ()),
             ('increment', 'recall_graph_diagnostics_total', 0, ()),
             ('increment', 'recall_graph_policy_total', 1, (('policy', POLICY_PREFIX),)),
             ('increment', 'recall_graph_candidates_rejected_total', 1, (('reason', 'budget'),)),
             ('increment', 'recall_graph_candidates_rejected_total', 1, (('reason', 'temporal_expired'),)),
             ('observe', 'recall_graph_latency_ms', ())],
 'spans': ['graph_readiness_check_ms',
           'projection_load_ms',
           'candidate_fetch_ms',
           'query_embedding_ms',
           'cosine_rescoring_ms',
           'trust_reevaluation_ms'],
 'counters': {'candidate_count': 2,
              'candidate_fetched_count': 3,
              'candidate_payload_bytes': 957,
              'candidate_scored_count': 2,
              'trust_reevaluated_count': 2,
              'query_clauses': 1},
 'values': {'graph_readiness': 'ready'},
 'store': ['graph_readiness', 'load_semantic_graph', 'supersession', 'chunks_by_ids', 'cosines_for']}

EXPECTED_DEFERRED: dict[str, Any] = {'readiness': 'ready',
 'gate_reason': None,
 'entities': 1,
 'relations': 1,
 'discovered': 3,
 'rejected': 0,
 'rejections': (),
 'refusals': (),
 'seed_activations': {'supports': 1},
 'accepted': {'supports': 3},
 'new_trusted': {},
 'diagnostics': 0,
 'policy': 64,
 'scored': [('candidate-000000', 0.9, 'dense_cosine', 300),
            ('candidate-000001', 0.9, 'dense_cosine', 300),
            ('candidate-000003', 0.9, 'dense_cosine', 300)],
 'hits': [('seed', 'ok', 1.0, 1.0, 'unknown', None, None, None, 4)],
 'result': (False, '', True, 'certified', 'tenant-a', GENERATION, 'p', 'c'),
 'metrics': [('increment', 'recall_graph_query_total', 1, ()),
             ('increment', 'recall_graph_expansion_total', 1, ()),
             ('increment', 'recall_graph_candidates_total', 3, ()),
             ('increment', 'recall_graph_rejected_candidates_total', 0, ()),
             ('increment', 'recall_graph_diagnostics_total', 0, ()),
             ('increment', 'recall_graph_policy_total', 1, (('policy', POLICY_PREFIX),)),
             ('observe', 'recall_graph_latency_ms', ())],
 'spans': ['graph_readiness_check_ms',
           'projection_load_ms',
           'candidate_fetch_ms',
           'query_embedding_ms',
           'cosine_rescoring_ms'],
 'counters': {'candidate_count': 3,
              'candidate_fetched_count': 3,
              'candidate_payload_bytes': 957,
              'candidate_scored_count': 3,
              'query_clauses': 1},
 'values': {'graph_readiness': 'ready'},
 'store': ['graph_readiness', 'load_semantic_graph', 'supersession', 'chunks_by_ids', 'cosines_for']}

EXPECTED_METADATA_FIRST: dict[str, Any] = {'readiness': 'ready',
 'gate_reason': None,
 'entities': 1,
 'relations': 1,
 'discovered': 13,
 'rejected': 0,
 'rejections': (),
 'refusals': (),
 'seed_activations': {'supports': 1},
 'accepted': {'supports': 13},
 'new_trusted': {},
 'diagnostics': 0,
 'policy': 64,
 'scored': [('candidate-000000', 0.9, 'dense_cosine', 300),
            ('candidate-000001', 0.9, 'dense_cosine', 300),
            ('candidate-000002', 0.9, 'dense_cosine', 300),
            ('candidate-000004', 0.9, 'dense_cosine', 300),
            ('candidate-000005', 0.9, 'dense_cosine', 300),
            ('candidate-000006', 0.9, 'dense_cosine', 300),
            ('candidate-000007', 0.9, 'dense_cosine', 300),
            ('candidate-000008', 0.9, 'dense_cosine', 300),
            ('candidate-000009', 0.9, 'dense_cosine', 300),
            ('candidate-000010', 0.9, 'dense_cosine', 300)],
 'hits': [('seed', 'ok', 1.0, 1.0, 'unknown', None, None, None, 4)],
 'result': (False, '', True, 'certified', 'tenant-a', GENERATION, 'p', 'c'),
 'metrics': [('increment', 'recall_graph_query_total', 1, ()),
             ('increment', 'recall_graph_expansion_total', 1, ()),
             ('increment', 'recall_graph_candidates_total', 13, ()),
             ('increment', 'recall_graph_rejected_candidates_total', 0, ()),
             ('increment', 'recall_graph_diagnostics_total', 0, ()),
             ('increment', 'recall_graph_policy_total', 1, (('policy', POLICY_PREFIX),)),
             ('observe', 'recall_graph_latency_ms', ())],
 'spans': ['graph_readiness_check_ms',
           'projection_load_ms',
           'query_embedding_ms',
           'cosine_rescoring_ms',
           'candidate_fetch_ms'],
 'counters': {'candidate_count': 13,
              'candidate_fetched_count': 10,
              'candidate_payload_bytes': 3190,
              'candidate_scored_count': 13,
              'query_clauses': 1},
 'values': {'graph_readiness': 'ready'},
 'store': ['graph_readiness',
           'load_semantic_graph',
           'supersession',
           'chunk_metadata_by_ids',
           'cosines_for',
           'chunks_by_ids']}

EXPECTED_STORE_PROJECTION: dict[str, Any] = {'readiness': 'ready',
 'gate_reason': None,
 'entities': 1,
 'relations': 1,
 'discovered': 2,
 'rejected': 0,
 'rejections': (),
 'refusals': (),
 'seed_activations': {'supports': 1},
 'accepted': {'supports': 2},
 'new_trusted': {'supports': 2},
 'diagnostics': 0,
 'policy': 64,
 'scored': [],
 'hits': [('seed', 'ok', 1.0, 1.0, 'unknown', None, None, None, 4),
          ('candidate-000000', 'ok', 0.9, 0.999665, 'unknown', None, 'dense_cosine', None, 300),
          ('candidate-000001', 'ok', 0.9, 0.999665, 'unknown', None, 'dense_cosine', None, 300)],
 'result': (False, '', True, 'certified', 'tenant-a', None, 'p', 'c'),
 'metrics': [('increment', 'recall_graph_query_total', 1, ()),
             ('increment', 'recall_graph_expansion_total', 1, ()),
             ('increment', 'recall_graph_candidates_total', 2, ()),
             ('increment', 'recall_graph_rejected_candidates_total', 0, ()),
             ('increment', 'recall_graph_diagnostics_total', 0, ()),
             ('increment', 'recall_graph_policy_total', 1, (('policy', POLICY_PREFIX),)),
             ('observe', 'recall_graph_latency_ms', ())],
 'spans': ['graph_readiness_check_ms',
           'projection_load_ms',
           'candidate_fetch_ms',
           'query_embedding_ms',
           'cosine_rescoring_ms',
           'trust_reevaluation_ms'],
 'counters': {'candidate_count': 2,
              'candidate_fetched_count': 2,
              'candidate_payload_bytes': 638,
              'candidate_scored_count': 2,
              'trust_reevaluated_count': 2,
              'query_clauses': 1},
 'values': {'graph_readiness': 'ready'},
 'store': ['graph_readiness',
           'supersession',
           'iter_chunks',
           'load_semantic_graph',
           'supersession',
           'chunks_by_ids',
           'cosines_for']}


def test_existing_direct_hit_does_not_consume_a_graph_slot() -> None:
    """Red proof: red_proofs.toml#graph-expansion-excludes-direct-before-budget."""
    snapshot = _run(
        _Store(_semantic(2)),
        max_nodes=2,
        defer=True,
        excluded=frozenset({"candidate-000000"}),
    )

    assert [row[0] for row in snapshot["scored"]] == ["candidate-000001"]


def test_full_post_trust_window_can_replace_one_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#graph-expansion-budgets-tail-replacement."""
    monkeypatch.setattr(
        "recall.application.semantic_graph_cache.runtime_environment", lambda: {"RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN": "0.05"}
    )
    retrieval, _ = _retrieval()
    tail = replace(_trusted("tail"), cosine=0.1)
    retrieval = replace(retrieval, hits=[retrieval.hits[0], *(_trusted(f"direct-{i}") for i in range(3)), tail])

    snapshot = _run(_Store(_semantic(2)), retrieval=retrieval)

    assert [row[0] for row in snapshot["hits"]] == ["seed", "direct-0", "direct-1", "direct-2", "candidate-000000"]


def test_neighbor_membership_is_read_once_for_multiple_relations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#graph-expansion-groups-shared-neighbors."""
    semantic = _semantic(3)
    (relation,) = semantic.relations
    semantic = replace(semantic, relations=(relation, replace(relation, id="second", relation="references")))
    original_indexes = semantic_graph_cache._semantic_graph_indexes
    membership_reads: list[str] = []
    index_calls = 0

    class Membership(dict):
        def get(self, key, default=None):
            membership_reads.append(key)
            return super().get(key, default)

    def indexes(graph):
        nonlocal index_calls
        index_calls += 1
        index = original_indexes(graph)
        if index_calls == 2:
            return replace(index, chunks_by_entity=Membership(index.chunks_by_entity))
        return index

    monkeypatch.setattr(semantic_graph_cache, "_semantic_graph_indexes", indexes)
    snapshot = _run(_Store(semantic))

    assert snapshot["accepted"] == {"supports": 3, "references": 3}
    assert membership_reads.count(relation.object_id) == 1


def test_tail_replacement_preserves_an_oversized_direct_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#graph-expansion-keeps-oversized-direct-result."""
    monkeypatch.setattr(
        "recall.application.semantic_graph_cache.runtime_environment", lambda: {"RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN": "0.05"}
    )
    retrieval, _ = _retrieval()
    tail = replace(_trusted("tail"), cosine=0.1)
    direct = [retrieval.hits[0], *(_trusted(f"direct-{i}") for i in range(3)), tail, _trusted("overflow")]

    snapshot = _run(_Store(_semantic(2)), retrieval=replace(retrieval, hits=direct))

    assert [row[0] for row in snapshot["hits"]] == [hit.chunk.id for hit in direct]
    assert "chunks_by_ids" not in snapshot["store"]



def test_rejected_relations_do_not_increment_candidate_totals() -> None:
    """Red proof: red_proofs.toml#graph-rejection-totals-count-only-candidates."""
    semantic = _semantic(2)
    (relation,) = semantic.relations
    rejected = replace(relation, id="without-trusted-evidence", evidence_chunk_ids=("other-seed",))
    snapshot = _run(_Store(replace(semantic, relations=(relation, rejected))))

    assert snapshot["rejections"] == (("relation_evidence_not_trusted", 1),)
    assert snapshot["rejected"] == 0
    assert ("increment", "recall_graph_rejected_candidates_total", 0, ()) in snapshot["metrics"]
    assert (
        "increment", "recall_graph_relations_rejected_total", 1, (("reason", "relation_evidence_not_trusted"),)
    ) in snapshot["metrics"]


def test_prefetch_keeps_an_already_normalized_metadata_mapping() -> None:
    """Red proof: red_proofs.toml#graph-metadata-prefetch-keeps-normalized-mapping."""
    from contextlib import nullcontext

    chunk = Chunk("candidate", "candidate.md", "", {"file": "candidate.md"})
    metadata = {chunk.id: chunk}
    request = SimpleNamespace(generation=SimpleNamespace(generation_id=GENERATION))

    loaded = graph_expansion._load_candidate_metadata(
        cast(Any, object()),
        cast(Any, request),
        lambda _ids: metadata,
        (chunk.id,),
        lambda *_args: nullcontext(),
    )

    assert loaded is metadata
