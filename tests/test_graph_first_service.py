from __future__ import annotations

from recall.application import graph_projection as _s5b_graph_projection
from recall.application import reasoning_engine as _s5b_reasoning_engine
from recall.application import retrieval as _s5b_retrieval

from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from recall.graph_first import MAX_GRAPH_FIRST_CANDIDATES
from recall.index_graph import build_semantic_graph
from recall.reasoning_graph import build_reasoning_graph
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall_mcp import graph_first_api, service
from scripts.summarize_graph_first_batch import _hits


NOW = datetime(2026, 8, 28, tzinfo=UTC)


def _graph():
    return build_semantic_graph(
        [
            Chunk(
                "c1",
                "release.md",
                "Release decision",
                {
                    "file": "release.md",
                    "recall_graph": {
                        "entities": [
                            {"name": "Release", "kind": "project"},
                            {"name": "Deploy", "kind": "service"},
                        ],
                        "relations": [
                            {
                                "relation": "supports",
                                "subject": "Release",
                                "object": "Deploy",
                            }
                        ],
                    },
                },
            ),
            Chunk("c2", "deploy.md", "Deploy procedure", {"file": "deploy.md", "service": "Deploy"}),
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
    )


def _result(query: str, ids: tuple[str, ...]) -> TrustedResult:
    hits = [
        TrustedHit(
            chunk=Chunk(chunk_id, f"{chunk_id}.md", f"trusted {chunk_id}"),
            cosine=0.9 - index * 0.01,
            confidence=0.9,
            verdict="ok",
            provenance=Provenance(f"{chunk_id}.md", f"{chunk_id}.md", index, NOW),
            validity=Validity(NOW, None, None),
        )
        for index, chunk_id in enumerate(ids)
    ]
    return TrustedResult(
        query=query,
        hits=hits,
        abstained=not hits,
        reason="" if hits else "retrieval_gap",
        gap_warning=not hits,
        staleness=StalenessReport(False, NOW, timedelta(days=1), timedelta(days=2)),
        calibration_status="certified",
        tenant_id="tenant-a",
        generation_id="generation-a",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
    )


class _Store:
    tenant = "tenant-a"
    generation_id = "generation-a"

    def __init__(self):
        self.load_calls = 0

    def generation_binding(self):
        return {
            "generation_id": self.generation_id,
            "pipeline_fingerprint": "p" * 64,
            "corpus_fingerprint": "c" * 64,
        }

    def graph_readiness(self):
        return _graph().readiness()

    def load_semantic_graph(self, generation_id=None):
        assert generation_id == self.generation_id
        self.load_calls += 1
        return _graph()


def test_graph_first_builds_candidates_before_trusted_retrieval(monkeypatch):
    calls: list[str] = []

    def fake_retrieve(_store, _embedder, query, _source, _k, _calibration, _policy):
        calls.append(query)
        ids = ("c1",) if query == "release procedure" else ("c2",)
        return type("Wrapper", (), {"result": _result(query, ids)})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    response = service.graph_first_retrieval(
        _Store(),
        object(),
        "release procedure",
        mode="hybrid",
        expected_generation_id="generation-a",
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "complete"
    assert response["diagnostics"]["graph"]["readiness"] == "ready"
    assert response["diagnostics"]["retrieval_calls"] == len(calls)
    assert calls[0] == "release procedure"
    assert len(response["candidate_queries"]) <= 3
    assert response["new_trusted_chunk_ids"] == ["c2"]


def test_graph_first_reuses_semantic_graph_for_one_generation(monkeypatch):
    """Node graph-first-cache-001: mutate the cache call to direct loading and this fails."""
    service._reset_graph_projection_cache()
    store = _Store()

    def fake_retrieve(_store, _embedder, query, _source, _k, _calibration, _policy):
        ids = ("c1",) if query == "release procedure" else ("c2",)
        return type("Wrapper", (), {"result": _result(query, ids)})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    for _ in range(2):
        response = service.graph_first_retrieval(
            store,
            object(),
            "release procedure",
            mode="hybrid",
            expected_generation_id="generation-a",
            policy=TrustPolicy.development(),
        )
        assert response["status"] == "complete"
        assert response["diagnostics"]["graph"]["readiness"] == "ready"

    assert store.load_calls == 1  # Failure reason under mutation: direct loader runs twice.


def test_graph_first_drops_a_candidate_judged_under_another_trust_state(monkeypatch):
    """The merge reports the baseline's trust state, so a candidate must carry the same one.

    Red proof: red_proofs.toml#expansion-binding-ignores-trust-state.
    """

    def fake_retrieve(_store, _embedder, query, _source, _k, _calibration, _policy):
        if query == "release procedure":
            return type("Wrapper", (), {"result": _result(query, ("c1",))})()
        result = replace(_result(query, ("c2",)), trust_state="degraded")
        return type("Wrapper", (), {"result": result})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    response = service.graph_first_retrieval(
        _Store(),
        object(),
        "release procedure",
        mode="hybrid",
        expected_generation_id="generation-a",
        policy=TrustPolicy.development(),
    )

    assert response["new_trusted_chunk_ids"] == []
    assert set(response["diagnostics"]["provider_failures"]) == {"ValueError"}



class _PromotingStore(_Store):
    """A store whose active generation moves on right after the call first reads it."""

    def __init__(self):
        super().__init__()
        self.pinned: str | None = None
        self.promoted = False

    @contextmanager
    def snapshot(self):
        if self.pinned is not None:
            yield self.pinned
            return
        self.pinned = self.generation_id
        try:
            yield self.pinned
        finally:
            self.pinned = None

    def generation_binding(self):
        binding = {**super().generation_binding(), "generation_id": self.pinned or self.generation_id}
        if not self.promoted:
            self.promoted = True
            self.generation_id = "generation-b"
        return binding

    def load_semantic_graph(self, generation_id=None):
        self.load_calls += 1
        return _graph()


def test_graph_first_keeps_one_generation_through_a_promotion(monkeypatch):
    """Every retrieval of one graph-first call sees the generation the call started on.

    Red proof: red_proofs.toml#query-construction-reads-without-one-snapshot.
    """
    store = _PromotingStore()

    def pinned_retrieve(_store, _embedder, query, _source, _k, _calibration, _policy):
        ids = ("c1",) if query == "release procedure" else ("c2",)
        with store.snapshot() as generation_id:
            result = replace(_result(query, ids), generation_id=generation_id)
        return type("Wrapper", (), {"result": result})()

    monkeypatch.setattr(service, "_retrieve_trusted", pinned_retrieve)
    try:
        response = service.graph_first_retrieval(
            store,
            object(),
            "release procedure",
            mode="hybrid",
            policy=TrustPolicy.development(),
        )
    except ValueError as exc:
        response = {"escaped_error": str(exc)}

    assert "escaped_error" not in response
    assert response["new_trusted_chunk_ids"] == ["c2"]
    assert response["diagnostics"]["provider_failures"] == []

def test_graph_first_fails_closed_on_generation_mismatch(monkeypatch):
    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("retrieval must not run")

    monkeypatch.setattr(service, "_retrieve_trusted", fail)
    response = service.graph_first_retrieval(
        _Store(),
        object(),
        "release procedure",
        expected_generation_id="wrong-generation",
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "refused"
    assert response["refusal_reason"] == "generation_mismatch"
    assert not called


def test_graph_first_forwards_security_context_and_hides_unscoped_graph(monkeypatch):
    calls: list[dict[str, object]] = []
    security_policy = SourceSecurityPolicy((SourceRule("public", classification="public"),))
    access_context = AccessContext("alice", "tenant-a", clearance="public")

    def fake_retrieve(*args, **kwargs):
        calls.append(kwargs)
        return type("Wrapper", (), {"result": _result(args[2], ("c1",))})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    response = service.graph_first_retrieval(
        _Store(),
        object(),
        "release procedure",
        mode="hybrid",
        policy=TrustPolicy.development(),
        security_policy=security_policy,
        access_context=access_context,
    )

    assert calls == [{"security_policy": security_policy, "access_context": access_context}]
    assert response["candidate_queries"] == []
    assert response["diagnostics"]["graph"]["reason"] == "security_policy_requires_scoped_graph"


def test_reasoning_proposals_receive_an_authorized_graph(monkeypatch):
    chunks = (
        Chunk("public", "public/memo.md", "public text", {"file": "public/memo.md"}),
        Chunk("secret", "secret/memo.md", "secret text", {"file": "secret/memo.md"}),
    )
    graph = build_reasoning_graph(
        chunks,
        tenant_id="tenant-a",
        generation_id="generation-a",
        include_text=True,
    )
    policy = SourceSecurityPolicy(
        (
            SourceRule("public", classification="public"),
            SourceRule("secret", classification="confidential", principals=frozenset({"admin"})),
        )
    )
    context = AccessContext("alice", "tenant-a", clearance="confidential")

    class Store:
        tenant = "tenant-a"

    def fake_retrieve(*_args, **_kwargs):
        return type("Wrapper", (), {"result": _result("q", ("public",))})()

    def fake_reason(request):  # type: ignore[no-untyped-def]
        retrieval = request.providers.retriever(request)
        graph_provider = request.providers.graph_provider
        proposal_provider = request.providers.proposal_provider
        assert graph_provider is not None
        assert proposal_provider is not None
        authorized = graph_provider(request, retrieval)
        assert {node.source for node in authorized.nodes} == {"public/memo.md"}
        proposal_provider(request, authorized, retrieval)
        return ()

    monkeypatch.setattr(_s5b_retrieval, "_retrieve_trusted", fake_retrieve)
    monkeypatch.setattr(_s5b_graph_projection, "_store_graph", lambda *_args, **_kwargs: graph)
    monkeypatch.setattr(_s5b_reasoning_engine, "reason", fake_reason)

    assert service.reasoning_query(
        Store(),
        object(),
        "q",
        policy=TrustPolicy.development(),
        security_policy=policy,
        access_context=context,
    ) == ()


def _raised(call) -> BaseException | None:
    try:
        call()
    except Exception as exc:
        return exc
    return None


def test_graph_first_refuses_each_invalid_argument_before_reading_the_store():
    """red_proofs.toml#graph-first-argument-check-skipped"""

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"store read {name}")

    def run(**kwargs):
        return lambda: graph_first_api.graph_first_retrieval(Untouched(), object(), **kwargs)

    observed = [
        (type(exc).__name__, str(exc))
        for exc in (
            _raised(run(query="q", mode="graph")),
            _raised(run(query="q", max_candidates=0)),
            _raised(run(query="q", max_candidates=MAX_GRAPH_FIRST_CANDIDATES + 1)),
            _raised(run(query="   ")),
        )
        if exc is not None
    ]
    assert observed == [
        ("ValueError", "mode must be 'entity', 'relation', or 'hybrid'"),
        ("ValueError", f"max_candidates must be between 1 and {MAX_GRAPH_FIRST_CANDIDATES}"),
        ("ValueError", f"max_candidates must be between 1 and {MAX_GRAPH_FIRST_CANDIDATES}"),
        ("ValueError", "query must be non-empty"),
    ]


class _NotReady:
    ready = False


def _graph_reason(semantic_fn, store=None, store_graph_fn=None):
    def retrieve(_store, _embedder, query, *_args, **_kwargs):
        return type("Wrapper", (), {"result": _result(query, ("c1",))})()

    extra = {} if store_graph_fn is None else {"_store_graph_fn": store_graph_fn}
    response = graph_first_api.graph_first_retrieval(
        store or _Store(),
        object(),
        "release procedure",
        policy=TrustPolicy.development(),
        _retrieve_trusted_fn=retrieve,
        _cached_semantic_graph_fn=semantic_fn,
        **extra,
    )
    graph = response["diagnostics"]["graph"]
    return graph["readiness"], graph["reason"], len(response["candidate_queries"])


def test_graph_first_names_why_the_semantic_graph_was_not_used():
    """red_proofs.toml#graph-first-graph-checks-skipped"""

    def fails(*_args):
        raise RuntimeError("graph store down")

    class NotReadyStore(_Store):
        def graph_readiness(self):
            return _NotReady()

    class LoaderlessStore:
        tenant = "tenant-a"
        generation_id = "generation-a"
        generation_binding = _Store.generation_binding
        graph_readiness = _Store.graph_readiness

    store_graph = type("Projection", (), {"semantic_graph": _graph()})()
    observed = [
        _graph_reason(lambda *_args: _graph()),
        _graph_reason(lambda *_args: None),
        _graph_reason(lambda *_args: _graph(), store=NotReadyStore()),
        _graph_reason(lambda *_args: replace(_graph(), tenant_id="tenant-b")),
        _graph_reason(lambda *_args: replace(_graph(), generation_id="generation-b")),
        _graph_reason(lambda *_args: replace(_graph(), pipeline_fingerprint="q" * 64)),
        _graph_reason(lambda *_args: replace(_graph(), corpus_fingerprint="d" * 64)),
        _graph_reason(fails),
        _graph_reason(fails, store=LoaderlessStore(), store_graph_fn=lambda *_a, **_k: store_graph),
    ]
    assert observed == [
        ("ready", None, 2),
        ("not_ready", "graph_not_ready", 0),
        ("not_ready", "graph_not_ready", 0),
        ("not_ready", "tenant_mismatch", 0),
        ("not_ready", "generation_mismatch", 0),
        ("not_ready", "pipeline_mismatch", 0),
        ("not_ready", "corpus_mismatch", 0),
        ("not_ready", "RuntimeError", 0),
        ("ready", None, 2),
    ]


def test_graph_first_payload_counts_failed_candidates_and_fills_the_store_identity():
    """red_proofs.toml#graph-first-candidate-failure-dropped"""

    def retrieve(_store, _embedder, query, *_args, **_kwargs):
        if query != "release procedure":
            raise LookupError("candidate retrieval down")
        result = replace(_result(query, ("c1",)), tenant_id=None, generation_id=None)
        return type("Wrapper", (), {"result": result})()

    response = graph_first_api.graph_first_retrieval(
        _Store(),
        object(),
        "release procedure",
        policy=TrustPolicy.development(),
        _retrieve_trusted_fn=retrieve,
        _cached_semantic_graph_fn=lambda *_args: _graph(),
    )
    graph = response["diagnostics"]["graph"]
    assert isinstance(graph.pop("latency_ms"), float)
    assert list(response) == [
        "status", "mode", "generation", "baseline_retrieval", "candidate_queries",
        "candidate_retrievals", "retrieval", "new_trusted_chunk_ids", "diagnostics",
    ]
    assert response["status"] == "complete"
    assert response["mode"] == "hybrid"
    assert response["generation"] == {
        "generation_id": "generation-a",
        "pipeline_fingerprint": "p" * 64,
        "corpus_fingerprint": "c" * 64,
    }
    assert [query["query"] for query in response["candidate_queries"]] == [
        "release procedure Release",
        "release procedure Deploy supports",
    ]
    assert response["candidate_retrievals"] == []
    for key in ("baseline_retrieval", "retrieval"):
        assert response[key]["tenant_id"] == "tenant-a"
        assert response[key]["generation_id"] == "generation-a"
        assert [hit["chunk_id"] for hit in response[key]["hits"]] == ["c1"]
    assert response["new_trusted_chunk_ids"] == []
    assert response["diagnostics"] == {
        "retrieval_calls": 3,
        "model_calls": 0,
        "token_cost": 0,
        "graph": {
            "readiness": "ready",
            "reason": None,
            "entities_inspected": 4,
            "mentions_inspected": 5,
            "relations_inspected": 1,
            "diagnostics_encountered": 0,
            "candidates_discovered": 2,
            "candidates_accepted": 2,
            "candidates_rejected": 0,
            "candidate_retrieval_failures": 2,
        },
        "new_trusted_items": 0,
        "provider_failures": ["LookupError", "LookupError"],
    }


def test_graph_first_summary_scores_direct_baseline_retrieval():
    payload = {
        "hits": [
            {
                "source": "file:///memory/governing-memo.md",
                "verdict": "ok",
            }
        ]
    }

    assert _hits(payload) == {"file:///memory/governing-memo.md"}


def test_graph_first_counts_failed_candidate_retrievals(monkeypatch):
    """Red proof: red_proofs.toml#graph-first-counts-retrieval-attempts."""
    calls = []

    def retrieve(_store, _embedder, query, *_args):
        calls.append(query)
        if len(calls) > 1:
            raise RuntimeError("candidate unavailable")
        return type("Wrapper", (), {"result": _result(query, ("c1",))})()

    monkeypatch.setattr(service, "_retrieve_trusted", retrieve)
    response = service.graph_first_retrieval(_Store(), object(), "release procedure")

    assert response["candidate_queries"]
    assert response["diagnostics"]["graph"]["candidate_retrieval_failures"] == len(calls) - 1
    assert response["diagnostics"]["retrieval_calls"] == len(calls)
