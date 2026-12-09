from __future__ import annotations

from recall_mcp import graph_projection as _s5b_graph_projection
from recall_mcp import reasoning_engine as _s5b_reasoning_engine
from recall_mcp import retrieval as _s5b_retrieval

from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from recall.semantic_graph import build_semantic_graph
from recall.reasoning_graph import build_reasoning_graph
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall_mcp import service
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
        Chunk("public", "public/memo.md", "public text", {"file": "memo.md"}),
        Chunk("secret", "secret/memo.md", "secret text", {"file": "memo.md"}),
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
