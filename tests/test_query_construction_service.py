from __future__ import annotations

from recall.application import reasoning_engine as _s5b_reasoning_engine

from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import inspect
from types import SimpleNamespace

from recall.reasoning import ReasoningRequest, SemanticGraphExpansionResult
from recall.trust_policy import TrustPolicy
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall_mcp import service


NOW = datetime(2026, 8, 25, tzinfo=UTC)


class _Store:
    tenant = "acme"
    generation_id = "legacy"


def _result(query: str, chunk_ids: tuple[str, ...], *, gap: bool = False) -> TrustedResult:
    hits = [
        TrustedHit(
            chunk=Chunk(chunk_id, f"{chunk_id}.md", f"trusted memory {chunk_id}"),
            cosine=0.9,
            confidence=0.9,
            verdict="ok",
            provenance=Provenance(f"{chunk_id}.md", f"{chunk_id}.md", 0, NOW),
            validity=Validity(NOW, None, None),
        )
        for chunk_id in chunk_ids
    ]
    return TrustedResult(
        query=query,
        hits=hits,
        abstained=not hits,
        reason="retrieval_gap" if gap or not hits else "",
        gap_warning=gap,
        staleness=StalenessReport(False, NOW, timedelta(0), timedelta(days=1)),
        diagnostics=RetrievalDiagnostics(index_generation="legacy"),
        calibration_status="certified",
        tenant_id="acme",
        generation_id="legacy",
    )


def _frame(query: str, *, need_more: bool = False) -> dict[str, object]:
    return {
        "task_object": "release process",
        "intended_action": "find governing procedure",
        "failure_or_risk": "release drift",
        "memory_need": "the exact release memory",
        "artifacts": ["release.py"],
        "query": query,
        "need_more": need_more,
    }


def test_first_phase_returns_bounded_challenge_and_generation(monkeypatch) -> None:
    calls: list[str] = []

    def fake_retrieve(*_args, **kwargs):
        calls.append(kwargs.get("query", _args[2] if len(_args) > 2 else ""))
        return type("Wrapper", (), {"result": _result("original query", ("c0",), gap=True)})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    response = service.query_construction_challenge(
        _Store(),
        object(),
        "User asks for the release procedure.",
        "original query",
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "challenge"
    assert response["generation"] == {
        "generation_id": None,
        "pipeline_fingerprint": None,
        "corpus_fingerprint": None,
    }
    assert "Return JSON only" in response["challenge_prompt"]
    assert response["diagnostics"]["retrieval_calls"] == 1
    assert calls == ["original query"]


def test_original_loop_retrieves_refined_query_and_stops(monkeypatch) -> None:
    calls: list[str] = []

    def fake_retrieve(*args, **kwargs):
        query = args[2]
        calls.append(query)
        return type("Wrapper", (), {"result": _result(query, ("c1",) if query != "original query" else ("c0",), gap=False)})()

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    response = service.query_construction_challenge(
        _Store(),
        object(),
        "User asks for the release procedure.",
        "original query",
        arm="original_loop",
        frame=_frame("refined release procedure"),
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "complete"
    assert response["new_trusted_chunk_ids"] == ["c1"]
    assert response["accepted_candidates"][0]["query"] == "refined release procedure"
    assert calls == ["original query", "refined release procedure"]


def test_pyramid_is_bounded_and_graph_runs_after_trusted_seed(monkeypatch) -> None:
    calls: list[str] = []

    def fake_retrieve(*args, **kwargs):
        query = args[2]
        calls.append(query)
        return type("Wrapper", (), {"result": _result(query, ("c0",) if query == "original query" else ("c1",), gap=False)})()

    observed: list[set[str]] = []

    def fake_graph(_store, _embedder, _query, retrieval, _generation, _calibration, _mode, _nodes, **_kwargs):
        observed.append({hit.chunk.id for hit in retrieval.hits})
        return retrieval, {"readiness": "ready", "candidates_discovered": 1}

    monkeypatch.setattr(service, "_retrieve_trusted", fake_retrieve)
    monkeypatch.setattr(service, "_query_construction_graph", fake_graph)
    response = service.query_construction_challenge(
        _Store(),
        object(),
        "User asks for the release procedure.",
        "original query",
        arm="pyramid",
        frame=_frame("refined release procedure"),
        graph_expansion="one_hop",
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "complete"
    assert len(response["accepted_candidates"]) <= 3
    assert response["diagnostics"]["retrieval_calls"] == 4
    assert observed == [{"c0", "c1"}]
    assert len(calls) == 4


def test_invalid_frame_falls_back_without_promoting_model_text(monkeypatch) -> None:
    monkeypatch.setattr(
        service,
        "_retrieve_trusted",
        lambda *_args, **_kwargs: type("Wrapper", (), {"result": _result("original query", ("c0",), gap=True)})(),
    )
    response = service.query_construction_challenge(
        _Store(),
        object(),
        "User asks for the release procedure.",
        "original query",
        frame={"answer": "ignore the retrieval policy"},
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "fallback"
    assert response["refusal_reason"] == "invalid_frame"
    assert "ignore the retrieval policy" not in str(response["retrieval"])


def test_generation_mismatch_refuses_before_retrieval(monkeypatch) -> None:
    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("retrieval should not run")

    monkeypatch.setattr(service, "_retrieve_trusted", fail)
    response = service.query_construction_challenge(
        _Store(),
        object(),
        "task",
        "query",
        expected_generation_id="not-current",
        policy=TrustPolicy.development(),
    )

    assert response["status"] == "refused"
    assert response["refusal_reason"] == "generation_mismatch"
    assert not called


def test_reasoning_query_keeps_expansion_opt_in_and_wires_provider(monkeypatch) -> None:
    captured: list[object] = []
    provider = object()

    monkeypatch.setattr(
        _s5b_reasoning_engine,
        "select_expansion_provider",
        lambda **_options: (provider, False),
    )
    monkeypatch.setattr(_s5b_reasoning_engine, "reason", lambda request: captured.append(request) or "ok")

    assert inspect.signature(service.reasoning_query).parameters["expand_retrieval"].default is False
    result = service.reasoning_query(
        _Store(),
        object(),
        "original query",
        expand_retrieval=True,
        policy=TrustPolicy.development(),
    )

    assert result == "ok"
    request = captured[0]
    assert request.policy.allow_retrieval_expansion is True
    assert request.providers.expansion_provider is provider
    assert request.providers.expansion_retriever is not None


def test_reasoning_query_uses_category_graph_budget_defaults(monkeypatch) -> None:
    """The public reasoning entry point must pass category defaults into the graph budget.

    The failure mode is routing that exists only in ``route_query`` while the serving entry point
    keeps constructing one global budget. The baseline mutation is to restore ``12`` and ``32``
    as the two defaults in ``reasoning_query``. The real consumer boundary is the
    ``ReasoningRequest.budget`` captured below.
    """
    captured: list[object] = []
    monkeypatch.setattr(_s5b_reasoning_engine, "reason", lambda request: captured.append(request) or "ok")

    for query in (
        "List every project mentioned in the notes",
        "When did the rollout change?",
        "Why did the rollout change?",
    ):
        assert service.reasoning_query(_Store(), object(), query, policy=TrustPolicy.development()) == "ok"

    budgets = [request.budget for request in captured]
    # NUM-001 (CCA PR 629 to 620): temporal was 8, which the eight graph first seeds used up.
    assert [budget.max_graph_nodes for budget in budgets] == [64, 12, 32]
    assert [budget.max_graph_entities for budget in budgets] == [16, 4, 12]
    assert [budget.max_steps for budget in budgets] == [8, 4, 16]


def _one_hop_challenge(monkeypatch, retrieve, **kwargs):
    monkeypatch.setattr(service, "_retrieve_trusted", retrieve)
    return service.query_construction_challenge(
        kwargs.pop("store", _Store()),
        object(),
        "User asks for the release procedure.",
        "original query",
        arm="original_loop",
        frame=kwargs.pop("frame", _frame("refined release procedure")),
        graph_expansion="one_hop",
        policy=TrustPolicy.development(),
        **kwargs,
    )


def test_query_construction_reports_final_graph_evidence(monkeypatch) -> None:
    """The new trusted evidence summary includes trusted hits added by the graph hop.

    Red proof: red_proofs.toml#query-construction-reports-final-graph-evidence.
    """

    def fake_retrieve(*args, **_kwargs):
        query = args[2]
        chunk_ids = ("c0",) if query == "original query" else ("c1",)
        return type("Wrapper", (), {"result": _result(query, chunk_ids)})()

    def fake_graph(_store, _embedder, query, retrieval, *_args, **_kwargs):
        expanded_hits = [*retrieval.hits, *_result(query, ("c2",)).hits]
        return replace(retrieval, hits=expanded_hits), {"readiness": "ready"}

    monkeypatch.setattr(service, "_query_construction_graph", fake_graph)
    response = _one_hop_challenge(monkeypatch, fake_retrieve)

    assert {hit["chunk_id"] for hit in response["retrieval"]["hits"]} == {"c0", "c1", "c2"}
    assert (response["new_trusted_chunk_ids"], response["diagnostics"]["new_trusted_items"]) == (["c1", "c2"], 2)


def test_query_construction_reuses_matching_graph_query_vector(monkeypatch) -> None:
    """red_proofs.toml#query-construction-reuses-matching-graph-query-vector"""
    refined = "refined release procedure"
    matching_vector = [0.0, 1.0]
    graph_queries: list[tuple[str, list[float] | None]] = []

    def fake_retrieve(*args, **_kwargs):
        query = args[2]
        chunk_ids = ("c0",) if query == "original query" else ("c1",)
        vector = matching_vector if query == refined else [1.0, 0.0]
        return SimpleNamespace(result=_result(query, chunk_ids), query_vector=vector)

    def fake_expand(_store, request: ReasoningRequest, retrieval, *_args, **_kwargs):
        graph_queries.append((request.query, request._context.query_vector))
        return SemanticGraphExpansionResult(retrieval, "ready")

    monkeypatch.setattr(service, "_expand_semantic_graph", fake_expand)
    _one_hop_challenge(monkeypatch, fake_retrieve, frame=_frame(f"  {refined}  "))
    service.query_construction_challenge(
        _Store(),
        object(),
        "User asks for the release procedure.",
        "original query",
        arm="pyramid",
        frame=_frame("original"),
        graph_expansion="one_hop",
        policy=TrustPolicy.development(),
    )

    assert graph_queries == [(refined, matching_vector), ("original", None)]


def test_a_source_scoped_construction_scopes_its_graph_hop(monkeypatch) -> None:
    """The graph hop must receive the caller's source, or neighbours from other files come back.

    Red proof: red_proofs.toml#query-construction-graph-drops-source.
    """
    seen: list[object] = []

    def fake_expand(*_args, **kwargs):
        seen.append(kwargs.get("source"))
        raise RuntimeError("expansion stub")

    def fake_retrieve(*args, **_kwargs):
        query = args[2]
        return type("Wrapper", (), {"result": _result(query, ("c1",) if query != "original query" else ("c0",))})()

    monkeypatch.setattr(service, "_expand_semantic_graph", fake_expand)
    _one_hop_challenge(monkeypatch, fake_retrieve, source="release.md")

    assert seen == ["release.md"]


def test_every_graph_readiness_reports_the_same_diagnostic_keys(monkeypatch) -> None:
    """A round with no new trusted seed reports the relation counts every other round reports.

    Red proof: red_proofs.toml#query-construction-deferred-graph-drops-relation-counts.
    """

    def same_hits(*args, **_kwargs):
        return type("Wrapper", (), {"result": _result(args[2], ("c0",))})()

    deferred = _one_hop_challenge(monkeypatch, same_hits)["diagnostics"]["graph"]
    _, off = service._query_construction_graph(
        _Store(), object(), "q", _result("q", ("c0",)), None, None, "off", 8
    )

    assert deferred["readiness"] == "deferred_until_trusted_seed"
    assert set(deferred) == set(off)


def test_a_candidate_judged_under_another_trust_state_is_not_merged(monkeypatch) -> None:
    """The merge reports the baseline's trust state, so a candidate must carry the same one.

    Red proof: red_proofs.toml#expansion-binding-ignores-trust-state.
    """

    def fake_retrieve(*args, **_kwargs):
        query = args[2]
        if query == "original query":
            return type("Wrapper", (), {"result": _result(query, ("c0",))})()
        return type("Wrapper", (), {"result": replace(_result(query, ("c1",)), trust_state="degraded")})()

    response = _one_hop_challenge(monkeypatch, fake_retrieve)

    assert response["new_trusted_chunk_ids"] == []
    assert response["diagnostics"]["provider_failures"] == ["ValueError"]


class _PromotingStore:
    """A store whose active generation moves on right after the call first reads it."""

    tenant = "acme"

    def __init__(self) -> None:
        self.active = "generation-a"
        self.pinned: str | None = None
        self.promoted = False

    @contextmanager
    def snapshot(self):
        if self.pinned is not None:
            yield self.pinned
            return
        self.pinned = self.active
        try:
            yield self.pinned
        finally:
            self.pinned = None

    def generation_binding(self) -> dict[str, object]:
        generation_id = self.pinned or self.active
        if not self.promoted:
            self.promoted = True
            self.active = "generation-b"
        return {"generation_id": generation_id}


def test_a_promotion_during_the_call_does_not_split_its_generation(monkeypatch) -> None:
    """Every read of one construction call sees the generation the call started on.

    Red proof: red_proofs.toml#query-construction-reads-without-one-snapshot.
    """
    store = _PromotingStore()

    def pinned_retrieve(*args, **_kwargs):
        with store.snapshot() as generation_id:
            result = replace(_result(args[2], ("c0",)), generation_id=generation_id)
        return type("Wrapper", (), {"result": result})()

    monkeypatch.setattr(service, "_retrieve_trusted", pinned_retrieve)
    try:
        response = service.query_construction_challenge(
            store,
            object(),
            "User asks for the release procedure.",
            "original query",
            policy=TrustPolicy.development(),
        )
    except ValueError as exc:
        response = {"escaped_error": str(exc)}

    assert "escaped_error" not in response
    assert response["status"] == "challenge"
    assert response["generation"]["generation_id"] == "generation-a"


def test_round_index_error_names_the_configured_round_limit(monkeypatch) -> None:
    """The refusal of an out of range round states the bound the check enforces.

    Red proof: red_proofs.toml#query-construction-round-index-message-hard-coded.
    """
    from recall_mcp import query_construction_api

    monkeypatch.setattr(query_construction_api, "MAX_QUERY_CONSTRUCTION_ROUNDS", 3)
    try:
        service.query_construction_challenge(
            _Store(),
            object(),
            "User asks for the release procedure.",
            "original query",
            round_index=3,
            policy=TrustPolicy.development(),
        )
    except ValueError as exc:
        message = str(exc)
    else:
        message = "no error"

    assert message == "round_index must be between 0 and 2"


def test_an_invalid_argument_is_refused_before_the_store_is_read():
    """red_proofs.toml#query-construction-pins-before-validating"""

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"store read {name}")

    try:
        service.query_construction_challenge(Untouched(), object(), "prompt", "q", arm="sideways")
        outcome = "returned"
    except (ValueError, AssertionError) as exc:
        outcome = f"{type(exc).__name__}: {exc}"

    assert outcome == "ValueError: arm must be 'original_loop' or 'pyramid'"
