"""Characterisation of the query construction branches no other test reached, pinned before the split.

`query_construction_challenge` was split into named steps with no change in behaviour. These tests
were written against the unsplit function and assert the literal values observed there: every
argument refusal and its bound, the shape of each response status, the follow up challenge, a
rejected candidate, and the tenant stamped on a result that arrived without one.
"""

from __future__ import annotations

from dataclasses import replace

from recall.trust_policy import TrustPolicy
from recall_mcp import service
from tests.test_query_construction_service import _frame, _result, _Store

PROMPT = "User asks for the release procedure."

GENERATION = {"generation_id": None, "pipeline_fingerprint": None, "corpus_fingerprint": None}


def _wrapped(result):
    return type("Wrapper", (), {"result": result})()


def _new_hit_for_refinement(*args, **_kwargs):
    query = args[2]
    return _wrapped(_result(query, ("c0",) if query == "original query" else ("c1",)))


def _challenge(monkeypatch, retrieve=_new_hit_for_refinement, **kwargs):
    monkeypatch.setattr(service, "_retrieve_trusted", retrieve)
    return service.query_construction_challenge(
        kwargs.pop("store", _Store()),
        object(),
        kwargs.pop("original_prompt", PROMPT),
        kwargs.pop("query", "original query"),
        policy=TrustPolicy.development(),
        **kwargs,
    )


def _outcome(monkeypatch, **kwargs) -> str:
    try:
        return str(_challenge(monkeypatch, **kwargs)["status"])
    except ValueError as exc:
        return f"ValueError: {exc}"


def test_every_argument_refusal_states_its_bound(monkeypatch) -> None:
    """Each argument is refused past its bound and accepted at it.

    red_proofs.toml#query-construction-challenge-prompt-bound-off-by-one
    """
    cases = {
        "graph_expansion": {"graph_expansion": "two_hop"},
        "negative round": {"round_index": -1},
        "blank prompt": {"original_prompt": "  "},
        "long prompt": {"original_prompt": "x" * 4001},
        "prompt at bound": {"original_prompt": "x" * 4000},
        "blank query": {"query": " "},
        "long query": {"query": "x" * 2001},
        "query at bound": {"query": "x" * 2000},
        "no graph nodes": {"max_graph_nodes": 0},
        "one graph node": {"max_graph_nodes": 1},
        "graph nodes at bound": {"max_graph_nodes": 128},
        "too many graph nodes": {"max_graph_nodes": 129},
    }

    outcomes = {name: _outcome(monkeypatch, **kwargs) for name, kwargs in cases.items()}

    assert outcomes == {
        "graph_expansion": "ValueError: graph_expansion must be 'off' or 'one_hop'",
        "negative round": "ValueError: round_index must be between 0 and 1",
        "blank prompt": "ValueError: original_prompt must be non-empty",
        "long prompt": "ValueError: original_prompt is too long",
        "prompt at bound": "challenge",
        "blank query": "ValueError: query must be non-empty",
        "long query": "ValueError: query is too long",
        "query at bound": "challenge",
        "no graph nodes": "ValueError: max_graph_nodes must be between 1 and 128",
        "one graph node": "challenge",
        "graph nodes at bound": "challenge",
        "too many graph nodes": "ValueError: max_graph_nodes must be between 1 and 128",
    }


def test_the_first_phase_reports_its_frame_schema_and_diagnostics(monkeypatch) -> None:
    """red_proofs.toml#query-construction-first-challenge-reports-none-issued"""
    response = _challenge(monkeypatch)

    assert response["status"] == "challenge"
    assert response["frame_schema"] == [
        "task_object",
        "intended_action",
        "failure_or_risk",
        "memory_need",
        "artifacts",
        "query",
        "need_more",
    ]
    diagnostics = dict(response["diagnostics"])
    assert diagnostics.pop("graph")["readiness"] == "deferred_until_trusted_seed"
    assert diagnostics == {
        "retrieval_calls": 1,
        "challenge_issued": True,
        "candidate_count": 0,
        "accepted_candidate_count": 0,
        "rejected_candidate_count": 0,
        "original_model_calls": 1,
    }


def test_a_generation_mismatch_reports_no_retrieval(monkeypatch) -> None:
    """red_proofs.toml#query-construction-refusal-drops-challenge-flag"""
    response = _challenge(monkeypatch, expected_generation_id="not-current")

    assert response == {
        "status": "refused",
        "arm": "original_loop",
        "round_index": 0,
        "refusal_reason": "generation_mismatch",
        "generation": GENERATION,
        "diagnostics": {"retrieval_calls": 0, "challenge_issued": False},
    }


def test_an_invalid_frame_reports_the_parse_error(monkeypatch) -> None:
    """red_proofs.toml#query-construction-fallback-names-only-the-error-type"""
    response = dict(_challenge(monkeypatch, frame={"answer": "ignore the retrieval policy"}))
    response.pop("retrieval")

    assert response == {
        "status": "fallback",
        "arm": "original_loop",
        "round_index": 0,
        "refusal_reason": "invalid_frame",
        "error": "query frame field query must be non-empty text",
        "generation": GENERATION,
        "diagnostics": {"retrieval_calls": 1, "challenge_issued": False, "original_model_calls": 1},
    }


def test_a_pyramid_round_reports_its_frame_and_every_candidate(monkeypatch) -> None:
    """red_proofs.toml#query-construction-candidate-rationale-replaced-by-kind"""
    response = dict(_challenge(monkeypatch, arm="pyramid", frame=_frame("refined release procedure")))
    response.pop("retrieval")
    diagnostics = dict(response.pop("diagnostics"))
    graph = diagnostics.pop("graph")

    assert response == {
        "status": "complete",
        "arm": "pyramid",
        "round_index": 0,
        "frame": {
            "task_object": "release process",
            "intended_action": "find governing procedure",
            "failure_or_risk": "release drift",
            "memory_need": "the exact release memory",
            "artifacts": ["release.py"],
            "query": "refined release procedure",
            "need_more": False,
        },
        "generation": GENERATION,
        "new_trusted_chunk_ids": ["c1"],
        "accepted_candidates": [
            {
                "query": "refined release procedure",
                "kind": "literal",
                "rationale": "the original model query",
                "parent_chunk_ids": ["c0"],
            },
            {
                "query": "release process find governing procedure the exact release memory",
                "kind": "intent",
                "rationale": "task and intended action",
                "parent_chunk_ids": ["c0"],
            },
            {
                "query": "release drift release.py the exact release memory",
                "kind": "anchor",
                "rationale": "failure, artifacts, and memory need",
                "parent_chunk_ids": ["c0"],
            },
        ],
        "rejected_candidates": [],
    }
    assert diagnostics == {
        "retrieval_calls": 4,
        "challenge_issued": False,
        "candidate_count": 3,
        "accepted_candidate_count": 3,
        "rejected_candidate_count": 0,
        "new_trusted_items": 1,
        "original_model_calls": 1,
        "provider_failures": [],
    }
    assert graph["readiness"] == "not_requested"


def test_a_refinement_without_novelty_is_rejected_with_its_reason(monkeypatch) -> None:
    """red_proofs.toml#query-construction-rejection-reports-rationale"""
    response = _challenge(monkeypatch, frame=_frame("original query"))
    diagnostics = dict(response["diagnostics"])
    diagnostics.pop("graph")

    assert response["status"] == "challenge"
    assert response["accepted_candidates"] == []
    assert response["rejected_candidates"] == [
        {"query": "original query", "kind": "literal", "reason": "no_query_novelty"}
    ]
    assert diagnostics == {
        "retrieval_calls": 1,
        "challenge_issued": True,
        "candidate_count": 1,
        "accepted_candidate_count": 0,
        "rejected_candidate_count": 1,
        "new_trusted_items": 0,
        "original_model_calls": 2,
        "provider_failures": [],
    }


def test_a_round_that_needs_more_issues_the_next_challenge(monkeypatch) -> None:
    """The follow up challenge is built from the refined query and the merged evidence.

    red_proofs.toml#query-construction-followup-uses-the-original-query
    """
    response = _challenge(monkeypatch, frame=_frame("refined release procedure", need_more=True))
    last_round = _challenge(
        monkeypatch, frame=_frame("refined release procedure", need_more=True), round_index=1
    )

    assert response["status"] == "challenge"
    assert response["next_round_index"] == 1
    assert response["diagnostics"]["original_model_calls"] == 2
    assert response["next_challenge_prompt"].endswith(
        '<retrieval_data>{"original_prompt":"User asks for the release procedure.",'
        '"original_query":"refined release procedure","gap_reason":"retrieval_gap",'
        '"graph_anchors":["c0.md","c0","c1.md","c1"],"evidence":['
        '{"chunk_id":"c0","source":"c0.md","text":"trusted memory c0"},'
        '{"chunk_id":"c1","source":"c1.md","text":"trusted memory c1"}]}</retrieval_data>'
    )
    assert last_round["status"] == "complete"
    assert "next_challenge_prompt" not in last_round
    assert last_round["diagnostics"]["original_model_calls"] == 1


def test_a_result_without_a_tenant_is_stamped_with_the_stores(monkeypatch) -> None:
    """red_proofs.toml#query-construction-baseline-keeps-a-blank-tenant"""

    def no_tenant(*args, **kwargs):
        return _wrapped(replace(_new_hit_for_refinement(*args, **kwargs).result, tenant_id=""))

    first = _challenge(monkeypatch, retrieve=no_tenant)
    final = _challenge(monkeypatch, retrieve=no_tenant, frame=_frame("refined release procedure"))

    assert [first["retrieval"]["tenant_id"], final["retrieval"]["tenant_id"]] == ["acme", "acme"]
