"""Characterisation of the exits of `recall.reasoning._expand_retrieval` that end after the
deterministic depth round, or with no round at all, before any model proposed round.

Each test pins the evidence kept, the provider failures and the whole expansion trace as literals
observed before the function was split into its steps.
"""

from __future__ import annotations

from dataclasses import replace

from recall import reasoning
from recall.evidence import build_evidence_bundle
from recall.reasoning import ReasoningPolicy, ReasoningResponse, reason
from recall.reasoning_expansion import RetrievalExpansionTrace
from recall.reasoning_planner import ReasoningBudget
from recall.reasoning_proposals import ProviderFailure
from tests.test_reasoning_api import _chunk, _hit, _request, _result

FIRST = _chunk("first", "first.md", "The first document is incomplete.")
SECOND = _chunk("second", "second.md", "The second document contains the owner: Ada.")


def _answer(_system: str, _user: str) -> dict[str, object]:
    return {"answer": "x", "citations": ["first"], "insufficient_evidence": False}


def _trace(trace: RetrievalExpansionTrace | None) -> tuple[object, ...]:
    assert trace is not None
    return (
        trace.attempted,
        trace.rounds,
        [proposal.id for proposal in trace.proposals],
        trace.executed_queries,
        trace.accepted_chunk_ids,
        trace.fallback_reason,
        trace.provider_skipped_reason,
    )


def _failures(failures: tuple[ProviderFailure, ...]) -> list[tuple[str, str]]:
    return [(failure.kind, failure.message) for failure in failures]


def _observed(response: ReasoningResponse) -> tuple[object, ...]:
    return (
        [item.chunk_id for item in response.trusted_evidence.items],
        _failures(response.provider_failures),
        _trace(response.diagnostics.retrieval_expansion),
    )


def test_an_uncertified_depth_round_keeps_the_initial_evidence() -> None:
    """red_proofs.toml#reasoning-depth-uncertified-round-accepted

    The initial retrieval is uncertified as well, so the lineage checks pass and only the depth
    round's own certification check refuses it.
    """
    initial = replace(_result(_hit(FIRST), gap_warning=True), trust_state="degraded")
    request = _request(
        initial,
        policy=ReasoningPolicy(allow_retrieval_expansion=True),
        budget=ReasoningBudget(max_model_calls=1),
        expansion_retriever=lambda *_args: replace(_result(_hit(SECOND)), trust_state="degraded"),
        answer=_answer,
    )
    bundle = build_evidence_bundle(initial, request.evidence_policy)

    retrieval, kept, trace, failures, model_calls = reasoning._expand_retrieval(
        request, initial, bundle
    )

    assert (retrieval is initial, kept is bundle, _trace(trace), _failures(failures), model_calls) == (
        True,
        True,
        (True, 1, ["depth_0"], (), (), "depth_retrieval_failure", None),
        [("provider_error", "ReasoningValidationError")],
        0,
    )


def test_a_depth_round_with_no_provider_keeps_the_merged_evidence() -> None:
    """red_proofs.toml#reasoning-depth-kept-without-provider-dropped"""
    response = reason(
        _request(
            _result(_hit(FIRST), gap_warning=True),
            policy=ReasoningPolicy(allow_retrieval_expansion=True),
            budget=ReasoningBudget(max_model_calls=1),
            expansion_retriever=lambda *_args: _result(_hit(SECOND), gap_warning=True),
            answer=_answer,
        )
    )

    assert _observed(response) == (
        ["first", "second"],
        [],
        (True, 1, ["depth_0"], ("who owns rollout?",), ("second",), None, None),
    )


def test_no_model_budget_without_a_depth_round_skips_expansion() -> None:
    """red_proofs.toml#reasoning-budget-exhausted-without-depth-attempted"""

    def provider(_request: object) -> object:
        raise AssertionError("the model round must not run with max_model_calls=0")

    response = reason(
        _request(
            _result(_hit(FIRST)),
            policy=ReasoningPolicy(allow_retrieval_expansion=True),
            budget=ReasoningBudget(max_model_calls=0),
            expansion_provider=provider,
            expansion_retriever=lambda *_args: _result(_hit(SECOND)),
            answer=_answer,
        )
    )

    assert _observed(response) == (
        ["first"],
        [],
        (False, 0, [], (), (), "budget_exhausted", None),
    )
