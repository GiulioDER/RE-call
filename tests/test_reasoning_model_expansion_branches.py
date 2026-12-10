"""Characterisation of each exit of `recall.reasoning_expansion_service.run_model_expansion`.

Each test drives `reason` with retrieval expansion on and one model call allowed, and pins the
evidence kept, the provider failures and the whole expansion trace as literals observed before the
function was split into its steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from recall.reasoning import ReasoningPolicy, ReasoningResponse, reason
from recall.reasoning_expansion import ExpansionProposal, ExpansionReport, ExpansionRequest
from recall.reasoning_planner import ReasoningBudget
from recall.reasoning_proposals import ProviderFailure, ProviderFailureKind
from recall.types import TrustedResult
from tests.test_reasoning_api import _chunk, _hit, _request, _result

FIRST = _chunk("first", "first.md", "The first document is incomplete.")
SECOND = _chunk("second", "second.md", "The second document names a follow up.")
THIRD = _chunk("third", "third.md", "The third document contains the owner: Ada.")


def _expand(
    initial: TrustedResult,
    provider: Callable[[ExpansionRequest], object],
    retriever: Callable[..., TrustedResult],
) -> ReasoningResponse:
    return reason(
        _request(
            initial,
            policy=ReasoningPolicy(allow_retrieval_expansion=True),
            budget=ReasoningBudget(max_model_calls=1),
            expansion_provider=provider,
            expansion_retriever=retriever,
            answer=lambda _system, _user: {
                "answer": "x",
                "citations": ["first"],
                "insufficient_evidence": False,
            },
        )
    )


def _observed(response: ReasoningResponse) -> tuple[object, ...]:
    trace = response.diagnostics.retrieval_expansion
    assert trace is not None
    return (
        [item.chunk_id for item in response.trusted_evidence.items],
        response.provider_failures,
        trace.attempted,
        trace.rounds,
        [proposal.id for proposal in trace.proposals],
        trace.executed_queries,
        trace.accepted_chunk_ids,
        trace.fallback_reason,
        trace.provider_skipped_reason,
    )


def _internal(kind: ProviderFailureKind, message: str) -> ProviderFailure:
    return ProviderFailure(kind, "recall.reasoning", "unknown", "unknown", message)


def test_a_report_carrying_provider_failures_keeps_the_baseline_and_those_failures() -> None:
    """Characterisation: the report's own failures replace the expansion."""
    failure = ProviderFailure("rate_limited", "p", "m", "r", "slow down")

    response = _expand(
        _result(_hit(FIRST)),
        lambda _request: ExpansionReport(
            proposals=(ExpansionProposal("r1", "rewrite", "q1"),), provider_failures=(failure,)
        ),
        lambda *_args: _result(_hit(SECOND)),
    )

    assert _observed(response) == (
        ["first"], (failure,), True, 0, ["r1"], (), (), "provider_failure", None
    )


def test_a_provider_returning_no_report_is_a_provider_failure() -> None:
    """Characterisation: a non report value fails the call with TypeError."""
    response = _expand(
        _result(_hit(FIRST)), lambda _request: {"proposals": []}, lambda *_args: _result(_hit(SECOND))
    )

    assert _observed(response) == (
        ["first"],
        (_internal("provider_error", "TypeError"),),
        True,
        0,
        [],
        (),
        (),
        "provider_failure",
        None,
    )


def test_more_proposals_than_the_request_allows_is_wrong_cardinality() -> None:
    """Characterisation: one proposal over `max_queries` refuses the whole report."""
    response = _expand(
        _result(_hit(FIRST)),
        lambda request: ExpansionReport(
            proposals=tuple(
                ExpansionProposal(f"r{index}", "rewrite", f"q{index}")
                for index in range(request.max_queries + 1)
            )
        ),
        lambda *_args: _result(_hit(SECOND)),
    )

    assert _observed(response) == (
        ["first"],
        (_internal("wrong_cardinality", "too_many_expansion_queries"),),
        True,
        0,
        [],
        (),
        (),
        "wrong_cardinality",
        None,
    )


def test_a_failing_expanded_retrieval_keeps_the_queries_that_ran_before_it() -> None:
    """Characterisation: the second proposal fails after the first one's query was recorded."""

    def retriever(_request: object, proposal: ExpansionProposal, _initial: object) -> TrustedResult:
        if proposal.id == "r2":
            raise RuntimeError("boom")
        return _result(_hit(SECOND))

    response = _expand(
        _result(_hit(FIRST)),
        lambda _request: ExpansionReport(
            proposals=(
                ExpansionProposal("r1", "rewrite", "q1"),
                ExpansionProposal("r2", "rewrite", "q2"),
            )
        ),
        retriever,
    )

    assert _observed(response) == (
        ["first"],
        (_internal("provider_error", "RuntimeError"),),
        True,
        1,
        ["r1", "r2"],
        ("q1",),
        (),
        "expanded_retrieval_failure",
        None,
    )


def test_an_expanded_retrieval_without_trusted_evidence_is_refused() -> None:
    """Characterisation: an expanded result the binding check refuses ends the round."""
    response = _expand(
        _result(_hit(FIRST)),
        lambda _request: ExpansionReport(proposals=(ExpansionProposal("r1", "rewrite", "q1"),)),
        lambda *_args: _result(_hit(SECOND, verdict="superseded")),
    )

    assert _observed(response) == (
        ["first"],
        (_internal("provider_error", "ReasoningValidationError"),),
        True,
        1,
        ["r1"],
        (),
        (),
        "expanded_retrieval_failure",
        None,
    )


def test_an_uncertified_expanded_retrieval_is_refused_under_the_certified_policy() -> None:
    """Characterisation: trusted hits in a degraded result still end the round.

    The expanded result's trust state differs from the initial retrieval's, so the binding check
    (`validate_expansion_binding`) refuses it before the certified policy is consulted.
    """
    degraded = replace(_result(_hit(SECOND)), trust_state="degraded")

    response = _expand(
        _result(_hit(FIRST)),
        lambda _request: ExpansionReport(proposals=(ExpansionProposal("r1", "rewrite", "q1"),)),
        lambda *_args: degraded,
    )

    assert _observed(response) == (
        ["first"],
        (_internal("provider_error", "ValueError"),),
        True,
        1,
        ["r1"],
        (),
        (),
        "expanded_retrieval_failure",
        None,
    )


def test_an_empty_report_without_a_depth_round_keeps_the_initial_evidence() -> None:
    """Characterisation: no proposal and no depth result."""
    response = _expand(
        _result(_hit(FIRST)),
        lambda _request: ExpansionReport(proposals=()),
        lambda *_args: _result(_hit(SECOND)),
    )

    assert _observed(response) == (
        ["first"], (), True, 0, [], (), (), "no_expansion_proposal", None
    )


def test_depth_proposals_are_dropped_after_a_depth_round_and_its_evidence_is_kept() -> None:
    """Characterisation: the model's own depth proposal is not retrieved again.

    Red proof: `red_proofs.toml#reasoning-expansion-depth-evidence-dropped` and
    `red_proofs.toml#reasoning-expansion-depth-proposals-retrieved-again`.
    """
    response = _expand(
        _result(_hit(FIRST), gap_warning=True),
        lambda _request: ExpansionReport(proposals=(ExpansionProposal("d1", "depth", "q-depth"),)),
        lambda *_args: _result(_hit(SECOND), gap_warning=True),
    )

    assert _observed(response) == (
        ["first", "second"],
        (),
        True,
        1,
        ["depth_0", "d1"],
        ("who owns rollout?",),
        ("second",),
        "no_expansion_proposal",
        None,
    )


def test_a_model_round_after_a_depth_round_merges_both_and_counts_two_rounds() -> None:
    """Characterisation: the depth proposal leads the trace, the model's follow.

    Red proof: `red_proofs.toml#reasoning-expansion-depth-proposals-retrieved-again`.
    """

    def retriever(_request: object, proposal: ExpansionProposal, _initial: object) -> TrustedResult:
        if proposal.mode == "depth":
            return _result(_hit(SECOND), gap_warning=True)
        return _result(_hit(THIRD))

    response = _expand(
        _result(_hit(FIRST), gap_warning=True),
        lambda _request: ExpansionReport(
            proposals=(
                ExpansionProposal("d1", "depth", "q-depth"),
                ExpansionProposal("r1", "rewrite", "q1"),
            )
        ),
        retriever,
    )

    assert _observed(response) == (
        ["first", "second", "third"],
        (),
        True,
        2,
        ["depth_0", "d1", "r1"],
        ("who owns rollout?", "q1"),
        ("third",),
        None,
        None,
    )


def test_a_model_round_alone_asks_for_completeness_and_merges_its_evidence() -> None:
    """Characterisation: with no gap the provider is asked to assess completeness."""
    response = _expand(
        _result(_hit(FIRST)),
        lambda request: ExpansionReport(
            proposals=(ExpansionProposal("r1", "rewrite", "q1:" + request.gap_reason),)
        ),
        lambda *_args: _result(_hit(THIRD)),
    )

    assert _observed(response) == (
        ["first", "third"],
        (),
        True,
        1,
        ["r1"],
        ("q1:assess_evidence_completeness",),
        ("third",),
        None,
        None,
    )
