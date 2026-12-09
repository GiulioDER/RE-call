"""Characterisation of the exits of `recall.reasoning.reason` and `_answer_from_evidence`.

Each case drives one exit and pins what the response carries there: outcome, answer, refusal
reason, whether the generator ran and normalized citations, whether a plan was kept, the provider
failures in order, the proposals, the expansion trace, the premise notice, the citations and the
model calls counted. The literals are what the unsplit functions produced.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from recall.reasoning import (
    ReasoningPolicy,
    ReasoningRequest,
    ReasoningResponse,
    ReasoningValidationError,
    reason,
)
from recall.reasoning_graph import build_reasoning_graph
from recall.reasoning_planner import ReasoningBudget
from recall.reasoning_proposals import InferenceProposal, ProposalProtocolReport
from tests.test_reasoning_api import _chunk, _hit, _request, _result

C1 = _chunk("c1", "rollout.md", "Ada owns rollout.")
OLD = _chunk("old", "rollout_v1.md", "decision: rollout owner. Ada owns it.")
NEW = _chunk("new", "rollout_v2.md", "decision: rollout owner. Bea owns it.")
ANSWERED = {"answer": "Ada owns rollout.", "citations": ["c1"], "insufficient_evidence": False}


def _answer(payload: dict[str, object]) -> Callable[[str, str], dict[str, object]]:
    return lambda _system, _user: payload


def _graph():
    return build_reasoning_graph(
        [OLD, NEW],
        tenant_id="acme",
        generation_id="gen_1",
        pipeline_fingerprint="pipe-a",
        corpus_fingerprint="corpus-a",
        include_text=True,
    )


def _proposal() -> InferenceProposal:
    evidence_ids = tuple(node.id for node in _graph().nodes if node.kind == "source")[:2]
    return InferenceProposal(
        id="p1",
        source_evidence_ids=evidence_ids,
        proposed_relation="supersedes",
        subject_id="rollout_v1.md",
        object_id="rollout_v2.md",
        explanation="x",
        model_id="rules",
        pipeline_id="pipe-a",
        provider_id="test",
        provider_revision="rev",
        confidence=0.8,
        uncertainty=(),
        generation_id="gen_1",
    )


def _empty_query() -> ReasoningRequest:
    request = _request(_result(_hit(C1)), answer=_answer(ANSWERED))
    request.query = "  "
    return request


def _foreign_report() -> ProposalProtocolReport:
    return ProposalProtocolReport(
        schema_version=1,
        generation_id="gen_1",
        pipeline_id="other",
        proposals=(),
        rejected_proposals=(),
        provider_failures=(),
    )


_CASES: dict[str, tuple[Callable[[], ReasoningRequest], tuple[object, ...]]] = {
    "empty query": (
        _empty_query,
        ("needs_clarification", None, "empty_query", False, False, True, (), 0, None, (), (), None),
    ),
    "abstaining bundle": (
        lambda: _request(_result(abstained=True), answer=_answer(ANSWERED)),
        ("abstained", None, "corpus_gap", False, False, True, (), 0, None, (), (), None),
    ),
    "no answer provider": (
        lambda: _request(_result(_hit(C1))),
        ("abstained", None, "no_answer_provider", False, False, True, (), 0, None, (), (), None),
    ),
    "provider abstains": (
        lambda: _request(
            _result(_hit(C1)),
            answer=_answer({"answer": None, "citations": [], "insufficient_evidence": True}),
        ),
        ("abstained", None, "provider_abstained", True, False, True, (), 0, None, (), (), 1),
    ),
    "citations normalized": (
        lambda: _request(
            _result(_hit(C1)),
            answer=_answer(
                {"answer": "Ada owns rollout.", "citations": ["c1", "c1"], "insufficient_evidence": False}
            ),
        ),
        ("answered", "Ada owns rollout.", None, True, True, True, (), 0, None, (), ("c1",), 1),
    ),
    "proposal failure after expansion": (
        lambda: _request(
            _result(_hit(OLD)),
            policy=ReasoningPolicy(name="proposal_assisted", allow_retrieval_expansion=True),
            graph=_graph(),
            proposals=_foreign_report(),
            answer=_answer(ANSWERED),
        ),
        (
            "needs_review",
            None,
            "provider_failure",
            False,
            False,
            True,
            ("expansion_retriever_unavailable", "report_pipeline_mismatch"),
            0,
            "expansion_retriever_unavailable",
            (),
            (),
            None,
        ),
    ),
    "planner fails closed": (
        lambda: _request(
            _result(_hit(OLD)),
            policy=ReasoningPolicy(name="proposal_assisted"),
            budget=ReasoningBudget(max_steps=0),
            graph=_graph(),
            answer=_answer(ANSWERED),
        ),
        ("abstained", None, "budget_exhausted", False, False, False, (), 0, None, (), (), 0),
    ),
    "review required": (
        lambda: _request(
            _result(_hit(OLD)),
            policy=ReasoningPolicy(name="review_required"),
            graph=_graph(),
            proposals=(_proposal(),),
            answer=_answer(ANSWERED),
        ),
        ("needs_review", None, "review_required_policy", False, False, False, (), 1, None, (), (), 0),
    ),
    "planned answer": (
        lambda: _request(
            _result(_hit(OLD)),
            policy=ReasoningPolicy(name="proposal_assisted"),
            graph=_graph(),
            proposals=(_proposal(),),
            answer=_answer({"answer": "Ada owns it.", "citations": ["old"], "insufficient_evidence": False}),
        ),
        ("answered", "Ada owns it.", None, True, False, False, (), 1, None, (), ("old",), 1),
    ),
}


def _fingerprint(response: ReasoningResponse) -> tuple[object, ...]:
    diagnostics = response.diagnostics
    trace = diagnostics.retrieval_expansion
    return (
        response.outcome,
        response.answer,
        response.refusal_reason,
        diagnostics.generator_invoked,
        diagnostics.citations_normalized,
        response.reasoning_trace is None,
        tuple(failure.message for failure in response.provider_failures),
        len(response.inference_proposals),
        None if trace is None else trace.fallback_reason,
        diagnostics.premise_notice,
        tuple(citation.chunk_id for citation in response.citations),
        None if diagnostics.budget_used is None else diagnostics.budget_used.model_calls,
    )


@pytest.mark.parametrize(("build", "expected"), list(_CASES.values()), ids=list(_CASES))
def test_each_reasoning_exit_carries_its_own_fields(
    build: Callable[[], ReasoningRequest], expected: tuple[object, ...]
) -> None:
    """Characterisation: one exit of the reasoning run per case.

    Red proof: `red_proofs.toml#reasoning-answer-normalization-unreported` and
    `red_proofs.toml#reasoning-proposal-stop-drops-failures`.
    """
    assert _fingerprint(reason(build())) == expected


def test_proposal_assisted_reasoning_without_a_graph_provider_is_refused() -> None:
    """Characterisation: the proposal phase refuses before any proposal is asked for."""
    request = _request(_result(_hit(C1)), policy=ReasoningPolicy(name="proposal_assisted"))

    try:
        reason(request)
    except ReasoningValidationError as exc:
        message = str(exc)
    else:
        message = "no refusal"

    assert message == "proposal assisted reasoning requires graph_provider"
