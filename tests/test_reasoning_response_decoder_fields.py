"""Characterisation of `recall.reasoning_response.reasoning_response_from_dict`.

Every field the decoder reads is pinned to its own key with a literal value, every optional key
to its documented default, and every refusal the decoder raises on malformed input to its type and
message. The payload starts from a real answered response, so it stays in the shape `to_dict`
emits.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest

from recall.evidence import EvidenceValidationError
from recall.reasoning import reasoning_response_from_dict
from recall.reasoning_planner import ReasoningBudget, ReasoningBudgetUsage, UnresolvedGap
from recall.reasoning_proposals import ProviderFailure
from tests.test_reasoning_api import _answered_payload

_FAILURE = {
    "kind": "timeout",
    "provider_id": "prov-a",
    "model_id": "model-a",
    "provider_revision": "rev-a",
    "message": "deadline",
}
_DIAGNOSTIC_FAILURE = {
    "kind": "malformed_output",
    "provider_id": "prov-b",
    "model_id": "model-b",
    "provider_revision": "rev-b",
    "message": "bad envelope",
}
_PROPOSAL = {
    "id": "p1",
    "source_evidence_ids": ["c1"],
    "proposed_relation": "supersedes",
    "subject_id": "s",
    "object_id": "o",
    "explanation": "x",
    "model_id": "m",
    "pipeline_id": "pipe",
    "provider_id": "prov",
    "provider_revision": "rev",
    "confidence": 0.5,
    "uncertainty": [],
    "generation_id": "gen_1",
    "status": "candidate",
}


def _full_payload() -> dict[str, Any]:
    payload = _answered_payload()
    payload.update(
        schema_version=1,
        outcome="corrected",
        answer="Bea owns rollout now.",
        clarification_request="which rollout?",
        inference_proposals=[_PROPOSAL],
        provider_failures=[_FAILURE],
        contradictions=[
            {
                "proposal_id": "p1",
                "subject_id": "s",
                "object_id": "o",
                "evidence_ids": ["c1", "c2"],
                "explanation": "two owners",
            }
        ],
        unsupported_gaps=[
            {"id": "g1", "kind": "budget", "node_ids": ["n1"], "proposal_ids": ["p1"], "reason": "r"}
        ],
        calibration_id="cal-1",
        calibration_status="certified-x",
        tenant_id="acme-x",
        generation_id="gen-x",
        pipeline_fingerprint="pipe-x",
        corpus_fingerprint="corpus-x",
        query_set_digest="digest-x",
        refusal_reason="reason-x",
        premise_correction="Ada no longer owns rollout.",
    )
    payload["diagnostics"].update(
        latency_ms=17,
        budget={
            "max_steps": 3,
            "max_graph_nodes": 4,
            "max_model_calls": 5,
            "max_evidence_tokens": 6,
            "max_wall_time_ms": 7,
            "max_graph_hops": 1,
            "max_graph_entities": 9,
        },
        budget_used={
            "steps": 1,
            "graph_nodes": 2,
            "model_calls": 3,
            "evidence_tokens": 4,
            "wall_time_ms": 5,
        },
        retrieval_stage_ms={"dense_retrieval": 2.5, "rerank": 1},
        generator_invoked=False,
        citations_normalized=True,
        retrieval_expansion={"attempted": True, "rounds": 2, "fallback_reason": "fb"},
        provider_failures=[_DIAGNOSTIC_FAILURE],
        provider_metadata=[
            {"provider_id": "prov-m", "model_id": "model-m", "model_revision": None, "monetary_cost_usd": None}
        ],
        graph_expansion_mode="one_hop",
        graph_readiness="ready",
        graph_entities_inspected=11,
        graph_relations_inspected=12,
        graph_candidates_discovered=13,
        graph_candidates_rejected=14,
        graph_relation_seed_activations={"owns": 21},
        graph_relation_candidates_accepted={"owns": 22},
        graph_relation_new_trusted_evidence={"owns": 23},
        graph_diagnostics_encountered=15,
        graph_expansion_latency_ms=16.5,
        graph_admission_rejections={"stale": 24},
        graph_expansion_refusals={"budget": 25},
        graph_gate_reason="gate-x",
        graph_policy_fingerprint="policy-x",
        performance={"total_server_ms": 3.0},
        answer_profile="dated-premise",
        premise_notice=["c1"],
        premise_citations_from_notice=True,
    )
    return payload


def test_the_decoder_reads_every_top_level_field_from_its_own_key() -> None:
    """Characterisation: each top level field of the response comes from its own key."""
    response = reasoning_response_from_dict(_full_payload())

    assert response.schema_version == 1
    assert response.outcome == "corrected"
    assert response.answer == "Bea owns rollout now."
    assert response.clarification_request == "which rollout?"
    assert [item.chunk_id for item in response.trusted_evidence.items] == ["c1"]
    assert response.trusted_evidence.trust_state == "trusted"
    assert [proposal.id for proposal in response.inference_proposals] == ["p1"]
    assert response.provider_failures == (
        ProviderFailure("timeout", "prov-a", "model-a", "rev-a", "deadline"),
    )
    assert response.reasoning_trace is None
    assert len(response.contradictions) == 1
    contradiction = response.contradictions[0]
    assert (
        contradiction.proposal_id,
        contradiction.subject_id,
        contradiction.object_id,
        contradiction.evidence_ids,
        contradiction.explanation,
    ) == ("p1", "s", "o", ("c1", "c2"), "two owners")
    assert response.unsupported_gaps == (UnresolvedGap("g1", "budget", ("n1",), ("p1",), "r"),)
    assert [(c.chunk_id, c.source, c.ordinal) for c in response.citations] == [("c1", "rollout.md", 0)]
    assert response.calibration_id == "cal-1"
    assert response.calibration_status == "certified-x"
    assert response.tenant_id == "acme-x"
    assert response.generation_id == "gen-x"
    assert response.pipeline_fingerprint == "pipe-x"
    assert response.corpus_fingerprint == "corpus-x"
    assert response.query_set_digest == "digest-x"
    assert response.trust_state == "trusted"
    assert response.refusal_reason == "reason-x"
    assert response.premise_correction == "Ada no longer owns rollout."


def test_the_decoder_reads_every_diagnostics_field_from_its_own_key() -> None:
    """Characterisation: each diagnostics field comes from its own key, with its own type.

    Red proof: `red_proofs.toml#reasoning-decoder-reads-rejected-from-discovered`.
    """
    diagnostics = reasoning_response_from_dict(_full_payload()).diagnostics

    assert diagnostics.latency_ms == 17
    assert diagnostics.budget == ReasoningBudget(3, 4, 5, 6, 7, 1, 9)
    assert diagnostics.budget_used == ReasoningBudgetUsage(1, 2, 3, 4, 5)
    assert diagnostics.retrieval_stage_ms == {"dense_retrieval": 2.5, "rerank": 1.0}
    assert diagnostics.generator_invoked is False
    assert diagnostics.citations_normalized is True
    expansion = diagnostics.retrieval_expansion
    assert expansion is not None
    assert (expansion.attempted, expansion.rounds, expansion.fallback_reason) == (True, 2, "fb")
    assert diagnostics.provider_failures == (
        ProviderFailure("malformed_output", "prov-b", "model-b", "rev-b", "bad envelope"),
    )
    assert [(m.provider_id, m.model_id) for m in diagnostics.provider_metadata] == [("prov-m", "model-m")]
    assert diagnostics.graph_expansion_mode == "one_hop"
    assert diagnostics.graph_readiness == "ready"
    assert diagnostics.graph_entities_inspected == 11
    assert diagnostics.graph_relations_inspected == 12
    assert diagnostics.graph_candidates_discovered == 13
    assert diagnostics.graph_candidates_rejected == 14
    assert diagnostics.graph_relation_seed_activations == {"owns": 21}
    assert diagnostics.graph_relation_candidates_accepted == {"owns": 22}
    assert diagnostics.graph_relation_new_trusted_evidence == {"owns": 23}
    assert diagnostics.graph_diagnostics_encountered == 15
    assert diagnostics.graph_expansion_latency_ms == 16.5
    assert diagnostics.graph_admission_rejections == {"stale": 24}
    assert diagnostics.graph_expansion_refusals == {"budget": 25}
    assert diagnostics.graph_gate_reason == "gate-x"
    assert diagnostics.graph_policy_fingerprint == "policy-x"
    assert diagnostics.performance == {"total_server_ms": 3.0}
    assert diagnostics.answer_profile == "dated-premise"
    assert diagnostics.premise_notice == ("c1",)
    assert diagnostics.premise_citations_from_notice is True


_OPTIONAL_DIAGNOSTICS = (
    "budget_used",
    "provider_failures",
    "provider_metadata",
    "retrieval_expansion",
    "graph_expansion_mode",
    "graph_readiness",
    "graph_entities_inspected",
    "graph_relations_inspected",
    "graph_candidates_discovered",
    "graph_candidates_rejected",
    "graph_relation_seed_activations",
    "graph_relation_candidates_accepted",
    "graph_relation_new_trusted_evidence",
    "graph_diagnostics_encountered",
    "graph_expansion_latency_ms",
    "graph_admission_rejections",
    "graph_expansion_refusals",
    "graph_gate_reason",
    "graph_policy_fingerprint",
    "performance",
    "answer_profile",
    "premise_notice",
    "premise_citations_from_notice",
)
_OPTIONAL_TOP_LEVEL = (
    "answer",
    "clarification_request",
    "provider_failures",
    "reasoning_trace",
    "calibration_id",
    "tenant_id",
    "generation_id",
    "pipeline_fingerprint",
    "corpus_fingerprint",
    "query_set_digest",
    "refusal_reason",
    "premise_correction",
)


def test_the_decoder_fills_the_documented_default_for_every_absent_optional_key() -> None:
    """Characterisation: a payload written before a field existed reads as that field's default."""
    payload = _full_payload()
    payload["citations"] = []
    payload["trusted_evidence"]["calibration_coverage"]["calibration_id"] = None
    for key in _OPTIONAL_TOP_LEVEL:
        del payload[key]
    for key in _OPTIONAL_DIAGNOSTICS:
        del payload["diagnostics"][key]

    response = reasoning_response_from_dict(payload)

    assert response.answer is None
    assert response.clarification_request is None
    assert response.provider_failures == ()
    assert response.reasoning_trace is None
    assert response.calibration_id is None
    assert response.tenant_id is None
    assert response.generation_id is None
    assert response.pipeline_fingerprint is None
    assert response.corpus_fingerprint is None
    assert response.query_set_digest is None
    assert response.refusal_reason is None
    assert response.premise_correction is None
    diagnostics = response.diagnostics
    assert diagnostics.budget_used is None
    assert diagnostics.provider_failures == ()
    assert diagnostics.provider_metadata == ()
    assert diagnostics.retrieval_expansion is None
    assert diagnostics.graph_expansion_mode == "off"
    assert diagnostics.graph_readiness == "not_requested"
    assert diagnostics.graph_entities_inspected == 0
    assert diagnostics.graph_relations_inspected == 0
    assert diagnostics.graph_candidates_discovered == 0
    assert diagnostics.graph_candidates_rejected == 0
    assert diagnostics.graph_relation_seed_activations == {}
    assert diagnostics.graph_relation_candidates_accepted == {}
    assert diagnostics.graph_relation_new_trusted_evidence == {}
    assert diagnostics.graph_diagnostics_encountered == 0
    assert diagnostics.graph_expansion_latency_ms == 0.0
    assert diagnostics.graph_admission_rejections == {}
    assert diagnostics.graph_expansion_refusals == {}
    assert diagnostics.graph_gate_reason is None
    assert diagnostics.graph_policy_fingerprint is None
    assert diagnostics.performance == {}
    assert diagnostics.answer_profile == "plain"
    assert diagnostics.premise_notice == ()
    assert diagnostics.premise_citations_from_notice is False


def test_a_null_dates_reads_as_no_dates() -> None:
    """A payload written before the encoder left the key out holds a null.

    Red proof: `red_proofs.toml#relative-dates-reasoning-null-refused`.
    """
    payload = _full_payload()
    payload["trusted_evidence"]["items"][0]["dates"] = None

    assert _refusal(payload) == (None, "accepted")
    assert reasoning_response_from_dict(payload).trusted_evidence.items[0].dates is None


def _set(*path: str, value: object) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        target: Any = payload
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _delete(*path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        target: Any = payload
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _refused_with_evidence(payload: dict[str, Any]) -> None:
    payload["trust_state"] = "refused"
    payload["trusted_evidence"]["trust_state"] = "refused"


def _refused_without_code(payload: dict[str, Any]) -> None:
    _refused_with_evidence(payload)
    payload["trusted_evidence"]["items"] = []
    payload["citations"] = []
    payload["refusal_reason"] = None


def _dates_as_pairs(payload: dict[str, Any]) -> None:
    payload["trusted_evidence"]["items"][0]["dates"] = [["said_at", "2023-05-10"]]


_INT_MAPS = (
    "graph_relation_seed_activations",
    "graph_relation_candidates_accepted",
    "graph_relation_new_trusted_evidence",
    "graph_admission_rejections",
    "graph_expansion_refusals",
)
_INT_COUNTERS = (
    "latency_ms",
    "graph_entities_inspected",
    "graph_relations_inspected",
    "graph_candidates_discovered",
    "graph_candidates_rejected",
    "graph_diagnostics_encountered",
)
_OPTIONAL_STRINGS = (
    "answer",
    "clarification_request",
    "calibration_id",
    "tenant_id",
    "generation_id",
    "pipeline_fingerprint",
    "corpus_fingerprint",
    "query_set_digest",
    "refusal_reason",
    "premise_correction",
)

_REFUSALS: list[tuple[str, Callable[[dict[str, Any]], None], type[Exception], str]] = [
    ("trusted_evidence not an object", _set("trusted_evidence", value=[]), EvidenceValidationError, "expected object"),
    ("unknown trust_state", _set("trust_state", value="maybe"), EvidenceValidationError, "trust_state must be one of"),
    (
        "trust_state mismatch",
        _set("trust_state", value="degraded"),
        EvidenceValidationError,
        "trust_state mismatch between response and trusted_evidence",
    ),
    (
        "coverage names another calibration",
        _set("trusted_evidence", "calibration_coverage", "calibration_id", value="cal-other"),
        EvidenceValidationError,
        "calibration_coverage names another calibration than the response",
    ),
    (
        "refused with evidence",
        _refused_with_evidence,
        EvidenceValidationError,
        "refused responses must carry no evidence and a refusal code",
    ),
    (
        "refused without a code",
        _refused_without_code,
        EvidenceValidationError,
        "refused responses must carry no evidence and a refusal code",
    ),
    ("evidence dates not an object", _dates_as_pairs, EvidenceValidationError, "expected object"),
    ("inference_proposals missing", _delete("inference_proposals"), KeyError, "inference_proposals"),
    ("inference_proposals not an array", _set("inference_proposals", value="p1"), EvidenceValidationError, "expected array"),
    ("provider_failures not an array", _set("provider_failures", value={}), EvidenceValidationError, "expected array"),
    (
        "provider failure kind unknown",
        _set("provider_failures", value=[dict(_FAILURE, kind="weird")]),
        EvidenceValidationError,
        "provider failure kind must be one of",
    ),
    ("contradictions missing", _delete("contradictions"), KeyError, "contradictions"),
    ("contradiction not an object", _set("contradictions", value=["x"]), EvidenceValidationError, "expected object"),
    (
        "contradiction missing a key",
        _set("contradictions", value=[{"proposal_id": "p1"}]),
        KeyError,
        "subject_id",
    ),
    ("citations missing", _delete("citations"), KeyError, "citations"),
    (
        "citation ordinal not an integer",
        _set("citations", value=[{"chunk_id": "c1", "source": "rollout.md", "ordinal": "x"}]),
        EvidenceValidationError,
        "expected integer",
    ),
    (
        "citation names no evidence item",
        _set("citations", value=[{"chunk_id": "zz", "source": "rollout.md"}]),
        EvidenceValidationError,
        "citation does not name an item of trusted_evidence",
    ),
    (
        "citation names another source",
        _set("citations", value=[{"chunk_id": "c1", "source": "other.md"}]),
        EvidenceValidationError,
        "citation does not name an item of trusted_evidence",
    ),
    ("diagnostics missing", _delete("diagnostics"), KeyError, "diagnostics"),
    ("diagnostics not an object", _set("diagnostics", value=[]), EvidenceValidationError, "expected object"),
    ("budget missing", _delete("diagnostics", "budget"), KeyError, "budget"),
    ("budget_used not an object", _set("diagnostics", "budget_used", value=3), EvidenceValidationError, "expected object"),
    (
        "stage time not finite",
        _set("diagnostics", "retrieval_stage_ms", value={"dense_retrieval": "nan"}),
        EvidenceValidationError,
        "expected finite number",
    ),
    ("generator_invoked not a bool", _set("diagnostics", "generator_invoked", value=1), EvidenceValidationError, "expected boolean"),
    (
        "citations_normalized not a bool",
        _set("diagnostics", "citations_normalized", value="no"),
        EvidenceValidationError,
        "expected boolean",
    ),
    (
        "diagnostic provider failure not an object",
        _set("diagnostics", "provider_failures", value=["x"]),
        EvidenceValidationError,
        "expected object",
    ),
    (
        "provider metadata without a provider",
        _set("diagnostics", "provider_metadata", value=[{"provider_id": "", "model_id": "m", "model_revision": None, "monetary_cost_usd": None}]),
        EvidenceValidationError,
        "expected non-empty string",
    ),
    (
        "retrieval_expansion not an object",
        _set("diagnostics", "retrieval_expansion", value="x"),
        EvidenceValidationError,
        "expected object",
    ),
    (
        "graph_expansion_mode unknown",
        _set("diagnostics", "graph_expansion_mode", value="two_hop"),
        EvidenceValidationError,
        "graph_expansion_mode must be one of",
    ),
    (
        "graph latency not finite",
        _set("diagnostics", "graph_expansion_latency_ms", value="inf"),
        EvidenceValidationError,
        "expected finite number",
    ),
    (
        "graph_gate_reason not a string",
        _set("diagnostics", "graph_gate_reason", value=4),
        EvidenceValidationError,
        "expected string or null",
    ),
    (
        "graph_policy_fingerprint not a string",
        _set("diagnostics", "graph_policy_fingerprint", value=4),
        EvidenceValidationError,
        "expected string or null",
    ),
    ("performance not an object", _set("diagnostics", "performance", value=[]), EvidenceValidationError, "expected object"),
    (
        "answer_profile unknown",
        _set("diagnostics", "answer_profile", value="fancy"),
        EvidenceValidationError,
        "answer_profile must be one of",
    ),
    ("premise_notice not an array", _set("diagnostics", "premise_notice", value="c1"), EvidenceValidationError, "expected array"),
    (
        "premise_citations_from_notice not a bool",
        _set("diagnostics", "premise_citations_from_notice", value=0),
        EvidenceValidationError,
        "expected boolean",
    ),
    ("schema_version missing", _delete("schema_version"), KeyError, "schema_version"),
    ("schema_version a bool", _set("schema_version", value=True), EvidenceValidationError, "expected integer"),
    ("outcome unknown", _set("outcome", value="answred"), EvidenceValidationError, "outcome must be one of"),
    ("reasoning_trace not an object", _set("reasoning_trace", value=[]), EvidenceValidationError, "expected object"),
    ("unsupported_gaps missing", _delete("unsupported_gaps"), KeyError, "unsupported_gaps"),
    ("unsupported gap not an object", _set("unsupported_gaps", value=[1]), EvidenceValidationError, "expected object"),
    ("calibration_status missing", _delete("calibration_status"), KeyError, "calibration_status"),
    *[
        (f"{key} not an integer map", _set("diagnostics", key, value={"k": "x"}), EvidenceValidationError, "expected integer")
        for key in _INT_MAPS
    ],
    *[
        (f"{key} not an object", _set("diagnostics", key, value=[]), EvidenceValidationError, "expected object")
        for key in _INT_MAPS
    ],
    *[
        (f"{key} not an integer", _set("diagnostics", key, value="x"), EvidenceValidationError, "expected integer")
        for key in _INT_COUNTERS
    ],
    *[
        (f"{key} not a string", _set(key, value=5), EvidenceValidationError, "expected string or null")
        for key in _OPTIONAL_STRINGS
    ],
]


@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    [pytest.param(mutate, error, message, id=name) for name, mutate, error, message in _REFUSALS],
)
def test_the_decoder_refuses_each_malformed_field(
    mutate: Callable[[dict[str, Any]], None], error: type[Exception], message: str
) -> None:
    """Characterisation: each malformed field is refused with its own type and message.

    Red proof: `red_proofs.toml#reasoning-decoder-citation-source-unchecked`,
    `red_proofs.toml#reasoning-decoder-int-map-unchecked` and
    `red_proofs.toml#relative-dates-reasoning-unchecked`.
    """
    payload = _full_payload()
    mutate(payload)

    refused_with, text = _refusal(payload)

    assert refused_with is error, text
    assert message in text


def _refusal(payload: dict[str, Any]) -> tuple[type[Exception] | None, str]:
    """The type and text of the decoder's refusal, or None and "accepted" when it decodes."""
    try:
        reasoning_response_from_dict(payload)
    except Exception as exc:
        return type(exc), str(exc)
    return None, "accepted"


_ORDERINGS: list[tuple[str, tuple[Callable[[dict[str, Any]], None], ...], str]] = [
    (
        "the trust check precedes the proposals",
        (_set("trust_state", value="degraded"), _set("inference_proposals", value="x")),
        "trust_state mismatch",
    ),
    (
        "the refusal rule precedes the contradictions",
        (_refused_with_evidence, _set("contradictions", value="x")),
        "refused responses must carry",
    ),
    (
        "the citation rule precedes the diagnostics",
        (_set("citations", value=[{"chunk_id": "zz", "source": "s"}]), _set("diagnostics", value=[])),
        "citation does not name",
    ),
    (
        "the diagnostics precede the top level scalars",
        (_set("diagnostics", "latency_ms", value="x"), _set("outcome", value="answred")),
        "expected integer",
    ),
    (
        "the outcome precedes the optional strings",
        (_set("outcome", value="answred"), _set("answer", value=5)),
        "outcome must be one of",
    ),
    (
        "the gate reason is read before the answer profile",
        (_set("diagnostics", "graph_gate_reason", value=5), _set("diagnostics", "answer_profile", value="x")),
        "expected string or null",
    ),
]


@pytest.mark.parametrize(
    ("mutations", "message"),
    [pytest.param(mutations, message, id=name) for name, mutations, message in _ORDERINGS],
)
def test_the_first_malformed_field_in_reading_order_is_the_one_refused(
    mutations: tuple[Callable[[dict[str, Any]], None], ...], message: str
) -> None:
    """Characterisation: with two malformed fields the decoder names the one it reads first."""
    payload = copy.deepcopy(_full_payload())
    for mutate in mutations:
        mutate(payload)

    refused_with, text = _refusal(payload)

    assert refused_with is EvidenceValidationError, text
    assert message in text
