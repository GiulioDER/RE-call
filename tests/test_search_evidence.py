"""`recall_search` carries the citable part of `recall_evidence`'s decision.

Measured basis (2026-10-10, 1,440 tool conversations over three models): given a search result, no
model called `recall_evidence` before answering in more than 10% of conversations, even with the
tool's description and the routing guide in front of it. So search now says what may be cited.

Invariants, each with the mutation that turns its test red (recorded in the test's docstring):
- S1 search's `evidence.citable` is exactly the chunk ids `recall_evidence` would admit for the same
  trusted result: the `ok` hits, in retrieval order, never a demoted one; and the advice tells the
  agent to cite them.
- S2 an abstaining search cites nothing, carries the evidence tool's reason code, and its advice
  does not invite an answer.
- S3 `RECALL_SEARCH_EVIDENCE=off` removes the field and the advice sentence.
- S4 the citation sentence names no other tool (a named tool primes small models to call it).
- S5 the `recall_search` description names no other tool either (EV-1c: about half the effect).
- H1, H2 a relevant `superseded` or `expired` hit adds, last, an exception for questions about an
  earlier time; an irrelevant one, or any other verdict, does not.

The trusted search is a stand-in; `_retrieve_trusted`, `search_memory` and `evidence_memory` are the
real ones.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from typing import Any
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, Mock

import pytest

from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall.application import retrieval

_AT = datetime(2026, 1, 1, tzinfo=UTC)
_STALE = StalenessReport(False, None, None, timedelta(days=2))
_DIAG = RetrievalDiagnostics("bge-small-symmetric-v1", "legacy", "gen-7", 20, False, {})


def _hit(i: int, verdict: str, demoted_confidence: float = 0.2) -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(f"c{i}", f"note{i}.md", f"text {i}", {"file": f"note{i}.md"}),
        cosine=0.9 - i * 0.01,
        confidence=0.9 if verdict == "ok" else demoted_confidence,
        verdict=verdict,
        provenance=Provenance(source=f"note{i}.md", file=f"note{i}.md", ord=0, indexed_at=_AT),
        validity=Validity(valid_from=_AT, valid_until=None,
                          superseded_by="note9.md" if verdict == "superseded" else None),
    )


class _FakeSearch:
    """`trusted_search` with fixed verdicts: valid hits first, abstained when none is `ok`."""

    def __init__(self, verdicts: list[str], demoted_confidence: float = 0.2) -> None:
        self.verdicts = verdicts
        self.demoted_confidence = demoted_confidence

    def __call__(self, store, embedder, query, *, k, pre_trust_transform=None, **_kw):  # type: ignore[no-untyped-def]
        hits = [_hit(i, v, self.demoted_confidence) for i, v in enumerate(self.verdicts)][:k]
        ok = [h for h in hits if h.verdict == "ok"]
        rest = [h for h in hits if h.verdict != "ok"]
        return TrustedResult(
            query=query, hits=ok + rest, abstained=not ok,
            reason="" if ok else "no hit above the calibrated confidence threshold (probable corpus gap)",
            gap_warning=False, staleness=_STALE, diagnostics=_DIAG,
            calibration_id="cal-fixture", calibration_status="certified",
        )


class _Store:
    generation_id = "gen-7"


class _Embedder:
    dim = 2
    name = "search-evidence-fixture"

    def embed(self, texts):  # type: ignore[no-untyped-def]
        return [[1.0, 0.0] for _ in texts]


def _both(verdicts: list[str], env: dict[str, str] | None = None,  # type: ignore[no-untyped-def]
          demoted_confidence: float = 0.2, **caller):
    retrieve = functools.partial(
        retrieval._retrieve_trusted,
        reranker_builder=lambda *_a, **_k: None,
        admission_factory=lambda _profile: contextlib.nullcontext(),
        trusted_search_fn=_FakeSearch(verdicts, demoted_confidence),
    )
    env = {} if env is None else env
    search = retrieval.search_memory(_Store(), _Embedder(), "q", k=5, env=env,  # type: ignore[arg-type]
                                     retrieve=retrieve, **caller)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(retrieval, "register_evidence_cards", lambda *_a, **_k: None)
        evidence = retrieval.evidence_memory(_Store(), _Embedder(), "q", k=5, env=env,  # type: ignore[arg-type]
                                             retrieve=retrieve, **caller)
    return search, evidence


def test_search_cites_exactly_what_the_evidence_tool_would() -> None:
    """S1. Red proof: `_search_evidence` taking every hit (`citable=[h.chunk.id for h in
    result.hits]`) fails `assert ['c0', 'c2', 'c1', 'c3'] == ['c0', 'c2']`; dropping
    `evidence=evidence` from the `SearchResult` call fails "search carried no evidence"."""
    search, evidence = _both(["ok", "superseded", "ok", "low_confidence"])
    assert search.evidence is not None, "search carried no evidence"
    assert search.evidence.decision == "answer" == evidence.decision
    assert search.evidence.citable == [item.chunk_id for item in evidence.items]
    assert search.evidence.citable == ["c0", "c2"]
    assert search.advice.endswith(retrieval.SEARCH_EVIDENCE_NOTE), "the advice does not say what to cite"


@pytest.mark.parametrize(
    "tool", (retrieval.search_memory, retrieval.evidence_memory), ids=("search", "evidence"),
)
def test_explicit_retriever_can_be_falsey(
    monkeypatch: pytest.MonkeyPatch, tool: Callable[..., object],
) -> None:
    """red_proofs.toml#explicit-falsey-retriever"""
    builtin = functools.partial(
        retrieval._retrieve_trusted,
        reranker_builder=lambda *_a, **_k: None,
        admission_factory=lambda _profile: contextlib.nullcontext(),
        trusted_search_fn=_FakeSearch(["ok"]),
    )
    retrieve = MagicMock(wraps=builtin)
    retrieve.__bool__.return_value = False
    monkeypatch.setattr(retrieval, "_retrieve_trusted", builtin)
    monkeypatch.setattr(retrieval, "register_evidence_cards", lambda *_a, **_k: None)

    tool(_Store(), _Embedder(), "q", k=5, env={}, retrieve=retrieve)

    retrieve.assert_called_once()


def test_invalid_query_aware_setting_refuses_before_retrieval() -> None:
    """red_proofs.toml#query-aware-retrieval-before-validation"""
    retrieve = Mock(wraps=functools.partial(
        retrieval._retrieve_trusted,
        reranker_builder=lambda *_a, **_k: None,
        admission_factory=lambda _profile: contextlib.nullcontext(),
        trusted_search_fn=_FakeSearch(["ok"]),
    ))
    store: Any = _Store()
    embedder: Any = _Embedder()

    with pytest.raises(ValueError, match="RECALL_QUERY_AWARE_EVIDENCE must be off or on"):
        retrieval.evidence_memory(
            store, embedder, "q", env={"RECALL_QUERY_AWARE_EVIDENCE": "yes"}, retrieve=retrieve,
        )

    retrieve.assert_not_called()


def test_an_abstaining_search_cites_nothing() -> None:
    """S2. Red proof: the advice condition `evidence.decision == "answer"` weakened to
    `evidence is not None` fails "an abstaining search invited an answer"."""
    search, evidence = _both(["superseded", "low_confidence"])
    assert search.abstained and search.evidence is not None
    assert search.evidence.decision == "abstain" == evidence.decision
    assert search.evidence.citable == []
    assert search.evidence.reason_code == evidence.reason_code is not None
    assert retrieval.SEARCH_EVIDENCE_NOTE not in search.advice, "an abstaining search invited an answer"


def test_the_switch_turns_search_evidence_off() -> None:
    """S3. Red proof: `search_evidence_enabled` returning True always fails "evidence despite the
    switch"."""
    search, _ = _both(["ok"], env={"RECALL_SEARCH_EVIDENCE": "off"})
    assert search.evidence is None, "evidence despite the switch"
    assert retrieval.SEARCH_EVIDENCE_NOTE not in search.advice
    on, _ = _both(["ok"])
    assert on.evidence is not None and on.evidence.citable == ["c0"]


def test_the_citation_advice_names_no_other_tool() -> None:
    """S4. Measured 2026-10-10: a citation sentence that named `recall_evidence` made a 3B model call
    that tool in 60 of 60 conversations, after abstentions too. Red proof: the wording merged in
    #906 ("...; `recall_evidence` adds card warrants, a rendered answer prompt, and related or paged
    passages these hits do not include.") fails "the advice names another tool"."""
    assert "recall_" not in retrieval.SEARCH_EVIDENCE_NOTE, "the advice names another tool"


def test_the_search_description_names_no_other_tool() -> None:
    """S5. Measured 2026-10-10 (EV-1c): a `recall_search` description that named `recall_evidence`
    caused about half of a 3B model's evidence calls after abstentions. The in-process copy is pinned
    verbatim to the server docstring by tests/test_recall_agent_descriptions.py, so this reads the
    copy. Red proof: the description merged in #906 ("It applies `recall_evidence`'s rule to these
    hits only: call `recall_evidence` for card warrants, ...") fails "the search description names
    recall_evidence"."""
    from recall_agent._descriptions import RECALL_SEARCH_DESCRIPTION

    assert "recall_evidence" not in RECALL_SEARCH_DESCRIPTION, "the search description names recall_evidence"


def test_a_relevant_superseded_or_expired_hit_is_a_record_of_the_past() -> None:
    """H1. Every rule in search's advice is about the present ("say you don't know", "rely only on
    the current version", "cite only `evidence.citable`"), so a question about an earlier time was
    told to refuse the very memory that answers it. The exception must come LAST, after the
    citation rule it qualifies, on the abstaining and the answering path alike.
    Red proof: `_has_historical_record` returning False fails "no historical exception"; appending
    the note before `SEARCH_EVIDENCE_NOTE` fails "the citation rule overrides the exception"."""
    for verdicts in (["superseded", "low_confidence"], ["expired"], ["ok", "superseded"]):
        search, _ = _both(verdicts, demoted_confidence=0.7)
        assert retrieval.HISTORICAL_RECORD_NOTE in search.advice, f"no historical exception: {verdicts}"
        assert search.advice.endswith(retrieval.HISTORICAL_RECORD_NOTE), (
            f"the citation rule overrides the exception: {verdicts}")


def test_the_historical_exception_needs_a_relevant_record() -> None:
    """H2. The gate assigns `superseded` and `expired` before it reads the score, so an irrelevant
    superseded memory must not invite an answer to a question it does not match.
    Red proof: dropping `and hit.confidence >= 0.5` from `_has_historical_record` fails
    "irrelevant record invited an answer"; widening `_HISTORICAL_VERDICTS` with `low_confidence`
    fails "exception without a superseded or expired hit"."""
    search, _ = _both(["superseded", "expired"], demoted_confidence=0.2)
    assert retrieval.HISTORICAL_RECORD_NOTE not in search.advice, "irrelevant record invited an answer"
    search, _ = _both(["ok", "low_confidence", "not_yet_valid"], demoted_confidence=0.7)
    assert retrieval.HISTORICAL_RECORD_NOTE not in search.advice, (
        "exception without a superseded or expired hit")


def _transform_fake_result(
    monkeypatch: pytest.MonkeyPatch, transform: Callable[[TrustedResult], TrustedResult]
) -> None:
    original = _FakeSearch.__call__

    def transformed(*args, **kwargs):  # type: ignore[no-untyped-def]
        return transform(original(*args, **kwargs))

    monkeypatch.setattr(_FakeSearch, "__call__", transformed)


@pytest.mark.parametrize("verdicts", [["expired"], ["ok", "superseded"]])
def test_historical_candidates_are_separate_from_current_evidence(verdicts: list[str]) -> None:
    """DAT-001: current abstention/citations and conditional historical eligibility must agree.

    Red proof: PR HEAD 0367a335, search_memory's historical advice had no structured candidates;
    this exact node fails the assertion 'historical guidance has no structured eligibility'.
    """
    search, evidence = _both(verdicts, demoted_confidence=0.7)
    historical = search.model_dump().get("historical")
    assert historical is not None, "historical guidance has no structured eligibility"
    assert historical["candidates"] == ["c0" if verdicts == ["expired"] else "c1"]
    assert historical["requires_validity_check"] is True
    assert "historical.candidates" in search.advice
    assert search.evidence is not None
    assert search.evidence.citable == [item.chunk_id for item in evidence.items]
    assert search.evidence.citable == ([] if verdicts == ["expired"] else ["c0"])


def test_historical_candidates_exclude_a_low_confidence_neighbor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STAKES-001: one eligible record must not authorize another below the threshold.

    Red proof: PR HEAD 0367a335's result-wide _has_historical_record switch omits individual
    eligibility, failing 'one relevant record must not authorize its irrelevant neighbor'.
    """
    _transform_fake_result(
        monkeypatch,
        lambda result: replace(result, hits=[result.hits[0], replace(result.hits[1], confidence=0.2)]),
    )
    search, _ = _both(["superseded", "expired"], demoted_confidence=0.7)
    historical = search.model_dump().get("historical")
    assert historical is not None and historical["candidates"] == ["c0"], (
        "one relevant record must not authorize its irrelevant neighbor")


@pytest.mark.parametrize(
    "changes", [{"calibration_id": None}, {"calibration_status": "uncertified"},
                {"trust_state": "degraded"}],
)
def test_historical_eligibility_needs_certified_trust(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object],
) -> None:
    """The historical exception cannot use an uncertified confidence threshold.

    Red proof: PR HEAD 0367a335's _has_historical_record ignores result.calibrated;
    every parameter fails 'uncertified historical confidence invited an answer'.
    """
    _transform_fake_result(monkeypatch, lambda result: replace(result, **changes))
    search, _ = _both(["superseded"], demoted_confidence=0.7)
    assert search.model_dump().get("historical") is None
    assert retrieval.HISTORICAL_RECORD_NOTE not in search.advice, (
        "uncertified historical confidence invited an answer")


def test_historical_candidates_require_the_requested_validity_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STAKES-002: archival eligibility is not proof of a fact at the requested past instant.

    Red proof: PR HEAD 0367a335's unconditional historical note fails 'a superseded future
    assertion was presented as an established past fact'; no date parser is claimed here.
    """
    _transform_fake_result(
        monkeypatch,
        lambda result: replace(result, hits=[replace(
            result.hits[0], validity=Validity(
                valid_from=datetime(2050, 1, 1, tzinfo=UTC),
                valid_until=datetime(2100, 1, 1, tzinfo=UTC), superseded_by="note9.md"))]),
    )
    search, _ = _both(["superseded"], demoted_confidence=0.7)
    historical = search.model_dump().get("historical")
    assert historical is not None and historical["requires_validity_check"] is True, (
        "a superseded future assertion was presented as an established past fact")
    assert "valid_from" in search.advice and "valid_until" in search.advice
    assert "do not claim it held then" in search.advice


def test_disabling_search_evidence_disables_historical_eligibility() -> None:
    """DAT-001: disabling the evidence surface must not leave historical citation advice.

    Red proof: PR HEAD 0367a335 appends its historical exception despite the off switch;
    this node fails 'historical answer guidance survived disabled evidence'.
    """
    search, _ = _both(["expired"], env={"RECALL_SEARCH_EVIDENCE": "off"}, demoted_confidence=0.7)
    assert search.evidence is None and search.model_dump().get("historical") is None
    assert retrieval.HISTORICAL_RECORD_NOTE not in search.advice, (
        "historical answer guidance survived disabled evidence")


def test_supported_historical_time_explicitly_permits_an_answer() -> None:
    """FIX-003, L6 revision: temporal support must preserve the authorized historical answer.

    Red proof: the first repair's HISTORICAL_RECORD_NOTE (tree 48857418) prohibited asserting
    that a record ever held. This node fails 'supported historical time is not allowed an answer'
    on that wording at the public search_memory boundary; the unsupported-time control above
    still requires the prohibition when neither interval nor text establishes the requested time.
    """
    search, _ = _both(["expired"], demoted_confidence=0.7)
    assert "If they establish it, answer for that time" in search.advice, (
        "supported historical time is not allowed an answer")


@pytest.mark.parametrize(
    "metadata",
    [
        {"recall_graph": {"facts": [{"predicate": "owns"}]}},
        {"recall_graph": {"facts": 5}},
        {"facts": [{"subject": "a", "predicate": "b", "valid_from": "not a date"}]},
        {"recall_graph": {"facts": [{"subject": "a", "predicate": "b"}], "support_refs": ["\ud800"]}},
    ],
    ids=["no-subject", "facts-not-a-list", "bad-date", "lone-surrogate-link"],
)
def test_a_malformed_authored_fact_does_not_fail_search(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object],
) -> None:
    """BUG-001: an `ok` hit whose authored facts do not parse still yields search evidence.

    Authored `recall_graph` metadata is stored as written, and since search builds the evidence
    bundle on every call, a fact that does not parse failed the whole `recall_search`, not just
    its card.

    Red proof, recorded 2026-10-27 on branch claude/cca-pr910-descending: restoring the unguarded
    `AtomicFact.from_payload` comprehension in `recall.evidence.cards_from_trusted_result` failed
    the first three at "a malformed authored fact failed the search". Restored, passes. The last:
    red_proofs.toml#evidence-card-that-cannot-be-built-raises.
    """
    def with_metadata(result: TrustedResult) -> TrustedResult:
        first = result.hits[0]
        chunk = replace(first.chunk, metadata={**first.chunk.metadata, **metadata})
        return replace(result, hits=[replace(first, chunk=chunk), *result.hits[1:]])

    _transform_fake_result(monkeypatch, with_metadata)
    raised: Exception | None = None
    try:
        search, evidence = _both(["ok", "ok"])
    except (KeyError, TypeError, ValueError) as exc:
        raised = exc
    assert raised is None, f"a malformed authored fact failed the search: {raised!r}"
    assert search.evidence is not None
    assert search.evidence.citable == [item.chunk_id for item in evidence.items] == ["c0", "c1"]


def test_a_degraded_search_qualifies_its_citations_as_evidence_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STAKES-001: a degraded result that keeps its `ok` hits says its citations are unverified.

    In development mode a degraded result can keep `ok` verdicts, so `evidence.citable` is not
    empty; `recall_evidence` qualifies those items as unverified and search told the agent to cite
    them with no such qualification.

    Red proof, recorded 2026-10-27 on branch claude/cca-pr910-descending: deleting the
    `result.trust_state != "trusted"` branch in `recall.application.retrieval.search_memory` failed at
    "a degraded search told the agent to cite without qualification". Restored, passes.
    """
    _transform_fake_result(
        monkeypatch,
        lambda result: replace(result, trust_state="degraded",
                               failure_code="dependency_graph_not_ready"),
    )
    search, evidence = _both(["ok", "ok"])
    note = retrieval._degraded_note("dependency_graph_not_ready")
    assert search.evidence is not None and search.evidence.decision == "answer"
    assert search.evidence.citable == [item.chunk_id for item in evidence.items]
    assert note in evidence.advice
    assert note in search.advice, "a degraded search told the agent to cite without qualification"


@pytest.mark.parametrize(
    ("query", "routing", "include_related", "expands"),
    [
        ("guitar", "active", False, False),
        ("why did the guitar break", "shadow", False, False),
        ("why did the guitar break", "active", False, True),
        ("guitar", "shadow", True, True),
    ],
    ids=["unrouted-active", "causal-shadow", "causal-active", "client-asked"],
)
def test_both_tools_take_the_same_related_expansion_decision(
    monkeypatch: pytest.MonkeyPatch, query: str, routing: str, include_related: bool, expands: bool,
) -> None:
    """Related expansion runs when the client asks for it or active routing chooses it for the
    query's class, and compact packing runs exactly when it does not, in both tools.

    red_proofs.toml#related-expansion-ignores-active-routing
    red_proofs.toml#compact-packing-runs-while-expanding
    """
    from time import perf_counter
    from types import SimpleNamespace

    from recall.profiles import resolve_retrieval_profile
    from recall.related import RelatedEvidenceResult
    from recall.timing import TimedEmbedder

    trusted = TrustedResult(
        query, [_hit(0, "ok"), _hit(1, "ok")], False, "", False, _STALE, diagnostics=_DIAG,
        calibration_id="cal", calibration_status="certified", tenant_id="t1", generation_id="g1",
    )
    seeds: list[str] = []

    def related(_store: object, seed: str, *, relation: str, **_kwargs: object) -> RelatedEvidenceResult:
        seeds.append(seed)
        return RelatedEvidenceResult(seed, relation, (_hit(5, "ok"),), 0, "g1")

    def retrieve(*_args: object, **_kwargs: object) -> retrieval._Retrieval:
        return retrieval._Retrieval(
            trusted, TimedEmbedder(object()), resolve_retrieval_profile({}), perf_counter(), 0, 5
        )

    monkeypatch.setattr(retrieval, "trusted_related", related)
    monkeypatch.setattr(retrieval, "register_evidence_cards", lambda *_a, **_k: None)
    env = {
        "RECALL_ROUTING_MODE": routing,
        "RECALL_TEXTUAL_EVIDENCE_PACKING": "original",
        "RECALL_TEXTUAL_EVIDENCE_TENANT": "t1",
    }
    store: Any = SimpleNamespace(tenant="t1")
    embedder: Any = _Embedder()
    for tool in (retrieval.search_memory, retrieval.evidence_memory):
        seeds.clear()
        response = tool(store, embedder, query, k=5, env=env, explain=True,
                        include_related=include_related, retrieve=retrieve)
        assert seeds == (["c0"] if expands else []), f"{tool.__name__} expanded wrongly"
        assert [item.chunk_id for item in response.related_items] == (["c5"] if expands else [])
        packed = "textual_packing" in response.explanation["details"]
        assert packed is not expands, f"{tool.__name__} packed while expanding, or neither"


def test_a_sampled_shadow_that_kept_no_candidate_trace_refuses() -> None:
    """red_proofs.toml#candidate-trace-count-unchecked"""
    caught: str | None = None
    try:
        retrieval._retrieve_trusted(
            _Store(), _Embedder(), "q", None, 5, None, None, env={},  # type: ignore[arg-type]  # stand-ins: the fake search never reads them
            capture_candidate_trace=True,
            reranker_builder=lambda *_a, **_k: None,
            admission_factory=lambda _profile: contextlib.nullcontext(),
            trusted_search_fn=_FakeSearch(["ok"]),
        )
    except Exception as exc:
        caught = f"{type(exc).__name__}: {exc}"
    assert caught == "RuntimeError: sampled shadow did not retain exactly one candidate trace"


def _explained(monkeypatch: pytest.MonkeyPatch, abstained: bool) -> list[tuple[object, ...]]:
    """Each tool's explanation and related fields for one expanded, explained request."""
    from time import perf_counter
    from types import SimpleNamespace

    from recall.profiles import resolve_retrieval_profile
    from recall.related import RelatedEvidenceResult
    from recall.timing import TimedEmbedder

    trusted = TrustedResult(
        "q", [_hit(0, "ok"), _hit(1, "superseded")], False, "", False, _STALE, diagnostics=_DIAG,
        calibration_id="cal", calibration_status="certified", tenant_id="t1", generation_id=None,
    )
    if abstained:
        trusted = replace(trusted, hits=[_hit(1, "superseded")], abstained=True, reason="gap")

    def related(_store: object, seed: str, *, relation: str, **_kwargs: object) -> RelatedEvidenceResult:
        return RelatedEvidenceResult(seed, relation, (_hit(5, "ok"),), 2, "gen-7")

    def retrieve(*_args: object, **_kwargs: object) -> retrieval._Retrieval:
        return retrieval._Retrieval(
            trusted, TimedEmbedder(object()), resolve_retrieval_profile({}), perf_counter(), 0, 5
        )

    monkeypatch.setattr(retrieval, "trusted_related", related)
    monkeypatch.setattr(retrieval, "register_evidence_cards", lambda *_a, **_k: None)
    observed: list[tuple[object, ...]] = []
    for tool in (retrieval.search_memory, retrieval.evidence_memory):
        response: Any = tool(
            SimpleNamespace(tenant="t1"), _Embedder(), "q", k=5, env={}, explain=True,
            include_related=True, retrieve=retrieve,
        )
        explanation = response.explanation
        audit = explanation["details"]["memory_audit"]
        observed.append((
            explanation["selection_reason"], explanation["trust_reason"],
            explanation["abstention_reason"], explanation["generation_id"],
            explanation["related_seed_chunk_id"], explanation["related_relation"],
            audit["retrieved_count"], audit["context"]["selected_count"],
            response.related_diagnostics, [item.chunk_id for item in response.related_items],
        ))
    return observed


def test_each_tool_explains_its_selection_trust_and_related_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-explanation-reasons-swapped
    red_proofs.toml#evidence-explanation-related-seed-dropped
    """
    assert _explained(monkeypatch, abstained=False) == [
        ("retrieval_order_preserved", None, None, "legacy", None, None, 2, None,
         ["rejected_related:2"], ["c5"]),
        ("evidence_bundle_prefix", "trusted", None, "gen-7", "c0", "source", 3, 2,
         ["rejected_related:2"], ["c5"]),
    ]
    assert _explained(monkeypatch, abstained=True) == [
        ("retrieval_order_preserved", "gap", "gap", "legacy", None, None, 1, None,
         ["rejected_related:2"], ["c5"]),
        ("evidence_bundle_prefix", "trusted", None, "gen-7", "c1", "source", 2, 0,
         ["rejected_related:2"], ["c5"]),
    ]
