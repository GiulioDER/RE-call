"""`recall_search` lists memories whose period has not started, unless RECALL_UPCOMING_EVIDENCE is off.

The mutations that turn each test red are rows of `tests/red_proofs.toml`, cited in its docstring.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from recall import answerability, authored_projection, eval_clock, supersession
from recall.application import retrieval
from recall.application.models import SearchResult
from recall.calibration import Calibration
from recall.calibration_v2 import CalibrationStatus
from recall.embeddings import HashingEmbedder
from recall.lite import LiteStore
from recall.supersession import SupersessionGraph, Window
from recall.trust import trusted_search
from recall.trust_gate import evaluate
from recall.trust_policy import TrustPolicy, TrustRefusal
from recall.types import Chunk, RetrievalResult, ScoredChunk, TrustedResult
from recall_mcp import service, settings
from recall_mcp.assistant import AssistantMemos
from recall_mcp.compat import serving_json
from recall_mcp.settings import bootstrap_settings
from tests.test_search_evidence import _STALE, _both, _Embedder, _Store, _transform_fake_result

ON = {"RECALL_UPCOMING_EVIDENCE": "on"}
OFF = {"RECALL_UPCOMING_EVIDENCE": "off"}

BEFORE_THE_TRIP = datetime(2026, 12, 26, 12, tzinfo=UTC)
TRIP = {"valid_from": "2027-01-04", "valid_until": "2027-01-08"}
AFTER_THE_TRIP = {"valid_from": "2027-02-01"}
NOON = "2027-01-06T12:00:00Z"
AT_NOON = {"valid_from": NOON, "valid_until": NOON}
#: Scores on each side of the 0.5 confidence an upcoming candidate needs.
RELEVANT, WEAK = 0.8, 0.2

ABOUT_AR25 = "hotel booking for the trip to AR25"
#: Differs from the stored text only by a name the memory has never held.
ABOUT_QQ01 = "hotel booking for the trip to QQ01"
ANOTHER_SUBJECT = "kitchen paint colours"
JUDGE_GATE = {
    "RECALL_ANSWERABILITY_JUDGE": "1", "RECALL_ANSWERABILITY_JUDGE_MODE": "gate",
    "OPENROUTER_API_KEY": "sk-or-offline-fixture",
}


def _chunk(file: str, metadata: Mapping[str, str]) -> Chunk:
    return Chunk(file, f"/trip/{metadata.get('file', file)}", file, {"file": file, "ord": 0, **metadata})


def _graph(tmp_path: Path, memos: Mapping[str, Mapping[str, str]]) -> SupersessionGraph:
    """The supersession graph a store resolves from `memos`, file to metadata."""
    chunks = [_chunk(file, metadata) for file, metadata in memos.items()]
    with closing(LiteStore(tmp_path / "memory.db", dim=64)) as store:
        store.upsert(chunks, HashingEmbedder(dim=64).embed([chunk.text for chunk in chunks]))
        return store.supersession_graph()


def _judged(
    tmp_path: Path, memos: Mapping[str, Mapping[str, str]], scores: Mapping[str, float] | None = None,
    known_as_of: datetime | None = None,
) -> TrustedResult:
    """The trust gate's own answer, before the trip, for the retrieved memos in `scores` (default: all)."""
    retrieved = scores or dict.fromkeys(memos, RELEVANT)
    hits = [ScoredChunk(_chunk(file, memos[file]), score) for file, score in retrieved.items()]
    return evaluate(
        RetrievalResult("q", hits, False, _STALE), _graph(tmp_path, memos), Calibration("fixture", 0.5),
        BEFORE_THE_TRIP, known_as_of=known_as_of, calibration_id="cal-fixture", calibration_status="certified",
    )


def _listed(monkeypatch: pytest.MonkeyPatch, result: TrustedResult) -> list[str]:
    """What `recall_search` lists as upcoming when the trust gate answered `result`."""
    _transform_fake_result(monkeypatch, lambda _fake: result)
    search, _ = _both([], env=ON)
    return search.upcoming.candidates if search.upcoming is not None else []


def _searched(
    tmp_path: Path, memos: Mapping[str, Mapping[str, str]], query: str, env: Mapping[str, str] | None = None,
    texts: Mapping[str, str] | None = None,
) -> SearchResult:
    """`recall_search` over a real store holding `memos`, each about AR25 unless `texts` says otherwise.

    Every verdict and the vocabulary check are the real ones, before the trip; only the certification
    of the threshold is supplied.
    """
    def certified(*args: Any, **kwargs: Any) -> TrustedResult:
        return replace(
            trusted_search(*args, **kwargs, now=BEFORE_THE_TRIP), trust_state="trusted", failure_code=None,
            calibration_id="cal-fixture", calibration_status="certified",
        )

    retrieve = functools.partial(
        retrieval._retrieve_trusted, reranker_builder=lambda *_a, **_k: None,
        admission_factory=lambda _profile: nullcontext(), trusted_search_fn=certified,
    )
    chunks = [
        replace(_chunk(file, metadata), text=(texts or {}).get(file, ABOUT_AR25)) for file, metadata in memos.items()
    ]
    embedder = HashingEmbedder(dim=64)
    with closing(LiteStore(tmp_path / "memory.db", dim=64)) as store:
        store.upsert(chunks, embedder.embed([chunk.text for chunk in chunks]))
        served: Any = store
        return retrieval.search_memory(
            served, embedder, query, env={**ON, **(env or {})}, retrieve=retrieve,
            calibration=Calibration("fixture", 0.5), policy=TrustPolicy.development(),
        )


@pytest.mark.parametrize(
    "env", [{}, {"RECALL_UPCOMING_EVIDENCE": ""}, {"RECALL_UPCOMING_EVIDENCE": "  "}], ids=["unset", "empty", "blank"],
)
def test_upcoming_is_on_by_default(env: dict[str, str]) -> None:
    """red_proofs.toml#search-upcoming-off-by-default"""
    search, _ = _both(["ok", "not_yet_valid"], env=env, demoted_confidence=0.7)
    assert search.upcoming is not None, "a memory that has not started was left out without being asked to"
    assert search.upcoming.candidates == ["c1"]
    assert search.advice.endswith(retrieval.UPCOMING_RECORD_NOTE), "the advice does not say how to use it"


def test_switching_upcoming_off_leaves_the_answer_without_it() -> None:
    """red_proofs.toml#search-upcoming-ignores-the-switch, red_proofs.toml#search-upcoming-null-is-served"""
    search, _ = _both(["ok", "not_yet_valid"], env=OFF, demoted_confidence=0.7)
    assert search.upcoming is None, "upcoming candidates with the switch off"
    assert retrieval.UPCOMING_RECORD_NOTE not in search.advice
    assert "upcoming" not in json.loads(serving_json(search)), "an unused field reached the client"


@pytest.mark.parametrize(
    ("verdicts", "upcoming", "citable"),
    [
        (["ok", "not_yet_valid"], ["c1"], ["c0"]),
        (["not_yet_valid", "low_confidence"], ["c0"], []),
        (["ok", "superseded", "not_yet_valid"], ["c2"], ["c0"]),
    ],
    ids=["beside-a-current-one", "alone", "beside-a-historical-one"],
)
def test_a_relevant_memory_that_has_not_started_is_listed_apart(
    verdicts: list[str], upcoming: list[str], citable: list[str],
) -> None:
    """red_proofs.toml#search-upcoming-lists-any-demoted-hit, red_proofs.toml#search-upcoming-note-missing"""
    search, evidence = _both(verdicts, env=ON, demoted_confidence=0.7)
    assert search.upcoming is not None and search.upcoming.candidates == upcoming
    assert search.upcoming.scope == "upcoming_only"
    assert search.evidence is not None
    assert search.evidence.citable == citable == [item.chunk_id for item in evidence.items]
    assert search.advice.endswith(retrieval.UPCOMING_RECORD_NOTE), "the advice does not say how to use them"
    assert json.loads(serving_json(search))["upcoming"]["candidates"] == upcoming


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (TRIP, TRIP),
        (TRIP, {"valid_from": "2027-01-06"}),
        (TRIP, {"valid_from": "2027-01-02", "valid_until": "2027-01-04"}),
        (TRIP, {"valid_from": "2027-01-05", "valid_until": "2027-01-06"}),
        (TRIP, {"valid_from": "2027-01-08", "valid_until": "2027-01-12"}),
        ({"valid_from": "2027-01-01"}, {"valid_from": "2027-07-01"}),
        (TRIP, AT_NOON),
        (AT_NOON, TRIP),
        (AT_NOON, {"valid_from": NOON}),
        (AT_NOON, AT_NOON),
    ],
    ids=["same-period", "starts-later-inside", "covers-the-start", "covers-the-middle", "covers-the-end",
         "both-open-ended", "one-instant-inside", "covers-one-instant", "starts-at-one-instant", "same-instant"],
)
def test_a_plan_replaced_during_its_own_period_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: dict[str, str], new: dict[str, str],
) -> None:
    """red_proofs.toml#search-upcoming-lists-a-replaced-plan, red_proofs.toml#supersession-overlap-needs-the-start,
    red_proofs.toml#supersession-overlap-drops-a-single-instant
    """
    result = _judged(tmp_path, {"old.md": old, "new.md": {**new, "supersedes": "old"}})
    assert _listed(monkeypatch, result) == ["new.md"], "a replaced plan was offered"
    replaced = next(hit for hit in result.hits if hit.chunk.id == "old.md")
    assert (replaced.verdict, replaced.validity.superseded_by) == ("not_yet_valid", None)


@pytest.mark.parametrize(
    "scores", [{"old.md": RELEVANT}, {"old.md": RELEVANT, "new.md": WEAK}],
    ids=["not-retrieved", "below-half-confidence"],
)
def test_a_replaced_plan_is_not_listed_when_its_successor_is_not_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: dict[str, float],
) -> None:
    """red_proofs.toml#search-upcoming-lists-a-replaced-plan"""
    result = _judged(tmp_path, {"old.md": TRIP, "new.md": {**TRIP, "supersedes": "old"}}, scores)
    assert _listed(monkeypatch, result) == [], "the only plan offered is the replaced one"


@pytest.mark.parametrize(
    "successors",
    [
        {"b.md": {**AFTER_THE_TRIP, "supersedes": "old"}, "c.md": {**TRIP, "supersedes": "b"}},
        {"b.md": {**TRIP, "supersedes": "old"}, "c.md": {**AFTER_THE_TRIP, "supersedes": "old"}},
    ],
    ids=["last-of-a-chain", "one-of-two-claimants"],
)
def test_every_successor_of_a_plan_is_checked_against_its_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, successors: dict[str, dict[str, str]],
) -> None:
    """red_proofs.toml#supersession-overlap-stops-at-direct-claimants,
    red_proofs.toml#supersession-overlap-follows-the-primary-claim
    """
    result = _judged(tmp_path, {"old.md": TRIP, **successors}, {"old.md": RELEVANT})
    assert _listed(monkeypatch, result) == [], "a successor valid during the period was missed"


def test_two_plans_that_replace_each_other_are_both_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-upcoming-lists-a-replaced-plan"""
    memos = {"a.md": {**TRIP, "supersedes": "b"}, "b.md": {**TRIP, "supersedes": "a"}}
    assert _listed(monkeypatch, _judged(tmp_path, memos)) == [], "a cycle of replacements was offered"


@pytest.mark.parametrize(
    "memos",
    [
        {"a.md": {**TRIP, "supersedes": "b"}, "b.md": {**AFTER_THE_TRIP, "supersedes": "a"}},
        {"a.md": TRIP, "b.md": {**AFTER_THE_TRIP, "supersedes": ["a", "c"]},
         "c.md": {**AFTER_THE_TRIP, "supersedes": "b"}},
    ],
    ids=["through-the-plan", "past-the-plan"],
)
def test_a_cycle_of_later_replacements_leaves_the_plan_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memos: dict[str, dict[str, Any]],
) -> None:
    """red_proofs.toml#supersession-overlap-forgets-the-plan, red_proofs.toml#supersession-overlap-walks-a-cycle-again

    The steps are bounded, so a walk that never leaves the cycle fails instead of hanging.
    """
    follow, steps = supersession._live_claims, iter(range(100))

    def bounded(*args: Any) -> tuple[str | None, list[str]]:
        assert next(steps, None) is not None, "the walk never left the cycle"
        return follow(*args)

    monkeypatch.setattr(supersession, "_live_claims", bounded)
    result = _judged(tmp_path, memos, {"a.md": RELEVANT})
    assert _listed(monkeypatch, result) == ["a.md"], "a plan was withheld by a cycle that starts after it"


@pytest.mark.parametrize("windows", [{}, None], ids=["absent", "no-windows"])
def test_a_successor_with_no_known_window_covers_every_period(windows: dict[str, Window] | None) -> None:
    """red_proofs.toml#supersession-overlap-skips-unknown-window"""
    period = (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 1, 8, tzinfo=UTC))
    assert supersession.superseded_during("old.md", period, {"old.md": "new.md"}, windows=windows), (
        "an unknown window was read as no overlap")


@pytest.mark.parametrize(
    "other",
    [{"valid_from": "2027-01-09", "supersedes": "old"}, {**TRIP, "supersedes_held": "old"}, TRIP],
    ids=["back-to-back", "waiting-for-approval", "unrelated"],
)
def test_a_plan_nothing_replaces_during_its_period_stays_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: dict[str, str],
) -> None:
    """red_proofs.toml#supersession-overlap-ignores-the-windows,
    red_proofs.toml#search-upcoming-withholds-a-held-claim, red_proofs.toml#search-upcoming-withholds-every-plan
    """
    result = _judged(tmp_path, {"old.md": TRIP, "other.md": other})
    assert _listed(monkeypatch, result) == ["old.md", "other.md"], "a plan that still holds was withheld"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({**TRIP, "valid_until": NOON}, {"valid_from": NOON}),
        ({**TRIP, "valid_from": NOON}, {"valid_from": "2027-01-02", "valid_until": NOON}),
    ],
    ids=["starts-as-it-ends", "ends-as-it-starts"],
)
def test_a_successor_that_only_touches_the_period_leaves_the_plan_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: dict[str, str], new: dict[str, str],
) -> None:
    """red_proofs.toml#supersession-overlap-counts-a-shared-boundary"""
    result = _judged(tmp_path, {"old.md": old, "new.md": {**new, "supersedes": "old"}})
    assert _listed(monkeypatch, result) == ["old.md", "new.md"], "a handover at one instant withheld the older plan"


def test_a_replay_before_the_replacement_was_written_still_lists_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-upcoming-replay-ignores-known-as-of"""
    memos = {"old.md": TRIP, "new.md": {**TRIP, "supersedes": "old"}}
    result = _judged(tmp_path, memos, known_as_of=datetime(2020, 1, 1, tzinfo=UTC))
    assert _listed(monkeypatch, result) == ["old.md", "new.md"], "a later replacement reached an earlier replay"


@pytest.mark.parametrize("beside", [{"now.md": {}}, {}], ids=["beside-a-current-one", "alone"])
def test_no_plan_is_listed_when_the_question_names_an_unknown_term(
    tmp_path: Path, beside: dict[str, dict[str, str]],
) -> None:
    """red_proofs.toml#search-upcoming-ignores-an-unknown-term"""
    search = _searched(tmp_path, {"plan.md": TRIP, **beside}, ABOUT_QQ01)
    assert search.abstained and search.unknown_terms == ["QQ01"]
    assert {hit.chunk_id: hit.verdict for hit in search.hits} == {
        "plan.md": "not_yet_valid", **dict.fromkeys(beside, "unknown_term")}
    assert search.upcoming is None, "a plan about another subject was offered"
    assert retrieval.UPCOMING_RECORD_NOTE not in search.advice


@pytest.mark.parametrize(
    ("query", "check"),
    [(ABOUT_AR25, "checked"), (ABOUT_QQ01, "disabled"), (ABOUT_QQ01, "unavailable")],
    ids=["every-term-known", "gate-off", "check-unavailable"],
)
def test_a_plan_stays_listed_when_no_term_is_reported_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str, check: str,
) -> None:
    """red_proofs.toml#search-upcoming-withholds-on-the-check-status"""
    if check == "unavailable":
        monkeypatch.setattr(LiteStore, "unknown_terms", None)
    env = {"RECALL_UNKNOWN_TERM_GATE": "0"} if check == "disabled" else {}
    search = _searched(tmp_path, {"plan.md": TRIP}, query, env)
    assert (search.unknown_term_check, search.unknown_terms) == (check, [])
    assert search.upcoming is not None, "a plan was withheld with no term reported unknown"
    assert search.upcoming.candidates == ["plan.md"]
    assert search.advice.endswith(retrieval.UPCOMING_RECORD_NOTE)


@pytest.mark.parametrize(
    "memos",
    [{"past.md": {"valid_until": "2026-01-01"}}, {"past.md": {}, "now.md": {"supersedes": "past"}}],
    ids=["expired", "superseded"],
)
def test_an_unknown_term_leaves_the_historical_candidates_listed(
    tmp_path: Path, memos: dict[str, dict[str, str]],
) -> None:
    """red_proofs.toml#search-historical-withheld-for-an-unknown-term"""
    search = _searched(tmp_path, memos, ABOUT_QQ01)
    assert search.unknown_terms == ["QQ01"]
    assert search.historical is not None, "an unknown term withheld the historical candidates"
    assert search.historical.candidates == ["past.md"]


@pytest.mark.parametrize(
    ("text", "verdict"), [(ABOUT_AR25, "not_stated"), (ANOTHER_SUBJECT, "low_confidence")],
    ids=["beside-an-ok-hit", "beside-a-low-confidence-hit"],
)
def test_a_judge_that_finds_no_answer_leaves_the_plan_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, verdict: str,
) -> None:
    """red_proofs.toml#search-upcoming-withheld-by-the-judge"""
    transport = Mock(return_value='{"stated": false, "confidence": 95}')
    monkeypatch.setattr(answerability, "openrouter_transport", lambda _key: transport)
    search = _searched(tmp_path, {"plan.md": TRIP, "now.md": {}}, ABOUT_AR25, JUDGE_GATE, {"now.md": text})
    transport.assert_called_once()
    assert {hit.chunk_id: hit.verdict for hit in search.hits} == {"plan.md": "not_yet_valid", "now.md": verdict}
    assert search.upcoming is not None, "the judge withheld a plan whose dates it never read"
    assert search.upcoming.candidates == ["plan.md"]


ENFORCED = {**ON, "RECALL_DEPENDENCY_INVALIDATION": "enforce"}
TRIP_START = datetime(2027, 1, 4, tzinfo=UTC)
#: Periods of a prerequisite, by what each has done by `BEFORE_THE_TRIP` or does by `TRIP_START`.
LAPSED, LAPSES = {"valid_until": "2026-12-01"}, {"valid_until": "2027-01-01"}
STARTS_IN_TIME, STARTS_TOO_LATE = {"valid_from": "2027-01-02"}, {"valid_from": "2027-01-06"}
REPLACES_BASE = {"supersedes": "base"}

Memos = dict[str, dict[str, Any]]


def _on(*files: str, authority: str = "user_confirmed_decision") -> dict[str, Any]:
    return {"recall_graph": {"authority": authority, "depends_on": list(files)}}


PLAN = {**TRIP, **_on("base.md")}
HEALTHY: Memos = {"plan.md": PLAN, "base.md": {}}
#: base.md is on a refused cycle with a.md and b.md, and `_find_cycles` marks only those two.
HALF_MARKED_CYCLE: Memos = {
    "plan.md": PLAN, "base.md": _on("b.md"), "b.md": _on("a.md", authority="model_inference"),
    "a.md": _on("b.md", "base.md", authority="model_inference"),
}
PAST_THE_DEPTH_LIMIT: Memos = {
    "plan.md": PLAN, "base.md": _on("n00.md"), "n70.md": {"text": "unrelated words"},
    **{f"n{hop:02}.md": {**_on(f"n{hop + 1:02}.md"), "text": "unrelated words"} for hop in range(70)},
}


@pytest.fixture
def before_the_trip() -> Iterator[None]:
    eval_clock.install(lambda: BEFORE_THE_TRIP)
    yield
    eval_clock.uninstall()


def _search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memos: Memos, env: Mapping[str, str] = ENFORCED,
    *, project: Callable[..., Any] | None = None, certified: bool = True, policy: TrustPolicy | None = None,
    query: str = "the trip plan",
) -> tuple[list[str], list[datetime | None]]:
    """What a real search of a store of `memos` lists as upcoming, and each instant other than the
    present that it projected dependencies at. `project` answers those in place of the real one."""
    chunks = [
        replace(_chunk(file, {key: value for key, value in memo.items() if key != "text"}),
                text=memo.get("text", "the trip plan"))
        for file, memo in memos.items()
    ]
    embedder, read = HashingEmbedder(dim=64), authored_projection.project_dependency_state
    asked: list[datetime | None] = []

    def projected(store: Any, as_of: datetime | None = None, known_as_of: datetime | None = None) -> Any:
        if as_of == BEFORE_THE_TRIP:
            return read(store, as_of=as_of, known_as_of=known_as_of)
        assert known_as_of == BEFORE_THE_TRIP, "the later projection forgot what was known"
        asked.append(as_of if store._conn.in_transaction else None)
        return (project or read)(store, as_of=as_of, known_as_of=known_as_of)

    monkeypatch.setattr(authored_projection, "project_dependency_state", projected)
    with closing(LiteStore(tmp_path / "memory.db", dim=64)) as lite:
        store: Any = lite
        store.upsert(chunks, embedder.embed([chunk.text for chunk in chunks]))
        if certified:
            artifact = SimpleNamespace(
                runtime=Calibration("fixture", 0.5), calibration_id="cal-fixture", query_set_digest="qs")
            resolution = SimpleNamespace(status=CalibrationStatus.CERTIFIED, artifact=artifact)
            monkeypatch.setattr(store, "resolve_calibration", lambda: resolution)
        found = service.search_memory(store, embedder, query, policy=policy, env=env)
    assert "plan.md" in {hit.source for hit in found.hits}, "the plan was not retrieved"
    assert (retrieval.UPCOMING_RECORD_NOTE in found.advice) is (found.upcoming is not None)
    return (found.upcoming.candidates if found.upcoming is not None else []), asked


@pytest.mark.parametrize(
    "memos",
    [
        {**HEALTHY, "new.md": REPLACES_BASE},
        {**HEALTHY, "base.md": LAPSED},
        {"plan.md": PLAN},
        {**HEALTHY, "base.md": _on("root.md"), "root.md": LAPSED},
        {**HEALTHY, "base.md": LAPSES},
        {**HEALTHY, "base.md": STARTS_TOO_LATE},
        {**HEALTHY, "new.md": {**REPLACES_BASE, **LAPSES}},
        {**HEALTHY, "plan.md": {**TRIP, **_on("mid.md")}, "mid.md": {**STARTS_IN_TIME, **_on("base.md")},
         "new.md": {**REPLACES_BASE, **LAPSES}},
        {**HEALTHY, "plan.md": {**TRIP, **_on("base.md", authority="model_inference")}, "new.md": REPLACES_BASE},
        HALF_MARKED_CYCLE,
        PAST_THE_DEPTH_LIMIT,
    ],
    ids=["superseded", "expired", "missing", "transitive", "expires-before-the-start", "starts-after-the-start",
         "superseded-only-until-then", "superseded-behind-an-upcoming-one", "inferred-plan",
         "half-marked-cycle", "past-the-depth-limit"],
)
@pytest.mark.usefixtures("before_the_trip")
def test_a_plan_whose_prerequisite_does_not_hold_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memos: Memos,
) -> None:
    """red_proofs.toml#search-upcoming-lists-a-doubtful-plan,
    red_proofs.toml#search-upcoming-ignores-a-prerequisite-bad-now,
    red_proofs.toml#search-upcoming-ignores-the-start, red_proofs.toml#dependency-bad-now-stops-at-an-upcoming-node
    """
    listed, _ = _search(tmp_path, monkeypatch, memos)
    assert "plan.md" not in listed, "a plan was offered on a prerequisite that does not hold"


@pytest.mark.parametrize(
    ("memos", "env"),
    [
        (HEALTHY, ENFORCED),
        ({"plan.md": TRIP, "base.md": LAPSED}, ENFORCED),
        ({**HEALTHY, "base.md": STARTS_IN_TIME}, ENFORCED),
        ({**HEALTHY, "base.md": LAPSED}, ON),
    ],
    ids=["healthy", "no-dependencies", "started-by-then", "mode-off"],
)
@pytest.mark.usefixtures("before_the_trip")
def test_a_plan_whose_prerequisites_hold_stays_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memos: Memos, env: dict[str, str],
) -> None:
    """red_proofs.toml#search-upcoming-lists-only-doubtful-plans,
    red_proofs.toml#search-upcoming-withholds-a-checked-plan,
    red_proofs.toml#dependency-bad-now-refuses-an-upcoming-node
    """
    listed, _ = _search(tmp_path, monkeypatch, memos, env)
    assert "plan.md" in listed, "a plan that holds was withheld"


@pytest.mark.parametrize(
    ("authority", "expected"),
    [("policy", []), ("no such tier", []), ("user_confirmed_decision", ["plan.md", "rest"])],
    ids=["another-tier", "malformed", "same-tier"],
)
@pytest.mark.usefixtures("before_the_trip")
def test_a_plan_without_dependencies_is_listed_only_when_its_own_source_is_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, authority: str, expected: list[str],
) -> None:
    """red_proofs.toml#search-upcoming-checks-only-a-plan-with-dependencies,
    red_proofs.toml#search-upcoming-projects-for-a-plan-without-dependencies
    """
    memos: Memos = {
        "plan.md": {**TRIP, "recall_graph": {"authority": "user_confirmed_decision"}},
        "rest": {**TRIP, "file": "plan.md", "ord": 1, "recall_graph": {"authority": authority}},
    }
    listed, asked = _search(tmp_path, monkeypatch, memos)
    assert sorted(listed) == expected, "the memory's own source decides whether it is offered"
    assert asked == [], "a memory without prerequisites paid for a second projection"


@pytest.mark.parametrize("outcome", [{"return_value": None}, {"side_effect": OSError("gone")}], ids=["none", "raises"])
@pytest.mark.usefixtures("before_the_trip")
def test_a_plan_with_no_projection_at_its_start_is_withheld_and_the_search_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: dict[str, Any],
) -> None:
    """red_proofs.toml#search-upcoming-reads-no-projection-as-healthy,
    red_proofs.toml#search-upcoming-refuses-without-the-later-projection
    """
    listed: list[str] | None = None
    with contextlib.suppress(TrustRefusal):
        listed, _ = _search(tmp_path, monkeypatch, HEALTHY, project=Mock(**outcome))
    assert listed is not None, "the search was refused over the later projection"
    assert "plan.md" not in listed, "a missing projection was read as a healthy one"


@pytest.mark.usefixtures("before_the_trip")
def test_a_retrieval_that_skips_the_start_check_withholds_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-upcoming-lists-a-doubtful-plan"""
    retrieve = service._retrieve_trusted
    monkeypatch.setattr(service, "_retrieve_trusted", lambda *args, upcoming=False: retrieve(*args))
    assert _search(tmp_path, monkeypatch, HEALTHY) == ([], []), "a plan nobody checked was offered"


@pytest.mark.parametrize(
    ("memos", "env", "certified"),
    [
        (HEALTHY, {**ENFORCED, **OFF}, True),
        (HEALTHY, {**ENFORCED, "RECALL_SEARCH_EVIDENCE": "off"}, True),
        ({**HEALTHY, "plan.md": TRIP}, ENFORCED, True),
        ({**HEALTHY, "plan.md": {**PLAN, "valid_from": "2026-12-01"}}, ENFORCED, True),
        ({**HEALTHY, "base.md": LAPSED}, ENFORCED, True),
        ({**HEALTHY, "plan.md": {**PLAN, "text": "unrelated words"}}, ENFORCED, True),
        ({**HEALTHY, "new.md": {**TRIP, "supersedes": "plan"}}, ENFORCED, True),
        (HEALTHY, ENFORCED, False),
    ],
    ids=["switch-off", "evidence-off", "no-dependencies", "nothing-upcoming", "bad-now", "irrelevant", "replaced",
         "uncertified"],
)
@pytest.mark.usefixtures("before_the_trip")
def test_a_search_with_no_plan_to_check_reads_no_later_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memos: Memos, env: dict[str, str], certified: bool,
) -> None:
    """red_proofs.toml#search-upcoming-checked-without-being-asked,
    red_proofs.toml#search-upcoming-projects-for-every-dated-hit,
    red_proofs.toml#search-upcoming-projects-for-an-unlistable-plan,
    red_proofs.toml#search-upcoming-projects-without-certified-trust
    """
    policy = None if certified else TrustPolicy.development()
    _, asked = _search(tmp_path, monkeypatch, memos, env, certified=certified, policy=policy)
    assert asked == [], "a second projection was paid for and could change nothing"


@pytest.mark.usefixtures("before_the_trip")
def test_a_search_for_an_unknown_term_reads_no_later_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-upcoming-projects-for-an-unknown-term"""
    found = _search(tmp_path, monkeypatch, HEALTHY, query="the trip plan to QQ01")
    assert found == ([], []), "a second projection was paid for when no plan can be listed"


@pytest.mark.usefixtures("before_the_trip")
def test_plans_with_the_same_start_share_one_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#search-upcoming-projects-once-per-plan,
    red_proofs.toml#search-upcoming-checked-outside-the-snapshot,
    red_proofs.toml#search-upcoming-start-forgets-known-as-of
    """
    listed, asked = _search(tmp_path, monkeypatch, {**HEALTHY, "other.md": PLAN})
    assert sorted(listed) == ["other.md", "plan.md"]
    assert asked == [TRIP_START], "not one projection, at the start, inside the search's snapshot"


def test_an_irrelevant_memory_that_has_not_started_is_not_listed() -> None:
    """red_proofs.toml#search-conditional-candidates-ignore-confidence"""
    search, _ = _both(["ok", "not_yet_valid"], env=ON, demoted_confidence=0.2)
    assert search.upcoming is None, "an irrelevant memory was offered for a later time"
    assert retrieval.UPCOMING_RECORD_NOTE not in search.advice


def test_upcoming_needs_certified_trust(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#search-conditional-candidates-ignore-certification"""
    _transform_fake_result(monkeypatch, lambda result: replace(result, calibration_status="uncertified"))
    search, _ = _both(["not_yet_valid"], env=ON, demoted_confidence=0.7)
    assert search.upcoming is None, "an uncertified confidence invited an answer"


def test_disabling_search_evidence_disables_upcoming() -> None:
    """red_proofs.toml#search-upcoming-survives-disabled-evidence"""
    search, _ = _both(["not_yet_valid"], env={**ON, "RECALL_SEARCH_EVIDENCE": "off"}, demoted_confidence=0.7)
    assert search.upcoming is None, "upcoming guidance survived disabled evidence"
    assert retrieval.UPCOMING_RECORD_NOTE not in search.advice


def test_the_schema_names_what_makes_upcoming_null() -> None:
    """red_proofs.toml#search-upcoming-description-omits-search-evidence"""
    description = SearchResult.model_json_schema()["properties"]["upcoming"]["description"]
    names = ("RECALL_UPCOMING_EVIDENCE", "RECALL_SEARCH_EVIDENCE", "unknown_terms")
    missing = [name for name in names if name not in description]
    assert not missing, f"the description of `upcoming` does not name {missing}"


def test_an_invalid_value_refuses_before_retrieval() -> None:
    """red_proofs.toml#search-upcoming-validated-after-retrieval"""
    retrieve = Mock(side_effect=AssertionError("retrieval ran before the switch was checked"))
    store: Any = _Store()
    embedder: Any = _Embedder()
    with pytest.raises(ValueError, match="RECALL_UPCOMING_EVIDENCE"):
        retrieval.search_memory(store, embedder, "q", env={"RECALL_UPCOMING_EVIDENCE": "maybe"}, retrieve=retrieve)


def test_an_invalid_value_refuses_startup() -> None:
    """red_proofs.toml#search-upcoming-not-validated-at-startup"""
    with pytest.raises(ValueError, match="RECALL_UPCOMING_EVIDENCE"):
        bootstrap_settings({"RECALL_UPCOMING_EVIDENCE": "maybe"})
    bootstrap_settings({"RECALL_UPCOMING_EVIDENCE": ""})


def test_startup_refuses_a_value_a_request_would_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#search-upcoming-startup-parses-the-switch-itself"""
    def refuse(env: Mapping[str, str]) -> bool:
        raise ValueError(f"refused by the request path: {env['RECALL_UPCOMING_EVIDENCE']}")

    assert settings.upcoming_evidence_enabled is retrieval.upcoming_evidence_enabled
    for module in (retrieval, settings):
        monkeypatch.setattr(module, "upcoming_evidence_enabled", refuse)
    store: Any = _Store()
    embedder: Any = _Embedder()
    with pytest.raises(ValueError, match="refused by the request path: on"):
        retrieval.search_memory(store, embedder, "q", env=ON)
    with pytest.raises(ValueError, match="refused by the request path: on"):
        bootstrap_settings(ON)


def test_the_note_is_the_wording_that_was_measured() -> None:
    """red_proofs.toml#search-upcoming-note-reworded

    Two readers were measured with this exact sentence; an earlier wording made one of them answer
    "unknown" more often for dates outside the period.
    """
    digest = hashlib.sha256(retrieval.UPCOMING_RECORD_NOTE.encode()).hexdigest()
    assert digest == "0027d5ca40259a140749d8d7ae1e02212002858453d4e29ebf54af32c5fc58a0", "the wording changed: measure it again before serving it"


def test_the_compact_view_carries_upcoming_only_when_there_is_some(tmp_path: Path) -> None:
    """red_proofs.toml#assistant-search-drops-upcoming, red_proofs.toml#assistant-search-null-upcoming"""
    memos = AssistantMemos(tmp_path / "memos", index_root=tmp_path)
    with_one, _ = _both(["ok", "not_yet_valid"], env=ON, demoted_confidence=0.7)
    without, _ = _both(["ok"], env=ON)
    view = memos.render_search(json.loads(serving_json(with_one)))
    assert view.get("upcoming") == {"candidates": ["c1"], "scope": "upcoming_only"}
    assert "upcoming" not in memos.render_search(json.loads(serving_json(without)))
