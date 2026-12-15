"""Rules kept apart from observations: `recall.lessons`.

Each behaviour test cites its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from recall.lessons import claim_records, parse_claim, rule_statuses, task_lessons
from recall.lite import LiteStore
from recall.lite.assistant_memos import MemoFolder
from recall.lite.refresh import Outcome, refresh
from recall.types import Chunk
from tests.test_lite_calibration import DIM, ContentWordEmbedder

NOW = datetime(2026, 12, 10, 12, tzinfo=UTC)


def _obs(episode: str, at: str, **extra: Any) -> dict[str, Any]:
    return {"class": "observation", "at": at, "episode": episode, **extra}


def _rule(at: str, evidence: list[str], **extra: Any) -> dict[str, Any]:
    return {"class": "rule", "at": at, "evidence": evidence, **extra}


class Store:
    """A served generation of memos, each one chunk carrying its claim."""

    tenant = "tenant-a"
    generation_id = "gen-1"

    def __init__(self, claims: dict[str, dict[str, Any] | None], superseded: dict[str, str] | None = None):
        self._chunks = [
            Chunk(f"c-{name}", f"m/{name}.md", f"text of {name}",
                  {"file": f"m/{name}.md", **({"recall_graph": {"claim": claim}} if claim else {})})
            for name, claim in claims.items()
        ]
        self._candidates = {f"m/{old}.md": [(f"m/{new}.md", NOW)] for old, new in (superseded or {}).items()}

    def iter_chunks(self, batch_size: int = 1000) -> Any:
        del batch_size
        return iter(self._chunks)

    def supersession_all(self) -> Any:
        return {}, frozenset(), self._candidates

    def result(self, *names: str, verdict: str = "ok") -> Any:
        by_name = {chunk.source.split("/")[-1][:-3]: chunk for chunk in self._chunks}
        return SimpleNamespace(hits=[SimpleNamespace(chunk=by_name[n], verdict=verdict) for n in names])


def _status(store: Store, name: str, k: int = 2) -> str:
    return rule_statuses(claim_records(store, NOW), k)[f"m/{name}.md"][0]


def test_a_rule_without_evidence_is_refused() -> None:
    """red_proofs.toml#lessons-rule-needs-evidence"""
    try:
        parse_claim(_rule("2026-12-01", []))
    except ValueError as exc:
        refusal = str(exc)
    else:
        refusal = ""
    assert "must cite the observations" in refusal


def test_the_same_episode_twice_does_not_establish_a_rule() -> None:
    """red_proofs.toml#lessons-support-counts-episodes"""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-1", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"], scope={"domain": "fees"}),
    })
    assert _status(store, "r") == "candidate"
    distinct = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"], scope={"domain": "fees"}),
    })
    assert _status(distinct, "r") == "established"
    assert _status(distinct, "r", k=3) == "candidate"


def test_a_later_failure_that_followed_the_rule_contests_it() -> None:
    """red_proofs.toml#lessons-later-failure-contests"""
    claims = {
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"]),
        "o3": _obs("ep-3", "2026-12-04", outcome="fail", follows=["r"]),
    }
    assert _status(Store(claims), "r") == "contested"


def test_a_contradiction_before_the_rule_is_history() -> None:
    """red_proofs.toml#lessons-contradiction-time-ordered"""
    store = Store({
        "o0": _obs("ep-0", "2026-12-01", rule_key="fee_aggregation", value="average"),
        "o1": _obs("ep-1", "2026-12-02", rule_key="fee_aggregation", value="sum"),
        "o2": _obs("ep-2", "2026-12-03", rule_key="fee_aggregation", value="sum"),
        "r": _rule("2026-12-04", ["o1", "o2"], rule_key="fee_aggregation", value="sum"),
    })
    assert _status(store, "r") == "established"
    store_after = Store({
        "o1": _obs("ep-1", "2026-12-02", rule_key="fee_aggregation", value="sum"),
        "o2": _obs("ep-2", "2026-12-03", rule_key="fee_aggregation", value="sum"),
        "r": _rule("2026-12-04", ["o1", "o2"], rule_key="fee_aggregation", value="sum"),
        "o9": _obs("ep-9", "2026-12-05", rule_key="fee_aggregation", value="average"),
    })
    assert _status(store_after, "r") == "contested"


def test_a_superseded_rule_is_retired() -> None:
    store = Store(
        {"o1": _obs("ep-1", "2026-12-01"), "o2": _obs("ep-2", "2026-12-02"),
         "r": _rule("2026-12-03", ["o1", "o2"]), "r2": _rule("2026-12-04", ["o1", "o2"])},
        superseded={"r": "r2"},
    )
    assert _status(store, "r") == "retired"
    assert _status(store, "r2") == "established"


def test_an_observation_from_another_instance_is_in_no_block() -> None:
    """red_proofs.toml#lessons-cases-need-shared-instance"""
    store = Store({
        "mine": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"}),
        "theirs": _obs("ep-2", "2026-12-02", instance={"merchant": "Globex"}),
    })
    lessons = task_lessons(store, store.result("theirs", "mine"), scope={}, instance={"merchant": "Acme"}, as_of=NOW)
    assert [lesson.source for lesson in lessons.cases] == ["m/mine.md"]
    assert lessons.rules == () and lessons.candidates == ()


def test_an_unclassed_memo_is_never_a_rule() -> None:
    """red_proofs.toml#lessons-unclassed-is-not-a-rule"""
    store = Store({"plain": None, "broken": {"class": "rule", "at": "2026-12-01"}})
    lessons = task_lessons(store, store.result("plain", "broken"), scope={}, instance={},
                           include_candidates=True, as_of=NOW)
    assert lessons == type(lessons)((), (), ())


def test_only_established_rules_in_scope_are_rules_and_candidates_only_on_request() -> None:
    """red_proofs.toml#lessons-only-established-rules"""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "est": _rule("2026-12-03", ["o1", "o2"], scope={"domain": "fees", "merchant": "*"}),
        "cand": _rule("2026-12-03", ["o1"], scope={"domain": "fees"}),
        "other": _rule("2026-12-03", ["o1", "o2"], scope={"domain": "refunds"}),
        "bad": _rule("2026-12-03", ["o1", "o2"], scope={"domain": "fees"}),
        "o3": _obs("ep-3", "2026-12-04", outcome="fail", follows=["bad"]),
    })
    result = store.result("bad", "other", "cand", "est")
    scope = {"domain": "fees", "merchant": "Acme"}
    withheld = task_lessons(store, result, scope=scope, instance={}, as_of=NOW)
    assert [(lesson.source, lesson.status, lesson.support) for lesson in withheld.rules] == [("m/est.md", "established", 2)]
    assert withheld.candidates == ()
    labelled = task_lessons(store, result, scope=scope, instance={}, include_candidates=True, as_of=NOW)
    assert [lesson.source for lesson in labelled.candidates] == ["m/cand.md"]
    assert labelled.rules == withheld.rules


def test_an_untrusted_hit_is_dropped() -> None:
    """red_proofs.toml#lessons-untrusted-hit-dropped"""
    store = Store({"o1": _obs("ep-1", "2026-12-01"), "o2": _obs("ep-2", "2026-12-02"),
                   "r": _rule("2026-12-03", ["o1", "o2"])})
    lessons = task_lessons(store, store.result("r", verdict="low_confidence"), scope={}, instance={}, as_of=NOW)
    assert lessons.rules == ()


def test_a_written_claim_reaches_the_store_and_a_bad_one_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "memos"
    memos = MemoFolder(folder, index_root=tmp_path)
    assert memos.write("Fees are summed per merchant.", kind="obs",
                       claim=_obs("ep-1", "2026-12-01", instance={"merchant": "Acme"})) == {"memo_id": "obs-0001"}
    refused = memos.write("Fees are summed.", kind="rule", claim=_rule("2026-12-02", []))
    assert refused == {"refused": "claim is not a valid claim: a rule must cite the observations it rests on in claim.evidence"}
    assert json.loads((folder / "obs-0001.md").read_text(encoding="utf-8").splitlines()[1].split(": ", 1)[1]) == {
        "claim": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"})}
    with LiteStore(tmp_path / ".recall" / "memory.db", dim=DIM) as store:
        report = refresh(store, [folder], ContentWordEmbedder())
        assert report.outcome is Outcome.REFRESHED, report.to_dict()
        records = claim_records(store, NOW)
    assert [(record.claim.episode, record.current) for record in records.values()] == [("ep-1", True)]


def _prefix_the_file_rule(monkeypatch, *modules) -> None:
    import recall.dependency_invalidation as dependency_invalidation

    owner_rule = dependency_invalidation.source_file

    def prefixed(chunk: Chunk) -> str:
        return "corpus/" + owner_rule(chunk)

    for module in (dependency_invalidation, *modules):
        monkeypatch.setattr(module, "source_file", prefixed, raising=False)


def test_claims_are_named_by_the_current_state_projections_file_rule(monkeypatch) -> None:
    """A claim finds its memo's state by file name, so one rule must name both.

    red_proofs.toml#lessons-names-files-by-the-dependency-rule
    """
    import recall.current_state as current_state
    import recall.lessons as lessons

    _prefix_the_file_rule(monkeypatch, current_state, lessons)
    records = claim_records(Store({"o1": _obs("ep-1", "2026-12-01")}), NOW)

    assert [(record.claim.episode, record.current) for record in records.values()] == [("ep-1", True)]


def test_a_hit_finds_its_claim_by_the_current_state_projections_file_rule(monkeypatch) -> None:
    """A ranked hit finds its claim record by file name, so one rule must name both.

    red_proofs.toml#lessons-names-hits-by-the-dependency-rule
    """
    import recall.current_state as current_state
    import recall.lessons as lessons

    _prefix_the_file_rule(monkeypatch, current_state, lessons)
    store = Store({"o1": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"})})
    served = task_lessons(store, store.result("o1"), scope={}, instance={"merchant": "Acme"}, as_of=NOW)

    assert [lesson.source for lesson in served.cases] == ["corpus/m/o1.md"]
