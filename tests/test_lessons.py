"""Rules kept apart from observations: `recall.lessons`.

Each behaviour test cites its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.frontmatter import parse_frontmatter
from recall.lessons import claim_records, parse_claim, rule_statuses, task_lessons
from recall.lite import LiteStore
from recall.lite.assistant_memos import ASSISTANT_AUTHOR, MemoFolder
from recall.lite.memo_requests import write_memo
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


def test_rule_contradiction_uses_full_timestamp_precision() -> None:
    """red_proofs.toml#lessons-contradiction-time-exact"""
    observations = {
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03T12:00:00.000000100Z", ["o1", "o2"]),
    }
    for at, expected in (
        ("2026-12-03T13:00:00.00000005+01:00", "established"),
        ("2026-12-03T13:00:00.0000001000+01:00", "established"),
        ("2026-12-03T13:00:00.0000002+01:00", "contested"),
    ):
        store = Store({**observations, "o3": _obs("ep-3", at, outcome="fail", follows=["r"])})
        records = claim_records(store, NOW)
        projected = datetime(2026, 12, 3, 12, microsecond=1, tzinfo=UTC)
        assert records["m/r.md"].claim.at == records["m/o3.md"].claim.at == projected
        assert rule_statuses(records, k=2)["m/r.md"] == (expected, 2), at


def test_rule_statuses_only_compares_possible_contradictions(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#lessons-index-contradiction-candidates"""
    import recall.lessons as lessons

    store = Store({
        "o1": _obs("ep-1", "2026-12-05", rule_key="fees", value=["sum"]),
        "o2": _obs("ep-2", "2026-12-05", rule_key="weights", value=["sum"]),
        "o3": _obs("ep-3", "2026-12-03", outcome="fail", follows=["another-rule"]),
        "o4": _obs("ep-4", "2026-12-03", outcome="fail", follows=["r", "r"], rule_key="fees", value=["sum"]),
        "r": _rule("2026-12-04", ["o1"], rule_key="fees", value=["sum"]),
    })
    records = claim_records(store, NOW)
    compared: list[lessons.Claim] = []
    contradicts = lessons._contradicts

    def track_comparison(observation: lessons.Claim, *arguments: Any) -> bool:
        compared.append(observation)
        return contradicts(observation, *arguments)

    monkeypatch.setattr(lessons, "_contradicts", track_comparison)
    assert rule_statuses(records, k=1) == {"m/r.md": ("established", 1)}
    assert compared == [records["m/o1.md"].claim, records["m/o4.md"].claim]


def test_rule_statuses_short_circuits_dense_candidate_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#lessons-short-circuit-dense-candidates"""
    import recall.lessons as lessons

    claims = {
        f"o{index}": _obs(f"ep-{index}", "2026-12-05", rule_key="fees", value="average")
        for index in range(64)
    }
    claims.update({
        "r1": _rule("2026-12-04", ["o0"], rule_key="fees", value="sum"),
        "r2": _rule("2026-12-04", ["o0"], rule_key="fees", value="sum"),
    })
    records = claim_records(Store(claims), NOW)
    sorted_positions = 0

    def track_sort(positions: Iterable[Any], **kwargs: Any) -> list[Any]:
        nonlocal sorted_positions
        ordered = sorted(positions, **kwargs)
        sorted_positions += len(ordered)
        return ordered

    monkeypatch.setattr(lessons, "sorted", track_sort, raising=False)

    assert rule_statuses(records, k=1) == {
        "m/r1.md": ("contested", 0),
        "m/r2.md": ("contested", 0),
    }
    assert sorted_positions <= 2


def test_a_superseded_rule_is_retired() -> None:
    store = Store(
        {"o1": _obs("ep-1", "2026-12-01"), "o2": _obs("ep-2", "2026-12-02"),
         "r": _rule("2026-12-03", ["o1", "o2"]), "r2": _rule("2026-12-04", ["o1", "o2"])},
        superseded={"r": "r2"},
    )
    assert _status(store, "r") == "retired"
    assert _status(store, "r2") == "established"


def test_claim_and_status_stay_on_the_same_generation_during_promotion() -> None:
    """red_proofs.toml#lessons-use-one-store-snapshot"""
    before = Store({"memo": _obs("before", "2026-12-01")})
    after = Store(
        {"memo": _obs("after", "2026-12-02"), "replacement": None},
        superseded={"memo": "replacement"},
    )

    class PromotingStore:
        tenant = before.tenant
        generation_id = "before"
        _pinned = False

        @contextmanager
        def snapshot(self) -> Iterator[str]:
            if self._pinned:
                yield self.generation_id
                return
            self._pinned = True
            try:
                yield self.generation_id
            finally:
                self._pinned = False
                self.generation_id = "after"

        def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
            store = before if self.generation_id == "before" else after
            return store.iter_chunks(batch_size)

        def supersession_all(self) -> Any:
            store = before if self.generation_id == "before" else after
            return store.supersession_all()

    store = PromotingStore()
    first = claim_records(store, NOW)["m/memo.md"]
    assert (first.claim.episode, first.current) == ("before", True)
    second = claim_records(store, NOW)["m/memo.md"]
    assert (second.claim.episode, second.current) == ("after", False)


def test_claim_records_enters_the_store_snapshot_once() -> None:
    """red_proofs.toml#lessons-snapshot-enters-once"""

    class CountingStore(Store):
        snapshot_entries = 0

        @contextmanager
        def snapshot(self) -> Iterator[str]:
            self.snapshot_entries += 1
            yield self.generation_id

    store = CountingStore({"memo": _obs("ep-1", "2026-12-01")})
    record = claim_records(store, NOW)["m/memo.md"]

    assert (record.claim.episode, record.current) == ("ep-1", True)
    assert store.snapshot_entries == 1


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


def test_task_lessons_skips_store_reads_without_trusted_hits() -> None:
    """red_proofs.toml#lessons-no-scan-without-trusted-hits"""

    class CountingStore(Store):
        scans = 0

        def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
            self.scans += 1
            return super().iter_chunks(batch_size)

    store = CountingStore({"memo": _obs("ep-1", "2026-12-01")})
    for result in (store.result(), store.result("memo", verdict="low_confidence")):
        lessons = task_lessons(store, result, scope={}, instance={}, as_of=NOW)
        assert lessons.rules == lessons.candidates == lessons.cases == ()
        with pytest.raises(ValueError, match="k must be a positive int"):
            task_lessons(store, result, scope={}, instance={}, k=0, as_of=NOW)

    assert store.scans == 0


def test_memo_write_refuses_a_non_string_claim_key(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-claim-keys-must-be-strings"""
    memos = MemoFolder(tmp_path / "memos", index_root=tmp_path)
    known_claim = _obs("ep-1", "2026-12-01")
    refused = memos.write("Observation.", claim={**known_claim, "unexpected": True})
    assert refused == {"refused": "claim is not a valid claim: claim has keys a observation does not take: unexpected"}

    bad_claim: dict[object, Any] = dict(known_claim)
    bad_claim[1] = True
    try:
        refused = memos.write("Observation.", claim=bad_claim)
    except TypeError as error:
        refused = {"raised": type(error).__name__}
    assert refused == {"refused": "claim is not a valid claim: claim keys must be strings"}
    assert not list(tmp_path.iterdir())


def test_memo_write_refuses_claims_that_cannot_round_trip_as_json(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-claim-write-requires-json-round-trip"""
    claim = _obs("ep-1", "2026-12-01", rule_key="fees")
    invalid_claims = {
        "date": {**claim, "at": date(2026, 12, 1)},
        "tuple": {**claim, "value": {"nested": [(1, 2)]}},
        "key": {**claim, "value": {"nested": [{1: "one"}]}},
        "nonfinite": {**claim, "value": {"nested": [float("inf")]}},
    }
    outcomes = {}
    for case, invalid in invalid_claims.items():
        memos = MemoFolder(tmp_path / case, index_root=tmp_path)
        try:
            result = memos.write("Observation.", claim=invalid)
        except (TypeError, ValueError) as error:
            result = {"raised": type(error).__name__}
        outcomes[case] = ("refused" in result, memos.folder.exists())

    assert outcomes == dict.fromkeys(invalid_claims, (True, False))

    valid = {**claim, "value": {"nested": [None, True, 0.25, {"merchant": "Café"}]}}
    memos = MemoFolder(tmp_path / "valid", index_root=tmp_path)
    assert memos.write("Observation.", claim=valid) == {"memo_id": "note-0001"}
    metadata, _ = parse_frontmatter((memos.folder / "note-0001.md").read_text(encoding="utf-8"))
    assert metadata["recall_graph"] == {"claim": valid}


def test_memo_write_replays_a_published_legacy_json_claim(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-claim-write-replays-published-legacy-json"""
    folder = MemoFolder(tmp_path / "assistant", index_root=tmp_path)
    text = "Observation about fees."
    legacy_claim = _obs("ep-1", "2026-12-01", rule_key="fees", value=(1, 2))
    published_claim = {**legacy_claim, "value": [1, 2]}
    original = folder.write(text, claim=published_claim, request_id="first")
    memo = folder.folder / f"{original['memo_id']}.md"
    memo_bytes = memo.read_bytes()
    ledger_bytes = folder.ledger_path.read_bytes()

    replay = folder.write(text, claim=legacy_claim, request_id="first")
    assert replay == {
        "memo_id": original["memo_id"],
        "receipt": {**original["receipt"], "replayed": True},
    }
    assert folder.write(text + " Changed.", claim=legacy_claim, request_id="first").get(
        "conflict"
    ) == "request_mismatch"
    assert "refused" in folder.write(text, claim=legacy_claim, request_id="fresh")
    assert list(folder.folder.glob("*.md")) == [memo]
    assert memo.read_bytes() == memo_bytes
    assert folder.ledger_path.read_bytes() == ledger_bytes


def test_conflicting_dimensions_refuse_new_claims_but_allow_matching_replay(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-normalized-dimension-values-agree"""
    aliases = {" merchant ": "Acme", "merchant": "Other"}
    conflicting = {
        "scope": _rule("2026-12-03", ["o1"], scope=aliases),
        "instance": _obs("ep-1", "2026-12-01", instance=aliases),
    }
    refusals = {}
    folder = MemoFolder(tmp_path / "assistant", index_root=tmp_path)
    for dimension, claim in conflicting.items():
        try:
            parse_claim(claim)
        except ValueError as exc:
            refusals[dimension] = str(exc)
    assert refusals == {
        "scope": "claim.scope has conflicting values for 'merchant'",
        "instance": "claim.instance has conflicting values for 'merchant'",
    }
    for dimension, claim in conflicting.items():
        for request_id in (None, "fresh"):
            assert folder.write("Fees.", claim=claim, request_id=request_id) == {
                "refused": f"claim is not a valid claim: {refusals[dimension]}",
            }
    assert not folder.folder.exists()

    agreeing = {" merchant ": " Acme ", "merchant": "Acme"}
    assert parse_claim(_rule("2026-12-03", ["o1"], scope=agreeing)).scope == (("merchant", "Acme"),)
    assert parse_claim(_obs("ep-1", "2026-12-01", instance=agreeing)).instance == (("merchant", "Acme"),)

    claim = conflicting["instance"]
    text = "Observation about fees."
    graph = json.dumps({"claim": claim}, ensure_ascii=False)
    body = "---\n" + f"recall_graph: {graph}\n" + f"---\n{text}\n"
    original = write_memo(
        folder.folder, folder.ledger_path, body, kind="note", author=ASSISTANT_AUTHOR,
        supersedes=None, request_id="first", expected_revision=None, include_receipt=True,
    )
    memo = folder.folder / f"{original['memo_id']}.md"
    memo_bytes = memo.read_bytes()
    ledger_bytes = folder.ledger_path.read_bytes()
    assert folder.write(text, claim=claim, request_id="first") == {
        "memo_id": original["memo_id"],
        "receipt": {**original["receipt"], "replayed": True},
    }
    assert folder.write(text + " Changed.", claim=claim, request_id="first").get(
        "conflict"
    ) == "request_mismatch"
    assert list(folder.folder.glob("*.md")) == [memo]
    assert memo.read_bytes() == memo_bytes
    assert folder.ledger_path.read_bytes() == ledger_bytes


def test_indexed_ambiguous_instances_preserve_only_contradictions() -> None:
    """red_proofs.toml#lessons-stored-instance-conflicts-contest-only"""
    aliases = {" merchant ": "Acme", "merchant": "Other"}
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "followed": _rule("2026-12-03", ["o1", "o2"]),
        "keyed": _rule("2026-12-03", ["o1", "o2"], rule_key="fees", value="sum"),
        "needs_support": _rule("2026-12-03", ["o1", "ambiguous_pass"]),
        "clean": _rule("2026-12-03", ["o1", "o2"]),
        "legacy_scope": _rule("2026-12-03", ["o1", "o2"], scope={" merchant ": "*", "merchant": "Acme"}),
        "ambiguous_fail": _obs("ep-3", "2026-12-04", instance=aliases, outcome="fail", follows=["followed"]),
        "ambiguous_value": _obs("ep-4", "2026-12-04", instance=aliases, rule_key="fees", value="average"),
        "ambiguous_pass": _obs("ep-5", "2026-12-02", instance=aliases, outcome="pass"),
        "malformed": _obs("ep-6", "2026-12-04", instance=aliases, outcome="fail", follows=["clean", ""]),
    })

    assert rule_statuses(claim_records(store, NOW), k=2) == {
        "m/followed.md": ("contested", 2),
        "m/keyed.md": ("contested", 2),
        "m/needs_support.md": ("candidate", 1),
        "m/clean.md": ("established", 2),
        "m/legacy_scope.md": ("established", 2),
    }
    lessons = task_lessons(
        store, store.result(
            "followed", "keyed", "needs_support", "clean",
            "ambiguous_fail", "ambiguous_value", "ambiguous_pass", "malformed",
        ),
        scope={}, instance={"merchant": "Acme"}, include_candidates=True, as_of=NOW,
    )
    assert [lesson.source for lesson in lessons.rules] == ["m/clean.md"]
    assert [lesson.source for lesson in lessons.candidates] == ["m/needs_support.md"]
    assert lessons.cases == ()

    result = store.result("legacy_scope")
    acme = task_lessons(store, result, scope={"merchant": "Acme"}, instance={}, as_of=NOW)
    other = task_lessons(store, result, scope={"merchant": "Other"}, instance={}, as_of=NOW)
    assert [lesson.source for lesson in acme.rules] == ["m/legacy_scope.md"]
    assert other.rules == ()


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


def _prefix_the_file_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    from recall import authored_projection, current_state, dependency_invalidation

    owner_rule = dependency_invalidation.source_file

    def prefixed(chunk: Chunk) -> str:
        return "corpus/" + owner_rule(chunk)

    for module in (dependency_invalidation, authored_projection, current_state):
        monkeypatch.setattr(module, "source_file", prefixed)


def test_claims_are_named_by_the_current_state_projections_file_rule(monkeypatch) -> None:
    """A claim finds its memo's state by file name, so one rule must name both.

    red_proofs.toml#lessons-names-files-by-the-dependency-rule
    """
    _prefix_the_file_rule(monkeypatch)
    records = claim_records(Store({"o1": _obs("ep-1", "2026-12-01")}), NOW)

    assert [(record.claim.episode, record.current) for record in records.values()] == [("ep-1", True)]


def test_a_hit_finds_its_claim_by_the_current_state_projections_file_rule(monkeypatch) -> None:
    """A ranked hit finds its claim record by file name, so one rule must name both.

    red_proofs.toml#lessons-names-hits-by-the-dependency-rule
    """
    _prefix_the_file_rule(monkeypatch)
    store = Store({"o1": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"})})
    served = task_lessons(store, store.result("o1"), scope={}, instance={"merchant": "Acme"}, as_of=NOW)

    assert [lesson.source for lesson in served.cases] == ["corpus/m/o1.md"]


def _memo(source: str, claim: dict[str, Any], **metadata: Any) -> Chunk:
    """One memo indexed from the folder that holds `source`, under its root-relative name."""
    name = source.rsplit("/", 1)[-1]
    return Chunk(source, source, f"text of {source}", {"file": name, "ord": 0, "recall_graph": {"claim": claim}, **metadata})


def _indexed(tmp_path: Path, memos: list[Chunk]) -> LiteStore:
    store = LiteStore(tmp_path / "memory.db", dim=DIM)
    store.upsert(memos, ContentWordEmbedder().embed([memo.text for memo in memos]))
    return store


def _hits(*memos: Chunk) -> Any:
    return SimpleNamespace(hits=[SimpleNamespace(chunk=memo, verdict="ok") for memo in memos])


def test_task_lessons_skips_stale_hits_before_picking_the_best_current_chunk() -> None:
    """red_proofs.toml#lessons-hit-matches-indexed-version"""
    store = Store({
        "rule": _rule("2026-12-03", ["support"]),
        "support": _obs("ep-1", "2026-12-01"),
    })
    head = store._chunks[0]
    head = replace(head, metadata={**head.metadata, "content_hash": "current"})
    tail = replace(head, id="c-rule-tail", text="Current continuation", metadata={**head.metadata, "ord": 1})
    store._chunks[:1] = [head, tail]
    annotated_tail = replace(tail, metadata={**tail.metadata, "graph_link": "llm_compiled"})
    stale_hits = (
        replace(head, text="Older excerpt with the same chunk id"),
        replace(head, metadata={**head.metadata, "recall_graph": {"claim": _obs("old-ep", "2026-12-02")}}),
        replace(head, metadata={**head.metadata, "content_hash": "previous"}),
    )
    shown = [
        [(lesson.chunk_id, lesson.text) for lesson in task_lessons(
            store, _hits(stale, annotated_tail, head), scope={}, instance={}, k=1, as_of=NOW,
        ).rules]
        for stale in stale_hits
    ]

    assert shown == [[(tail.id, tail.text)]] * len(stale_hits)


def _rule_under_two_roots() -> list[Chunk]:
    """`r.md` in both roots, superseded in root one only; its evidence has names of its own."""
    return [
        _memo("/one/r.md", _rule("2026-12-03", ["o1", "o2"])),
        _memo("/two/r.md", _rule("2026-12-03", ["o1", "o2"])),
        _memo("/one/r2.md", _rule("2026-12-04", ["o1", "o2"]), supersedes="r"),
        _memo("/one/o1.md", _obs("ep-1", "2026-12-01")),
        _memo("/two/o2.md", _obs("ep-2", "2026-12-02")),
    ]


def test_each_roots_claim_keeps_its_own_state(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-names-files-by-the-dependency-rule"""
    with closing(_indexed(tmp_path, _rule_under_two_roots())) as store:
        records = claim_records(store, NOW)

    assert {source: record.current for source, record in records.items()} == {
        "/one/r.md": False, "/two/r.md": True, "r2.md": True, "o1.md": True, "o2.md": True}


def test_a_live_rule_two_roots_hold_is_not_retired(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-names-files-by-the-dependency-rule"""
    with closing(_indexed(tmp_path, _rule_under_two_roots())) as store:
        statuses = rule_statuses(claim_records(store, NOW), 2)

    assert statuses == {"/one/r.md": ("retired", 2), "/two/r.md": ("established", 2), "r2.md": ("established", 2)}


def test_a_hit_finds_its_own_roots_claim(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-names-hits-by-the-dependency-rule"""
    rules = _rule_under_two_roots()
    cases = [_memo("/one/case.md", _obs("ep-3", "2026-12-01", instance={"merchant": "Globex"})),
             _memo("/two/case.md", _obs("ep-4", "2026-12-01", instance={"merchant": "Acme"}))]
    with closing(_indexed(tmp_path, rules + cases)) as store:
        served = task_lessons(store, _hits(rules[0], rules[1], *cases), scope={}, instance={"merchant": "Acme"}, as_of=NOW)

    assert [(lesson.source, lesson.chunk_id, lesson.status) for lesson in served.rules] == [
        ("/two/r.md", "/two/r.md", "established")]
    assert [lesson.chunk_id for lesson in served.cases] == ["/two/case.md"]


def test_a_path_one_root_holds_keeps_its_root_relative_name(tmp_path: Path) -> None:
    """red_proofs.toml#lessons-one-root-keeps-its-path"""
    with closing(_indexed(tmp_path, [_memo("/one/a.md", _obs("ep-1", "2026-12-01")),
                                     _memo("/two/b.md", _obs("ep-2", "2026-12-02"))])) as store:
        records = claim_records(store, NOW)

    assert {source: record.current for source, record in records.items()} == {"a.md": True, "b.md": True}
