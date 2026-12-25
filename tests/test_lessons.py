"""Rules kept apart from observations: `recall.lessons`.

Each behaviour test cites its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall import lessons
from recall.frontmatter import parse_frontmatter
from recall.index import Indexer
from recall.lessons import claim_records, parse_claim, rule_statuses, task_lessons
from recall.lite import LiteStore
from recall.lite.assistant_memos import ASSISTANT_AUTHOR, MemoFolder
from recall.lite.memo_requests import write_memo
from recall.lite.refresh import Outcome, refresh
from recall.memory_lifecycle import forget_memory, withdraw_memory
from recall.supersession import SupersessionGraph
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


@pytest.mark.parametrize(
    ("followed", "expected"),
    [
        ("rule-a", "contested"),
        ("Rule-A", "contested"),
        ("Rule-A.md", "contested"),
        ("m/Rule-A.md", "contested"),
        ("[[Rule-A]]", "contested"),
        ("Rule-B", "established"),
    ],
)
def test_a_failure_contests_the_rule_it_followed_however_the_name_is_spelled(followed: str, expected: str) -> None:
    """red_proofs.toml#lessons-follows-names-are-stemmed"""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "Rule-A": _rule("2026-12-03", ["o1", "o2"]),
        "o3": _obs("ep-3", "2026-12-04", outcome="fail", follows=[followed]),
    })
    assert _status(store, "Rule-A") == expected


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


def _keyed_status(rule: dict[str, Any], later: dict[str, Any]) -> tuple[str, int]:
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"], rule_key="fees", **rule),
        "o3": _obs("ep-3", "2026-12-04", rule_key="fees", **later),
    })
    return rule_statuses(claim_records(store, NOW), 2)["m/r.md"]


@pytest.mark.parametrize("stated", ["sum", None], ids=["value", "null"])
def test_a_later_observation_that_states_no_value_does_not_contest(stated: str | None) -> None:
    """red_proofs.toml#lessons-observation-without-value-does-not-contest"""
    assert _keyed_status({"value": stated}, {"outcome": "pass"}) == ("established", 2)


@pytest.mark.parametrize("stated", ["average", None], ids=["value", "null"])
def test_a_rule_that_states_no_value_is_not_contested_by_a_stated_one(stated: str | None) -> None:
    """red_proofs.toml#lessons-rule-without-value-is-not-contested"""
    assert _keyed_status({}, {"outcome": "pass", "value": stated}) == ("established", 2)


def test_differing_stated_values_contest() -> None:
    """red_proofs.toml#lessons-differing-stated-values-contest"""
    assert _keyed_status({"value": "sum"}, {"outcome": "pass", "value": "average"}) == ("contested", 2)


def test_an_explicit_null_is_a_stated_value() -> None:
    """red_proofs.toml#lessons-explicit-null-is-a-stated-value"""
    assert _keyed_status({"value": "sum"}, {"value": None}) == ("contested", 2)
    assert _keyed_status({"value": None}, {"value": "sum"}) == ("contested", 2)
    assert _keyed_status({"value": None}, {"value": None}) == ("established", 2)


def test_a_failed_follower_contests_without_stating_a_value() -> None:
    """red_proofs.toml#lessons-failed-follower-needs-no-value"""
    failure = {"outcome": "fail", "follows": ["r"]}
    assert _keyed_status({"value": "sum"}, failure) == ("contested", 2)
    assert _keyed_status({}, failure) == ("contested", 2)


def test_a_missing_value_still_supports_only_a_rule_whose_value_is_missing_or_null() -> None:
    """red_proofs.toml#lessons-support-compares-missing-values-as-null"""
    support = {}
    for rule_name, rule in (("none", {}), ("null", {"value": None}), ("sum", {"value": "sum"})):
        for name, cited in (("none", {}), ("null", {"value": None}), ("sum", {"value": "sum"})):
            store = Store({
                "o1": _obs("ep-1", "2026-12-01", rule_key="fees", **cited),
                "r": _rule("2026-12-03", ["o1"], rule_key="fees", **rule),
            })
            support[rule_name, name] = rule_statuses(claim_records(store, NOW), 1)["m/r.md"][1]
    assert support == {
        ("none", "none"): 1, ("none", "null"): 1, ("none", "sum"): 0,
        ("null", "none"): 1, ("null", "null"): 1, ("null", "sum"): 0,
        ("sum", "none"): 0, ("sum", "null"): 0, ("sum", "sum"): 1,
    }


_NFC, _NFD = "caf\u00e9", "cafe\u0301"


def _agreement(rule_value: Any, stated: Any, key: str = "fees", stated_key: str = "fees") -> tuple[bool, bool]:
    """Whether an observation supports the rule when cited, and whether it contests the rule when later."""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01", rule_key=stated_key, value=stated),
        "cites": _rule("2026-12-03", ["o1"], rule_key=key, value=rule_value),
        "o2": _obs("ep-2", "2026-12-04", rule_key=stated_key, value=stated),
    })
    status, support = rule_statuses(claim_records(store, NOW), 1)["m/cites.md"]
    return support == 1, status == "contested"


_NESTED = pytest.mark.parametrize("nest", [
    lambda value: value,
    lambda value: ["x", value],
    lambda value: {"x": [{"y": value}]},
    lambda value: {_NFC: "x", _NFD: [value]},
], ids=["plain", "list", "mapping", "colliding_keys"])


@_NESTED
@pytest.mark.parametrize(("flag", "number"), [(True, 1), (False, 0)], ids=["true_1", "false_0"])
def test_a_flag_and_a_number_are_different_values(flag: bool, number: int, nest: Any) -> None:
    """red_proofs.toml#lessons-flag-is-not-a-number,
    red_proofs.toml#lessons-values-under-colliding-keys-keep-the-rule"""
    assert [_agreement(nest(number), nest(flag)), _agreement(nest(flag), nest(number))] == [(False, True)] * 2


def test_a_flag_and_a_number_are_different_mapping_keys() -> None:
    """red_proofs.toml#lessons-flag-key-is-not-a-number-key"""
    assert _agreement({1: "sum"}, {True: "sum"}) == (False, True)


@_NESTED
def test_two_unicode_spellings_of_one_string_are_the_same_value(nest: Any) -> None:
    """red_proofs.toml#lessons-value-strings-compare-in-nfc,
    red_proofs.toml#lessons-values-under-colliding-keys-keep-the-rule"""
    assert _agreement(nest(_NFC), nest(_NFD)) == (True, False)


def test_two_unicode_spellings_of_a_mapping_key_are_the_same_value() -> None:
    """red_proofs.toml#lessons-value-keys-compare-in-nfc"""
    assert _agreement([{_NFC: "sum"}], [{_NFD: "sum"}]) == (True, False)


def test_an_observation_finds_a_rule_key_spelled_in_another_unicode_form() -> None:
    """red_proofs.toml#lessons-rule-key-index-compares-in-nfc, red_proofs.toml#lessons-rule-key-lookup-compares-in-nfc,
    red_proofs.toml#lessons-support-rule-key-compares-in-nfc"""
    spelled = [(_NFC, _NFD), (_NFD, _NFC)]
    assert [_agreement("sum", "average", *keys) for keys in spelled] == [(False, True)] * 2
    assert [_agreement("sum", "sum", *keys) for keys in spelled] == [(True, False)] * 2


class _CountedList(list[Any]):
    """A list that fails the test when a comparison keeps coming back to it."""

    lookups = 0

    def __len__(self) -> int:
        self.lookups += 1
        assert self.lookups < 100, "the comparison went round the cycle again"
        return super().__len__()


def test_values_that_contain_themselves_are_compared_once() -> None:
    """red_proofs.toml#lessons-value-cycles-end"""
    one, other = _CountedList(), _CountedList()
    one.append(one)
    other.append(other)
    assert lessons._same_value(one, other)


def test_mapping_keys_that_share_one_nfc_spelling_agree_only_when_equal_as_written() -> None:
    """red_proofs.toml#lessons-colliding-value-keys-compare-as-written"""
    colliding = {_NFC: "sum", _NFD: "average"}
    assert _agreement(colliding, dict(colliding)) == (True, False)
    assert _agreement(colliding, {_NFC: "average", _NFD: "sum"}) == (False, True)
    assert _agreement(colliding, {_NFC: "average"}) == _agreement({_NFC: "average"}, colliding) == (False, True)


def test_a_flag_and_a_number_are_different_keys_beside_colliding_keys() -> None:
    """red_proofs.toml#lessons-flag-key-beside-colliding-keys-is-not-a-number-key"""
    colliding = {_NFC: "sum", _NFD: "average"}
    assert _agreement({**colliding, 1: "sum"}, {**colliding, True: "sum"}) == (False, True)


def _deep_agreements(wrap: Callable[[Any], Any]) -> list[tuple[bool, bool]]:
    """`_agreement` of a deep value with an equal one and with one whose leaf differs; empty when it recurses too far."""
    def nested(leaf: str) -> Any:
        value: Any = leaf
        for _ in range(100_000):
            value = [value]
        return wrap(value)

    pairs = [(nested("sum"), nested(stated)) for stated in ("sum", "average")]
    try:
        return [_agreement(*pair) for pair in pairs]
    except RecursionError:
        return []


def test_a_deeply_nested_value_is_compared() -> None:
    """red_proofs.toml#lessons-deep-values-compare-without-recursion"""
    assert _deep_agreements(lambda value: value) == [(True, False), (False, True)]


def test_a_deeply_nested_value_under_colliding_keys_is_compared() -> None:
    """red_proofs.toml#lessons-values-under-colliding-keys-keep-the-rule"""
    assert _deep_agreements(lambda value: {_NFC: "x", _NFD: value}) == [(True, False), (False, True)]


@pytest.mark.parametrize(("rule_value", "stated", "same"), [
    (1, 1.0, True),
    ([1], [1.0], True),
    (date(2026, 12, 1), date(2026, 12, 1), True),
    (date(2026, 12, 1), date(2026, 12, 2), False),
    (True, True, True),
    (["a"], ["a", "b"], False),
    ({"a": 1}, {"a": 1, "b": 2}, False),
    ({"a": 1}, {"b": 1}, False),
    ([], {}, False),
], ids=["int_float", "nested_int_float", "date", "other_date", "flag", "longer_list", "extra_key", "other_key", "kinds"])
def test_control_other_values_compare_as_before(rule_value: Any, stated: Any, same: bool) -> None:
    """A control: green before and after the change to how values compare."""
    assert _agreement(rule_value, stated) == (same, not same)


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


def test_support_corrected_to_a_failure_no_longer_supports() -> None:
    """red_proofs.toml#lessons-superseded-support-is-dropped"""
    store = Store(
        {"o1": _obs("ep-1", "2026-12-01"), "o2": _obs("ep-2", "2026-12-02", outcome="pass"),
         "o2-corrected": _obs("ep-2", "2026-12-02", outcome="fail"),
         "r": _rule("2026-12-03", ["o1", "o2"])},
        superseded={"o2": "o2-corrected"},
    )
    assert rule_statuses(claim_records(store, NOW), 2) == {"m/r.md": ("candidate", 1)}


@pytest.mark.parametrize(
    ("wrong", "corrected"),
    [
        ({"outcome": "fail", "follows": ["r"]}, {"outcome": "pass", "follows": ["r"]}),
        ({"rule_key": "fees", "value": "average"}, {"rule_key": "fees", "value": "sum"}),
    ],
    ids=["follows", "rule_key"],
)
def test_a_contradiction_corrected_to_agreement_no_longer_contests(
    wrong: dict[str, Any], corrected: dict[str, Any],
) -> None:
    """red_proofs.toml#lessons-superseded-contradiction-is-dropped"""
    claims = {
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"], rule_key="fees", value="sum"),
        "o3": _obs("ep-3", "2026-12-04", **wrong),
        "o3-corrected": _obs("ep-3", "2026-12-04", **corrected),
    }
    assert _status(Store(claims), "r") == "contested"
    assert _status(Store(claims, superseded={"o3": "o3-corrected"}), "r") == "established"


@pytest.mark.parametrize("claimants", [
    {"m/o2.md": [("m/fix-a.md", NOW), ("m/fix-b.md", NOW)]},
    {"m/o2.md": [("m/fix-a.md", NOW)], "m/fix-a.md": [("m/o2.md", NOW)]},
], ids=["two_successors", "cycle"])
def test_support_in_a_supersession_conflict_no_longer_supports(claimants: Any) -> None:
    """red_proofs.toml#lessons-conflicted-supersession-is-dropped"""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"), "o2": _obs("ep-2", "2026-12-02"),
        "fix-a": _obs("ep-2", "2026-12-02", outcome="fail"),
        "fix-b": _obs("ep-2", "2026-12-02", outcome="fail"),
        "r": _rule("2026-12-03", ["o1", "o2"]),
    })
    store._candidates = claimants
    assert rule_statuses(claim_records(store, NOW), 2) == {"m/r.md": ("candidate", 1)}


def _contested_through(claimants: dict[str, list[str]], expired: str | None = None) -> str:
    """The status of a rule every named memo followed: an `f` memo failed, a `p` memo passed."""
    names = sorted({*claimants, *(name for claims in claimants.values() for name in claims)})
    store: Any = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"]),
        **{name: _obs("ep-3", "2026-12-04", outcome="fail" if name[0] == "f" else "pass", follows=["r"])
           for name in names},
    })
    graph = SupersessionGraph.from_parts(
        {f"m/{old}.md": f"m/{claims[-1]}.md" for old, claims in claimants.items()},
        candidates={f"m/{old}.md": [(f"m/{name}.md", NOW) for name in claims] for old, claims in claimants.items()},
        windows={f"m/{expired}.md": (None, datetime(2026, 12, 5, tzinfo=UTC))} if expired else {},
    )
    store.supersession_graph = lambda: graph
    return _status(store, "r")


@pytest.mark.parametrize("claimants", [
    {"f1": ["f2"], "f2": ["f1"]},
    {"f1": ["f2", "f3"], "f2": ["f1"], "f3": ["f1"]},
    {"f1": ["p1"], "p1": ["p2"], "p2": ["p1"]},
], ids=["cycle", "fan_in_with_a_cycle", "corrected_into_a_cycle"])
def test_a_contradiction_with_no_live_replacement_still_contests(claimants: dict[str, list[str]]) -> None:
    """red_proofs.toml#lessons-unreplaced-contradiction-still-contests"""
    assert _contested_through(claimants) == "contested"


@pytest.mark.parametrize("claimants", [
    {"f1": ["p1", "p2"]},
    {"f1": ["f2"], "f2": ["f1", "p1"]},
], ids=["two_successors", "correction_of_a_cycle"])
def test_a_contradiction_a_live_correction_replaces_is_dropped(claimants: dict[str, list[str]]) -> None:
    """red_proofs.toml#lessons-conflict-with-a-live-replacement-is-dropped"""
    assert _contested_through(claimants) == "established"


@pytest.mark.parametrize("expired", [None, "f2"], ids=["live_link", "expired_link"])
def test_a_contradiction_corrected_twice_is_dropped(expired: str | None) -> None:
    """red_proofs.toml#lessons-replacement-is-found-along-the-chain"""
    assert _contested_through({"f1": ["f2"], "f2": ["p1"]}, expired) == "established"


def _statuses_around_a_removed_correction(tmp_path: Path, removal: str) -> list[str]:
    """The rule's status before and after the memo correcting its failure leaves a lite store."""
    folder = tmp_path / "memos"
    folder.mkdir()
    claims = {
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"]),
        "o3": _obs("ep-3", "2026-12-04", outcome="fail", follows=["r"]),
        "fix": _obs("ep-3", "2026-12-04", outcome="pass", follows=["r"]),
    }
    for name, claim in claims.items():
        extra = "supersedes: o3\n" if name == "fix" else ""
        graph = json.dumps({"claim": claim})
        (folder / f"{name}.md").write_text(f"---\nname: {name}\n{extra}recall_graph: {graph}\n---\nmemo {name}\n", encoding="utf-8")

    def status() -> str:
        return rule_statuses(claim_records(store, NOW), 2)["r.md"][0]

    store: Any
    with LiteStore(tmp_path / "memory.db", dim=DIM) as store:
        indexer = Indexer(store, ContentWordEmbedder(), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"})
        indexer.index_path(folder)
        before = status()
        fix = folder / "fix.md"
        if removal == "pruned":
            fix.unlink()
            indexer.index_path(folder)
        elif removal == "forgotten":
            forget_memory(store, [str(fix)])
        else:
            withdraw_memory(store, [str(fix)])
        assert not store.chunk_ids_for_sources([str(fix)])
        return [before, status()]


@pytest.mark.parametrize("removal", ["forgotten", "pruned"])
def test_a_correction_since_forgotten_or_pruned_still_replaces(tmp_path: Path, removal: str) -> None:
    """red_proofs.toml#lessons-removed-correction-still-replaces"""
    assert _statuses_around_a_removed_correction(tmp_path, removal) == ["established", "established"]


def test_control_a_withdrawn_correction_gives_the_contradiction_back(tmp_path: Path) -> None:
    """A control with no ledger row: the supersession graph, not `recall.lessons`, voids the correction."""
    assert _statuses_around_a_removed_correction(tmp_path, "withdrawn") == ["established", "contested"]


@pytest.mark.parametrize("window", [{"valid_until": "2026-12-05"}, {"valid_from": "2026-12-20"}],
                         ids=["expired", "not_yet_valid"])
def test_an_observation_outside_its_window_still_counts(window: dict[str, str]) -> None:
    """red_proofs.toml#lessons-only-supersession-drops-an-observation"""
    claims = {
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"]),
        "followed": _rule("2026-12-03", ["o1", "o2"]),
        "o3": _obs("ep-3", "2026-12-04", outcome="fail", follows=["followed"]),
    }
    store = Store(claims)
    store._chunks = [
        replace(chunk, metadata={**chunk.metadata, **window}) if chunk.id in {"c-o2", "c-o3"} else chunk
        for chunk in store._chunks
    ]
    records = claim_records(store, NOW)
    assert not records["m/o2.md"].current and not records["m/o3.md"].current
    assert rule_statuses(records, 2) == {"m/r.md": ("established", 2), "m/followed.md": ("contested", 2)}


_CONTRADICTIONS = {
    "follows": {"outcome": "fail", "follows": ["r"]},
    "rule_key": {"rule_key": "fees", "value": "average"},
}


def _scoped_status(
    scope: dict[str, str], *, cited: dict[str, str] | None = None, later: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """A scoped rule's status, given the instance of one cited observation and a later observation's fields."""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02", instance=cited or {}),
        "r": _rule("2026-12-03", ["o1", "o2"], scope=scope, rule_key="fees", value="sum"),
        "o3": _obs("ep-3", "2026-12-04", **(later or {})),
    })
    return rule_statuses(claim_records(store, NOW), 2)["m/r.md"]


_OUTSIDE = pytest.mark.parametrize(("scope", "instance"), [
    ({"repo": "x"}, {"repo": "y"}),
    ({"repo": "x", "team": "pay"}, {"repo": "x", "team": "ops"}),
    ({" repo ": "*", "repo": "x"}, {"repo": "y"}),
    ({_NFC: "x"}, {_NFD: "y"}),
    ({_NFD: "x"}, {_NFC: "y"}),
], ids=["one_name", "second_name", "stored_conjunction", "nfd_name", "nfc_name"])


@_OUTSIDE
def test_an_observation_outside_the_rules_scope_does_not_support_it(
    scope: dict[str, str], instance: dict[str, str],
) -> None:
    """red_proofs.toml#lessons-outside-scope-does-not-support, red_proofs.toml#lessons-scope-names-compare-in-nfc"""
    assert _scoped_status(scope, cited=instance) == ("candidate", 1)


@_OUTSIDE
@pytest.mark.parametrize("route", _CONTRADICTIONS)
def test_an_observation_outside_the_rules_scope_does_not_contest_it(
    route: str, scope: dict[str, str], instance: dict[str, str],
) -> None:
    """red_proofs.toml#lessons-outside-scope-does-not-contest, red_proofs.toml#lessons-scope-names-compare-in-nfc"""
    assert _scoped_status(scope, later={"instance": instance, **_CONTRADICTIONS[route]}) == ("established", 2)


@pytest.mark.parametrize(("scope", "instance"), [
    ({"repo": "x"}, {"repo": "x", "team": "ops"}),
    ({"repo": "*"}, {"repo": "y"}),
    ({"repo": "x"}, {"team": "ops"}),
    ({"repo": _NFC}, {"repo": _NFD}),
    ({"repo": _NFD}, {"repo": _NFC}),
    ({_NFC: _NFC}, {_NFC: _NFC, _NFD: _NFD}),
], ids=["in_scope", "wildcard", "missing_name", "nfd_value", "nfc_value", "one_pair_in_two_spellings"])
def test_an_observation_not_outside_the_rules_scope_still_counts(
    scope: dict[str, str], instance: dict[str, str],
) -> None:
    """red_proofs.toml#lessons-in-scope-observation-counts, red_proofs.toml#lessons-scope-wildcard-allows-any-value,
    red_proofs.toml#lessons-unstated-scope-name-still-counts, red_proofs.toml#lessons-scope-values-compare-in-nfc"""
    contested = [_scoped_status(scope, later={"instance": instance, **fields}) for fields in _CONTRADICTIONS.values()]
    assert (_scoped_status(scope, cited=instance), contested) == (("established", 2), [("contested", 2)] * 2)


@pytest.mark.parametrize("route", _CONTRADICTIONS)
def test_an_ambiguous_instance_still_contests_a_scoped_rule_and_never_supports_it(route: str) -> None:
    """red_proofs.toml#lessons-unstated-scope-name-still-counts"""
    ambiguous = {" repo ": "x", "repo": "y"}
    assert _scoped_status({"repo": "x"}, later={"instance": ambiguous, **_CONTRADICTIONS[route]}) == ("contested", 2)
    assert _scoped_status({"repo": "x"}, cited=ambiguous) == ("candidate", 1)


@pytest.mark.parametrize("route", _CONTRADICTIONS)
def test_one_instance_name_in_two_spellings_with_different_values_is_ambiguous(route: str) -> None:
    """red_proofs.toml#lessons-respelled-instance-conflict-is-ambiguous,
    red_proofs.toml#lessons-respelled-instance-conflict-is-not-outside"""
    for values in (("y", "z"), ("x", "y"), ("y", "x")):
        ambiguous = dict(zip((_NFC, _NFD), values, strict=True))
        later = {"instance": ambiguous, **_CONTRADICTIONS[route]}
        assert _scoped_status({_NFC: "x"}, later=later) == ("contested", 2)
        assert _scoped_status({_NFC: "x"}, cited=ambiguous) == ("candidate", 1)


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


_SPELLED = pytest.mark.parametrize(("stored", "task"), [
    ({_NFC: "x"}, {_NFD: "x"}),
    ({_NFD: "x"}, {_NFC: "x"}),
    ({"repo": _NFC}, {"repo": _NFD}),
    ({"repo": _NFD}, {"repo": _NFC}),
], ids=["nfd_name", "nfc_name", "nfd_value", "nfc_value"])


def _blocks(
    rule_scope: dict[str, str], case_instance: dict[str, str], **task: dict[str, str],
) -> tuple[list[str], list[str]]:
    """The rules and cases a task is shown from one established rule and one observation."""
    store = Store({
        "o1": _obs("ep-1", "2026-12-01"),
        "o2": _obs("ep-2", "2026-12-02"),
        "r": _rule("2026-12-03", ["o1", "o2"], scope=rule_scope),
        "case": _obs("ep-3", "2026-12-04", instance=case_instance),
    })
    shown = task_lessons(store, store.result("r", "case"), as_of=NOW, **task)
    return [lesson.source for lesson in shown.rules], [lesson.source for lesson in shown.cases]


@_SPELLED
def test_a_task_finds_a_rule_whose_scope_is_spelled_in_another_unicode_form(
    stored: dict[str, str], task: dict[str, str],
) -> None:
    """red_proofs.toml#lessons-task-scope-compares-in-nfc, red_proofs.toml#lessons-task-rule-scope-compares-in-nfc"""
    assert _blocks(stored, {}, scope=task, instance={})[0] == ["m/r.md"]


def test_a_task_finds_a_wildcard_scope_name_spelled_in_another_unicode_form() -> None:
    """red_proofs.toml#lessons-task-scope-compares-in-nfc"""
    assert _blocks({_NFC: "*"}, {}, scope={_NFD: "x"}, instance={})[0] == ["m/r.md"]


@_SPELLED
def test_a_task_finds_a_case_whose_instance_is_spelled_in_another_unicode_form(
    stored: dict[str, str], task: dict[str, str],
) -> None:
    """red_proofs.toml#lessons-task-instance-compares-in-nfc, red_proofs.toml#lessons-task-case-instance-compares-in-nfc"""
    assert _blocks({}, stored, scope={}, instance=task)[1] == ["m/case.md"]


def test_control_another_name_or_value_is_still_no_match() -> None:
    """A control: it holds before and after tasks were compared in NFC, so it has no ledger row."""
    for task in ({_NFD: "y"}, {"repo": "x"}, {}):
        assert _blocks({_NFC: "x"}, {_NFC: "x"}, scope=task, instance=task) == ([], [])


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


def _two_of_each_block() -> Store:
    return Store({
        "o1": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"}),
        "o2": _obs("ep-2", "2026-12-02", instance={"merchant": "Acme"}),
        "r1": _rule("2026-12-03", ["o1", "o2"]),
        "r2": _rule("2026-12-03", ["o1", "o2"]),
        "c1": _rule("2026-12-03", ["o1"]),
        "c2": _rule("2026-12-03", ["o1"]),
    })


def _limited(verdict: str, **limits: Any) -> Any:
    store = _two_of_each_block()
    result = store.result("r1", "r2", "c1", "c2", "o1", "o2", verdict=verdict)
    return task_lessons(store, result, scope={}, instance={"merchant": "Acme"}, include_candidates=True,
                        as_of=NOW, **limits)


@pytest.mark.parametrize("verdict", ["ok", "low_confidence"], ids=["hits", "no_ok_hits"])
@pytest.mark.parametrize("limit", [-1, True, 1.5, None], ids=["negative", "bool", "float", "none"])
@pytest.mark.parametrize("name", ["max_rules", "max_cases"])
def test_a_block_limit_that_is_not_a_non_negative_int_is_refused(name: str, limit: Any, verdict: str) -> None:
    """red_proofs.toml#lessons-negative-max-rules-refused, red_proofs.toml#lessons-negative-max-cases-refused,
    red_proofs.toml#lessons-block-limits-checked-without-hits"""
    try:
        _limited(verdict, **{name: limit})
    except (TypeError, ValueError) as exc:
        refusal = f"{type(exc).__name__}: {exc}"
    else:
        refusal = "served"
    assert refusal == f"ValueError: {name} must be a non-negative int"


@pytest.mark.parametrize("limit", [0, 1])
def test_control_zero_empties_a_block_and_a_positive_limit_cuts_it(limit: int) -> None:
    """A control: green before and after the block limits were checked."""
    rules = _limited("ok", max_rules=limit)
    assert (len(rules.rules), len(rules.candidates), len(rules.cases)) == (limit, limit, 2)
    cases = _limited("ok", max_cases=limit)
    assert (len(cases.rules), len(cases.candidates), len(cases.cases)) == (2, 2, limit)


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


@pytest.mark.parametrize("dimension", ["scope", "instance"])
def test_one_name_in_two_spellings_with_different_values_refuses_a_new_claim(tmp_path: Path, dimension: str) -> None:
    """red_proofs.toml#lessons-respelled-conflict-refuses-a-new-claim"""
    def claim(first: str, second: str) -> dict[str, Any]:
        named = {dimension: {_NFC: first, _NFD: second}}
        return _rule("2026-12-03", ["o1"], **named) if dimension == "scope" else _obs("ep-1", "2026-12-01", **named)

    folder = MemoFolder(tmp_path / "assistant", index_root=tmp_path)
    refusal = f"claim is not a valid claim: claim.{dimension} has conflicting values for {_NFC!r}"
    assert folder.write("Fees.", claim=claim("x", "y")) == {"refused": refusal}
    assert not folder.folder.exists()
    assert "memo_id" in folder.write("Fees.", claim=claim(_NFC, _NFD))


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


def test_a_memos_claim_is_parsed_once_and_a_hit_on_a_later_chunk_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#lessons-parses-each-memos-claim-once, red_proofs.toml#lessons-later-chunk-hit-is-kept"""
    store = Store({"case": _obs("ep-1", "2026-12-01", instance={"merchant": "Acme"})})
    head = store._chunks[0]
    tails = [replace(head, id=f"c-case-{n}", text=f"continuation {n}") for n in (1, 2)]
    store._chunks += tails
    parsed: list[object] = []
    parse = lessons._parse_claim

    def counted(raw: object, *, indexed: bool = False) -> lessons.Claim:
        parsed.append(raw)
        return parse(raw, indexed=indexed)

    monkeypatch.setattr(lessons, "_parse_claim", counted)
    served = task_lessons(store, _hits(tails[-1]), scope={}, instance={"merchant": "Acme"}, as_of=NOW)

    assert ([lesson.chunk_id for lesson in served.cases], len(parsed)) == (["c-case-2"], 1)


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
