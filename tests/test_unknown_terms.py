"""The unknown-term gate: a question naming something the memory never contained is not answered.

Invariants and the failure each one catches:
- U1 only entity-like tokens are checked (letter and digit, all capitals, inner capital), so a
  plain word the memory lacks ("happens", "worth") can never refuse a real answer.
- U2 the lite store says which tokens occur nowhere in it, by its own FTS5 terms.
- U3 end to end on a LiteStore: a near-miss differing from an answerable question only by a name
  the memory lacks ("QQ01" for "AR25") is demoted to `unknown_term` and abstains, naming the
  token; the answerable question itself stays `ok`. This is the ARC-AGI-3 failure of 2026-10-08:
  20 of 20 such questions were trusted.
- U4 a store that cannot answer the vocabulary question is reported `unavailable` and its verdicts
  are left exactly as they were.
- U5 RECALL_UNKNOWN_TERM_GATE=0 switches the gate off, and the result says so.

Node IDs, all in `tests/test_unknown_terms.py`:
U1 `test_only_entity_like_tokens_are_checked`, U2 `test_lite_store_names_the_tokens_it_never_saw`,
U3 `test_a_question_naming_an_unknown_entity_abstains_and_the_real_one_does_not`,
U4 `test_a_store_without_a_vocabulary_is_reported_and_left_alone`,
U5 `test_the_gate_can_be_switched_off`.

Red proof, 2026-10-09, each mutation alone, the named test failing in the named assertion, then
restored byte for byte and all five green:
- M1 (U1) the letter-and-digit rule removed from `entity_like_tokens`: `build42` was missing from
  the tokens. The first version of U1 stayed green under M1, because QQ01 and ACTION3 are also
  all capitals; `build42` was added so the rule is observed on its own.
- M2 (U2, U3) `LiteStore.unknown_terms` never reporting a token: `assert [] == ['QQ01']`, and
  "a question about QQ01 was trusted".
- M3 (U3) `apply_unknown_term_gate` never demoting: "a question about QQ01 was trusted".
- M4 (U3) the call in `recall.trust._trusted_search` removed: "a question about QQ01 was trusted".
U4 and U5 are controls of the skip paths (a store without `unknown_terms`, and the switch); they
assert that nothing changes, so no mutation of the gate's positive path can turn them red.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.lite import LiteStore
from recall.types import (
    Chunk,
    Provenance,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall.unknown_terms import (
    UnknownTermCheck,
    apply_unknown_term_gate,
    check_unknown_terms,
    entity_like_tokens,
)
from tests.conftest import dev_search

DIM = 64
NOTES = {
    "ar25-lesson1.md": "# AR25: lesson 1\n\nIn AR25, pressing ACTION3 rotates the blue piece one quarter turn.\n",
    "cn04-lesson1.md": "# CN04: lesson 1\n\nIn CN04, ACTION6 on a lamp toggles it and its four neighbours.\n",
}
REAL = "In AR25, pressing ACTION3 rotates the blue piece one quarter turn?"
NEAR_MISS = "In QQ01, pressing ACTION3 rotates the blue piece one quarter turn?"


def _store(tmp_path: Path) -> LiteStore:
    store = LiteStore(tmp_path / "memory.db", dim=DIM)
    root = tmp_path / "notes"
    root.mkdir()
    for name, text in NOTES.items():
        (root / name).write_text(text, encoding="utf-8")
    Indexer(store, HashingEmbedder(dim=DIM), env={}).index_path(root)
    return store


def test_only_entity_like_tokens_are_checked() -> None:
    tokens = entity_like_tokens(
        "In QQ01, what happens when I press ACTION3 on the SKU of PgVector in build42?"
    )
    # build42 is caught by the letter-and-digit rule alone: no capital anywhere.
    assert tokens == ["QQ01", "ACTION3", "SKU", "PgVector", "build42"]
    assert entity_like_tokens("What is worth doing when nothing happens?") == []


@pytest.mark.parametrize("word", [
    "5th", "21st", "2nd", "3RD", "10am", "3PM", "14h30", "1990s", "90s",
    "1400s", "2100s", "12Z", "00z",
    "2027-01-05T10:00:00Z", "10:30am",
    "2027-01-05T10:00Z", "2027-01-05T10:00:00+02:00", "2027-01-05T10:00:00", "2027-01-05T10",
    "2027-01-05T24:00:00Z", "2027-01-05T10:00:00.45Z", "2027-01-05t10:00:00z",
    "14:45Z", "9:45Z", "14:00:45Z", "14:45z", "05T10:00", "log_2027-01-05T10:00:00Z",
    "05/Jan/2027:10:00:45Z", "25:14:45Z", "2026-12-31T23:59:60Z",
    "2027-01-05T10:00:00.123Z", "2027-01-05T10:00:00.123456Z", "14:00:00.123Z", "2027-01-05T10Z",
    "20270105T100000Z", "20270105T1000", "20270105T100000.123Z", "20261231T235960Z",
    "10a.m.", "11p.m.", "10:30a.m.", "10P.M.", "09a.m.", "14h", "10h",
    "10.30a.m.", "9.45p.m.", "14:30h", "14.30h", "9:30h", "10:30:15a.m.", "14:30:45h",
    "19990105T100000Z", "1100s", "2080s", "1h27", "05T24:00", "24:00:00.123Z", "31T23:59:60Z",
    "23:59:60Z", "14:45Z_log", "2.30h",
])
def test_a_date_or_time_word_names_nothing(word: str) -> None:
    """A date or a time says when, not what, in every spelling listed here (red_proofs.toml#unknown-term-clock-time-minute-after-dot-is-a-name,
    red_proofs.toml#unknown-term-clock-time-second-is-a-name,
    red_proofs.toml#unknown-term-date-word-is-a-name,
    red_proofs.toml#unknown-term-decade-1100s-is-a-name,
    red_proofs.toml#unknown-term-decade-2080s-is-a-name,
    red_proofs.toml#unknown-term-dotted-am-pm-is-a-name,
    red_proofs.toml#unknown-term-hour-and-minute-with-h-need-two-digits,
    red_proofs.toml#unknown-term-hour-with-h-is-a-name,
    red_proofs.toml#unknown-term-timestamp-compact-form-is-a-name,
    red_proofs.toml#unknown-term-timestamp-compact-last-century-is-a-name,
    red_proofs.toml#unknown-term-timestamp-end-of-day-is-a-name,
    red_proofs.toml#unknown-term-timestamp-fine-fraction-is-a-name,
    red_proofs.toml#unknown-term-timestamp-hour-with-z-is-a-name,
    red_proofs.toml#unknown-term-timestamp-is-split-into-names,
    red_proofs.toml#unknown-term-timestamp-leap-second-is-a-name,
    red_proofs.toml#unknown-term-timestamp-underscore-does-not-end-it)."""
    assert entity_like_tokens(f"Where is the meeting on {word}?") == []


@pytest.mark.parametrize("name", [
    "FY27", "2027Q1", "QQ01", "A320", "B2B", "5thGen", "x10am",
    "1H27", "2H26", "3H11", "4090s", "5090s", "1080s", "3080s", "2080S", "7750S", "50S", "80S",
    "16T12", "05T10", "24Z", "50Z", "85Z", "99Z", "99am", "45T99", "99h99",
    "123Z", "300Z", "10a", "11p", "05T10Z", "14H", "24h", "48h", "1030am",
    "99990105T100000Z", "20271305T100000Z", "20270139T1000", "20270105T2500", "20270105T1075",
    "20270105T100075Z", "A20270105T1000", "20270105T1000X",
    "18270105T1000", "21270105T1000", "20270005T1000", "20270132T1000", "20270105T2400",
    "20270105T1060", "20270105T100061Z", "20270105T10", "2200s", "24h30", "14h60", "A14h", "14hX",
])
def test_a_name_holding_date_like_letters_is_still_checked(name: str) -> None:
    """The exemption is for the whole word, so an identifier around one stays a name. The other
    cases fall outside the shapes the patterns accept, real times and decades among them (`14H`,
    `20270105T10`, `2200s`); the comments above `_DATE_WORD` and `_TIMESTAMP` and `docs/API.md`
    state the limits (red_proofs.toml#unknown-term-clock-time-is-unbounded,
    red_proofs.toml#unknown-term-date-word-takes-in-names,
    red_proofs.toml#unknown-term-decade-2200s-is-skipped,
    red_proofs.toml#unknown-term-dotted-am-pm-needs-no-dots,
    red_proofs.toml#unknown-term-hour-and-minute-with-h-are-unbounded,
    red_proofs.toml#unknown-term-hour-with-h-takes-a-capital,
    red_proofs.toml#unknown-term-timestamp-begins-inside-a-word,
    red_proofs.toml#unknown-term-timestamp-compact-date-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-compact-hour-needs-no-minutes,
    red_proofs.toml#unknown-term-timestamp-compact-minute-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-day-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-ends-inside-a-word,
    red_proofs.toml#unknown-term-timestamp-hour-24-takes-any-minute,
    red_proofs.toml#unknown-term-timestamp-hour-is-unbounded)."""
    assert entity_like_tokens(f"What about {name} here?") == [name]


@pytest.mark.parametrize(("text", "names"), [
    ("2027-13-05T10:00", ["05T10"]),
    ("2027-01-05T25:00", ["05T25"]),
    ("2027-01-39T10:00", ["39T10"]),
    ("2027-01-05T24:30", ["05T24"]),
    ("14:99Z", ["99Z"]),
    ("14:00:75Z", ["75Z"]),
    ("14:00Zulu", ["00Zulu"]),
    ("QA14:45Z", ["QA14", "45Z"]),
    ("10:00:75.123Z", ["123Z"]),
    ("14:00:00.1234567890Z", ["1234567890Z"]),
    ("13a.m.", ["13a"]),
    ("10:75a.m.", ["75a"]),
    ("10a.m", ["10a"]),
    ("10a.mk", ["10a"]),
    ("14:30H", ["30H"]),
    ("1.2.30h", ["30h"]),
    ("10.75a.m.", ["75a"]),
    ("14:75h", ["75h"]),
    ("24:30h", ["30h"]),
    ("1.2.05a.m.", ["05a"]),
    ("13:05a.m.", ["05a"]),
    ("v3.14h", ["14h"]),
    ("24:05h", ["05h"]),
    ("14.30.05h", ["05h"]),
    ("10:30:75a.m.", ["75a"]),
    ("14:30:75h", ["75h"]),
    ("11.59.59p.m.", ["59p"]),
    ("00a.m.", ["00a"]),
    ("20270105T100000.1234567890Z", ["1234567890Z"]),
    ("A2027-01-05T10:00", ["A2027", "05T10"]),
    ("A05T10:00", ["A05T10"]),
    ("2027-01-05T10:00X", ["00X"]),
    ("05T10:00X", ["05T10", "00X"]),
    ("10a.m.X", ["10a"]),
    ("05T24:30", ["05T24"]),
    ("24:30Z", ["30Z"]),
    ("2026-12-31T23:59:61Z", ["61Z"]),
    ("31T23:59:61Z", ["61Z"]),
    ("23:59:61Z", ["61Z"]),
    pytest.param("\u0661\u0662Z", ["\u0661\u0662Z"], id="arabic-utc-hour"),
    pytest.param("\u0661\u0664h", ["\u0661\u0664h"], id="arabic-h-hour"),
    pytest.param("2027-\u06601-05T10:00", ["05T10"], id="arabic-hyphen-month"),
    pytest.param("2027-01-\u06605T10:00", ["\u06605T10"], id="arabic-hyphen-day"),
    pytest.param("2027-01-05T\u06610:00", ["05T\u06610"], id="arabic-hyphen-hour"),
    pytest.param("2027-01-05T10:\u06630Z", ["\u06630Z"], id="arabic-hyphen-minute"),
    pytest.param("2027-01-05T10:00:\u06645Z", ["\u06645Z"], id="arabic-hyphen-second"),
    pytest.param("\u06605T10:00", ["\u06605T10"], id="arabic-day-day"),
    pytest.param("05T\u06610:00", ["05T\u06610"], id="arabic-day-hour"),
    pytest.param("05T10:\u06630Z", ["05T10", "\u06630Z"], id="arabic-day-minute"),
    pytest.param("05T10:00:\u06645Z", ["\u06645Z"], id="arabic-day-second"),
    pytest.param("\u06614:45Z", ["45Z"], id="arabic-z-hour"),
    pytest.param("14:\u06645Z", ["\u06645Z"], id="arabic-z-minute"),
    pytest.param("14:00:\u06645Z", ["\u06645Z"], id="arabic-z-second"),
    pytest.param("\u06619990105T1000", ["\u06619990105T1000"], id="arabic-compact-year"),
    pytest.param("2027\u0660105T1000", ["2027\u0660105T1000"], id="arabic-compact-month"),
    pytest.param("202701\u06605T1000", ["202701\u06605T1000"], id="arabic-compact-day"),
    pytest.param("20270105T\u0661000", ["20270105T\u0661000"], id="arabic-compact-hour"),
    pytest.param("20270105T10\u06630", ["20270105T10\u06630"], id="arabic-compact-minute"),
    pytest.param("20270105T1000\u06645", ["20270105T1000\u06645"], id="arabic-compact-second"),
    pytest.param("14:\u06630h", ["\u06630h"], id="arabic-h-minute"),
    pytest.param("14:30:\u06645h", ["\u06645h"], id="arabic-h-second"),
    pytest.param("\u06610a.m.", ["\u06610a"], id="arabic-am-pm-hour"),
    pytest.param("10:\u06630a.m.", ["\u06630a"], id="arabic-am-pm-minute"),
    pytest.param("10:30:\u06615a.m.", ["\u06615a"], id="arabic-am-pm-second"),
])
def test_only_a_possible_timestamp_is_skipped(text: str, names: list[str]) -> None:
    """A timestamp out of range, or begun or ended inside another word, keeps its pieces checked
    (red_proofs.toml#unknown-term-clock-time-begins-inside-a-number,
    red_proofs.toml#unknown-term-clock-time-is-unbounded,
    red_proofs.toml#unknown-term-date-word-takes-in-names,
    red_proofs.toml#unknown-term-dotted-am-pm-hour-zero-is-skipped,
    red_proofs.toml#unknown-term-dotted-am-pm-needs-no-dots,
    red_proofs.toml#unknown-term-dotted-am-pm-second-after-dot-is-skipped,
    red_proofs.toml#unknown-term-hour-with-h-takes-a-capital,
    red_proofs.toml#unknown-term-non-ascii-digits-are-read-as-a-time,
    red_proofs.toml#unknown-term-timestamp-begins-inside-a-word,
    red_proofs.toml#unknown-term-timestamp-compact-fraction-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-day-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-ends-inside-a-word,
    red_proofs.toml#unknown-term-timestamp-fraction-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-hour-24-takes-any-minute,
    red_proofs.toml#unknown-term-timestamp-hour-is-unbounded,
    red_proofs.toml#unknown-term-timestamp-second-is-unbounded)."""
    assert entity_like_tokens(f"What about {text} here?") == names


def test_an_ordinal_date_the_memory_spells_otherwise_keeps_its_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question's "5th" does not refuse a memory that wrote the date with a plain 5
    (red_proofs.toml#unknown-term-date-word-is-a-name)."""
    monkeypatch.delenv("RECALL_UNKNOWN_TERM_GATE", raising=False)
    store = _store(tmp_path)
    result = dev_search(store, HashingEmbedder(dim=DIM), f"{REAL} on the 5th", k=2)
    assert result.diagnostics.unknown_term_check == "checked"
    assert result.diagnostics.unknown_terms == ()
    assert result.hits[0].verdict == "ok", "the date word refused an answerable question"
    assert result.abstained is False


def test_a_timestamp_with_milliseconds_keeps_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question's millisecond timestamp does not refuse a memory that never spells it
    (red_proofs.toml#unknown-term-timestamp-fine-fraction-is-a-name)."""
    monkeypatch.delenv("RECALL_UNKNOWN_TERM_GATE", raising=False)
    store = _store(tmp_path)
    result = dev_search(store, HashingEmbedder(dim=DIM), f"{REAL} at 2027-01-05T10:00:00.123Z", k=2)
    assert result.diagnostics.unknown_term_check == "checked"
    assert result.diagnostics.unknown_terms == ()
    assert result.hits[0].verdict == "ok", "the timestamp refused an answerable question"
    assert result.abstained is False


def test_a_half_year_code_the_memory_lacks_is_not_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A period code shaped like a clock time still refuses a question about it
    (red_proofs.toml#unknown-term-date-word-takes-in-names)."""
    monkeypatch.delenv("RECALL_UNKNOWN_TERM_GATE", raising=False)
    store = _store(tmp_path)
    result = dev_search(store, HashingEmbedder(dim=DIM), f"{REAL} in 1H27", k=2)
    assert result.diagnostics.unknown_terms == ("1H27",)
    assert result.hits[0].verdict == "unknown_term", "a question about 1H27 was trusted"
    assert result.abstained is True


def test_lite_store_names_the_tokens_it_never_saw(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.unknown_terms(["AR25", "ACTION3", "QQ01", "CN04"]) == ["QQ01"]


def test_a_question_naming_an_unknown_entity_abstains_and_the_real_one_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALL_UNKNOWN_TERM_GATE", raising=False)
    store = _store(tmp_path)
    embedder = HashingEmbedder(dim=DIM)

    real = dev_search(store, embedder, REAL, k=2)
    assert real.hits[0].provenance.file == "ar25-lesson1.md"
    assert real.hits[0].verdict == "ok", "the answerable question lost its trusted answer"
    assert real.abstained is False

    near = dev_search(store, embedder, NEAR_MISS, k=2)
    assert near.hits, "the near-miss retrieved nothing, so the test would prove nothing"
    assert all(h.verdict != "ok" for h in near.hits), "a question about QQ01 was trusted"
    assert near.hits[0].verdict == "unknown_term"
    assert near.abstained is True
    assert "QQ01" in near.reason
    assert near.diagnostics.unknown_terms == ("QQ01",)
    assert real.diagnostics.unknown_term_check == "checked"


def _result() -> TrustedResult:
    hit = TrustedHit(
        chunk=Chunk(id="c1", source="s", text="t"),
        cosine=0.9,
        confidence=0.9,
        verdict="ok",
        provenance=Provenance(source="s", file="f.md", ord=0, indexed_at=None),
        validity=Validity(valid_from=None, valid_until=None, superseded_by=None),
    )
    return TrustedResult(query="In QQ01?", hits=[hit], abstained=False, reason="",
                         gap_warning=False,
                         staleness=StalenessReport(False, None, None, timedelta(days=1)))


def test_a_store_without_a_vocabulary_is_reported_and_left_alone() -> None:
    check = check_unknown_terms(object(), "In QQ01, what happens?", env={})
    assert check == UnknownTermCheck("unavailable")
    gated = apply_unknown_term_gate(_result(), check)
    assert gated.hits[0].verdict == "ok" and gated.abstained is False
    assert gated.diagnostics.unknown_term_check == "unavailable"


def test_the_gate_can_be_switched_off(tmp_path: Path) -> None:
    store = _store(tmp_path)
    check = check_unknown_terms(store, NEAR_MISS, env={"RECALL_UNKNOWN_TERM_GATE": "0"})
    assert check == UnknownTermCheck("disabled")
    assert apply_unknown_term_gate(_result(), check).hits[0].verdict == "ok"

