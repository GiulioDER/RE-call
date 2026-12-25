"""`recall_search` lists memories whose period has not started, when RECALL_UPCOMING_EVIDENCE is on.

The mutations that turn each test red are rows of `tests/red_proofs.toml`, cited in its docstring.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from recall.application import retrieval
from recall_mcp.assistant import AssistantMemos
from recall_mcp.compat import serving_json
from recall_mcp.settings import bootstrap_settings
from tests.test_search_evidence import _both, _Embedder, _Store, _transform_fake_result

ON = {"RECALL_UPCOMING_EVIDENCE": "on"}


def test_upcoming_is_off_by_default_and_leaves_the_answer_unchanged() -> None:
    """red_proofs.toml#search-upcoming-on-by-default, red_proofs.toml#search-upcoming-null-is-served"""
    search, _ = _both(["ok", "not_yet_valid"], demoted_confidence=0.7)
    assert search.upcoming is None, "upcoming candidates without the switch"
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
