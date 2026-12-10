"""Characterization of `recall.lite.refresh._refresh_locked`: the steps the tests elsewhere leave unpinned.

Each test drives a real lite store through `refresh` and stops it at one step, recording what a
caller and the state file observe. The expected values were taken from the function before it
was split into its steps, so the split is held to the same observable behaviour.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import recall.lite.upkeep as upkeep
from recall.lite import LiteStore
from recall.lite.refresh import Outcome, read_state, refresh
from tests.test_lite_calibration import DIM, ContentWordEmbedder, _write_memos


def _embedder() -> Any:
    return ContentWordEmbedder()


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LiteStore]:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    _write_memos(tmp_path / "memory", 3)
    with LiteStore(tmp_path / ".recall" / "memory.db", dim=DIM) as opened:
        yield opened


def test_an_embedder_spec_failure_propagates_and_records_nothing(
    store: LiteStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-refresh-step-embedder-spec-raises"""
    first = refresh(store, [tmp_path / "memory"], _embedder())
    assert first.outcome is Outcome.REFRESHED, first.reason
    recorded = read_state(store.path)
    _write_memos(tmp_path / "memory", 1, start=3)
    error = OSError("the spec file is read only")

    def failing(*args: object, **kwargs: object) -> upkeep.Upkeep:
        return upkeep.Upkeep(failure=(upkeep.EMBEDDER_SPEC, error))

    monkeypatch.setattr(upkeep, "after_write", failing)
    raised: BaseException | None = None
    try:
        refresh(store, [tmp_path / "memory"], _embedder())
    except OSError as exc:
        raised = exc

    assert raised is error
    assert read_state(store.path) == recorded


@pytest.mark.parametrize(
    ("stage", "reason"),
    [(upkeep.CALIBRATION, "OSError: disk full"), (upkeep.SEMANTIC_GRAPH, "semantic graph: OSError: disk full")],
    ids=["calibration", "graph"],
)
def test_an_upkeep_failure_fails_the_refresh_with_its_stage(
    store: LiteStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, reason: str,
) -> None:
    """red_proofs.toml#lite-refresh-step-upkeep-stage-prefix"""
    def failing(*args: object, **kwargs: object) -> upkeep.Upkeep:
        return upkeep.Upkeep(failure=(stage, OSError("disk full")))

    monkeypatch.setattr(upkeep, "after_write", failing)
    report = refresh(store, [tmp_path / "memory"], _embedder())

    assert (report.outcome, report.reason) == (Outcome.FAILED, reason)
    assert report.indexed_files == 3
    assert read_state(store.path)["last"]["outcome"] == "failed"
    assert not read_state(store.path).get("last_success")
