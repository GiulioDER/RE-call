"""Characterisation of `recall.trust_rescue.prepare_atomic_rescue` for a store that cannot load a
rescued parent at its own cosine.

An active rescue needs both `scored_chunk_by_id` and `cosines_for` on the store; a store lacking
either is refused before any transform is built, and a store with both gets the dense transform.
The outcome is recorded as a string rather than asserted with `pytest.raises`, so a mutation that
lets the store through fails in the test's own assertion.
"""

from __future__ import annotations

from typing import Any

import pytest

from recall import trust_rescue
from recall.types import Chunk, ScoredChunk


class _Artifact:
    def assert_lineage(self, **kwargs: object) -> None:
        del kwargs


class _ScoringStore:
    def scored_chunk_by_id(self, chunk_id: str, score: float) -> ScoredChunk:
        return ScoredChunk(Chunk(chunk_id, "parent.md", "parent", {}), score)


class _CompleteStore(_ScoringStore):
    def cosines_for(self, ids: list[str], vec: list[float]) -> dict[str, float]:
        del vec
        return {chunk_id: 0.4 for chunk_id in ids}


def _outcome(monkeypatch: pytest.MonkeyPatch, tmp_path, store: Any) -> str:
    monkeypatch.setattr(trust_rescue, "load_atomic_rescue_artifact", lambda path: _Artifact())
    try:
        dense, fused, skipped = trust_rescue.prepare_atomic_rescue(
            store,
            object(),
            {"RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT": str(tmp_path)},
            binding={"generation_id": "generation"},
            calibration_id="calibration",
            calibration_is_certified=False,
            placement="dense",
            when_missing="refuse",
        )
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return f"dense={callable(dense)} fused={callable(fused)} skipped={skipped!r}"


def test_a_store_with_both_parent_lookups_gets_the_dense_transform(monkeypatch, tmp_path) -> None:
    """Control: the refused store below differs from this one only by `cosines_for`."""
    assert _outcome(monkeypatch, tmp_path, _CompleteStore()) == (
        "dense=True fused=False skipped=''"
    )


def test_a_store_without_parent_cosines_is_refused(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#trust-rescue-store-without-parent-cosines-accepted"""
    assert _outcome(monkeypatch, tmp_path, _ScoringStore()) == (
        "AtomicRescueArtifactError: active atomic rescue store lacks generation-bound parent"
        " loading"
    )
