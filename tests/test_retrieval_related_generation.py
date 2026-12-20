"""`recall_search` and `recall_evidence` never serve related items from another generation than the ranked hits."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from recall.related import RelatedEvidenceResult
from recall.application import retrieval
from tests.test_query_aware_evidence import _hit, _patch_evidence_calls, _result


class _Store:
    """Each read sees the active generation; with `promotes`, a new one lands after every read.

    The promotion stands in for one landing between the ranked read and the related read of a
    single call, which every path can meet, a federation leg on a worker thread included.
    """

    def __init__(self, *, promotes: bool) -> None:
        self._active = 1
        self._promotes = promotes

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        try:
            yield f"g{self._active}"
        finally:
            if self._promotes:
                self._active += 1


def _related_in_snapshot(store, seed, *, relation, **_kwargs) -> RelatedEvidenceResult:
    with store.snapshot() as generation:
        near = _hit(f"near-{generation}", "guitar setup", ordinal=1)
        return RelatedEvidenceResult(seed, relation, (near,), 0, generation)


def _retrieve_in_snapshot(store, *_args, **_kwargs) -> SimpleNamespace:
    with store.snapshot() as generation:
        return SimpleNamespace(
            result=replace(_result([_hit("anchor", "guitar recommendations")]), generation_id=generation),
            profile=SimpleNamespace(enforced_budget_ms=None), effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
            federation_delivery=None, timed=SimpleNamespace(stats=SimpleNamespace(total_ms=0.0)),
        )


def _call(monkeypatch, tool: str, *, promotes: bool):
    _patch_evidence_calls(monkeypatch, _related_in_snapshot)
    call = retrieval.search_memory if tool == "search" else retrieval.evidence_memory
    return call(
        _Store(promotes=promotes), object(), "guitar", env={}, include_related=True,
        retrieve=_retrieve_in_snapshot,
    )


@pytest.mark.parametrize("tool", ["search", "evidence"])
def test_related_items_from_a_later_generation_are_dropped_and_reported(monkeypatch, tool) -> None:
    """red_proofs.toml#retrieval-related-generation-unchecked"""
    response = _call(monkeypatch, tool, promotes=True)
    assert [item.chunk_id for item in response.related_items] == []
    assert "related_generation_mismatch" in response.related_diagnostics


@pytest.mark.parametrize("tool", ["search", "evidence"])
def test_related_items_from_the_ranked_generation_are_served(monkeypatch, tool) -> None:
    """red_proofs.toml#retrieval-related-generation-always-mismatched"""
    response = _call(monkeypatch, tool, promotes=False)
    assert [item.chunk_id for item in response.related_items] == ["near-g1"]
    assert "related_generation_mismatch" not in response.related_diagnostics
