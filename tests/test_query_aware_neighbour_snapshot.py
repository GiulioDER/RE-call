"""`recall_evidence` reads every query-aware neighbour inside one generation snapshot."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

from recall.related import RelatedEvidenceResult
from recall.application import retrieval
from tests.test_query_aware_evidence import _Characters, _hit, _patch_evidence_calls, _result


class _PinCountingStore:
    """A store whose `snapshot()` re-enters an open pin, as `GenerationStore.snapshot` does."""

    def __init__(self) -> None:
        self.depth = 0
        self.outermost_pins = 0

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        if self.depth == 0:
            self.outermost_pins += 1
        self.depth += 1
        try:
            yield "g1"
        finally:
            self.depth -= 1


def _build(store, anchors, monkeypatch, *, seed_in_store: bool) -> list[str]:
    """Run `recall_evidence` with query-aware packing over `anchors`; return the seeds read."""
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)
    reads: list[str] = []

    def read_neighbours(read_store, seed, *, relation, **_kwargs):
        with read_store.snapshot():
            reads.append(seed)
            return RelatedEvidenceResult(seed, relation, (), 0, "g1")

    _patch_evidence_calls(monkeypatch, read_neighbours)
    retrieval.evidence_memory(
        store, object(), "guitar",
        env={"RECALL_QUERY_AWARE_EVIDENCE": "on"},
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result(anchors), profile=SimpleNamespace(enforced_budget_ms=None),
            effective_k=5, related_seed_in_store=seed_in_store, native_jira_items=(),
            paged_depth=None,
        ),
    )
    return reads


def _anchors() -> list:
    return [
        _hit(f"anchor-{n}", f"guitar note {n}", ordinal=n, source=f"s{n}") for n in (1, 2, 3)
    ]


def test_the_neighbour_reads_of_one_bundle_share_one_snapshot(monkeypatch) -> None:
    """Every anchor's ordinal read re-enters one pin for the bundle, never one pin per anchor.

    red_proofs.toml#retrieval-query-aware-neighbours-share-one-snapshot
    """
    store = _PinCountingStore()
    reads = _build(store, _anchors(), monkeypatch, seed_in_store=True)
    assert reads == ["anchor-1", "anchor-2", "anchor-3"]
    assert store.outermost_pins == 1


def test_a_bundle_that_reads_no_neighbour_opens_no_snapshot(monkeypatch) -> None:
    """With the seeds outside the store no neighbour is read, so the build pins nothing.

    red_proofs.toml#retrieval-query-aware-pin-opens-at-first-read
    """
    store = _PinCountingStore()
    reads = _build(store, _anchors(), monkeypatch, seed_in_store=False)
    assert reads == []
    assert store.outermost_pins == 0
