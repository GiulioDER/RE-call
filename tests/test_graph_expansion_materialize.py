"""Candidate materialization on the metadata only path, through every filter before the budget.

One call reaches the branches the expansion tests do not: no graph handed in, a source scope read
that returns a list holding a non chunk, a neighbour not yet valid and one expired, a neighbour
outside the source, and a candidate the store no longer has.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

from recall.types import Chunk
from recall_mcp import graph_expansion

NOW = datetime(2026, 8, 10, tzinfo=UTC)
LATER = datetime(2026, 9, 1, tzinfo=UTC)
EARLIER = datetime(2026, 7, 1, tzinfo=UTC)


def _relation(neighbour: str, confidence: float) -> SimpleNamespace:
    return SimpleNamespace(
        subject_id="seed",
        object_id=neighbour,
        evidence_chunk_ids=("s1", "other"),
        relation="related_to",
        confidence=confidence,
        metadata={"source": f"{neighbour}.md"},
    )


def test_metadata_only_materialization_filters_scope_time_and_missing_chunks() -> None:
    """Cites red_proofs.toml#graph-expansion-materialize-not-yet-valid-admitted."""
    stored = {
        cid: Chunk(cid, f"/corpus/{file}", "", {"file": file})
        for cid, file in (("c1", "notes/a.md"), ("c2", "notes/a.md"), ("c3", "notes/a.md"),
                          ("c5", "notes/b.md"))
    }
    reads: list[tuple[str, ...]] = []

    class Store:
        def chunk_metadata_by_ids(self, ids: tuple[str, ...]) -> list[Any]:
            reads.append(ids)
            return ["not a chunk", *(stored[cid] for cid in ids if cid in stored)]

        def chunks_by_ids(self, ids: tuple[str, ...]) -> dict[str, Chunk]:
            raise AssertionError("the metadata only path loads no text")

    stats = graph_expansion.ExpansionStats()
    result = graph_expansion._materialize_candidates(
        store=cast(Any, Store()),
        request=cast(
            Any, SimpleNamespace(generation=SimpleNamespace(generation_id="g"), known_as_of=None)
        ),
        candidate_relations_by_chunk={
            "c1": [_relation("n1", 0.4), _relation("n2", 0.9)],
            "c2": [_relation("n1", 0.5)],
            "c3": [_relation("n3", 0.5)],
            "c4": [_relation("n4", 0.5)],
            "c5": [_relation("n5", 0.5)],
        },
        indexes=SimpleNamespace(
            validity_by_chunk={"c2": (LATER, None), "c3": (None, EARLIER), "c1": (None, None)},
            chunks_by_entity={"n1": ("a", "b", "c"), "n2": ("a",)},
        ),
        seed_entities={"seed"},
        trusted_seed_ids={"s1"},
        as_of=NOW,
        supersession={},
        edge_candidates=cast(Any, None),
        candidate_budget=8,
        defer_trust_evaluation=True,
        max_graph_rescoring_candidates=512,
        performance=None,
        security_policy=None,
        access_context=None,
        stats=stats,
        generation_scope=lambda *_args: nullcontext(),
        excluded_chunk_ids=frozenset(),
        source="notes/a.md",
    )
    assert reads == [("c1", "c2", "c3", "c4", "c5")]
    # The absent chunk has no metadata to bind it to the requested source.
    assert stats.rejections == {
        "temporal_not_yet_valid": 1,
        "temporal_expired": 1,
    }
    assert result.metadata_only is True
    assert result.candidate_count == 1
    assert list(result.chunks_by_id) == ["c1"]
    candidate = result.candidates_by_chunk["c1"]
    assert candidate.neighbor_ids == {"n1", "n2"}
    assert candidate.trusted_seed_chunk_ids == {"s1"}
    assert candidate.relation_evidence_chunk_ids == {"s1", "other"}
    assert candidate.best_confidence == 0.9
    assert candidate.neighbor_chunk_count == 3
    assert candidate.relation_types == {"related_to"}


def test_scoped_materialization_skips_metadata_without_capacity() -> None:
    """Cites red_proofs.toml#graph-materialization-avoids-work-without-capacity."""
    reads: list[tuple[str, ...]] = []

    class Store:
        def chunk_metadata_by_ids(self, ids: tuple[str, ...]) -> dict[str, Chunk]:
            reads.append(ids)
            return {"c1": Chunk("c1", "/corpus/notes/a.md", "", {"file": "notes/a.md"})}

    result = graph_expansion._materialize_candidates(
        store=cast(Any, Store()),
        request=cast(Any, SimpleNamespace(generation=SimpleNamespace(generation_id="g"))),
        candidate_relations_by_chunk={"c1": [_relation("n1", 0.5)]},
        indexes=SimpleNamespace(validity_by_chunk={}, chunks_by_entity={}),
        seed_entities={"seed"},
        trusted_seed_ids={"s1"},
        as_of=NOW,
        supersession={},
        edge_candidates=cast(Any, None),
        candidate_budget=0,
        defer_trust_evaluation=True,
        max_graph_rescoring_candidates=512,
        performance=None,
        security_policy=None,
        access_context=None,
        stats=graph_expansion.ExpansionStats(),
        generation_scope=lambda *_args: nullcontext(),
        excluded_chunk_ids=frozenset(),
        source="notes/a.md",
    )
    assert reads == []
    assert result.candidate_count == 0
