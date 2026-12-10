from __future__ import annotations

from dataclasses import replace

from recall.graph_first import build_graph_first_candidates
from recall.query_entity_resolution import resolve_query_entities
from recall.semantic_graph import build_semantic_graph
from recall.types import Chunk


def _graph():
    return build_semantic_graph(
        [
            Chunk(
                "c1",
                "release.md",
                "Release decision",
                {
                    "file": "release.md",
                    "recall_graph": {
                        "entities": [
                            {"name": "Release", "kind": "project"},
                            {"name": "Deploy", "kind": "service"},
                        ],
                        "relations": [
                            {
                                "relation": "supports",
                                "subject": "Release",
                                "object": "Deploy",
                            }
                        ],
                    },
                },
            )
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
    )


def test_graph_first_candidates_are_deterministic_and_bounded():
    graph = _graph()
    first = build_graph_first_candidates(graph, "release procedure", max_candidates=3)
    second = build_graph_first_candidates(graph, "release procedure", max_candidates=3)

    assert first == second
    assert len(first) == 2
    assert first[0].kind == "entity"
    assert first[1].kind == "relation"
    assert all(len(candidate.query) <= 2_000 for candidate in first)
    assert all(not candidate.query.startswith("-") for candidate in first)


def test_graph_first_uses_exact_aliases_and_no_graph_text():
    graph = _graph()
    assert build_graph_first_candidates(graph, "unrelated operation") == ()
    candidates = build_graph_first_candidates(graph, "release procedure")
    assert all("Release decision" not in candidate.query for candidate in candidates)
    assert candidates[0].entity_ids
    assert candidates[1].relation_ids


def test_graph_first_refuses_invalid_limits():
    graph = _graph()
    for mode in ("invalid", "entity"):
        try:
            build_graph_first_candidates(graph, "release", mode=mode, max_candidates=0)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError("invalid graph-first limits must be rejected")


def _shared_label_graph_without_diagnostics():
    graph = build_semantic_graph(
        [
            Chunk("a", "alpha.md", "a", {"file": "alpha.md", "entity_aliases": {"alpha.md": ["Shared Run"]}}),
            Chunk("b", "beta.md", "b", {"file": "beta.md", "entity_aliases": {"beta.md": ["Shared Run"]}}),
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
    )
    # A projection read back from storage need not carry the builder's ambiguity diagnostics;
    # the label two entities share is then the only sign that it names neither.
    return replace(graph, diagnostics=())


def test_graph_first_drops_a_shared_label_as_the_entity_resolver_does():
    """red_proofs.toml#graph-first-matches-a-shared-label"""
    graph = _shared_label_graph_without_diagnostics()
    query = "what broke in the shared run"

    assert resolve_query_entities(graph, query).entity_ids == ()
    assert build_graph_first_candidates(graph, query, mode="entity") == ()
    named = build_graph_first_candidates(graph, "what broke in alpha.md", mode="entity")
    assert [candidate.entity_ids for candidate in named] == [
        tuple(e.id for e in graph.entities if e.canonical_name == "alpha.md")
    ]


def test_graph_first_normalizes_the_query_once_whatever_the_graph_size(monkeypatch):
    """red_proofs.toml#graph-first-normalizes-the-query-per-label"""
    import recall.query_entity_resolution as resolution

    graph = build_semantic_graph(
        [
            Chunk(f"c{i}", f"doc{i}.md", "x", {"file": f"doc{i}.md", "entity_aliases": {f"doc{i}.md": [f"Label {i}"]}})
            for i in range(30)
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
    )
    query = "what changed in label 7"
    build_graph_first_candidates(graph, query, mode="entity")  # builds the label index
    seen: list[str] = []
    original = resolution.normalize_entity_name

    def counting(value: str) -> str:
        seen.append(value)
        return original(value)

    monkeypatch.setattr(resolution, "normalize_entity_name", counting)
    build_graph_first_candidates(graph, query, mode="entity")

    assert seen.count(query) == 1
