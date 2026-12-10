"""Entity discovery over declared aliases: the branches the build golden corpus does not reach.

The corpus names one entity under two spellings, declares an alias for a canonical name two
kinds share, lets two entities claim one alias, and mentions names that resolve to nothing. The
expected values were recorded from the code before entity discovery was split into its steps.
"""

from __future__ import annotations

from typing import Any

from recall.semantic_graph._build import _discover_entities
from recall.types import Chunk


def _chunk(index: int, source: str, text: str, **metadata: Any) -> Chunk:
    return Chunk(id=f"x{index}", source=source, text=text, metadata=metadata)


def _corpus() -> list[Chunk]:
    return [
        _chunk(
            1, "a.md", "# Alpha\n# alpha", file="a.md", entities=["Alpha", "Beta", "Alpha"],
            project=["Alpha"], entity_aliases={"Alpha": ["AL", "A1"], "Delta": ["D"]},
        ),
        _chunk(
            2, "b.md", "Beta AL", file="b.md", entities=["Beta", "AL", "D"],
            entity_aliases={"Beta": ["AL"], "Gamma": ["G"]},
        ),
        _chunk(
            3, "c.md", "G AL", file="c.md", entities=["G", "AL", "Gamma", "A1", "D", "D"],
            concept=["Gamma"],
        ),
        _chunk(
            4, "c.md", "dup", file="c.md", entities=["A1", "B2", "Z"],
            entity_aliases={"Beta": ["B2", "Z"], "Delta": ["Z"]},
        ),
    ]


def _readable(result: Any) -> dict[str, Any]:
    name = {entity.id: entity.normalized_name for entity in result.entity_by_key.values()}
    return {
        "entities": [
            (key[0], key[1], entity.aliases, entity.extraction_method)
            for key, entity in result.entity_by_key.items()
        ],
        "labels": {label: sorted(kinds) for label, kinds in result.labels_by_key.items()},
        "mentions": [
            (mention.chunk_id, name.get(mention.entity_id), mention.mention_text, mention.extraction_method)
            for mention in result.mentions
        ],
        "diagnostics": [
            (diagnostic.kind, diagnostic.reference, len(diagnostic.entity_ids))
            for diagnostic in result.diagnostics
        ],
        "by_chunk": {
            chunk_id: sorted(by_name) for chunk_id, by_name in result.entity_ids_by_chunk.items()
        },
        "files": {source: len(ids) for source, ids in result.file_entities_by_source.items()},
        "aliases": {
            chunk_id: [(alias, entity.normalized_name) for alias, entity in pairs]
            for chunk_id, pairs in result.alias_text_by_chunk.items()
        },
        "ambiguous": sorted(result.ambiguous_names),
        "mention_ids": len(result.mention_ids),
    }


EXPECTED: dict[str, Any] = {'entities': [('a md', 'file', ('a.md',), 'filename'),
              ('alpha', 'project', ('Alpha',), 'metadata'),
              ('alpha', 'unknown', ('Alpha',), 'metadata'),
              ('beta', 'unknown', ('AL', 'B2', 'Beta', 'Z'), 'metadata'),
              ('alpha', 'concept', ('Alpha', 'alpha'), 'heading'),
              ('b md', 'file', ('b.md',), 'filename'),
              ('c md', 'file', ('c.md',), 'filename'),
              ('gamma', 'concept', ('Gamma',), 'metadata'),
              ('gamma', 'unknown', ('Gamma',), 'metadata'),
              ('delta', 'unknown', ('D', 'Delta', 'Z'), 'metadata')],
 'labels': {'a md': ['file'],
            'alpha': ['concept', 'project', 'unknown'],
            'beta': ['unknown'],
            'b md': ['file'],
            'c md': ['file'],
            'gamma': ['concept', 'unknown'],
            'delta': ['unknown']},
 'mentions': [('x1', 'a md', 'a.md', 'filename'),
              ('x1', 'alpha', 'Alpha', 'metadata'),
              ('x1', 'beta', 'Beta', 'metadata'),
              ('x1', 'alpha', 'alpha', 'heading'),
              ('x2', 'b md', 'b.md', 'filename'),
              ('x2', 'beta', 'Beta', 'metadata'),
              ('x2', 'beta', 'AL', 'metadata'),
              ('x2', 'delta', 'D', 'metadata'),
              ('x3', 'c md', 'c.md', 'filename'),
              ('x3', 'gamma', 'Gamma', 'metadata'),
              ('x3', 'beta', 'AL', 'metadata'),
              ('x3', 'delta', 'D', 'metadata'),
              ('x4', 'c md', 'c.md', 'filename'),
              ('x4', 'beta', 'B2', 'metadata')],
 'diagnostics': [('ambiguous_entity', 'al', 3),
                 ('ambiguous_entity', 'a1', 3),
                 ('ambiguous_entity', 'g', 2),
                 ('ambiguous_entity', 'z', 2)],
 'by_chunk': {'x1': ['a md', 'alpha', 'beta'],
              'x2': ['al', 'b md', 'beta', 'd'],
              'x3': ['al', 'c md', 'd', 'gamma'],
              'x4': ['b2', 'c md']},
 'files': {'a.md': 1, 'b.md': 1, 'c.md': 1},
 'aliases': {'x1': [('D', 'delta')],
             'x2': [('AL', 'beta')],
             'x4': [('B2', 'beta'), ('Z', 'beta'), ('Z', 'delta')]},
 'ambiguous': ['z'],
 'mention_ids': 14}


def test_declared_aliases_resolve_once_and_ambiguity_is_diagnosed() -> None:
    """Cites red_proofs.toml#semantic-graph-discover-ambiguous-alias-undiagnosed."""
    result = _discover_entities(_corpus(), tenant_id="t", generation_id="g")
    assert _readable(result) == EXPECTED
