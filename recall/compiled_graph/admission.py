"""The graph expansion's entry to LLM mentions: decides whether they apply, and labels their hits.

The artifact code behind it needs numpy, so ``admit_llm_mentions`` imports it only for a tenant
whose mode is ``active``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TypeVar

from recall.compiled_graph.config import compiled_graph_mode
from recall.embedding_core import Embedder
from recall.index_graph import SemanticGraphProjection
from recall.types import ScoredChunk, TrustedHit

Hit = TypeVar("Hit", ScoredChunk, TrustedHit)

LABEL_KEY = "graph_link"
LABEL_VALUE = "llm_compiled"


def admit_llm_mentions(
    store: object,
    semantic: SemanticGraphProjection,
    embedder: Embedder,
    env: Mapping[str, str],
    *,
    scoped: bool,
) -> tuple[SemanticGraphProjection, frozenset[tuple[str, str]]]:
    """The graph expansion walks: ``semantic`` itself unless the tenant's mode is ``active``.

    ``scoped`` says ``semantic`` was rebuilt from the chunks a source policy lets the caller see;
    mentions are then admitted only on chunks that graph already holds.
    """
    tenant = getattr(store, "tenant", None)
    binding_reader = getattr(store, "generation_binding", None)
    if not isinstance(tenant, str) or not callable(binding_reader):
        return semantic, frozenset()
    if compiled_graph_mode(env, tenant) != "active":
        return semantic, frozenset()
    from recall.compiled_graph.mentions import serve_llm_mentions

    return serve_llm_mentions(tenant, binding_reader(), semantic, embedder, env, scoped=scoped)


def label_hits(hits: Sequence[Hit], labelled: frozenset[str]) -> list[Hit]:
    """``hits`` with ``graph_link: llm_compiled`` on each labelled chunk's metadata."""
    if not labelled:
        return list(hits)
    return [
        replace(hit, chunk=replace(hit.chunk, metadata={**hit.chunk.metadata, LABEL_KEY: LABEL_VALUE}))
        if hit.chunk.id in labelled
        else hit
        for hit in hits
    ]
