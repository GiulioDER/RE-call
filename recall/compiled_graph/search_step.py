"""The compiled graph step of one search in ``shadow`` or ``active`` mode: load, seed, promote.

``recall.compiled_graph.serving_search.compiled_graph_step`` imports this only once the tenant's
mode and scope let the step run, because the artifact and the seeds need numpy.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np

from recall.compiled_graph.artifact import (
    ArtifactLineageMismatch,
    ArtifactMissing,
    ArtifactUnconfigured,
    CompiledGraphArtifact,
    CompiledGraphArtifactError,
)
from recall.compiled_graph.config import GraphOutcome, Mode
from recall.compiled_graph.promotion import SEED_K, promote
from recall.compiled_graph.serving import load_serving_artifact
from recall.embedding_core import Embedder
from recall.types import GraphTransform, ScoredChunk

_log = logging.getLogger("recall.compiled_graph")


def _seeds(artifact: CompiledGraphArtifact, query_vector: list[float]) -> list[tuple[str, tuple[str, ...]]]:
    query: np.ndarray = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(query))
    if not len(artifact.records) or norm == 0.0:
        return []
    negated = -(artifact.vectors @ (query / norm))
    # The top SEED_K in the order a stable full sort gives, without sorting every record: every
    # record tied with the SEED_K-th is kept before the stable sort, so ties break by index.
    cut = negated[np.argpartition(negated, min(SEED_K, len(negated)) - 1)[:SEED_K]].max()
    candidates = np.flatnonzero(negated <= cut)
    order = candidates[np.argsort(negated[candidates], kind="stable")][:SEED_K]
    return [(artifact.records[i].key, artifact.records[i].edges) for i in order]


def promotion_step(
    tenant: str,
    binding: Mapping[str, str],
    embedder: Embedder,
    env: Mapping[str, str],
    *,
    mode: Mode,
) -> tuple[GraphTransform | None, GraphOutcome]:
    """The transform over the artifact this corpus serves, or None with the reason it cannot load."""
    outcome = GraphOutcome()
    try:
        artifact = load_serving_artifact(tenant, binding, embedder, env)
    except ArtifactLineageMismatch:
        outcome.note = "skipped:lineage"
        return None, outcome
    except ArtifactMissing:
        outcome.note = "skipped:missing"
        return None, outcome
    except ArtifactUnconfigured:
        outcome.note = "skipped:unconfigured"
        return None, outcome
    except CompiledGraphArtifactError:
        outcome.note = "skipped:damaged"
        return None, outcome

    def transform(query_vector: list[float], ranked: list[ScoredChunk]) -> list[ScoredChunk]:
        try:
            promotion = promote(ranked, _seeds(artifact, query_vector))
        except (ValueError, IndexError) as exc:
            # The search answers exactly as without the graph; the reason is in the log.
            _log.warning("compiled graph step failed for tenant %r: %s", tenant, exc)
            outcome.note = "skipped:error"
            return ranked
        if mode == "shadow":
            outcome.note = f"shadow:would_promote={promotion.promoted_count}"
            return ranked
        outcome.note = f"active:promoted={promotion.promoted_count}"
        return promotion.hits

    return transform, outcome
