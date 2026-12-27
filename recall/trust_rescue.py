"""Prepare an atomic rescue for an eligible trusted search.

Resolve the artifact against the active generation and calibration, then hand the
retriever one transform. The transform loads each selected parent at its chunk cosine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.atomic_artifact import (
    AtomicRescueArtifactError,
    AtomicRescueLineageError,
    AtomicRescueWhenMissing,
    load_atomic_rescue_artifact,
    require_atomic_dependency,
    resolve_atomic_rescue_manifest,
)
from recall.atomic_rescue_ranking import (
    RESCUE_PROTECTED_TOP,
    insert_atomic_rescue_dense,
    insert_atomic_rescue_fused,
)
from recall.hidden_sources import hidden_from_reader, only_hidden
from recall.types import ScoredChunk

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.store import PgVectorStore

DenseTransform = Callable[[list[float], list[ScoredChunk]], list[ScoredChunk]]
PostFusionTransform = Callable[[list[float], list[ScoredChunk], list[ScoredChunk]], list[ScoredChunk]]


def _hidden_parents(store: PgVectorStore) -> list[str]:
    """The chunks an open forget request hides, which a rescue must neither count nor pick."""
    if not hidden_from_reader(store):
        return []
    with only_hidden():
        return [chunk.id for chunk in store.iter_chunks()]


def _corpus_within_protected_top(store: PgVectorStore, hidden: int) -> bool:
    """Whether the bound corpus shows no parent past the protected top to rescue."""

    # A certified inventory of at most five chunks has no sixth parent to rescue. Count the
    # actual bound corpus inside its snapshot, since a dense shortlist can omit stored rows.
    counter = getattr(store, "count", None)
    bounded = getattr(store, "count_up_to", None)
    corpus_size = None
    if callable(counter):
        corpus_size = bounded(RESCUE_PROTECTED_TOP + hidden + 1) if callable(bounded) else counter()
    return (
        isinstance(corpus_size, int)
        and not isinstance(corpus_size, bool)
        and 0 <= corpus_size <= RESCUE_PROTECTED_TOP + hidden
    )


@dataclass(frozen=True, eq=False)
class _ParentLoader:
    """The store's parent lookups, bound once per prepared rescue."""

    one_query: Any
    parent_cosines: Any
    scored_loader: Any

    def __call__(
        self, query_vector: list[float], dense: list[ScoredChunk]
    ) -> Callable[[str, float], ScoredChunk | None]:
        """Load the rescued parent scored by ITS OWN chunk cosine, never the view's.

        The selection score is the cosine of a short view, and a view that matches the query
        scores above its whole chunk. `evaluate` puts every hit clearing the certified
        threshold ahead of the rest, and that threshold was fitted on chunk cosines, so a view
        score let the rescue jump the top five and turned abstentions into answers: measured
        2026-09-23 on the memory tenant, 8 of 103 dev queries per placement
        (`docs/preregistrations/2026-09-23-atomizer-production-rollout.md`).

        A parent already in the dense candidates is returned from there: dense search scored it
        against this same query vector with the same formula, so a database round trip would
        return the same hit. Otherwise one query fetches the parent and its cosine together.
        Both only save time; neither changes a rank or a score.
        """

        known = {hit.chunk.id: hit for hit in dense}
        one_query = self.one_query
        parent_cosines = self.parent_cosines
        scored_loader = self.scored_loader

        def load(chunk_id: str, view_score: float) -> ScoredChunk | None:
            del view_score
            if chunk_id in known:
                return known[chunk_id]
            if callable(one_query):
                fetched: ScoredChunk | None = one_query(chunk_id, list(query_vector))
                return fetched
            cosine = parent_cosines([chunk_id], list(query_vector)).get(chunk_id)
            if cosine is None:
                return None
            loaded: ScoredChunk | None = scored_loader(chunk_id, cosine)
            return loaded

        return load


def prepare_atomic_rescue(
    store: PgVectorStore,
    embedder: Embedder,
    environment_source: Mapping[str, str],
    *,
    binding: Mapping[str, str],
    calibration_id: str | None,
    calibration_is_certified: bool,
    placement: str,
    when_missing: AtomicRescueWhenMissing,
) -> tuple[DenseTransform | None, PostFusionTransform | None, str]:
    """Return a dense transform, a fused transform, and any reason the rescue was skipped."""
    atomic_skipped = ""
    hidden = _hidden_parents(store)
    if calibration_is_certified and calibration_id is not None:
        if _corpus_within_protected_top(store, len(hidden)):
            return None, None, ""
    artifact_root = environment_source.get(
        "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", ""
    ).strip()
    generation_id = binding.get("generation_id")
    if not artifact_root or not generation_id:
        raise AtomicRescueArtifactError(
            "active atomic rescue requires an artifact root and generation identity"
        )
    if when_missing == "skip":
        # Configuration errors a build cannot fix, so `skip` must not hide them: the root must be
        # absolute, and without the `atomic` packages no artifact can ever be built or loaded.
        if not Path(artifact_root).expanduser().is_absolute():
            raise AtomicRescueArtifactError("RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT must be an absolute path")
        require_atomic_dependency()
    if when_missing == "skip" and calibration_id is None:
        # No calibration resolved (development trust over a STALE or missing one): an artifact
        # is keyed by one, so there is nothing to load, and the search answers as with the rescue
        # off, as it would without this setting's rescue.
        atomic_skipped = "uncalibrated"
    else:
        # A store keys its artifacts by generation and calibration and names the path itself (a
        # lite store's calibration can change while its corpus does not, and so can a PostgreSQL
        # one's); a store without the method uses the generation alone.
        store_manifest = getattr(store, "atomic_rescue_manifest", None)
        manifest = (
            store_manifest(artifact_root, generation_id, calibration_id)
            if callable(store_manifest)
            else resolve_atomic_rescue_manifest(artifact_root, generation_id)
        )
        try:
            artifact = load_atomic_rescue_artifact(manifest)
            artifact.assert_lineage(
                generation_id=generation_id,
                calibration_id=calibration_id,
                pipeline_fingerprint=binding.get("pipeline_fingerprint"),
                corpus_fingerprint=binding.get("corpus_fingerprint"),
                embedder=embedder,
            )
        except AtomicRescueArtifactError as exc:
            if when_missing != "skip":
                raise
            # The artifact for this generation and calibration is not usable yet (a promotion or
            # recalibration the builder has not caught up with): answer as with the rescue off.
            if isinstance(exc, AtomicRescueLineageError):
                atomic_skipped = "lineage"
            elif not manifest.is_file() and not manifest.parent.exists():
                atomic_skipped = "missing"
            else:
                atomic_skipped = "damaged"
    scored_loader = getattr(store, "scored_chunk_by_id", None)
    parent_cosines = getattr(store, "cosines_for", None)
    if not callable(scored_loader) or not callable(parent_cosines):
        raise AtomicRescueArtifactError(
            "active atomic rescue store lacks generation-bound parent loading"
        )

    one_query = getattr(store, "scored_chunk_for_query", None)
    parent_loader = _ParentLoader(one_query, parent_cosines, scored_loader)

    if atomic_skipped:
        return None, None, atomic_skipped

    if placement == "fused":

        def post_fusion_transform(
            query_vector: list[float], dense: list[ScoredChunk], ranked: list[ScoredChunk]
        ) -> list[ScoredChunk]:
            return insert_atomic_rescue_fused(
                artifact, query_vector, dense, ranked, parent_loader(query_vector, dense), hidden
            )

        return None, post_fusion_transform, ""

    def dense_transform(
        query_vector: list[float], dense: list[ScoredChunk]
    ) -> list[ScoredChunk]:
        return insert_atomic_rescue_dense(
            artifact,
            query_vector,
            dense,
            parent_loader(query_vector, dense),
            hidden,
        )
    return dense_transform, None, ""
