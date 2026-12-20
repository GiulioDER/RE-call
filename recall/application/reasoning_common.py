"""Shared pure helpers for MCP reasoning contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar

from recall.reasoning import GenerationSelection
from recall.trust import decision_state_for, is_trusted
from recall.types import TrustedHit, TrustedResult

if TYPE_CHECKING:
    from recall.store import PgVectorStore

_Arguments = ParamSpec("_Arguments")
_Response = TypeVar("_Response")

_HIT_TEXT_MAX_CHARS = 2_000
_TRUSTED_EVIDENCE_MAX_HITS = 5
_GRAPH_ANCHORS_MAX = 8


@contextmanager
def _one_snapshot(store: PgVectorStore) -> Iterator[None]:
    """Pin every read inside the block to the generation the store serves when it opens.

    Each retrieval pins only its own snapshot, so a promotion between the generation the call
    reads first and a later retrieval would otherwise split the call across two generations.
    """
    snapshot = getattr(store, "snapshot", None)
    with snapshot() if callable(snapshot) else nullcontext():
        yield


def _in_one_snapshot(
    run: Callable[Concatenate[PgVectorStore, _Arguments], _Response],
) -> Callable[Concatenate[PgVectorStore, _Arguments], _Response]:
    """Run every read of one call inside `_one_snapshot`."""

    @wraps(run)
    def pinned(
        store: PgVectorStore, *args: _Arguments.args, **kwargs: _Arguments.kwargs
    ) -> _Response:
        with _one_snapshot(store):
            return run(store, *args, **kwargs)

    return pinned


def _reasoning_generation(store: PgVectorStore) -> GenerationSelection:
    binding = getattr(store, "generation_binding", None)
    if callable(binding):
        payload = binding()
        # `.get` for the fingerprints, as every other binding reader does: a lite store names no
        # pipeline until a calibration has recorded its embedder.
        pipeline = payload.get("pipeline_fingerprint")
        corpus = payload.get("corpus_fingerprint")
        return GenerationSelection(
            generation_id=str(payload["generation_id"]),
            pipeline_fingerprint=str(pipeline) if pipeline else None,
            corpus_fingerprint=str(corpus) if corpus else None,
        )
    generation_id = str(getattr(store, "generation_id", "legacy"))
    return GenerationSelection(generation_id=generation_id if generation_id != "legacy" else None)


def _with_store_identity(
    result: TrustedResult, store: PgVectorStore, generation: GenerationSelection
) -> TrustedResult:
    return replace(
        result,
        tenant_id=result.tenant_id or store.tenant,
        generation_id=result.generation_id or generation.generation_id,
    )


def _query_construction_generation(generation: GenerationSelection) -> dict[str, object]:
    return {
        "generation_id": generation.generation_id,
        "pipeline_fingerprint": generation.pipeline_fingerprint,
        "corpus_fingerprint": generation.corpus_fingerprint,
    }


def _query_construction_hit(trusted_hit: TrustedHit) -> dict[str, object]:
    chunk = trusted_hit.chunk
    return {
        "chunk_id": chunk.id,
        "source": chunk.source,
        "text": chunk.text[:_HIT_TEXT_MAX_CHARS],
        "score": trusted_hit.cosine,
        "confidence": trusted_hit.confidence,
        "verdict": trusted_hit.verdict,
        "ordinal": trusted_hit.provenance.ord,
    }


def _query_construction_retrieval(result: TrustedResult) -> dict[str, object]:
    return {
        "query": result.query,
        "decision_state": result.decision_state
        or decision_state_for(result.hits, gap_warning=result.gap_warning),
        "abstained": result.abstained,
        "reason": result.reason,
        "gap_warning": result.gap_warning,
        "trust_state": result.trust_state,
        "calibration_status": result.calibration_status,
        "tenant_id": result.tenant_id,
        "generation_id": result.generation_id,
        "pipeline_fingerprint": result.pipeline_fingerprint,
        "corpus_fingerprint": result.corpus_fingerprint,
        "hits": [_query_construction_hit(hit) for hit in result.hits],
    }


def _query_construction_evidence(result: TrustedResult) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {
            "chunk_id": hit.chunk.id,
            "source": hit.chunk.source,
            "text": hit.chunk.text,
            "verdict": hit.verdict,
        }
        for hit in result.hits[:_TRUSTED_EVIDENCE_MAX_HITS]
        if is_trusted(hit)
    )


def _query_construction_anchors(result: TrustedResult) -> tuple[str, ...]:
    """Expose only bounded corpus identifiers as graph anchors, never generated text."""
    anchors: list[str] = []
    for hit in result.hits:
        if not is_trusted(hit):
            continue
        for value in (hit.chunk.source, hit.chunk.id):
            if value and value not in anchors:
                anchors.append(value)
            if len(anchors) >= _GRAPH_ANCHORS_MAX:
                return tuple(anchors)
    return tuple(anchors)


def _same_generation(expected: GenerationSelection, result: TrustedResult) -> None:
    checks = (
        ("generation_id", expected.generation_id, result.generation_id),
        ("pipeline_fingerprint", expected.pipeline_fingerprint, result.pipeline_fingerprint),
        ("corpus_fingerprint", expected.corpus_fingerprint, result.corpus_fingerprint),
    )
    for name, requested, actual in checks:
        if requested is not None and actual != requested:
            raise ValueError(f"retrieval {name} does not match the construction generation")
