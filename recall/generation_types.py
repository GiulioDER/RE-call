"""Generation lifecycle errors and records, and the id and corpus fingerprint helpers that
`recall.generations` and `recall.generation_retention` both use.

A leaf, so code that only needs to catch `NoActiveGeneration` or read a `GenerationRecord`
does not load the build pipeline (extraction, embedding, manifests). `recall.generations`
re-exports every name.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from recall.errors import RecallError
from recall.lineage import GenerationState, IndexManifestV1, canonical_sha256


class GenerationError(RuntimeError, RecallError):
    """A generation lifecycle invariant was violated."""


class GenerationNotFound(GenerationError):
    pass


class InvalidGenerationTransition(GenerationError):
    pass


class _StepPrecondition(InvalidGenerationTransition):
    """A build or validate called on a generation in the wrong state.

    It says nothing about the generation, only about the call, so it must not fail the
    generation. It used to: `validate` on a generation another process was still building moved
    that build to `failed`, and the build then died at `_mark_validating` with its embedding spend
    lost; `build` on a VALIDATING generation discarded the finished build (CCA STAKES-001).
    """


def _failure(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2000]


class UnsafePromotion(GenerationError):
    pass


class ConcurrentIngest(GenerationError):
    """Another upload holds this tenant's bounded ingest lock."""


class NoActiveGeneration(GenerationError):
    pass


@dataclass(frozen=True)
class GenerationRecord:
    tenant_id: str
    generation_id: str
    state: GenerationState
    pipeline_fingerprint: str
    corpus_fingerprint: str
    manifest_digest: str
    corpus_version: str
    parent_generation_id: str | None
    failure_reason: str | None
    created_at: datetime
    activated_at: datetime | None
    retired_at: datetime | None


@dataclass(frozen=True)
class BuildStats:
    generation_id: str
    objects: int
    chunks: int
    reused_objects: int
    reused_chunks: int
    tombstoned_objects: int
    empty_objects: int


@dataclass(frozen=True)
class ValidationResult:
    generation_id: str
    sources: int
    chunks: int
    state: GenerationState


@dataclass(frozen=True)
class ErasureResult:
    source_uri: str
    generations: tuple[str, ...]
    chunks_removed: int
    event_id: str


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _effective_corpus_fingerprint(
    manifest: IndexManifestV1, tombstoned_sources: set[str]
) -> str:
    excluded = sorted({entry.uri for entry in manifest.objects} & tombstoned_sources)
    if not excluded:
        return manifest.corpus_fingerprint
    return canonical_sha256(
        {
            "manifest_corpus_fingerprint": manifest.corpus_fingerprint,
            "excluded_sources": excluded,
        }
    )
