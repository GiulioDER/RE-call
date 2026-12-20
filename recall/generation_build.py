"""Compatibility imports for the shared generation build workflow."""

from recall.application.generation_build import (
    BuildRequest as BuildRequest,
    ChunkerKind as ChunkerKind,
    __all__ as __all__,
    build_generation as build_generation,
    build_provenance as build_provenance,
    chunker_for as chunker_for,
    embedder_identity as embedder_identity,
    pipeline_for as pipeline_for,
    pipeline_identity as pipeline_identity,
)
