from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from recall.types import ScoredChunk


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]: ...


class NoOpReranker:
    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        return hits


COREB_CODE_RERANKER_MODEL = "hq-bench/coreb-code-reranker"
COREB_CODE_RERANKER_REVISION = "24d2ad50bb4a53149cfd3c42c0e966e954cdbcf1"


def _set_inference_threads(inference_threads: int | None) -> None:
    """Cap torch's intra-op threads for a local reranker; None leaves torch's own default."""
    if inference_threads is None:
        return
    if inference_threads < 1:
        raise ValueError("inference_threads must be positive")
    try:
        import torch

        torch.set_num_threads(inference_threads)
    except ImportError:  # pragma: no cover (torch arrives with the rerank extra)
        pass


def _refuse_shadowing_path(model: str, loading: str) -> None:
    """Refuse a local path named like a pinned hub model, which the loader would read instead."""
    if Path(model).exists():
        raise ValueError(
            f"a local path named {model!r} would shadow the pinned hub revision; "
            f"move or rename that path before loading {loading}"
        )
