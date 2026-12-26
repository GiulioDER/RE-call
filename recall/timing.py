"""Embedding and ranking adapters that preserve their wrapped runtime interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from recall.embedding_core import Embedder, EmbeddingProfile, embed_passages, embed_query
from recall.security_policy import on_host_part
from recall.timing_stats import TimingStats as TimingStats
from recall.timing_stats import timed_call as timed_call
from recall.types import ScoredChunk

if TYPE_CHECKING:
    from recall.rerank import Reranker


class TimedEmbedder:
    """Embedder wrapper that records ``embed`` latency without changing the interface.

    Additive by construction: it satisfies the Embedder protocol (``dim``/``name``/``embed``), so
    it drops in wherever an embedder is expected and the timing is read off ``.stats`` afterward.
    """

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.stats = TimingStats()
        self.last_query_vector: list[float] | None = None

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def profile(self) -> EmbeddingProfile | None:
        profile = getattr(self._inner, "profile", None)
        return profile if isinstance(profile, EmbeddingProfile) else None

    @property
    def observed_artifact(self) -> str | None:
        """The inner embedder's loaded artifact, which its legacy fingerprint is derived from."""
        observed = getattr(self._inner, "observed_artifact", None)
        return observed if isinstance(observed, str) else None

    @property
    def asks_with_image(self) -> bool:
        return getattr(self._inner, "asks_with_image", False) is True

    def embed(self, texts: list[str]) -> list[list[float]]:
        return timed_call(self.stats, lambda: self._inner.embed(texts))

    def embed_query(self, text: str) -> list[float]:
        vector = timed_call(self.stats, lambda: embed_query(self._inner, text))
        self.last_query_vector = vector
        return vector

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return timed_call(self.stats, lambda: embed_passages(self._inner, texts))


class TimedReranker:
    """Reranker wrapper that records ``rerank`` latency without changing the interface."""

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self.stats = TimingStats()

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        return timed_call(self.stats, lambda: self._inner.rerank(query, hits))

    def on_host(self) -> Reranker | None:
        """The inner re-ranker's on-host part, timed into these same `stats`; None without one."""
        inner = on_host_part(self._inner)
        if inner is self._inner:
            return self
        if inner is None:
            return None
        timed = TimedReranker(inner)
        timed.stats = self.stats
        return timed
