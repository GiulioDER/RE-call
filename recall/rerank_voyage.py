from __future__ import annotations

import math
import os
import threading
from typing import TYPE_CHECKING, Any

from recall.types import ScoredChunk

if TYPE_CHECKING:
    from recall._voyage_http import Client


#: Voyage's cross-encoder. Named here rather than inlined so the wizard, the docs and
#: `reranker_from_name` cannot drift apart on which model "voyage" means.
DEFAULT_VOYAGE_RERANK_MODEL = "rerank-2.5"


def voyage_admission_order(results: list[tuple[int, float]], size: int) -> list[int]:
    """Accept only a complete finite ranking and break score ties by original rank."""
    if len(results) != size or any(
        type(index) is not int
        or not 0 <= index < size
        or isinstance(score, bool)
        or not math.isfinite(score)
        for index, score in results
    ) or len({index for index, _ in results}) != size:
        raise ValueError("invalid Voyage rerank permutation")
    return [index for index, _ in sorted(results, key=lambda item: (-item[1], item[0]))]


#: The Textual admission stage of the MCP path and the hosted C10 variant (settled 2026-12-01).
#: One definition, so the two paths cannot drift onto different models, caps or waits.
VOYAGE_ADMISSION_MODEL = "rerank-3-lite"
EVIDENCE_TOKEN_CAP = 8_000
VOYAGE_ADMISSION_SECONDS = 1.25


def voyage_admission_client(api_key: str | None) -> Client:
    """A Voyage client bounded by the admission wait, with no connection retries."""
    from recall._voyage_http import Client

    return Client(api_key=api_key, timeout=VOYAGE_ADMISSION_SECONDS, connection_retries=0)


def voyage_admission_scores(
    client: Client, query: str, documents: list[str]
) -> tuple[list[tuple[int, float]], int]:
    """Score every document once, untruncated; returns (index, score) pairs and usage tokens."""
    result = client.rerank(
        query, documents, model=VOYAGE_ADMISSION_MODEL, top_k=len(documents), truncation=False,
    )
    return [(row.index, row.relevance_score) for row in result.results], result.total_tokens


class VoyageReranker:
    """Reorder hits by Voyage cross-encoder relevance. Reorders, never rescores."""

    def __init__(
        self,
        model: str = DEFAULT_VOYAGE_RERANK_MODEL,
        api_key: str | None = None,
        top_k: int | None = None,
        max_document_chars: int | None = None,
        client: Any | None = None,
        timeout: float | None = None,
    ) -> None:
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive when set")
        self._timeout = timeout
        self.model = model
        self.top_k = top_k
        if max_document_chars is not None and max_document_chars < 1:
            raise ValueError("max_document_chars must be positive when set")
        self.max_document_chars = max_document_chars
        self._client = client
        self._client_lock = threading.Lock()
        self._api_key = api_key or os.environ.get("VOYAGE_API_KEY")
        if self._client is None and not self._api_key:
            raise RuntimeError("VoyageReranker needs VOYAGE_API_KEY (env) or an explicit api_key")

    def _voyage_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                from recall.embedding_registry import _voyage_timeout
                from recall.embeddings import _voyage_client_class

                # RE-call's HTTP client rather than the SDK, whose import pulls in `torch`. The
                # timeout is stated because the SDK defaulted to none; a caller that reranks
                # inline on a request path passes its own, shorter than the embedding default.
                client_class = _voyage_client_class("VoyageReranker")
                self._client = client_class(
                    api_key=self._api_key,
                    timeout=self._timeout or _voyage_timeout(os.environ),
                )
            return self._client

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if not hits:
            return hits
        limit = self.top_k if self.top_k is not None else len(hits)
        documents = [
            h.chunk.text[: self.max_document_chars] if self.max_document_chars else h.chunk.text
            for h in hits
        ]
        result = self._voyage_client().rerank(query, documents, model=self.model, top_k=limit)
        return [hits[item.index] for item in result.results]

    def on_host(self) -> None:
        """Nothing: every call sends the query and the passages to Voyage."""
        return None
