"""Whole-item Textual packing with an optional bounded Voyage admission order."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from typing import Protocol

from recall.rerank import voyage_admission_order
from recall_aml.models import SearchItem
from recall_aml.search_deadline import bounded_call, stage_budget

MODEL = "rerank-3-lite"
EVIDENCE_TOKENS = 8_000
PROVIDER_SECONDS = 1.25
log = logging.getLogger(__name__)


class Ranker(Protocol):
    def __call__(self, query: str, documents: list[str]) -> list[tuple[int, float]]: ...


def evidence_body(rendered: Sequence[str]) -> str:
    """The token cap covers the same newline-delimited evidence bullets as the experiment."""
    return "\n".join(f"- {text.strip()}" for text in rendered)


class TextualCompactor:
    def __init__(self, ranker: Ranker, *, count_tokens: Callable[[str], int]) -> None:
        self._ranker = ranker
        self._count_tokens = count_tokens

    @classmethod
    def from_voyage(cls, api_key: str | None) -> TextualCompactor:
        from recall._voyage_http import Client
        from tiktoken import get_encoding

        encoding = get_encoding("o200k_base")
        client = Client(api_key=api_key, timeout=PROVIDER_SECONDS, connection_retries=0)

        def rank(query: str, documents: list[str]) -> list[tuple[int, float]]:
            result = client.rerank(
                query, documents, model=MODEL, top_k=len(documents), truncation=False
            )
            return [(row.index, row.relevance_score) for row in result.results]

        return cls(rank, count_tokens=lambda body: len(encoding.encode_ordinary(body)))

    def pack(
        self, query: str, items: list[SearchItem], *, top_k: int, allow_rerank: bool
    ) -> list[SearchItem]:
        if top_k <= 0:
            return []
        # A mixed response keeps the original multimodal contract.
        if any(not isinstance(item.content, str) for item in items):
            return items[:top_k]
        rendered: list[str] = []
        unique: list[SearchItem] = []
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                continue
            seen.add(item.id)
            assert isinstance(item.content, str)
            unique.append(item)
            rendered.append(item.content)
        order: Sequence[int] = range(len(unique))
        wait = stage_budget(PROVIDER_SECONDS)
        if allow_rerank and len(unique) > 1 and wait is not None and wait > 0:
            try:
                # The Voyage document contains only the item text this request can serve.
                results = bounded_call(lambda: self._ranker(query, rendered), wait)
                order = voyage_admission_order(results, len(unique))
                log.info("textual_rerank_completed", extra={"candidate_count": len(unique)})
            except Exception as exc:  # BROAD-CATCH: original rank is the complete packing fallback
                log.warning("textual_rerank_fallback", extra={"error_class": type(exc).__name__})

        kept: list[int] = []
        for index in order:
            trial = sorted([*kept, index])
            if self._count_tokens(evidence_body([rendered[pos] for pos in trial])) <= EVIDENCE_TOKENS:
                kept = trial
                if len(kept) == top_k:
                    break
        return [unique[index] for index in kept]
