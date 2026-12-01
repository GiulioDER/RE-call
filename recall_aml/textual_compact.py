"""Whole-item Textual packing with an optional bounded Voyage admission order."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from typing import Protocol

from recall.rerank import (
    EVIDENCE_TOKEN_CAP,
    VOYAGE_ADMISSION_SECONDS,
    voyage_admission_client,
    voyage_admission_order,
    voyage_admission_scores,
)
from recall_aml.models import SearchItem
from recall_aml.search_deadline import bounded_call, stage_budget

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
        from tiktoken import get_encoding

        encoding = get_encoding("o200k_base")
        client = voyage_admission_client(api_key)

        def rank(query: str, documents: list[str]) -> list[tuple[int, float]]:
            return voyage_admission_scores(client, query, documents)[0]

        return cls(rank, count_tokens=lambda body: len(encoding.encode_ordinary(body)))

    def pack(
        self, query: str, items: list[SearchItem], *, top_k: int, allow_rerank: bool
    ) -> list[SearchItem]:
        """Admit whole text items under the evidence token cap, in retrieval order.

        Items repeating an earlier id are dropped. A response holding any non-text item is
        returned as ``items[:top_k]`` without the cap, keeping the multimodal contract; the
        service sends only text queries here. With ``allow_rerank`` and time left, Voyage orders
        admission; any provider failure or invalid ranking falls back to original rank. Each item
        is counted once and admitted while the running estimate fits; the chosen body is then
        counted exactly, and the lowest priority item is dropped until it fits.
        """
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
        wait = stage_budget(VOYAGE_ADMISSION_SECONDS)
        if allow_rerank and len(unique) > 1 and wait is not None and wait > 0:
            try:
                # The Voyage document contains only the item text this request can serve.
                results = bounded_call(lambda: self._ranker(query, rendered), wait)
                order = voyage_admission_order(results, len(unique))
                log.info("textual_rerank_completed", extra={"candidate_count": len(unique)})
            # Original rank is the complete packing fallback.
            except Exception as exc:  # BROAD-CATCH: fail-open
                log.warning("textual_rerank_fallback", extra={"error_class": type(exc).__name__})

        kept: list[int] = []
        estimate = 0
        for index in order:
            # One newline joins each further bullet to the body.
            cost = self._count_tokens(evidence_body([rendered[index]])) + (1 if kept else 0)
            if estimate + cost <= EVIDENCE_TOKEN_CAP:
                kept.append(index)
                estimate += cost
                if len(kept) == top_k:
                    break
        while kept and self._count_tokens(
            evidence_body([rendered[pos] for pos in sorted(kept)])
        ) > EVIDENCE_TOKEN_CAP:
            kept.pop()
        return [unique[index] for index in sorted(kept)]
