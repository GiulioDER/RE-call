"""Render MCP responses with optional display translation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from recall.translation import (
    NullTranslationProvider as NullTranslationProvider,
    TranslateJsProvider as TranslateJsProvider,
    TranslationError as TranslationError,
    TranslationProvider as TranslationProvider,
    normalize_locale as normalize_locale,
    provider_from_env as provider_from_env,
    translate_for_display as translate_for_display,
)
from recall_mcp.compat import serving_json

if TYPE_CHECKING:
    from recall.application.models import EvidenceResult, SearchResult


def _localization_metadata(
    locale: str, provider: TranslationProvider, translated: bool, warning: str | None
) -> dict[str, object]:
    return {
        "locale": locale,
        "provider": provider.name,
        "translated": translated,
        "fallback": not translated,
        "warning": warning,
        "canonical_unchanged": True,
    }


def render_search_response(
    result: SearchResult, locale: str | None, provider: TranslationProvider
) -> str:
    """Render canonical search JSON, optionally adding localized display values."""

    normalized = normalize_locale(locale)
    if normalized is None:
        return serving_json(result)
    texts = [hit.text for hit in result.hits]
    if result.advice:
        texts.append(result.advice)
    values, translated, warning = translate_for_display(texts, normalized, provider)
    hit_count = len(result.hits)
    payload = json.loads(result.model_dump_json(indent=2))
    payload["localized"] = {
        **_localization_metadata(normalized, provider, translated, warning),
        "hits": [
            {"chunk_id": hit.chunk_id, "text": value}
            for hit, value in zip(result.hits, values[:hit_count], strict=True)
        ],
        "advice": values[-1] if result.advice else None,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_evidence_response(
    result: EvidenceResult, locale: str | None, provider: TranslationProvider
) -> str:
    """Render canonical evidence JSON plus localized display text.

    The exact ``system_prompt`` and ``user_message`` stay canonical.  They contain citation
    identifiers and data boundaries that must not be rewritten by a presentation provider.
    """

    normalized = normalize_locale(locale)
    if normalized is None:
        return serving_json(result)
    texts = [item.text for item in result.items]
    if result.advice:
        texts.append(result.advice)
    values, translated, warning = translate_for_display(texts, normalized, provider)
    item_count = len(result.items)
    payload = json.loads(result.model_dump_json(indent=2))
    payload["localized"] = {
        **_localization_metadata(normalized, provider, translated, warning),
        "items": [
            {"chunk_id": item.chunk_id, "text": value}
            for item, value in zip(result.items, values[:item_count], strict=True)
        ],
        "advice": values[-1] if result.advice else None,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
