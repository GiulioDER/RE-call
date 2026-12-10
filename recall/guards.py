from __future__ import annotations

from datetime import datetime, timedelta
from math import isfinite

from recall.types import StalenessReport

#: Default cosine-similarity floor: if every candidate scores below this, the corpus is
#: treated as lacking a relevant answer. Single source of truth for the gap heuristic.
DEFAULT_GAP_THRESHOLD = 0.50


def gap_warning(scores: list[float], threshold: float = DEFAULT_GAP_THRESHOLD) -> bool:
    """True when the corpus probably lacks a relevant answer.

    A finite candidate similarity must reach the finite threshold
    (default 0.50 cosine) to clear the warning.
    """
    return not isfinite(threshold) or not any(isfinite(score) and score >= threshold for score in scores)


def staleness(
    newest_indexed_at: datetime | None,
    now: datetime,
    max_age: timedelta,
) -> StalenessReport:
    """Report whether the most recent indexing is older than `max_age`.

    For aware timestamps, age is elapsed time across clock offset changes.
    """
    if newest_indexed_at is None:
        return StalenessReport(stale=True, newest_indexed_at=None, age=None, max_age=max_age)
    age = now - newest_indexed_at
    if now.tzinfo is newest_indexed_at.tzinfo:
        now_offset = now.utcoffset()
        indexed_offset = newest_indexed_at.utcoffset()
        if now_offset is not None and indexed_offset is not None:
            age += indexed_offset - now_offset
    return StalenessReport(
        stale=age > max_age,
        newest_indexed_at=newest_indexed_at,
        age=age,
        max_age=max_age,
    )
