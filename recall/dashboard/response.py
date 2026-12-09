"""The response value every dashboard page returns, the escape every page writes through, and the
evidence excerpt and highlight the review and health pages write with.

Split out of `recall.dashboard.server` as a pure move, so the page mixins can import them without
importing the server.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: tuple[tuple[str, str], ...] = ()


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


EXCERPT_CHARS = 600


def excerpt(text: str, evidence: str) -> str:
    """The lines around the quote, escaped and marked, so the evidence is on screen without scrolling.

    Whole lines, at most about EXCERPT_CHARS either side; an ellipsis line marks what was cut. Falls
    back to the opening of the memo when the quote is not found.
    """
    words = evidence.split()
    match = re.search(r"\s+".join(re.escape(word) for word in words), text) if words else None
    newline = "\n"
    if match is None:
        cut = len(text) > EXCERPT_CHARS * 2
        return _e(text[: EXCERPT_CHARS * 2]) + (newline + "…" if cut else "")
    start = text.rfind(newline, 0, max(0, match.start() - EXCERPT_CHARS)) + 1
    end = text.find(newline, min(len(text), match.end() + EXCERPT_CHARS))
    end = len(text) if end == -1 else end
    window = text[start:end]
    head = "…" + newline if start > 0 else ""
    tail = newline + "…" if end < len(text) else ""
    return head + highlight(window, evidence) + tail


def highlight(text: str, evidence: str) -> str:
    """`text` escaped, with the first whitespace-insensitive match of `evidence` wrapped in <mark>."""
    words = evidence.split()
    if not words:
        return _e(text)
    match = re.search(r"\s+".join(re.escape(word) for word in words), text)
    if match is None:
        return _e(text)
    return _e(text[: match.start()]) + "<mark>" + _e(match.group(0)) + "</mark>" + _e(text[match.end() :])
