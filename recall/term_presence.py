"""Check whether named terms occur in an allowed corpus vocabulary."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from recall.source_scope import Scope
from recall.support_model import UnknownTermGate


#: A run of letters and digits, the way a person writes an identifier; split on everything else so
#: "A-320" yields "A" and "320", which the length floor then drops or keeps on their own.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_MIN_LENGTH = 3
#: A whole token that says when, not what: an ordinal, a clock time, a decade, or a piece of an ISO
#: timestamp. A plain number is never checked, and these are numbers with their unit attached.
_DATE_WORD = re.compile(
    r"\d+(?:st|nd|rd|th)|\d{1,2}(?:am|pm)|\d{1,2}h\d{2}|(?:\d{2})?\d0s|\d{2}T\d{2}|\d{2}Z",
    re.IGNORECASE,
)

GATE_ENV = "RECALL_UNKNOWN_TERM_GATE"


def entity_like_tokens(text: str) -> list[str]:
    """The query's tokens that name something, in first-seen order, without repeats."""
    seen: dict[str, None] = {}
    for token in _TOKEN.findall(text):
        if len(token) < _MIN_LENGTH or _DATE_WORD.fullmatch(token):
            continue
        has_letter = any(c.isalpha() for c in token)
        has_digit = any(c.isdigit() for c in token)
        letters = [c for c in token if c.isalpha()]
        capitals = len(letters) >= 2 and all(c.isupper() for c in letters)
        inner_capital = any(c.isupper() for c in token[1:])
        if (has_letter and has_digit) or capitals or inner_capital:
            seen.setdefault(token, None)
    return list(seen)


@dataclass(frozen=True)
class UnknownTermCheck:
    """What the gate found. ``status`` is ``checked``, ``unavailable`` or ``disabled``."""

    status: UnknownTermGate
    unknown: tuple[str, ...] = ()


def gate_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(GATE_ENV, "1").strip().lower() not in {"0", "false", "no", "off"}


def check_unknown_terms(
    store: Any, query: str, env: Mapping[str, str] | None = None, *, scope: Scope | None = None
) -> UnknownTermCheck:
    """Check the global vocabulary only for an unrestricted request.

    A constrained request cannot safely consult that vocabulary: even its membership bits
    disclose denied sources. Until stores support scoped vocabulary, report unavailable.
    """
    if not gate_enabled(env):
        return UnknownTermCheck("disabled")
    if scope is not None and scope != Scope():
        return UnknownTermCheck("unavailable")
    lookup = getattr(store, "unknown_terms", None)
    if not callable(lookup):
        return UnknownTermCheck("unavailable")
    tokens = entity_like_tokens(query)
    if not tokens:
        return UnknownTermCheck("checked")
    return UnknownTermCheck("checked", tuple(lookup(tokens)))


def unknown_term_reason(unknown: tuple[str, ...]) -> str:
    names = ", ".join(repr(t) for t in unknown)
    return (
        f"the question names {names}, which this memory has never contained, so no retrieved "
        f"memory can be about it (unknown term)"
    )
