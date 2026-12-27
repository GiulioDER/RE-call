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
#: A whole token that says when, not what: an ordinal, an am or pm time (or its minutes: "10:30am"
#: splits into "10" and "30am"), a 24 hour time written like `14h30`, a UTC hour (`12Z`), a
#: decade. A plain number is never checked, and these are numbers with their unit attached. "h" and
#: the decade's "s" are lowercase only, because the capitals write names (`1H27`, `2080S`). `24h` can
#: be a name or a duration and `1030am` is a rare spelling, so both are checked. A name with a shape
#: accepted here or by `_TIMESTAMP` is still skipped: `45th` or `45TH`, `12Z`, `2080s`, `1h27`,
#: `14h`, `2.30h`.
_DATE_WORD = re.compile(
    r"\d+(?i:st|nd|rd|th)|[0-5]?\d(?i:am|pm)|(?:[01]?\d|2[0-3])h[0-5]\d"
    r"|(?:[01]\d|2[0-3])[Zz]|(?:1[1-9]|2[01])?\d0s"
)
_HOUR = r"(?:[01]\d|2[0-3]|24(?=:00))"
_DAY = r"(?:0[1-9]|[12]\d|3[01])"
_MINUTES = r":[0-5]\d(?::(?:[0-5]\d|60)(?:[.,]\d{1,9})?)?"
#: A time written across several tokens, removed before the text is split, so that `16T12`, `123Z`
#: or `10a` on its own is still checked as a name. Six forms: a date with a time, a day with a time,
#: a time with its "Z", the compact date with a time, an hour with a lowercase "h", an hour with a
#: dotted "a.m." or "p.m.". In the last two, minutes are optional, seconds follow a colon, and the
#: time does not begin inside a dotted number or another time (`v3.14h`, `24:05h`). Each form starts
#: and ends where a token does. An offset is left behind, being plain numbers. In the first three
#: forms 24:00 is ISO 8601's end of day; no other form takes hour 24 (`20270105T2400` is checked).
#: Second 60 is a leap second in the forms with a "T" or a "Z". After a "T", an hour without minutes
#: is recognised only when a full date written with hyphens precedes it, and the digits bounded by
#: value are the ASCII ones. The compact form has no separators to tell it from a serial number, so
#: its year is bounded too.
_TIMESTAMP = re.compile(
    rf"(?<![^\W_])(?:\d{{4}}-(?:0[1-9]|1[0-2])-{_DAY}T{_HOUR}(?:{_MINUTES})?Z?"
    rf"|(?<!\d{{4}}-\d\d-){_DAY}T{_HOUR}{_MINUTES}Z?"
    rf"|(?:{_HOUR}|\d){_MINUTES}Z"
    rf"|(?:19|20)\d\d(?:0[1-9]|1[0-2]){_DAY}T{_HOUR}[0-5]\d(?:(?:[0-5]\d|60)(?:[.,]\d{{1,9}})?)?Z?"
    r"|(?<!\d[:.])(?:(?:[01]?\d|2[0-3])(?:[:.][0-5]\d(?::[0-5]\d)?)?(?-i:h)"
    r"|(?:0?[1-9]|1[0-2])(?:[:.][0-5]\d(?::[0-5]\d)?)?[ap]\.m\.))(?![^\W_])",
    re.IGNORECASE,
)

GATE_ENV = "RECALL_UNKNOWN_TERM_GATE"


def entity_like_tokens(text: str) -> list[str]:
    """The query's tokens that name something, in first-seen order, without repeats."""
    seen: dict[str, None] = {}
    for token in _TOKEN.findall(_TIMESTAMP.sub(" ", text)):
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
