"""The real dates behind "yesterday" and "two months ago", worked out from the day a memo was said.

A memo that states when its words were said (`said_at` in its front matter) can have its relative
date phrases dated when it is read. `find_relative_dates` does the work, `served_dates` gives the
`dates` field of a search hit, and the text itself is never changed. A phrase that could mean more
than one date, or that is not about the memo's own day, is left alone: no date is better than a
wrong one. The phrases are English.

`valid_from` is not used in place of `said_at`: it says when a claim starts to hold.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from calendar import monthrange
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta

from recall._env import strict_bool
from recall.frontmatter import SAID_AT_KEY as SAID_AT_KEY, parse_bound
from recall.types import metadata_ordinal

_log = logging.getLogger(__name__)

RELATIVE_DATES_ENV = "RECALL_RELATIVE_DATES"
NOTE = (
    "RE-call worked these dates out from `said_at`, the day the memory says it was written or "
    "spoken. They are not part of the stored text."
)

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
)
_COUNTS = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_WEEKDAY = "|".join(_WEEKDAYS)
_MONTH = "|".join(_MONTHS) + "|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
_FLAGS = re.IGNORECASE | re.ASCII

#: Case is folded for ASCII letters only, so every match is a key of the tables above.
_PHRASE = re.compile(
    r"\b(?:(?P<before>(?:the\s)?day\sbefore\syesterday)"
    r"|(?P<after>(?:the\s)?day\safter\stomorrow)"
    r"|(?P<back>yesterday|last\snight)"
    r"|(?P<ahead>tomorrow)"
    rf"|last\s(?P<span>weekend|week|month|year|{_WEEKDAY})"
    rf"|(?P<count>\d{{1,2}}|{'|'.join(_COUNTS)})\s(?P<unit>day|week|month|year)s?\sago)\b",
    _FLAGS,
)

#: How much text on each side of a phrase decides whether it is dated.
_LOOK = 64
#: What may stand right before a phrase, and right after it. Anything else (a quote mark, `$`, `=`,
#: `/`, `(` of a call, a hyphen) makes it part of code, of a quotation or of a longer word.
_OPENS = re.compile(r"(?:^|\s|[\u2013\u2014]|(?:^|\s)\()\Z", re.ASCII)
_CLOSES = re.compile(
    r"\Z|\s(?!\s*(?:=|\[[=\u2248]\s))|[\u2013\u2014\u2026]|[.,;:!?)](?![\w=])|['\u2019]s\b(?!\s\[[=\u2248]\s)", re.ASCII
)
#: A shell option or an assignment, whose value the phrase would be.
_OPERAND_BEFORE = re.compile(r"(?:=|(?:^|\s)--?[a-z][\w-]*)\s*\Z", _FLAGS)
_SENTENCE_START = re.compile(r"(?:^|[.!?:\n\u2026]|[.!?][)\"'\u201d\u2019])\s*(?:[-*+#(\u2013\u2014]+\s*)?\Z")

#: The date itself stands beside the phrase, so there is nothing to add.
_DATE_AFTER = re.compile(
    rf"(?:\s(?:morning|afternoon|evening|night))?\s*[,(]?\s*(?:which\s(?:is|was)\s)?"
    rf"(?:(?:on\s)?(?:the\s)?\d{{1,2}}(?:st|nd|rd|th)?\s(?:of\s)?(?:{_MONTH})\b"
    rf"|(?:(?:in|on)\s)?(?:{_MONTH})\b|\d{{4}}\b|\d{{1,2}}[/.]\d{{1,2}}\b)",
    _FLAGS,
)
#: The same before it, as mail programs write it: `Tue, Feb 28, 3:04 PM (2 days ago)`.
_DATE_BEFORE = re.compile(rf"(?:\b(?:{_MONTH})\s\d{{1,2}}|\d{{4}}|\d:\d\d(?:[\s\u00a0\u202f]?[ap]m)?)\s\(\Z", _FLAGS)
#: The weekday the passage gives the day, as in "tomorrow [...] it's a Saturday".
_STATED_WEEKDAY = re.compile(
    rf"\b(?:it|which|that)(?:['\u2019]s|\sis|\swas|\swill\sbe)\s(?:on\s)?(?:a\s)?({_WEEKDAY})\b", _FLAGS
)
_OR_AFTER = re.compile(r"\sor\b", _FLAGS)
_UNCLEAR_BEFORE = {
    "back": re.compile(
        r"(?:\b(?:born|of|or|from|before|after|week|month|year|the|my|our|your|his|her|their|its|this|that|every)"
        r"|['\u2019]s|\b(?:like|feels?|felt|seems?|seemed|as\sif|as\sthough)\b[^.!?\n]{0,24})\s\Z", _FLAGS),
    "ahead": re.compile(
        r"\b(?:no|better|brighter|new|the|of|or|from|before|after|week|month|year|gone|like)\s\Z", _FLAGS),
    "span": re.compile(
        r"(?:\b(?:the|this|that|these|past|my|our|your|his|her|their|its|every|very|a|one|or"
        r"|will|would|can|could|may|might|must|should|not)|n['\u2019]t|['\u2019]s)\s\Z", _FLAGS),
    "unit": re.compile(
        r"(?:\b(?:over|under|than|least|most|within|almost|nearly|or|to|half|every|hundred(?:\sand)?|thousand"
        r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty)|\b(?:days?|weeks?|months?|years?)(?:\sand)?)\s\Z",
        _FLAGS),
}
_UNCLEAR_AFTER = {
    "span": re.compile(r"\s(?:of|and\sa\shalf)\b", _FLAGS),
    "unit": re.compile(rf"\s(?:today|yesterday|tomorrow|last|this|next|(?:on\s)?(?:{_WEEKDAY}))\b", _FLAGS),
}

_CODE_SPAN = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_QUOTED_LINE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_CURLY_QUOTED = re.compile("\u201c[^\u201d]*(?:\u201d|\\Z)|\\A[^\u201c]*\u201d")

#: Where another person's message starts without quote marks on its lines.
_OTHER_MESSAGE = re.compile(
    r"^[ \t]*(?:-{2,}[ \t]*(?:original|forwarded)[ \t]message\b"
    r"|begin[ \t]forwarded[ \t]message\b"
    r"|on\b[^\n]{4,160}\n?[^\n]{0,80}\bwrote:[ \t\r]*$"
    r"|from:[^\n]*\n(?:[a-z-]{2,12}:[^\n]*\n){0,4}(?:sent|date):)",
    _FLAGS | re.MULTILINE,
)


@dataclass(frozen=True)
class RelativeDate:
    """One phrase at `text[start:end]` and the day, or the first and last day, it names."""

    words: str
    start: int
    end: int
    first: date
    last: date
    approximate: bool = False


def relative_dates_enabled(env: Mapping[str, str]) -> bool:
    return strict_bool(env.get(RELATIVE_DATES_ENV), name=RELATIVE_DATES_ENV)


def said_day(value: str) -> date:
    """The day written in a `said_at` value, in the value's own offset; raises `ValueError`."""
    parse_bound(value, SAID_AT_KEY)
    day = parse_bound(re.split(r"[Tt ]", value.strip(), maxsplit=1)[0], SAID_AT_KEY).date()
    if not 1000 <= day.year < 9999:
        raise ValueError(f"bad {SAID_AT_KEY} date {value!r} (expected a year from 1000 to 9998)")
    return day


def admit_said_at(meta: Mapping[str, object], body: str, source: str) -> dict[str, object]:
    """`meta` with its `said_at` kept when it can date the whole of `body`, else dropped with a
    warning naming `source`. The warning quotes only the `said_at` value, escaped by `repr`."""
    admitted = dict(meta)
    if SAID_AT_KEY not in admitted:
        return admitted
    value = admitted[SAID_AT_KEY]
    if not isinstance(value, str):
        problem = "it is declared more than once"
    else:
        try:
            said_day(value)
        except ValueError as reason:
            problem = str(reason)
        else:
            if _OTHER_MESSAGE.search(body) is None:
                return admitted
            problem = "the memo holds another message, whose words were said on another day"
    _log.warning("%s: said_at ignored, relative dates are not worked out for it: %s", source, problem)
    del admitted[SAID_AT_KEY]
    return admitted


def find_relative_dates(text: str, said: date) -> tuple[RelativeDate, ...]:
    """The relative date phrases of `text` that name one date, or one range, when said on `said`."""
    excluded = _excluded_spans(text)
    starts = [start for start, _ in excluded]
    found = []
    for match in _PHRASE.finditer(text):
        index = bisect_right(starts, match.start()) - 1
        if index >= 0 and match.start() < excluded[index][1]:
            continue
        if not _is_plain_phrase(text, match):
            continue
        resolved = _resolve(match, said)
        if resolved is not None:
            first, last, approximate = resolved
            if first == last and not approximate and _another_weekday(text, match.end(), first):
                continue
            found.append(RelativeDate(match.group(), *match.span(), first, last, approximate))
    return tuple(found)


def served_dates(metadata: Mapping[str, object], text: str) -> dict[str, object] | None:
    """The `dates` field of a hit whose chunk holds `metadata` and `text`, or None for no field."""
    dated = _dated_chunk(metadata, text)
    if dated is None:
        return None
    said, found = dated
    return {"said_at": said.isoformat(), "note": NOTE, "phrases": [_served_phrase(item) for item in found]}


def dates_line(metadata: Mapping[str, object], text: str) -> str | None:
    """`served_dates` as one line for a terminal."""
    dated = _dated_chunk(metadata, text)
    if dated is None:
        return None
    said, found = dated
    listed = "; ".join(
        f"{' '.join(item.words.split())} = {'about ' if item.approximate else ''}{_days(item)}" for item in found
    )
    return f"{listed} (worked out from {SAID_AT_KEY} {said.isoformat()}, not in the text)"


def _dated_chunk(metadata: Mapping[str, object], text: str) -> tuple[date, tuple[RelativeDate, ...]] | None:
    value = metadata.get(SAID_AT_KEY)
    if not isinstance(value, str):
        return None
    try:
        said = said_day(value)
    except ValueError:
        return None
    # A chunk after the first can start inside a sentence, which may cut the words that change a
    # phrase's meaning ("the day before | yesterday").
    cut = metadata_ordinal(dict(metadata)) not in (None, 0) and text.lstrip()[:1].islower()
    found = tuple(
        item for item in find_relative_dates(text, said)
        if not (cut and not text[:item.start].strip())
    )
    return (said, found) if found else None


def with_brackets(text: str, said: date) -> str:
    """A copy of `text` with each date in brackets after its phrase: `yesterday [= 2023-05-09]`."""
    pieces = []
    position = 0
    for item in find_relative_dates(text, said):
        end = item.end + 2 * text.startswith(("'s", "\u2019s"), item.end)
        sign = "\u2248" if item.approximate else "="
        pieces.append(f"{text[position:end]} [{sign} {_days(item)}]")
        position = end
    return "".join([*pieces, text[position:]])


def _days(item: RelativeDate) -> str:
    return item.first.isoformat() + ("" if item.first == item.last else f" to {item.last.isoformat()}")


def _served_phrase(item: RelativeDate) -> dict[str, object]:
    phrase: dict[str, object] = {"words": item.words, "start": item.start, "end": item.end}
    if item.first == item.last:
        phrase["date"] = item.first.isoformat()
    else:
        phrase["first_day"], phrase["last_day"] = item.first.isoformat(), item.last.isoformat()
    if item.approximate:
        phrase["approximate"] = True
    return phrase


def _excluded_spans(text: str) -> list[tuple[int, int]]:
    """The code, quotations and quoted mail of `text`, as sorted spans that do not overlap."""
    if text.count("```") % 2:
        return [(0, len(text))]
    spans = [match.span() for match in _CODE_SPAN.finditer(text)]
    spans += [match.span() for match in _QUOTED_LINE.finditer(text)]
    spans += _quotations(text)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _quotations(text: str) -> Iterator[tuple[int, int]]:
    """The quoted parts of each paragraph, or the whole paragraph when its marks do not pair up."""
    start = 0
    for end in [*(match.start() for match in _BLANK_LINE.finditer(text)), len(text)]:
        paragraph = text[start:end]
        marks = [index for index, character in enumerate(paragraph) if character == '"']
        # A first mark right after a word closes a quotation that opened before this chunk.
        if len(marks) % 2 or (marks and marks[0] and paragraph[marks[0] - 1].isalnum()):
            yield start, end
        else:
            for opening, closing in zip(marks[::2], marks[1::2], strict=True):
                yield start + opening, start + closing
            for match in _CURLY_QUOTED.finditer(paragraph):
                yield start + match.start(), start + match.end()
        start = end


def _is_plain_phrase(text: str, match: re.Match[str]) -> bool:
    """Whether the words around the phrase leave it meaning one date in the memo's own sentence."""
    start, end = match.span()
    head = text[max(0, start - _LOOK):start]
    tail = text[end:end + _LOOK]
    kind = match.lastgroup or ""
    before = _UNCLEAR_BEFORE.get("back" if kind == "before" else "ahead" if kind == "after" else kind)
    after = _UNCLEAR_AFTER.get(kind)
    return bool(
        _OPENS.search(head)
        and _CLOSES.match(tail)
        and not _OPERAND_BEFORE.search(head)
        and not _OR_AFTER.match(tail)
        and not _DATE_AFTER.match(tail)
        and not _DATE_BEFORE.search(head)
        and not (before and before.search(head))
        and not (after and after.match(tail))
        and not _in_a_name(match.group(), head, tail)
    )


def _another_weekday(text: str, end: int, day: date) -> bool:
    """Whether the words after a phrase give its day another weekday, so `said_at` or the words are wrong."""
    stated = _STATED_WEEKDAY.search(text, end, end + 2 * _LOOK)
    return stated is not None and stated.group(1).lower() != _WEEKDAYS[day.weekday()]


def _in_a_name(words: str, head: str, tail: str) -> bool:
    """Whether capitals make the phrase a title or part of a name ("Last Week Tonight")."""
    first, *rest = words.split()
    if any(word[0].isupper() and word.lower() not in _WEEKDAYS for word in rest):
        return True
    if not first[0].isupper():
        return False
    if first.isupper() and len(first) > 1 or not _SENTENCE_START.search(head):
        return True
    following = re.match(r"\s([A-Z]\w+)", tail)
    return not rest and following is not None and following.group(1).lower() not in (*_WEEKDAYS, *_MONTHS)


def _resolve(match: re.Match[str], said: date) -> tuple[date, date, bool] | None:
    """The first and last day the phrase names, and whether they are approximate; None when people
    read the phrase two ways on that day of the week."""
    offsets = {"before": -2, "back": -1, "ahead": 1, "after": 2}
    if match.lastgroup in offsets:
        day = said + timedelta(days=offsets[match.lastgroup])
        return day, day, False
    if match["span"]:
        return _resolve_last(match["span"].lower(), said)
    count = int(match["count"]) if match["count"].isdigit() else _COUNTS[match["count"].lower()]
    unit = match["unit"].lower()
    if unit in ("day", "week"):
        day = said - timedelta(days=count * (7 if unit == "week" else 1))
        return day, day, unit == "week"
    return *(_month(said, count) if unit == "month" else _year(said, count)), True


def _resolve_last(span: str, said: date) -> tuple[date, date, bool] | None:
    monday = said - timedelta(days=said.weekday())
    if span == "month":
        return *_month(said, 1), False
    if span == "year":
        return *_year(said, 1), False
    if span == "week":
        # On a Sunday, a week that starts on Sunday and one that starts on Monday differ.
        return None if said.weekday() == 6 else (monday - timedelta(days=7), monday - timedelta(days=1), False)
    if span == "weekend":
        return monday - timedelta(days=2), monday - timedelta(days=1), False
    weekday = _WEEKDAYS.index(span)
    if weekday < said.weekday():
        return None
    day = monday - timedelta(days=7 - weekday)
    return day, day, False


def _month(said: date, back: int) -> tuple[date, date]:
    year, month = divmod(said.year * 12 + said.month - 1 - back, 12)
    return date(year, month + 1, 1), date(year, month + 1, monthrange(year, month + 1)[1])


def _year(said: date, back: int) -> tuple[date, date]:
    return date(said.year - back, 1, 1), date(said.year - back, 12, 31)
