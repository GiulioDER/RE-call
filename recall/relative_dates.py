"""The real dates behind "yesterday" and "two months ago", worked out from the day a memo was said.

A memo that states when its words were said (`said_at` in its front matter) can have its relative
date phrases dated when it is read. `find_relative_dates` does the work, `served_dates` gives the
`dates` field of a search hit, and the text itself is never changed. The phrases are English.

No date is better than a wrong one. So a phrase is dated only when nothing else in its sentence
speaks of time and nothing in its paragraph looks quoted or like code. The rule reads signs and not
grammar, and leaves many clear dates out on purpose.

`valid_from` is not used in place of `said_at`: it says when a claim starts to hold.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect, bisect_left
from calendar import monthrange
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from recall._env import strict_bool
from recall.frontmatter import SAID_AT_KEY as SAID_AT_KEY, parse_bound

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

#: The edges of a word. An underscore is one where it marks emphasis ("_Monday_"), not inside a name ("day_count").
_START = r"(?<![^\W_])(?<![^\W_]_)(?<![^\W_]__)"
_END = r"(?!_*[^\W_])"
#: Another sign of time in a sentence, which can move the phrase's date or name it already.
_TIME = re.compile(
    rf"{_START}(?:(?:{_WEEKDAY})s?|{_MONTH}|(?-i:Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)|today|tonight|yesterday|tomorrow"
    r"|ago|last|next|hours?|days?|weeks?|weekends?|fortnights?|months?|quarters?|years?|decades?"
    rf"|\d{{4}}|\d{{1,2}}(?:[/.:]\d{{1,2}}|st|nd|rd|th)){_END}",
    _FLAGS,
)
#: What else can change a count ("5 or 6 days ago", "about a year ago", "a year ago this spring").
_COUNT_CHANGED = re.compile(
    rf"\d|{_START}(?:{'|'.join(word for word in _COUNTS if word != 'a')}"
    r"|(?:twen|thir|fou?r|fif|six|seven|eigh|nine)(?:teen|ty)|(?:dozen|hundred|thousand|[a-z]*illion)s?"
    r"|half|couple|few|several|about|around|roughly|some|maybe|perhaps|almost|nearly"
    r"|over|under|exactly|within|between|than|least|most|every|spring|summer|autumn|fall|winter|christmas|easter)"
    rf"{_END}",
    _FLAGS,
)

#: The fence that opens a block of code, or the tag that opens a block of HTML that quotes. Without its end
#: a block runs to the end of the text.
_BLOCK = re.compile(r"(?P<fence>`{3,}|~{3,})|<(?P<tag>pre|code|blockquote|q)\b", re.IGNORECASE)
#: A line break, a fence, or a fence that only spaces, tabs and `>` part from the line break before it.
_FENCE_OR_LINE = re.compile(r"(?P<line>\n[ \t>]*)?(?P<fence>`{3,}|~{3,})|\n")
_BLANK_LINE = re.compile(r"\n[ \t\r]*\n")
#: A line indented by four columns counts as code at the start of a paragraph, after a `|` in its
#: paragraph, and under a line that may not be prose: one without a letter, `#` or `[`, one with a
#: heading's `#` or a link definition's `[...]:` before its first letter, or one with `<` or `>`. So does
#: text after a list marker and five spaces, or a tab and another blank. This leaves out some prose on
#: purpose, and does not see a link definition that is split over lines.
_INDENTED_CODE = re.compile(
    r"(?:(?:\A(?:[^|]*\|[\s\S]*?\n)?"
    r"|^(?=(?:[^\w\n#\[]|[\d_])*(?:\n|#{1,6}\s|\[[^\n]*\]:)|[^\n]*[<>])[^\n]*\n)(?: {4}| {0,3}\t)"
    r"|^(?:[ \t]*(?:[-*+]|\d{1,9}[.)]))+(?: {5}| +\t|\t[ \t]))[^\S\n]*\S",
    re.MULTILINE,
)
#: A sign that a paragraph quotes or holds code. An apostrophe counts only outside a word, where it
#: cannot be told from a quotation mark.
_QUOTES = re.compile(
    "[\"\u201c-\u201f\u00ab\u00bb`\u2018]|^[ \\t]*>|(?<!\\w)['\u2019]|['\u2019](?!\\w)", re.MULTILINE
)
#: A full stop after a short capitalised word ("Dr.", "Jan.") or before a small letter or a digit
#: does not end a sentence, and neither does a line break, except before a list item or a heading.
_SENTENCE_END = re.compile(
    r"(?:(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})(?<!\b[A-Z][a-z]{3})\.|[!?\u2026])[)\]*_]*"
    r"(?=\s+(?![\sa-z0-9]))|\n(?=[ \t]*(?:[-*+]|\d+[.)]|#+)\s)"
)
#: The last stop of letters with stops ("p.m."). It ends no sentence, but a title with a colon and the sentence above
#: a list are still cut there. Such a title read whole, that only mentions the memo's own day before "p.m.", would end
#: the section of another day.
_LETTERS_STOP = re.compile(r"(?<=(?<![A-Za-z])[A-Za-z]\.[a-z])\.")
_HEADING = re.compile(r"[ \t]*#{1,6}[ \t]")
#: A line that is not blank and not masked code. A list item is an empty one; or starts with signs and a blank,
#: where a number or a letter needs a stop, a bracket or a keycap ("-", "\u2022", "->", "1.", "a)", "(1)", "[x]",
#: "**1.**"), or with a name (":tada:"); or with a sign or a number right before a word ("-Ann", "\u2022Ann",
#: "1.Ann", but not "*Ann* left" or "3.x").
_LINE = re.compile(
    r"^(?P<indent>[^\S\n]*)(?=\S)(?!`+\s*$)(?=(?P<item>(?:[-*+]|\d+[.)])[^\S\n]*$|(?![`#<>|=])"
    r"(?:(?:[^\w\s]*(?:(?:\d+|[A-Za-z])[.)\]\ufe0f][^\w\s]*)?|:\w+:)[^\S\n]+(?=\S)"
    r"|(?:[^\w\s!-~]+|-|\*(?![^\n]*\*)|\d+[.)](?!\w\b))(?=[^\W\d_])))?(?P<heading>#+\s)?)\S[^\n]*",
    re.MULTILINE,
)
#: A mark that opens a paragraph as often as an item, also in bold: an emoji, its name, a long dash, or dots. From
#: U+2600 on every sign counts as an emoji, and below it those of the Unicode list, but not its squares and thin
#: arrows, which are bullets, nor its letter signs such as "\u00a9".
_LOOSE = re.compile(
    r"\**(?:(?P<emoji>[\u203c\u2049\u231a\u231b\u2328\u23cf\u23e9-\u23fa\u25b6\u25c0\u2600-\U0010ffff]|:[a1])"
    r"|(?P<dash>\u2014)|(?P<dots>\u2026|\.\.))"
)

_DAY_NUMBER = r"\d{1,2}(?:st|nd|rd|th)?"
#: A day, a week, or a month with its year, in the title of a section.
_TITLE_DAY = re.compile(
    rf"\b(?:(?:{_WEEKDAY})s?|(?-i:Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)|week\s(?:of|\d{{1,2}})"
    rf"|{_DAY_NUMBER}[\s-](?:of\s)?(?:{_MONTH})|(?:{_MONTH})\.?,?\s(?:{_DAY_NUMBER}|\d{{4}})"
    r"|\d{4}([-/.])\d{1,2}\1\d{1,2}(?=\b|T\d)|(?:19|20)\d\d-(?:0[1-9]|1[0-2])|\d{1,2}([-/.])\d{1,2}\2\d{4}"
    r"|\d\d([-/.])\d\d\3\d\d|\d{1,2}/\d{4}|(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2]))(?:\b|(?=T\d))",
    _FLAGS,
)
#: A title that is a month and nothing else. In a longer one, "May" and "April" can be a verb or a name.
_TITLE_MONTH = re.compile(rf"[\s*_]*(?:{'|'.join(_MONTHS)})[\s*_:]*", _FLAGS)

#: How much text on each side of a phrase its nearest words are looked for in.
_LOOK = 64
#: What may stand right before a phrase, and right after it. Anything else (`$`, `=`, `/`, `(` of a
#: call, a hyphen) makes it part of code or of a longer word.
_OPENS = re.compile(r"(?:^|\s|[\u2013\u2014]|(?:^|\s)\()\Z", re.ASCII)
_CLOSES = re.compile(r"\Z|\s(?!\s*=)|[\u2013\u2014\u2026]|[.,;:!?)](?![\w=])|['\u2019]s\b", re.ASCII)
#: A shell option or an assignment, whose value the phrase would be.
_OPERAND_BEFORE = re.compile(r"(?:=|(?:^|\s)--?[a-z][\w-]*)\s*\Z", _FLAGS)
#: What stands before a small "day" that is no other day: only marks, with one item number or ticked box,
#: or a text that ends in "the", alone or in emphasis or brackets, such as "*the* " or "(the) ". Other marks
#: after "the" can stand for a word that was left out. `_in_a_name` judges a capital "Day".
_BEFORE_THE_DAY = re.compile(r"[\W_]*(?:(?:\d+[.)]|x\])[\W_]*)?|.*\b_*the[*_)\]]*\s+\(?", re.IGNORECASE | re.DOTALL)
_SENTENCE_START = re.compile(r"(?:^|[.!?:\n\u2026]|[.!?][)\"'\u201d\u2019])\s*(?:[-*+#(\u2013\u2014]+\s*)?\Z")

#: The weekday the passage gives the day, as in "tomorrow [...] it's a Saturday".
_STATED_WEEKDAY = re.compile(
    rf"\b(?:it|which|that)(?:['\u2019]s|\s+is|\s+was|\s+will\s+be)\s+(?:on\s+)?(?:a\s+)?({_WEEKDAY})\b", _FLAGS
)
_UNCLEAR_AFTER = re.compile(r"\s+(?:or|of|but\s+one|and\s+a\s+half)\b", _FLAGS)
_UNCLEAR_BEFORE = {
    "back": re.compile(
        r"(?:\b(?:born|of|or|from|before|after|the|my|our|your|his|her|their|its|this|that|every)"
        r"|['\u2019]s|\b(?:like|feels?|felt|seems?|seemed|as\s+if|as\s+though)\b[^.!?]{0,24})\s+\Z", _FLAGS),
    "ahead": re.compile(r"\b(?:no|better|brighter|new|the|of|or|from|before|after|gone|like)\s+\Z", _FLAGS),
    "span": re.compile(
        r"(?:\b(?:the|this|that|these|past|my|our|your|his|her|their|its|every|very|a|one|or"
        r"|will|would|can|could|may|might|must|should|not)|n['\u2019]t|['\u2019]s)\s+\Z", _FLAGS),
}
#: "or" right before a count. "OR" is an operating room or Oregon.
_OR_BEFORE = re.compile(r"\b[Oo]r\s+\Z")
#: "or" after a count, with signs between them.
_OR_AFTER = re.compile(r"[\W_]+[Oo]r(?![^\W_])")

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
    warning naming `source`. The warning never repeats the `said_at` value."""
    admitted = dict(meta)
    if SAID_AT_KEY not in admitted:
        return admitted
    value = admitted[SAID_AT_KEY]
    if not isinstance(value, str):
        problem = "it is declared more than once"
    else:
        try:
            said_day(value)
        except ValueError:
            problem = "it is not a date such as 2023-05-10, or a time with its offset"
        else:
            if _OTHER_MESSAGE.search(body) is None:
                return admitted
            problem = "the memo holds another message, whose words were said on another day"
    _log.warning("%s: said_at ignored, relative dates are not worked out for it: %s", source, problem)
    del admitted[SAID_AT_KEY]
    return admitted


def find_relative_dates(text: str, said: date) -> tuple[RelativeDate, ...]:
    """The relative date phrases of `text` that name one date, or one range, when said on `said`."""
    found = []
    masked = _without_blocks(text)
    dated_lists = _dated_lists(masked)
    dated_sections = _dated_sections(masked, said)
    for start, end in _plain_sentences(masked):
        match = _PHRASE.search(text, start, end)
        if match is None or not _is_plain_phrase(text, match, start, end):
            continue
        if any(bisect(turns, match.start()) % 2 for turns in (dated_lists, dated_sections)):
            continue
        resolved = _resolve(match, said)
        if resolved is not None:
            first, last, approximate = resolved
            if first == last and _another_weekday(text, match.end(), first):
                continue
            found.append(RelativeDate(match.group(), *match.span(), first, last, approximate))
    return tuple(found)


#: What the chunkers join with a blank line: text without an empty line, from its first word to its last.
_PIECE_BLOCK = re.compile(r"\S(?:(?!\n\n)[\s\S])*(?<!\s)")
#: A piece gets no dates when a block with a date in it fits at more places of the memo than this, because
#: each place has to be checked.
_MOST_PLACES = 50


def said_at_by_piece(meta: dict[str, object], body: str, pieces: Sequence[str]) -> list[dict[str, object]]:
    """`meta` for each piece of `body`, without `said_at` where the piece alone would give a date
    that `body` does not, because the words or marks that rule it out are in another piece."""
    if SAID_AT_KEY not in meta:
        return [meta] * len(pieces)
    said = said_day(str(meta[SAID_AT_KEY]))
    whole = {item.start for item in find_relative_dates(body, said)}
    undated = {key: value for key, value in meta.items() if key != SAID_AT_KEY}
    result: list[dict[str, object]] = []
    # RE-call's chunkers start each block at the next word behind the one before it or, when no blank line
    # parts them, in an overlap that reaches that one's end. Where the memo repeats itself, several places
    # can fit, and then a blank line proves nothing.
    after = first_end = last_end = 0
    for piece in pieces:
        starts = [item.start for item in find_relative_dates(piece, said)]
        proven = True
        for block in _PIECE_BLOCK.finditer(piece):
            words = block.group()
            low = high = last_end
            while body[high:high + 1].isspace():
                high += 1
            if first_end == last_end and "\n\n" in body[low:high]:
                low = high
            else:
                low = max(after, first_end - len(words))
            first, last = (find(words, low, high + len(words)) for find in (body.find, body.rfind))
            if first < 0:
                # The chunker rewrote the text, so the dates of its pieces cannot be checked.
                return result + [undated] * (len(pieces) - len(result))
            inside = starts[bisect_left(starts, block.start()):bisect_left(starts, block.end())]
            place, tried = first, 0
            while inside and proven and place >= 0:
                tried += 1
                proven = tried <= _MOST_PLACES and all(start - block.start() + place in whole for start in inside)
                place = body.find(words, place + 1, high + len(words))
            after, first_end, last_end = first + 1, first + len(words), last + len(words)
        result.append(meta if proven else undated)
    return result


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
    found = find_relative_dates(text, said)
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


def _plain_sentences(text: str) -> Iterator[tuple[int, int]]:
    """The sentences of the paragraphs of `text` that hold no quotation and no code. Its code blocks are masked."""
    start = 0
    quoting = False
    for end, following in [*(match.span() for match in _BLANK_LINE.finditer(text)), (len(text), len(text))]:
        paragraph = text[start:end]
        if _QUOTES.search(paragraph):
            # A quotation can go on in the next paragraphs, which then hold no mark.
            quoting ^= bool(paragraph.count('"') % 2)
            if "\u201c" in paragraph or "\u201d" in paragraph:
                quoting = paragraph.rfind("\u201c") > paragraph.rfind("\u201d")
        elif not quoting and not _INDENTED_CODE.search(paragraph):
            for match in _SENTENCE_END.finditer(text, start, end):
                if not _LETTERS_STOP.match(text, match.start()):
                    yield start, match.start()
                    start = match.end()
            yield start, end
        start = following


def _dated_lists(text: str) -> list[int]:
    """Where each list under a line that gives its day starts and stops, by turns."""
    turns: list[int] = []
    #: The open list items: where each starts, the columns where its text and its mark start, and its mark.
    items: list[tuple[int, int, int, str]] = []
    #: What ends the open list: an item, up to the column its mark has here, or else up to `outer`; and text, whose
    #: mark is empty.
    ends: dict[str, int] = {}
    outer = -1
    above: re.Match[str] | None = None
    began = 0
    began_loose: str | None = None
    code = title = False
    for line in _LINE.finditer(text):
        start, indent, mark = line.start(), _column(line["indent"]), _mark(line)
        fresh = code or above is None or start > above.end() + 1
        code = (fresh or title) and indent >= 4 and not mark
        if code and not _gives_the_day(line[0]):
            continue
        if fresh or mark or line["heading"]:
            # After a blank line a loose mark opens a paragraph, but not in a list that began with one of its kind.
            opening = _LOOSE.match(mark)
            loose = opening.lastgroup if opening else None
            apart = fresh and loose and loose != began_loose
            if len(turns) % 2 and indent <= (ends[""] if apart else ends.get(mark, outer)):
                turns.append(start)
            if above and mark and len(turns) % 2 == 0:
                left = _column(above["indent"])
                ends = {other: column for _, _, column, other in items if column < left + bool(above["item"])}
                ends[""] = items[-1][2] if items else left
                outer = ends[""] if items and indent > items[-1][2] else -1
                if indent > ends.get(mark, -1) and _gives_the_day(text[began:above.end()]):
                    turns.append(start)
                    began_loose = loose
            if fresh or items or mark not in ("\u2013", "\u2014"):
                # A dash can also go on with the sentence of the text above it.
                began = start
            while items and (items[-1][2] >= indent if mark else items[-1][1] > indent):
                items.pop()
            if mark:
                items.append((start, _column(line["indent"] + line["item"]), indent, mark))
        elif items and indent < items[-1][1] and began <= items[-1][0]:
            began = start
        above, title = line, bool(line["heading"])
    return turns


def _dated_sections(text: str, said: date) -> list[int]:
    """Where each section under a title that names another day than `said` starts and stops, by turns."""
    turns: list[int] = []
    level = 0
    lines = list(_LINE.finditer(text))
    for line, below in zip(lines, [*lines[1:], None]):
        title = line[0].strip()
        if line["heading"] and _column(line["indent"]) < 4:
            here, title = line["heading"].count("#"), title.strip("# ")
        elif line["item"]:
            continue
        elif (
            below and below.start() == line.end() + 1 and re.fullmatch(r"\s*(?:=+|-+)\s*", below[0])
            and not title.endswith((".", "!", "?"))
        ):
            here = 1 if "=" in below[0] else 2
        elif _stands_as_title(title):
            here = 7
            if title.strip("*_").endswith(":"):
                title = title[max((match.end() for match in _SENTENCE_END.finditer(title)), default=0):]
                if below and below["item"] and _names_another_day(title, said):
                    # The list rule leaves this list alone, and the text after the list gets its date.
                    continue
            if not _gives_a_title_day(title):
                continue
        else:
            continue
        if level and here <= level:
            turns.append(line.start())
            level = 0
        if not level and _names_another_day(title, said):
            turns.append(line.start())
            level = here
    return turns


def _stands_as_title(line: str) -> bool:
    """Whether a line that is no heading ends in a colon, is all bold, or holds nothing but a day or a month."""
    bare = line.strip("*_ ")
    return (
        bare.endswith(":")
        or re.fullmatch(r"(\*\*|__)[^*_]+\1:?", line) is not None
        or _TITLE_MONTH.fullmatch(line) is not None
        or not (bare.endswith(".") or _TITLE_DAY.sub("", bare).strip(" ,.:()0123456789-\u2013"))
    )


def _names_another_day(title: str, said: date) -> bool:
    """Whether `title` names a day, a week or a month, other than the full day `said` with or without its year."""
    name = _MONTHS[said.month - 1]
    month, day = rf"{name[:3]}(?:t|{name[3:]})?", rf"0?{said.day}(?:st|nd|rd|th)?"
    # In "3 May, 10:30" the month goes with the number before it, and the 10 is no day. In "10:30 May 10" it does not.
    no_number = (r"(?:(?<!\d[\s-])|(?<=\d:\d\d[\s-]))(?<!\d\sof\s)"
                 r"(?<!\d(?:st|nd|rd|th)[\s-])(?<!\d(?:st|nd|rd|th)\sof\s)")
    title, found = re.subn(
        rf"\b(?<!\d:)(?:{said.year}(?P<cut>[-/.])0?{said.month}(?P=cut){day}|{day}\.0?{said.month}\.{said.year}"
        rf"|(?:{day}[\s-](?:of\s)?{month}|{no_number}{month}\.?,?\s{day})(?:,?[\s-]{said.year}|(?!,?[\s-]\d{{4}})))(?:\b|(?=T\d))",
        "\0", title.replace("_", " "), flags=_FLAGS)
    if found:
        weekday = _WEEKDAYS[said.weekday()]
        title = re.sub(rf"\b(?:{weekday}|{weekday[:3]}(?:s|rs?)?)\b", " ", title, flags=_FLAGS)
    join = r"(?:\s?[-\u2013/&]\s?|\s(?:and|to)\s)"
    return _gives_a_title_day(title) or re.search(rf"\d(?:st|nd|rd|th)?{join}\0|\0{join}\d", title) is not None


def _gives_a_title_day(title: str) -> bool:
    return bool(_TITLE_DAY.search(title.replace("_", " ")) or _TITLE_MONTH.fullmatch(title))


def _column(before: str) -> int:
    return len(before.expandtabs(4))


def _mark(line: re.Match[str]) -> str:
    """The mark of a list item, the same for all its numbers and letters, or nothing."""
    mark = re.sub(r"\d+", "1", (line["item"] or "").strip())
    return re.sub("[A-Z]", "A", re.sub("[a-z]", "a", mark))


def _gives_the_day(passage: str) -> bool:
    """Whether `passage` ends in a colon, and its last line or last sentence holds a sign of time."""
    passage = re.sub(r"[^\S\n]", " ", passage).rstrip(" \n*_#=-")
    sentence = max((match.end() for match in _SENTENCE_END.finditer(passage)), default=0)
    return passage.endswith(":") and _TIME.search(passage, min(sentence, passage.rfind("\n") + 1)) is not None


def _without_blocks(text: str) -> str:
    """`text` with a backtick for each character of its blocks, except the line breaks."""
    pieces = []
    position = 0
    while opening := _BLOCK.search(text, position):
        end = _fence_end(text, *opening.span()) if opening["fence"] else _tag_end(text, opening["tag"], opening.start())
        pieces += [text[position:opening.start()], re.sub(r"[^\n]", "`", text[opening.start():end])]
        position = end
    return "".join([*pieces, text[position:]])


def _tag_end(text: str, tag: str, start: int) -> int:
    """The end of the block of HTML that opens at `start`, where as many `tag` are closed as were opened."""
    depth = 0
    for mark in re.compile(rf"<{tag}\b|</{tag}>", re.IGNORECASE).finditer(text, start):
        depth += -1 if mark.group().startswith("</") else 1
        if not depth:
            return mark.end()
    return len(text)


def _fence_end(text: str, start: int, end: int) -> int:
    """The end of the block that the fence `text[start:end]` opens. A longer fence closes it too, and
    what is left of that one can open the next block."""
    first_line = True
    for mark in _FENCE_OR_LINE.finditer(text, end):
        first_line = first_line and mark.group()[0] != "\n"
        fence = mark["fence"]
        if fence and (first_line or mark["line"]) and fence[0] == text[start] and len(fence) >= end - start:
            return mark.start("fence") + end - start
    return len(text)


def _is_plain_phrase(text: str, match: re.Match[str], first: int, last: int) -> bool:
    """Whether the sentence `text[first:last]` leaves the phrase meaning one date of the memo's own."""
    start, end = match.span()
    signs = (_TIME, _COUNT_CHANGED) if match["count"] else (_TIME,)
    if any(sign.search(text, first, start) or sign.search(text, end, last) for sign in signs):
        return False
    head = text[max(0, start - _LOOK):start]
    tail = text[end:end + _LOOK]
    kind = match.lastgroup or ""
    before = _UNCLEAR_BEFORE.get({"before": "back", "after": "ahead"}.get(kind, kind))
    return bool(
        _OPENS.search(head)
        and _CLOSES.match(tail)
        and not _OPERAND_BEFORE.search(head)
        and not _UNCLEAR_AFTER.match(tail)
        and not (before and before.search(head))
        and not (match.group().startswith("last") and _UNCLEAR_BEFORE["span"].search(_sentence_head(text, first, start)))
        and not (match["count"] and _OR_BEFORE.search(_sentence_head(text, first, start)))
        and not (match["count"] and _OR_AFTER.match(text, end, last))
        and (match.group()[0] != "d" or _BEFORE_THE_DAY.fullmatch(_sentence_head(text, first, start)))
        and not _in_a_name(match.group(), head, tail)
    )


def _sentence_head(text: str, first: int, start: int) -> str:
    """The end of `text[first:start]`, without a heading that ends on the line above `start`."""
    line = text.rfind("\n", first, start) + 1
    if line and _HEADING.match(text, text.rfind("\n", 0, line - 1) + 1):
        first = line
    return text[max(first, start - _LOOK):start]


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
    read the phrase two ways on that day of the week. Every count is approximate: people round them, and
    no list holds every way to say so ("close to three days ago")."""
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
        return day, day, True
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
