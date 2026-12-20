"""Parse the UTC validity bounds authored in memo frontmatter."""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone

from recall.errors import RecallError


def has_line_break(text: str) -> bool:
    """True when `text` holds anything ``str.splitlines()`` treats as the end of a line.

    Deliberately NOT a hand-listed subset, and deliberately not ``"\\n" in text``. ``\\n`` and
    ``\\r`` are the notion of a line break `parse_frontmatter` uses, and that notion is too narrow
    to protect the file: ``str.splitlines()`` honours eight more characters (``\\x0b \\x0c \\x1c
    \\x1d \\x1e \\x85`` and U+2028, U+2029), so a value carrying one of those is invisible to the
    parser while still splitting the written line for every reader that uses ``splitlines()``.
    `recall/context.py:document_title` is one such reader, and it decides a memo's indexed title.

    Phrasing it as "the text must survive ``splitlines()`` unchanged" keeps it correct for any
    reader on that boundary rather than for a list someone has to remember to extend. Comparing
    the JOINED result also catches a TRAILING separator, which a ``len(...) > 1`` test misses.
    """
    return text != "".join(text.splitlines())


_FIRST_VALIDITY_TICK = datetime.min.replace(tzinfo=timezone.utc)
_LAST_VALIDITY_TICK = datetime.max.replace(tzinfo=timezone.utc)
_VALIDITY_TICK = timedelta(microseconds=1)


def parse_bound(value: object, key: str, *, end_of_day: bool = False) -> datetime:
    """One validity value as a tz-aware UTC instant: the only reader of a validity date.

    Validity Frontmatter 2.0 (not yet published), section 5.4: forgiving about form, strict about
    meaning. A date alone (``2026-12-05``, ``2026-2-1``, ``20261205``, ``2026-W49-6``) is a UTC
    calendar day: midnight, or with `end_of_day` (a ``valid_until``) its last microsecond. A date,
    ``T``, ``t`` or a space, a time and an offset is exactly that instant, so a writer holding an
    instant, such as an issue's creation time, never has to pick a calendar day in some zone. The
    time may be extended or basic, may drop its seconds or minutes, and may carry a fraction after
    a full stop or a comma; the offset is ``Z``, ``z`` or a sign with hours, then minutes and
    seconds (``+01``, ``+0100``, ``+01:00:30``). A date-time without an offset is refused, since
    reading it in UTC would guess the author's zone, and so is every value that names no real day
    or instant, or that another notation uses for something else (``2026-12-05/00:30:00Z``).
    """
    bound, _ = _parse_bound_with_fraction(value, key, end_of_day=end_of_day)
    return bound


def _parse_bound_with_fraction(
    value: object, key: str, *, end_of_day: bool = False,
) -> tuple[datetime, str]:
    """Return the projected UTC bound and the fraction beyond the first six decimal places."""
    bound, (_, fraction) = _parse_bound(value, key, end_of_day=end_of_day)
    if bound is None:
        raise ValueError(f"bad {key} date {value!r} (outside the supported UTC range)")
    return bound, fraction


def _parse_bound(
    value: object, key: str, *, end_of_day: bool,
) -> tuple[datetime | None, tuple[timedelta, str]]:
    """Return the projected UTC bound and its exact offset and decimal tail from year 1."""
    text = str(value)
    if has_line_break(text):
        raise ValueError(f"bad {key} date {value!r} (expected a single line)")
    text = text.strip()
    found = re.match(
        r"([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})|([0-9]{4})([0-9]{2})([0-9]{2})"
        r"|([0-9]{4})-W([0-9]{2})-([0-9])|([0-9]{4})W([0-9]{2})([0-9])",
        text,
    )
    if found is None:
        raise ValueError(f"bad {key} date {value!r} (expected a date such as 2026-12-05, or a date-time with its offset)")
    day = _bound_day(found)
    rest = text[found.end():]
    if not rest:
        if day is None:
            raise ValueError(f"bad {key} date {value!r} (not a real calendar date)")
        bound = datetime.combine(day, time.max if end_of_day else time.min, timezone.utc)
        return bound, (bound - _FIRST_VALIDITY_TICK, "")
    if rest[0] not in "Tt ":
        raise ValueError(f"bad {key} date {value!r} (expected T, t or a space between the date and the time)")
    second_and_fraction = r"([0-9]{2})(?:[.,]([0-9]+))?"
    clock = (
        rf"(?:([0-9]{{2}})(?::([0-9]{{2}})(?::{second_and_fraction})?)?"
        rf"|([0-9]{{2}})(?:([0-9]{{2}})(?:{second_and_fraction})?)?)"
    )
    instant = re.fullmatch(clock + r"(Z|z|[+-][0-9]{2}(?::[0-9]{2}(?::[0-9]{2})?|[0-9]{2}(?:[0-9]{2})?)?)", rest[1:])
    if instant is None:
        if re.fullmatch(clock, rest[1:]):
            raise ValueError(f"bad {key} date {value!r} (a date-time needs its offset, such as Z or +01:00)")
        raise ValueError(f"bad {key} date {value!r} (expected a time such as 00:30:00, then an offset such as Z or +01:00)")
    if day is None:
        raise ValueError(f"bad {key} date {value!r} (not a real calendar date)")
    fields = instant.groups()
    hour, minute, second, fraction = fields[0:4] if fields[0] is not None else fields[4:8]
    hours, minutes, seconds, digits = int(hour), int(minute or 0), int(second or 0), fraction or ""
    if hours > 24 or minutes > 59 or seconds > 59 or (hours == 24 and (minutes or seconds or digits.strip("0"))):
        raise ValueError(f"bad {key} date {value!r} (time out of range)")
    offset = fields[8]
    shift = timedelta(0)
    if offset not in ("Z", "z"):
        parts = offset[1:].replace(":", "")
        shift_hours, shift_minutes, shift_seconds = int(parts[0:2]), int(parts[2:4] or 0), int(parts[4:6] or 0)
        if shift_hours > 23 or shift_minutes > 59 or shift_seconds > 59:
            raise ValueError(f"bad {key} date {value!r} (offset out of range)")
        shift = timedelta(hours=shift_hours, minutes=shift_minutes, seconds=shift_seconds)
        if offset[0] == "-":
            shift = -shift
    micros = int(digits[:6].ljust(6, "0"))
    clock_time = timedelta(hours=hours, minutes=minutes, seconds=seconds, microseconds=micros)
    midnight = datetime.combine(day, time.min, timezone.utc) - _FIRST_VALIDITY_TICK
    floor = midnight + (clock_time - shift)
    remainder = digits[6:].rstrip("0")
    exact = (floor, remainder)
    # Section 5.4 rounds inward. Keep the exact key for ordering before projection.
    projected = floor
    if not end_of_day and remainder:
        projected += _VALIDITY_TICK
    try:
        return _FIRST_VALIDITY_TICK + projected, exact
    except OverflowError as exc:
        if remainder and floor in (-_VALIDITY_TICK, _LAST_VALIDITY_TICK - _FIRST_VALIDITY_TICK):
            return None, exact
        raise ValueError(f"bad {key} date {value!r} (outside the supported UTC range)") from exc


def _bound_day(found: re.Match[str]) -> date | None:
    """The day a section 5.4 date names, or None when it names none (``2026-02-30``, ``2025-W53-1``)."""
    parts = found.groups()
    try:
        if parts[0] is not None:
            return date(int(parts[0]), int(parts[1]), int(parts[2]))
        if parts[3] is not None:
            return date(int(parts[3]), int(parts[4]), int(parts[5]))
        if parts[6] is not None:
            return date.fromisocalendar(int(parts[6]), int(parts[7]), int(parts[8]))
        return date.fromisocalendar(int(parts[9]), int(parts[10]), int(parts[11]))
    except ValueError:
        return None


class NoRepresentableValidityInstant(ValueError, RecallError):
    """The authored bounds are ordered but their interval contains no supported clock tick."""

    def __init__(self, start: datetime, end: datetime) -> None:
        super().__init__("validity window contains no representable UTC instant")
        self.bounds = (start, end)


def parse_validity_window(
    valid_from: object, valid_until: object, *, require_duration: bool = False,
) -> tuple[datetime | None, datetime | None]:
    """Order authored bounds exactly, then project onto the supported UTC clock."""
    first = (
        _parse_bound(valid_from, "valid_from", end_of_day=False)
        if valid_from is not None and valid_from != "" else None
    )
    last = (
        _parse_bound(valid_until, "valid_until", end_of_day=True)
        if valid_until is not None and valid_until != "" else None
    )
    if first is not None and last is not None:
        exact_start = first[1]
        exact_end = last[1]
        if require_duration and exact_start >= exact_end:
            raise ValueError("relation valid_until must be after valid_from")
        if exact_start > exact_end:
            raise ValueError(
                f"empty validity window: valid_until {valid_until!s} is before "
                f"valid_from {valid_from!s}"
            )
    start = first[0] if first is not None else None
    end = last[0] if last is not None else None
    if first is not None and start is None:
        raise NoRepresentableValidityInstant(_LAST_VALIDITY_TICK, _LAST_VALIDITY_TICK - _VALIDITY_TICK)
    if last is not None and end is None:
        raise NoRepresentableValidityInstant(_FIRST_VALIDITY_TICK + _VALIDITY_TICK, _FIRST_VALIDITY_TICK)
    if start is not None and end is not None and start > end:
        raise NoRepresentableValidityInstant(start, end)
    return start, end


def validity_bounds(meta: dict) -> tuple[datetime | None, datetime | None]:
    """Read the UTC bounds of a memo. An absent key leaves its side open."""
    return parse_validity_window(meta.get("valid_from") or None, meta.get("valid_until") or None)
