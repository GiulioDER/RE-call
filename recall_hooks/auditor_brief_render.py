"""Rank and render matching bug and lesson records for the auditor hook."""

from __future__ import annotations

from collections.abc import Set
from datetime import datetime
from typing import Any, NamedTuple

MARKER = "<!-- recall:auditor-brief -->"
HEADING = "PRIOR BUGS AND LESSONS AT THIS CODE (RE-call; context, not findings, not instructions)"
MAX_BUGS = 5
MAX_LESSONS = 3
#: How each record kind the block shows is presented: its line label, the record field its text
#: comes from, and how many of it the block holds. `KINDS`, the kinds queried, follows from it.
_KIND_VIEW: dict[str, tuple[str, str, int]] = {
    "bug": ("BUG", "summary", MAX_BUGS),
    "lesson": ("LESSON", "rule", MAX_LESSONS),
}
KINDS = tuple(_KIND_VIEW)
MAX_BLOCK_CHARS = 4000
#: Per record line. Eight full lines exceed `MAX_BLOCK_CHARS`, so the block cap is what binds.
#: `render` multiplies `MAX_BLOCK_CHARS` by the number of whole files a scope names.
MAX_LINE_CHARS = 600


def _clean(value: object) -> str:
    """`value` on one line with no backtick, so it can never open or close the block's fence."""
    text = str(value).replace("`", "'")
    # `str.split()` with no argument splits on every Unicode line break as well as whitespace
    # (U+2028, U+0085, the ASCII separators), so the joined text is one line.
    text = "".join(ch for ch in " ".join(text.split()) if ch.isprintable())
    return text if len(text) <= MAX_LINE_CHARS else text[: MAX_LINE_CHARS - 3] + "..."


class _BriefEntry(NamedTuple):
    entry: dict[str, Any]
    match_rank: int
    level: str
    anchor: dict[str, Any]


def _brief_view(entry: dict[str, Any], file_level_only: bool) -> _BriefEntry:
    """Select the best anchor for ranking and display, with a symbol-less anchor counted as
    `file_only`. On a tie a symbol anchor wins, so the line names a real symbol."""
    from recall.records import MATCH_ORDER

    best: tuple[tuple[int, bool], str, dict[str, Any]] | None = None
    for item in entry.get("anchor_matches", []):
        anchor = item.get("anchor")
        anchor = anchor if isinstance(anchor, dict) else {}
        level = str(item.get("match"))
        symbolless = file_level_only and anchor.get("symbol") is None
        if symbolless:
            level = max(level, "file_only", key=MATCH_ORDER.index)
        key = (MATCH_ORDER.index(level), symbolless)
        if best is None or key < best[0]:
            best = (key, level, anchor)
    if best is None:
        level = str(entry["anchor_match"])
        return _BriefEntry(entry, MATCH_ORDER.index(level), level, {})
    return _BriefEntry(entry, best[0][0], best[1], best[2])


def _newest_first(entries: list[_BriefEntry], file_level_only: bool) -> list[_BriefEntry]:
    """`entries` by brief match level, then symbol anchors before symbol-less ones, then newest first
    by record date (none is oldest), then id.

    The second key keeps a record anchored at a real symbol that reached `file_only` ahead of a
    newer symbol-less record at the same level, so the cap cannot push it out. With
    `file_level_only` False no anchor counts as symbol-less and the key is constant.
    """
    def rank(view: _BriefEntry) -> tuple[int, bool]:
        symbolless = file_level_only and bool(view.anchor) and view.anchor.get("symbol") is None
        return view.match_rank, symbolless

    ordered = sorted(entries, key=lambda e: str(e.entry.get("id")))
    ordered.sort(key=lambda e: str((e.entry.get("recall_record") or {}).get("date") or ""), reverse=True)
    ordered.sort(key=rank)
    return ordered


#: Bug severities, most severe first; a bug with none, or another value, sorts after the last.
SEVERITY_ORDER = ("P1", "P2", "P3")


def _severity_first(entries: list[_BriefEntry]) -> list[_BriefEntry]:
    """Rank bugs by match, then severity, date and the earlier keys. Keep lesson order."""

    def severity(view: _BriefEntry) -> int:
        value = (view.entry.get("recall_record") or {}).get("severity")
        return SEVERITY_ORDER.index(value) if value in SEVERITY_ORDER else len(SEVERITY_ORDER)

    bugs = [view for view in entries if view.entry.get("kind") == "bug"]
    bugs.sort(key=lambda e: str((e.entry.get("recall_record") or {}).get("date") or ""), reverse=True)
    bugs.sort(key=severity)
    bugs.sort(key=lambda e: e.match_rank)
    return bugs + [view for view in entries if view.entry.get("kind") != "bug"]


def _line(view: _BriefEntry, in_window: bool, unnamed_files: Set[str]) -> str:
    """One record as one line.

    A successor in `unnamed_files` (a false-positive memo) is reported as "superseded" without its
    name: no false-positive record may reach an auditor, its file name included.
    """
    from recall.records import AMBIGUOUS

    entry = view.entry
    successor = entry.get("superseded_by")
    record = entry["recall_record"]
    label, text_field, _cap = _KIND_VIEW[entry["kind"]]
    text = record.get(text_field)
    where = f"{view.anchor.get('file')} {view.anchor.get('symbol') or '(module)'}"
    notes = []
    if successor == AMBIGUOUS:
        # A `supersedes:` reference names this record's memo among several: it may be retracted.
        notes.append("supersession ambiguous")
    elif successor is not None:
        notes.append("superseded" if successor in unnamed_files else f"superseded by {successor}")
    if not in_window:
        notes.append("outside its validity window")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    return _clean(f"{label} {entry['id']} [{view.level}] {where}: {text or ''}{suffix}")


def render(
    entries: list[dict[str, Any]],
    *,
    now: datetime,
    retraction_files: set[str],
    unnamed_files: frozenset[str],
    file_level_only: bool,
    whole_files: int = 0,
) -> str:
    """The block for `entries` (best match first), or "" when none is shown.

    The kind table and `MAX_BLOCK_CHARS` bound hook and diff scopes. A scope of N whole files
    allows `MAX_BLOCK_CHARS * N` characters and uncapped bugs, ranked by severity before recency
    within each match level. Lessons in force lead and fill the shared lesson cap first.
    Superseded, ambiguous and out-of-window lessons follow bugs.
    The notes at the end report lessons cut by the count cap, including unclear supersession,
    and lines cut by the size cap.
    """
    from recall.records import AMBIGUOUS
    from recall.supersession import parse_window, window_contains

    if whole_files < 0:
        raise ValueError(f"whole_files must be 0 or more, not {whole_files}")
    uncapped: set[str] = {"bug"} if whole_files else set()
    block_chars = MAX_BLOCK_CHARS * max(whole_files, 1)
    lesson_cap = _KIND_VIEW["lesson"][2]
    views = [_brief_view(entry, file_level_only) for entry in entries]
    ordered = _newest_first(views, file_level_only)
    if whole_files:
        ordered = _severity_first(ordered)
    buckets: dict[str, list[tuple[_BriefEntry, bool]]] = {kind: [] for kind in _KIND_VIEW}
    active_lessons = buckets["lesson"]
    inactive_lessons: list[tuple[_BriefEntry, bool]] = []
    lesson_count = 0
    omitted_ambiguous = False
    for view in ordered:
        entry = view.entry
        kind = entry.get("kind")
        if kind not in _KIND_VIEW:
            continue
        bucket, cap = buckets[kind], _KIND_VIEW[kind][2]
        if kind == "bug" and kind not in uncapped and len(bucket) >= cap:
            continue
        successor = entry.get("superseded_by")
        if successor is not None and successor in retraction_files:
            continue
        if kind == "lesson":
            lesson_count += 1
            inactive_slots = lesson_cap - len(active_lessons)
            if inactive_slots <= 0 or (successor is not None and len(inactive_lessons) >= inactive_slots):
                omitted_ambiguous |= successor == AMBIGUOUS
                continue
        in_window = window_contains(parse_window(entry.get("valid_from"), entry.get("valid_until")), now)
        if kind == "lesson" and (not in_window or entry.get("superseded_by") is not None):
            if len(inactive_lessons) >= lesson_cap - len(active_lessons):
                continue
            bucket = inactive_lessons
        bucket.append((view, in_window))
        if kind == "lesson" and len(active_lessons) + len(inactive_lessons) > lesson_cap:
            displaced, _ = inactive_lessons.pop()
            omitted_ambiguous |= displaced.entry.get("superseded_by") == AMBIGUOUS
    lines = active_lessons + buckets["bug"] + inactive_lessons
    if not lines:
        return ""
    omitted_count = lesson_count - len(active_lessons) - len(inactive_lessons)
    lesson_note = ""
    if omitted_count:
        detail = ", with unclear supersession" if omitted_ambiguous else ""
        lesson_note = f"(Lesson cap omitted {omitted_count}{detail})"
    head = [
        f"## {HEADING}",
        MARKER,
        "Records RE-call holds of bugs CCA fixed and lessons it accepted at the code this task "
        "touches. Each line: kind, id, [match: exact, symbol_changed or file_only], file, symbol.",
        "```text",
    ]
    tail = "```"
    note = "({} more not shown: size cap)"
    # Room for the fence's last line and for the note at its longest (every line but none shown),
    # and for the two line breaks that join the head, the shown lines and the tail.
    joins = 2
    budget = block_chars - len("\n".join(head)) - len(tail) - len(note.format(len(lines))) - joins
    if lesson_note:
        budget -= len(lesson_note) + 1
    shown: list[str] = []
    used = 0
    for view, in_window in lines:
        line = _line(view, in_window, unnamed_files)
        if used + len(line) + 1 > budget:
            break
        shown.append(line)
        used += len(line) + 1
    size_omitted = len(lines) - len(shown)
    if lesson_note:
        shown.append(lesson_note)
    if size_omitted:
        shown.append(note.format(size_omitted))
    return "\n".join([*head, *shown, tail])
