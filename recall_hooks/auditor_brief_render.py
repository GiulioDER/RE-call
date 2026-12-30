"""Rank and render matching bug and lesson records for the auditor hook."""

from __future__ import annotations

from collections.abc import Set
from datetime import datetime
from typing import Any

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


def _brief_view(entry: dict[str, Any], file_level_only: bool) -> tuple[str, dict[str, Any]]:
    """`(level, anchor)` the brief ranks and prints `entry` at: its best anchor, with a symbol-less
    anchor counted as `file_only`. On a tie a symbol anchor wins, so the line names a real symbol."""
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
        return str(entry["anchor_match"]), {}
    return best[1], best[2]


def _brief_match(entry: dict[str, Any], file_level_only: bool) -> str:
    """The match level the brief ranks and prints `entry` at."""
    return _brief_view(entry, file_level_only)[0]


def _newest_first(entries: list[dict[str, Any]], file_level_only: bool) -> list[dict[str, Any]]:
    """`entries` by brief match level, then symbol anchors before symbol-less ones, then newest first
    by record date (none is oldest), then id.

    The second key keeps a record anchored at a real symbol that reached `file_only` ahead of a
    newer symbol-less record at the same level, so the cap cannot push it out. With
    `file_level_only` False no anchor counts as symbol-less and the key is constant.
    """
    from recall.records import MATCH_ORDER

    def rank(entry: dict[str, Any]) -> tuple[int, bool]:
        level, anchor = _brief_view(entry, file_level_only)
        symbolless = file_level_only and bool(anchor) and anchor.get("symbol") is None
        return MATCH_ORDER.index(level), symbolless

    ordered = sorted(entries, key=lambda e: str(e.get("id")))
    ordered.sort(key=lambda e: str((e.get("recall_record") or {}).get("date") or ""), reverse=True)
    ordered.sort(key=rank)
    return ordered


#: Bug severities, most severe first; a bug with none, or another value, sorts after the last.
SEVERITY_ORDER = ("P1", "P2", "P3")


def _severity_first(entries: list[dict[str, Any]], file_level_only: bool) -> list[dict[str, Any]]:
    """Rank bugs by match, then severity, date and the earlier keys. Keep lesson order."""
    from recall.records import MATCH_ORDER

    def severity(entry: dict[str, Any]) -> int:
        value = (entry.get("recall_record") or {}).get("severity")
        return SEVERITY_ORDER.index(value) if value in SEVERITY_ORDER else len(SEVERITY_ORDER)

    bugs = [entry for entry in entries if entry.get("kind") == "bug"]
    bugs.sort(key=lambda e: str((e.get("recall_record") or {}).get("date") or ""), reverse=True)
    bugs.sort(key=severity)
    bugs.sort(key=lambda e: MATCH_ORDER.index(_brief_match(e, file_level_only)))
    return bugs + [entry for entry in entries if entry.get("kind") != "bug"]


def _line(entry: dict[str, Any], now: datetime, retraction_files: set[str], unnamed_files: Set[str], file_level_only: bool) -> str | None:
    """One record as one line, or None when a retraction in force hides it.

    A successor in `unnamed_files` (a false-positive memo) is reported as "superseded" without its
    name: no false-positive record may reach an auditor, its file name included.
    """
    from recall.records import AMBIGUOUS
    from recall.supersession import parse_window, window_contains

    successor = entry.get("superseded_by")
    if successor is not None and successor in retraction_files:
        return None
    record = entry["recall_record"]
    anchor = _brief_view(entry, file_level_only)[1]
    label, text_field, _cap = _KIND_VIEW[entry["kind"]]
    text = record.get(text_field)
    where = f"{anchor.get('file')} {anchor.get('symbol') or '(module)'}"
    notes = []
    if successor == AMBIGUOUS:
        # A `supersedes:` reference names this record's memo among several: it may be retracted.
        notes.append("supersession ambiguous")
    elif successor is not None:
        notes.append("superseded" if successor in unnamed_files else f"superseded by {successor}")
    if not window_contains(parse_window(entry.get("valid_from"), entry.get("valid_until")), now):
        notes.append("outside its validity window")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    return _clean(f"{label} {entry['id']} [{_brief_match(entry, file_level_only)}] {where}: {text or ''}{suffix}")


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

    With `whole_files` 0 (the hook, and a diff scope) it holds at most `MAX_BUGS` bugs and
    `MAX_LESSONS` lessons in `MAX_BLOCK_CHARS`. With `whole_files` N > 0, a scope of N whole files,
    bugs have no count cap and use severity before recency within each match level.
    The block may hold `MAX_BLOCK_CHARS * N`. Lessons keep their cap and lead the brief
    in either scope. The note at the end counts every line the size cap left out.
    """
    if whole_files < 0:
        raise ValueError(f"whole_files must be 0 or more, not {whole_files}")
    uncapped: set[str] = {"bug"} if whole_files else set()
    block_chars = MAX_BLOCK_CHARS * max(whole_files, 1)
    ordered = _newest_first(entries, file_level_only)
    if whole_files:
        ordered = _severity_first(ordered, file_level_only)
    buckets: dict[str, list[str]] = {kind: [] for kind in _KIND_VIEW}
    for entry in ordered:
        kind = entry.get("kind")
        if kind not in _KIND_VIEW:
            continue
        bucket, cap = buckets[kind], _KIND_VIEW[kind][2]
        if (kind in uncapped or len(bucket) < cap) and (line := _line(entry, now, retraction_files, unnamed_files, file_level_only)) is not None:
            bucket.append(line)
    lines = buckets["lesson"] + buckets["bug"]
    if not lines:
        return ""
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
    shown: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            break
        shown.append(line)
        used += len(line) + 1
    if len(shown) < len(lines):
        shown.append(note.format(len(lines) - len(shown)))
    return "\n".join([*head, *shown, tail])
