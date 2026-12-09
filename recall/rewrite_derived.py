"""Byte-preserving edits to the derived entries of a Markdown memo."""

from __future__ import annotations

from recall.errors import RecallError
from recall.frontmatter import dominant_newline, line_terminator, split_bom, split_lines
from recall.truth_extraction.types import STATUS_VOCABULARY

DERIVED_OPEN = "<!-- recall:derived -->"
DERIVED_CLOSE = "<!-- /recall:derived -->"


class RewriteRefused(ValueError, RecallError):
    """A rewrite was asked for that this module will not perform."""


# --- byte-level editing ---------------------------------------------------------------------------
#
# Everything below works on bytes and rejoins the file's own line terminators. Decoding to `str`,
# splitting on "\n" and re-encoding is how `recall/fix.py` eats a Windows memo's BOM and leaves one
# LF-only line inside a CRLF file: both are invisible in an editor and present in every diff.


def _fenced_flags(lines: list[bytes]) -> tuple[list[bool], bool]:
    """`(is this line inside a code fence, is a fence still open at the end)`.

    Matched the way CommonMark matches them, not toggled. A parity toggle gets both directions
    wrong and one of them is severe:

    * an inner ``` closes an outer ````, so wrapping an example in a longer fence — the only way
      to document this format at all — inverts the parity and exposes the markers inside it;
    * a fence left open swallows the rest of the file, so the module cannot see the block it
      wrote itself and appends a fresh one on every run.

    So a closing fence must use its opener's character with a run at least as long and carry
    nothing else, an opener may carry an info string, and neither may be indented four or more
    columns, which is an indented code block rather than a fence.

    One more rule, and it is the one that bites: **a backtick fence's info string may not contain
    a backtick.** ``` ```yaml``` is the fence ``` is therefore a paragraph with an inline code
    span in it, not an opener. Reading it as one starts a fence that never closes, which both
    hides the memo's real derived block (so the file becomes unwritable) and, when a genuine fence
    follows, inverts every later flag so the entry is written INSIDE the user's code. A tilde
    fence has no such restriction: `~~~` info strings may contain backticks and tildes alike.
    """
    flags: list[bool] = []
    fence: tuple[bytes, int] | None = None
    for line in lines:
        bare = line.rstrip(b"\r\n")
        stripped = bare.lstrip(b" ")
        indent = len(bare) - len(stripped)
        marker = stripped[:1]
        rest = stripped.lstrip(marker) if marker in (b"`", b"~") else b""
        run = len(stripped) - len(rest) if marker in (b"`", b"~") else 0
        if indent <= 3 and run >= 3:
            if fence is None:
                if marker != b"`" or b"`" not in rest:
                    fence = (marker, run)
                    flags.append(True)  # the opening fence line is part of the block
                    continue
            elif marker == fence[0] and run >= fence[1] and not rest.strip():
                fence = None
                flags.append(True)  # so is the closing one
                continue
        flags.append(fence is not None)
    return flags, fence is not None


def _derived_span(lines: list[bytes]) -> tuple[int, int, list[bool]] | None:
    """The one derived block's `(open, close, fenced-flags)`, `None` if there is none.

    Fence aware, because a memo DOCUMENTING this format contains these markers and a scan without
    that writes the new entry into the user's example — editing human prose, the one thing this
    module promises never to do. Markers must also start at column 0: accepting an indented one
    lets an indented code block supply one.

    The flags are returned rather than recomputed so the caller's dedup reads the same view. When
    only the marker scan skipped fenced lines, an entry shown as an EXAMPLE inside the block
    suppressed the real annotation, and said so with a refusal that was untrue.

    Anything other than exactly one open followed by one close is refused rather than guessed at.
    A half-open region cannot be appended past (that writes a second opening marker), a stray
    close cannot either (that is how a file grows an unpaired marker in the first place), and two
    complete blocks would have their entries deduped against only the first — writing a duplicate
    of something already recorded a few lines below.
    """
    flags, _ = _fenced_flags(lines)
    opens: list[int] = []
    closes: list[int] = []
    for index, line in enumerate(lines):
        if flags[index]:
            continue
        bare = line.rstrip(b"\r\n")
        if bare == DERIVED_OPEN.encode("utf-8"):
            opens.append(index)
        elif bare == DERIVED_CLOSE.encode("utf-8"):
            closes.append(index)
    if not opens and not closes:
        return None
    if len(opens) != 1 or len(closes) != 1 or opens[0] > closes[0]:
        raise RewriteRefused(
            f"refusing to write: the derived block is malformed — found {len(opens)} "
            f"{DERIVED_OPEN} and {len(closes)} {DERIVED_CLOSE}, expected exactly one of each "
            f"in that order (an unclosed or duplicated block needs a human)"
        )
    return opens[0], closes[0], flags




def _derived_value(raw: bytes, key: str) -> str | None:
    """The value already recorded for `key` in the derived block, or None.

    Matches on the KEY alone, unlike `_upsert_derived_entry`'s `key: value` identity. That is
    the whole point: it answers "is this single-valued key already declared, whatever it says?"

    Fence aware for the same reason every scan in this module is: a memo documenting this format
    contains these lines, and reading an EXAMPLE as a declaration would refuse a real annotation
    with a reason that is not true.
    """
    _, body = split_bom(raw)
    lines = split_lines(body)
    span = _derived_span(lines)
    if span is None:
        return None
    opened, closed, fenced = span
    prefix = f"{key}:".encode("utf-8")
    for index, line in enumerate(lines[opened + 1 : closed], start=opened + 1):
        if fenced[index]:
            continue
        stripped = line.strip()
        if stripped.startswith(prefix):
            return stripped[len(prefix) :].decode("utf-8", "replace").strip()
    return None


#: The public name the dashboard's memo editor reads a derived value through.
derived_value = _derived_value


def set_derived_status(raw: bytes, value: str | None) -> bytes | None:
    """Set the memo's `status` in the derived block to `value`, or remove it when None.

    `status` is single-valued, so an existing entry is REPLACED rather than joined by a second one,
    which `_upsert_derived_entry`'s `key: value` identity would otherwise do. Only a value from
    `STATUS_VOCABULARY` is accepted. Returns None when nothing would change. Fenced lines are never
    touched, for the reason `_derived_span` gives; an emptied block keeps its markers.
    """
    if value is not None and value not in STATUS_VOCABULARY:
        raise RewriteRefused(f"unknown status {value!r}; use one of {STATUS_VOCABULARY}")
    current = _derived_value(raw, "status")
    if current == value:
        return None
    bom, body = split_bom(raw)
    lines = split_lines(body)
    span = _derived_span(lines)
    if span is not None:
        opened, closed, fenced = span
        keep = [
            line
            for index, line in enumerate(lines)
            if not (opened < index < closed and not fenced[index] and line.strip().startswith(b"status:"))
        ]
        raw = bom + b"".join(keep)
    if value is None:
        return raw
    return _upsert_derived_entry(raw, "status", value)


def _upsert_derived_entry(raw: bytes, key: str, value: str) -> bytes | None:
    """`key: value` into the derived block, or ``None`` when it is already there.

    One block per file. A second block would make the file's derived state ambiguous and leave no
    way to strip the machine's annotations back off. `key: value` is the identity, not `key` alone
    — a memo may legitimately contradict more than one other memo.
    """
    bom, body = split_bom(raw)
    newline = dominant_newline(body)
    entry = f"{key}: {value}".encode("utf-8")
    open_marker, close_marker = DERIVED_OPEN.encode("utf-8"), DERIVED_CLOSE.encode("utf-8")
    lines = split_lines(body)

    span = _derived_span(lines)
    if span is not None:
        opened, closed, fenced = span
        # `strip`, not `rstrip`: a human who hand-indented an entry still wrote that entry, and
        # matching it is what keeps a second run from adding a near-duplicate beside it. Values
        # carrying their own surrounding whitespace are refused upstream, so the two readings
        # differ only for lines this module did not write. Fenced lines are skipped for the same
        # reason the marker scan skips them: an example is not a declaration.
        if any(
            line.strip() == entry
            for index, line in enumerate(lines[opened + 1 : closed], start=opened + 1)
            if not fenced[index]
        ):
            return None
        lines.insert(closed, entry + line_terminator(lines[closed], newline))
        return bom + b"".join(lines)

    if _fenced_flags(lines)[1]:
        # CommonMark reads an unclosed fence as running to the end of the document, so appending
        # here really would put the machine's annotations inside the user's code block — where
        # the next run cannot see them, and appends another. Three runs, three blocks. The file's
        # structure is ambiguous and a human has to close the fence.
        # A CR-only special case used to live here, explaining that such a memo reads as a single
        # line so a leading fence marker spans the file. That was true only while `split_lines`
        # split on LF alone; it now splits on a lone CR too, matching the universal-newline
        # decoding every reader of a memo already gets. A CR-only file with a CLOSED fence is now
        # simply fine, and one with an open fence has an open fence — so the line endings are no
        # longer the cause and naming them would send a reader after the wrong thing.
        raise RewriteRefused(
            "refusing to write: a code fence is still open at the end of the file, so an "
            "appended derived block would land inside it and be invisible to the next run"
        )

    tail = body if (not body or body.endswith(b"\n")) else body + newline
    return (
        bom + tail
        + open_marker + newline
        + entry + newline
        + close_marker + newline
    )
