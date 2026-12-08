"""Decode Git scope output and identify changed lines for auditor briefs."""

from __future__ import annotations

import difflib
import re


HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
BINARY_RE = re.compile(r'^Binary files ("?a/.+|/dev/null) and ("?b/.+|/dev/null) differ$')
#: git's C-quoting of a path (`core.quotepath=off` still quotes quotes, backslashes and controls).
_C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}

def _unquote_c(text: str) -> str:
    """A git C-quoted path's inside, unescaped: `\\"`, `\\\\`, the control escapes, and octal bytes."""
    out = bytearray()
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            if following in _C_ESCAPES:
                out.append(_C_ESCAPES[following])
                index += 2
                continue
            octal = text[index + 1 : index + 4]
            if len(octal) == 3 and all(digit in "01234567" for digit in octal):
                out.append(int(octal, 8))
                index += 4
                continue
        out.extend(char.encode("utf-8"))
        index += 1
    return out.decode("utf-8", "replace")


def _header_path(raw: str, prefix: str) -> str | None:
    """The path a `---`/`+++`/`Binary files` side names, without `prefix`, or None for `/dev/null`.

    git ends a header path holding a space with a tab, and C-quotes a path holding a quote, a
    backslash or a control character; both forms are read back to the plain path.
    """
    name = raw.removesuffix("\t")
    if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
        name = _unquote_c(name[1:-1])
    return name[len(prefix) :] if name.startswith(prefix) else None


def _mode_only_path(rest: str) -> str | None:
    """The path of a `diff --git a/P b/P` line, when both sides name the same unquoted path."""
    if not rest.startswith("a/") or (len(rest) - 5) % 2:
        return None
    half = (len(rest) - 5) // 2
    path = rest[2 : 2 + half]
    return path if path and rest == f"a/{path} b/{path}" else None


def changed_lines(diff: str) -> dict[str, set[int] | None]:
    """Each file a `git diff --unified=0` touches, with its changed new-side lines (None: deleted).

    Headers are read only between `diff --git` and the first hunk, so a removed line whose text
    starts with `-- ` is never mistaken for a file header. A file whose change has no text hunks
    (a binary file, a mode change) is listed with no lines, so it is still in scope at file level.
    """
    changes: dict[str, set[int] | None] = {}
    in_header = False
    old: str | None = None
    current: str | None = None
    pending: str | None = None  # a mode-only path, kept only if its block names no other path

    def flush() -> None:
        if pending is not None and current is None:
            changes.setdefault(pending, set())

    for line in diff.splitlines():
        if line.startswith("diff --git "):
            flush()
            in_header, old, current = True, None, None
            pending = _mode_only_path(line[len("diff --git ") :])
        elif in_header and line.startswith("--- "):
            old = _header_path(line[4:], "a/")
        elif in_header and line.startswith("+++ "):
            new = _header_path(line[4:], "b/")
            current = new or old
            if current is not None:
                changes.setdefault(current, set() if new else None)
        elif in_header and (binary := BINARY_RE.match(line)):
            new = _header_path(binary.group(2), "b/")
            current = new or _header_path(binary.group(1), "a/")
            if current is not None:
                changes.setdefault(current, set() if new else None)
        elif line.startswith("@@"):
            in_header = False
            match = HUNK_RE.match(line)
            lines = changes.get(current) if current is not None else None
            if match is None or lines is None:
                continue
            start, count = int(match.group(1)), int(match.group(2) or 1)
            # A pure deletion (count 0) sits after line `start`; that line is where it happened.
            lines.update(range(start, start + count) if count else {max(start, 1)})
    flush()
    return changes


def _parse_batch(output: bytes, files: list[str]) -> dict[str, bytes | None]:
    """`git cat-file --batch` output for `files`, in request order: each blob's bytes, or None when
    the path did not exist at that revision."""
    blobs: dict[str, bytes | None] = {}
    position = 0
    for file in files:
        end = output.find(b"\n", position)
        if end < 0:
            break
        header = output[position:end].split()
        position = end + 1
        if len(header) == 3 and header[2].isdigit():
            size = int(header[2])
            blobs[file] = output[position : position + size] if header[1] == b"blob" else None
            position += size + 1
        else:
            blobs[file] = None  # "<spec> missing": the file is new since the base
    return blobs


def _changed_since(base: str | None, current: str) -> set[int]:
    """The 1-based lines of `current` that differ from `base` (every line when `base` is None),
    compared over `recall.anchors.normalize`, the text the anchors hash and number."""
    from recall.anchors import normalize

    new = normalize(current).split("\n")
    if base is None:
        return set(range(1, len(new) + 1))
    lines: set[int] = set()
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, normalize(base).split("\n"), new).get_opcodes():
        if tag != "equal":
            # A pure deletion (j1 == j2) sits after line j1; that line is where it happened.
            lines.update(range(j1 + 1, j2 + 1) if j2 > j1 else {max(j1, 1)})
    return lines
