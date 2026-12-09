"""Find repository files named in a prompt without following links."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

#: Bounds on what the scope reads, so a huge prompt or diff cannot spend the budget on paths.
MAX_NAMED_FILES = 50
MAX_NAMED_TOKENS = 400
# A junction's reparse tag. `stat.IO_REPARSE_TAG_MOUNT_POINT` exists only on Windows, and so does
# `st_reparse_tag`, so elsewhere the comparison is simply never true.
JUNCTION_REPARSE_TAG = 0xA0000003


PATH_TOKEN_RE = re.compile(r"[\w./\\-]+\.[A-Za-z0-9]{1,10}")
DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _unlinked_lstat(root: Path, parts: list[str]) -> os.stat_result | None:
    """`lstat` of `root` joined with `parts`, or None when it is missing or any component below
    `root` is a symbolic link or a junction.

    The components are looked up one at a time from the top, so no call ever traverses a link: a
    link committed to an audited repository can point at a UNC path, and following it (to resolve
    or even to stat the path) makes Windows authenticate to that host, as SEC-002 found for a
    prompt-chosen path. `root` itself is the user's checkout and is not checked.

    Each component must also name exactly one child of the path above it. A changed file's name
    comes from a git tree, which a malicious commit can fill with anything: on Windows
    `root / "\\\\host\\share\\x.py"` IS that UNC path, a drive replaces `root`, and a backslash or
    a `..` climbs out of it. A colon is refused on Windows too (a drive or a data stream).
    """
    path = root
    result: os.stat_result | None = None
    for part in parts:
        child = path / part
        if part in ("", ".", "..") or child.parent != path or child.name != part or (os.name == "nt" and ":" in part):
            return None
        path = child
        try:
            result = os.lstat(path)
        except OSError:
            return None
        if stat.S_ISLNK(result.st_mode) or getattr(result, "st_reparse_tag", 0) == JUNCTION_REPARSE_TAG:
            return None
    return result


def named_files(prompt: str, root: Path) -> list[str]:
    """Repository-relative paths of the files `prompt` names that exist in `root`, in order.

    Every token is checked lexically before any filesystem call, so a prompt-chosen path outside
    the repository is never touched: on Windows even resolving a UNC path (``//host/share/x.py``)
    authenticates to that host, which could send the user's credentials anywhere. An absolute
    token counts only when it spells out a path under `root` (case-insensitively on Windows). A
    path that passes must then be a regular file reached through no link (`_unlinked_lstat`),
    since the repository's own content is not trusted either; only then is it resolved, so the
    name is the one git and the records use, in the file system's own case. At most
    `MAX_NAMED_TOKENS` distinct tokens reach the file system, so a prompt that pastes a long
    listing cannot spend the budget on it (measured 2026-10-22: 4000 tokens cost 6.6 s).
    """
    found: list[str] = []
    seen: set[str] = set()
    fold = str.casefold if os.name == "nt" else str
    root_text = fold(DRIVE_RE.sub("", root.as_posix()).rstrip("/"))
    try:
        resolved_root = root.resolve()
    except OSError:
        return found
    for token in PATH_TOKEN_RE.findall(prompt):
        token = token.replace("\\", "/")
        if token in seen:
            continue
        if len(seen) >= MAX_NAMED_TOKENS:
            break
        seen.add(token)
        if token.startswith("/"):
            if not root_text or not fold(token).startswith(root_text + "/"):
                continue
            token = token[len(root_text) + 1 :]
        parts = [part for part in token.split("/") if part not in ("", ".")]
        if not parts or ".." in parts:
            continue
        found_stat = _unlinked_lstat(root, parts)
        if found_stat is None or not stat.S_ISREG(found_stat.st_mode):
            continue
        try:
            resolved = root.joinpath(*parts).resolve()
            relative = resolved.relative_to(resolved_root).as_posix()
            if relative in found:
                continue
        except (OSError, ValueError):
            continue
        found.append(relative)
        if len(found) >= MAX_NAMED_FILES:
            break
    return found
