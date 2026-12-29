"""Whether a path really lies under a root: the one containment check for reads and writes (M3).

CCA's `access-control` class holds 35 confirmed RE-call findings, 20 of them P1 (measured
2026-11-04), and about half are one shape: each reader checked containment its own way, and some
way was wrong. The check ran on a link's name rather than its target, or after `Path.resolve()` had
already opened a UNC path (on Windows that contacts the host and sends the user's credentials), or
without refusing a drive-relative name such as `C:x`. Every reader under a root calls this module
instead. The ast-grep rule `containment-via-confined` refuses a hand-written `is_relative_to`, and
`scripts/check_unconfined_paths.py` counts, per file, accesses on a path joined or walked under a
root by hand. That script is a net, not a proof: its docstring says what it does not see.

- `confined(root, name)`: a NAME a caller supplies, joined under the root. Anything that names its
  own root, drive or share is refused before any filesystem call.
- `resolved_within(root, path)`: `within`, except that a path or root that cannot be resolved
  raises instead of returning None, for a caller that must tell "outside the root" from "cannot
  be reached".
- `within(root, path)`: a path already under the root by construction (a walk, a glob), or an
  absolute path a caller supplies. A drive-relative path, or a UNC share other than the root's, is
  refused before resolving, and the decision is made on the resolved target, so a symlink or
  junction that leaves the root is out.

Both return the RESOLVED path, or None. Read the returned path, never the one you passed in: a
decision made on a link's name and a read through its target is the confused deputy this exists to
prevent.
"""

from __future__ import annotations

from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath


def anchored(text: str) -> bool:
    """Whether a path names its own root, drive or share, so joining it would leave the root.

    Checked before any filesystem call: on Windows `resolve()` opens a UNC path such as
    `\\\\host\\share\\x` (or `//host/share/x`) to follow links, which contacts that host and sends the
    user's credentials, so a containment check that follows the resolve comes too late.
    """
    for flavour in (PureWindowsPath, PurePosixPath):
        candidate = flavour(text)
        if candidate.anchor or candidate.drive:
            return True
    return False


def is_full_source(name: str) -> bool:
    """Whether `name` is a full source path or a URI, not the file name of a memo.

    Narrower than `anchored`: a stored source is always rooted or a URI, and a drive without a root
    (`q:notes.md`) or a root without a drive (`\\x.md`) begins an ordinary file name on Linux.
    """
    windows = PureWindowsPath(name)
    # Not `is_absolute()`: since Python 3.13 it is also true of any two leading backslashes.
    return PurePosixPath(name).is_absolute() or bool(windows.drive and windows.root) or "://" in name


def remote_elsewhere(root: PurePath | str, path: PurePath | str) -> bool:
    """Whether resolving `path` would leave `root`'s machine or drive: a UNC share other than the
    one `root` is on (resolving it contacts that host), or a drive-relative name such as `C:x`
    (another drive's working directory). Refused even where absolute paths are allowed. A walk under
    a root on a share stays on that share, so its paths are not refused."""
    windows = PureWindowsPath(str(path))
    if windows.drive and not windows.root:
        return True
    return windows.drive.startswith("\\\\") and (
        windows.drive.casefold() != PureWindowsPath(str(root)).drive.casefold()
    )


def resolved_within(root: Path, path: PurePath | str) -> Path | None:
    """`path` resolved, if it lies under `root` resolved; None when it does not.

    Raises `OSError`, `RuntimeError` (a link loop before Python 3.13) or `ValueError` when either
    cannot be resolved: that is not an answer about containment.
    """
    if remote_elsewhere(root, path):
        return None
    resolved = Path(path).resolve()
    boundary = root.resolve()
    return resolved if resolved.is_relative_to(boundary) else None


def within(root: Path, path: PurePath | str) -> Path | None:
    """`path` resolved, if it lies under `root` resolved; None otherwise or when it cannot resolve."""
    try:
        return resolved_within(root, path)
    except (OSError, RuntimeError, ValueError):
        return None


def confined(root: Path, name: PurePath | str) -> Path | None:
    """The file a caller-supplied `name` names under `root`, resolved, or None if it leaves it."""
    if anchored(str(name)):
        return None
    return within(root, root / name)
