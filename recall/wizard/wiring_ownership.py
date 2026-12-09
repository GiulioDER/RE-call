"""Identify Claude Code project keys and the ownership of existing server entries."""

from __future__ import annotations

import re
from pathlib import Path


def _project_keys(projects: dict[str, object], project_root: Path) -> tuple[str, ...]:
    """Which `projects` keys this install belongs under, preferring the client's own spelling.

    ⚠️ **The client does NOT normalise this key, and one project can hold several spellings.**
    Measured 2026-08-19 on a real config with 313 project keys: the same directory appeared as both
    `C:\\Users\\...\\my project` and `C:/Users/.../my project`, which is
    what a native launch and a Git Bash launch produce. A local-scope entry written under a spelling
    the client does not use is invisible, with no error, which is the failure this whole change is
    removing.

    So every existing key that resolves to this directory is used, rather than one invented one. A
    project the user has never opened has no key at all, and only then is one invented from the
    resolved path.

    This runs under the configuration lock, so only keys whose last folder name matches this
    project's (as typed or as resolved, ignoring case) are resolved at all: resolving every key, one
    of which may name an offline network share, could hold the lock past the 30 s other writers
    wait. A spelling that reaches this folder under another final name (a junction or symlink named
    differently) is therefore not found; that is the accepted cost (owner decision 2026-11-06).
    """
    root = project_root.resolve()
    names = {project_root.name.casefold(), root.name.casefold()}
    matches = [
        key
        for key in projects
        if (_final_component(key) in names or "" in names) and _resolves_to(key, root)
    ]
    return tuple(matches) if matches else (str(root),)


def _final_component(key: str) -> str:
    """The last folder name of a key in either separator style, compared without case."""
    return re.split(r"[\\/]+", key.rstrip("\\/"))[-1].casefold()


def _resolves_to(key: str, resolved_root: Path) -> bool:
    try:
        return Path(key).resolve() == resolved_root
    except (OSError, ValueError):
        return False


def _written_by_this_project(existing: object, project_root: Path) -> bool:
    """Whether an entry already under this name came from an install of THIS project.

    Two judgements, and both were wrong in the first version of this function.

    **A missing `cwd` means the entry is NOT ours.** Every block this module writes carries one, so
    an entry without it was written by somebody else, by hand or by another tool. Treating "no cwd"
    as ours would silently replace a server the operator configured themselves, which is precisely
    the harm the conflict path exists to prevent.

    **Paths are compared RESOLVED.** A config that named the project relatively on one run and
    absolutely on the next would otherwise have its own previous install reported as a stranger, and
    the user would be told to rename a project that was already theirs.
    """
    if not isinstance(existing, dict):
        return False
    cwd = existing.get("cwd")
    if not isinstance(cwd, str):
        return False
    try:
        return Path(cwd).resolve() == project_root.resolve()
    except (OSError, ValueError):
        # A path the platform will not even parse cannot be shown to be ours, and guessing in the
        # permissive direction here overwrites somebody's configuration.
        return cwd == str(project_root)


def registered_server_dsn(entry: object) -> str | None:
    """The database selected by an MCP server definition, if it names one."""
    env = entry.get("env") if isinstance(entry, dict) else None
    if not isinstance(env, dict):
        return None
    dsn = env.get("RECALL_SERVING_DSN") or env.get("RECALL_DSN")
    return dsn if isinstance(dsn, str) else None


def _describe_owner(existing: object) -> str:
    """What to tell the user about the entry that is in the way, without pretending to know more."""
    if isinstance(existing, dict):
        cwd = existing.get("cwd")
        if isinstance(cwd, str):
            return f"cwd {cwd}"
    return "no cwd, so it was not written by this wizard"
