"""Which files an index run reads: the confined walk, the default exclusions and the glob rules.

Moved verbatim from `recall.index`, which re-exports every name; it never imports that module.
"""

from __future__ import annotations

import errno
import os
import stat as stat_module
from collections.abc import Iterable
from fnmatch import fnmatch
from pathlib import Path

from recall.confinement import within
from recall.extraction import (
    DOCUMENT_EXTENSIONS,
)
from recall.scope_predicates import _normalize_path
from recall.security_policy import SourceRule, SourceSecurityPolicy

DEFAULT_INDEX_GLOB = "**/*"
DEFAULT_MEMO_GLOB = "**/*.md"
_DEFAULT_INDEX_EXCLUDED_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "site-packages", "__pycache__"}
)
_DEFAULT_INDEX_EXCLUDED_NAMES = frozenset(
    {
        ".env",
        ".env.local",
        "tokens.json",
        "credentials.json",
        "secrets.json",
        "queries.json",
    }
)
_DEFAULT_INDEX_EXCLUDED_SUFFIXES = frozenset({".json", ".toml", ".yaml", ".yml"})


def _confined_to(root: Path, paths: Iterable[Path]) -> list[Path]:
    """Keep only the paths that REALLY live under `root` once symlinks are resolved.

    A caller that confines a path argument to an allowed root (as the MCP server does with
    ``RECALL_INDEX_ROOT``) has checked the argument, not the walk. The walk is a glob, and
    ``pathlib`` only gained ``recurse_symlinks`` — defaulting to False — in **3.13**, while this
    package supports **3.11+**. On 3.11 and 3.12 ``**`` follows directory symlinks, so a symlink
    planted inside an otherwise-confined root yields files from anywhere on the filesystem: the
    confinement check passes and the read happens anyway.

    Filtering on the RESOLVED path fixes it on every supported version and needs no version
    check, which is the point — a fix conditioned on the interpreter version is one refactor away
    from being wrong on the version nobody tests. It also covers the plain file symlink, which
    ``recurse_symlinks`` does not.

    Escapes are dropped silently rather than raising: a symlink out of the tree is a corpus
    layout choice, not an attack in progress, and a single stray link should not make the whole
    corpus unindexable.
    """
    return [p for p, _stat in _confined_with_stats(root, paths)]


#: The stat failures `Path.is_file` reads as "not a file" (pathlib's own list, Python 3.11 to 3.13);
#: any other error (permission, I/O) raised from it and must still raise here.
_NOT_A_FILE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})
_NOT_A_FILE_WINERRORS = frozenset({21, 123, 1921})  # not ready, invalid name, link loop


def _confined_with_stats(root: Path, paths: Iterable[Path]) -> list[tuple[Path, os.stat_result]]:
    """`_confined_to`, keeping the stat each regular-file check already took.

    `is_file()` stats the file and discards the answer; a caller that needs size and mtime would
    then stat it again. Same filter, same order, same errors: a missing or looping file is "not a
    file", and a permission or I/O error raises, exactly as `is_file` behaves.
    """
    kept: list[tuple[Path, os.stat_result]] = []
    for p in paths:
        resolved = within(root, p)
        if resolved is None:
            continue
        try:
            found = resolved.stat()
        except ValueError:  # an embedded NUL; `is_file` reads it as "not a file"
            continue
        except OSError as exc:
            if exc.errno in _NOT_A_FILE_ERRNOS or getattr(exc, "winerror", None) in _NOT_A_FILE_WINERRORS:
                continue
            raise
        if stat_module.S_ISREG(found.st_mode):
            kept.append((p, found))
    return kept


def _default_walk(root: Path) -> Iterable[Path]:
    """Walk the safe default corpus while pruning hidden and tool directories early."""
    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in _DEFAULT_INDEX_EXCLUDED_DIRS and not name.startswith(".")
        ]
        yield from (Path(directory) / name for name in filenames)


def _glob_walk(root: Path, glob: str) -> Iterable[Path]:
    """`root.glob(glob)`, without the tool directories the default walk prunes.

    The wizard's corpora walk `**/*.py` and `**/*.md`, not the default glob, and a code folder that
    is a repository root holds a `.venv` or `node_modules`: every vendored file was read, hashed,
    chunked and embedded three times over (measured 2026-11-04: listing 31,391 `.py` files of one
    site-packages took 22.4s before any was opened). The common `**/<pattern>` form is walked with
    those directories pruned before they are entered; any other glob is filtered afterwards. Hidden
    directories are NOT pruned here, as before: only the default scan treats them as private.
    """
    tail = glob.removeprefix("**/")
    if glob.startswith("**/") and "/" not in tail:
        for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            dirnames[:] = [name for name in dirnames if name not in _DEFAULT_INDEX_EXCLUDED_DIRS]
            yield from (Path(directory) / name for name in filenames if fnmatch(name, tail))
        return
    for path in root.glob(glob):
        if not any(part in _DEFAULT_INDEX_EXCLUDED_DIRS for part in path.relative_to(root).parts[:-1]):
            yield path


def _matches_glob(file: Path, glob: str) -> bool:
    """Whether a directory walk under `glob` would have yielded `file`.

    Compared against the glob's LAST component (`**/*.md` -> `*.md`), because that is the only
    part that constrains the file itself — the leading `**/` says where to look, not what to
    accept, and a file named directly has no walk root to anchor it against. `PurePath.match` is
    deliberately not used: its handling of a leading `**` differs across the supported 3.11-3.13
    range, and a confinement rule that means different things on different interpreters is the
    kind of fix that is one upgrade away from being wrong.
    """
    return fnmatch(file.name, glob.rsplit("/", 1)[-1])


def _safe_default_file(root: Path, path: Path, glob: str) -> bool:
    if glob != DEFAULT_INDEX_GLOB:
        return True
    relative = path.relative_to(root)
    if any(part in _DEFAULT_INDEX_EXCLUDED_DIRS or part.startswith(".") for part in relative.parts[:-1]):
        return False
    return (
        not path.name.startswith(".")
        and path.name.casefold() not in _DEFAULT_INDEX_EXCLUDED_NAMES
        and path.suffix.lower() not in _DEFAULT_INDEX_EXCLUDED_SUFFIXES
    )


def _safe_link_target(root: Path, path: Path, glob: str) -> bool:
    """Whether the file a link in the walk READS passes the default scan's own file rules.

    The walk lists a file symlink under the link's name, and every rule above judges that name,
    while the read follows the link. So `notes.md -> .env` passed as `notes.md` and indexed the
    `.env` it points at, searchable under the innocent name (CCA SEC-001). The single-file branch
    of `candidate_files` already judges the resolved file; this holds the walk to the same rule.

    The target's name and suffix, and the tool directories, are checked; a plain dot-directory
    above the target is not, because an in-root link into one is a supported layout (the lite
    refresh keys such a memo by the link: `tests/test_lite_refresh.py`). Under a source security
    policy the indexer also requires that one rule govern both the link and its target.
    """
    if glob != DEFAULT_INDEX_GLOB:
        return True
    target = path.resolve()
    if target == path:
        return True
    relative = target.relative_to(root)
    if any(part in _DEFAULT_INDEX_EXCLUDED_DIRS for part in relative.parts[:-1]):
        return False
    return (
        not target.name.startswith(".")
        and target.name.casefold() not in _DEFAULT_INDEX_EXCLUDED_NAMES
        and target.suffix.lower() not in _DEFAULT_INDEX_EXCLUDED_SUFFIXES
        and target.suffix.lower() in DOCUMENT_EXTENSIONS
    )


def _governing_rule(policy: SourceSecurityPolicy, source: str) -> SourceRule | None:
    """The rule that decides `source`: the longest matching prefix, as `SourceSecurityPolicy.decide`.

    Two paths under one rule share its principals, purposes, egress and redactions, which is the
    only condition under which a link may store one file under the other's path (CCA SEC-001).
    """
    normalized = _normalize_path(source)
    matches = [
        rule for rule in policy.rules
        if normalized == rule.prefix or normalized.startswith(rule.prefix + "/")
    ]
    return max(matches, key=lambda rule: (len(rule.prefix), rule.prefix), default=None)


def _directory_candidates(root: Path, glob: str) -> list[tuple[Path, os.stat_result]]:
    """The directory branch of `candidate_files`, each path with the stat its check took."""
    paths = _default_walk(root) if glob == DEFAULT_INDEX_GLOB else _glob_walk(root, glob)
    return sorted(
        (
            (p, found) for p, found in _confined_with_stats(root, paths)
            if (glob != DEFAULT_INDEX_GLOB or p.suffix.lower() in DOCUMENT_EXTENSIONS)
            and _safe_default_file(root, p, glob)
            and _safe_link_target(root, p, glob)
        ),
        key=lambda pair: pair[0],
    )


def candidate_files_with_stats(root: str | Path, glob: str = DEFAULT_INDEX_GLOB) -> list[tuple[Path, os.stat_result]]:
    """`candidate_files` for a directory, each file with its stat: the same list, walked once.

    For a caller that measures the tree (the lite refresh's snapshot) and would otherwise stat
    every file a second time. A directory only: a single-file root goes through `candidate_files`.
    """
    resolved = Path(root).resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"{str(resolved)!r} is not a directory")
    return _directory_candidates(resolved, glob)


def candidate_files(path: str | Path, glob: str = DEFAULT_INDEX_GLOB) -> list[Path]:
    """Return the confined, sorted supported file list that `index_path(path, glob)` indexes.

    A pure filesystem walk: it only `stat`s and `resolve`s paths — no file is opened, no chunker
    runs, no embedding is requested. This is what lets a caller MEASURE a tree (file count, total
    bytes) and refuse to index it before spending anything, using the exact same walk `index_path`
    uses, so the measurement can never diverge from what would actually be indexed.

    A SINGLE FILE is held to the same glob as a directory walk, and that is a security boundary
    rather than a consistency nicety. This branch used to return the file unconditionally, so the
    `**/*.md` filter that a walk applies simply did not exist for a path naming one file — while
    the caller that most needs it (`recall_index`, whose `RECALL_INDEX_ROOT` defaults to the
    server's own working directory) can only ever name one path. `.env` and a relative
    `tokens.json` both live in exactly that directory, the latter holding plaintext bearer tokens
    for OTHER tenants, and both were indexable and therefore searchable.

    Refused LOUDLY, not filtered to an empty list: `index_path` would report "indexed 0 file(s)"
    and exit 0, which is the same silence the prune guard exists to break — and here it would be
    reporting success for a request that was actually blocked. The message names `--glob`, so the
    legitimate case it also catches (`recall index somefile.py`) has an obvious way forward.
    """
    root = Path(path).resolve()
    if root.is_dir():
        return [p for p, _stat in _directory_candidates(root, glob)]
    if not _matches_glob(root, glob):
        raise ValueError(
            f"{str(root)!r} does not match the glob {glob!r}, so it is not part of this corpus. "
            f"Indexing a file reads it into memory that `recall_search` can return verbatim, so "
            f"a path is admitted only when the corpus pattern claims it. Pass an explicit glob "
            f"(CLI: --glob) if this file type really is your corpus."
        )
    if not _safe_default_file(root.parent, root, glob):
        raise ValueError(
            f"{str(root)!r} is excluded from the safe default document scan "
            f"(glob {glob!r}); "
            "pass an explicit --glob if it is intentionally part of the corpus"
        )
    if glob == DEFAULT_INDEX_GLOB and root.suffix.lower() not in DOCUMENT_EXTENSIONS:
        raise ValueError(
            f"{str(root)!r} has unsupported suffix {root.suffix or '<none>'!r}; "
            "the indexer accepts text, code, PDF, Office, spreadsheet, presentation, email, "
            "HTML, CSV, and TSV sources"
        )
    return [root]
