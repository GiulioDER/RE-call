"""Memo discovery, confinement and authored supersession within a corpus folder."""
from __future__ import annotations

from pathlib import Path

from recall.confinement import confined, within
from recall.document import parse_document
from recall.frontmatter import encodable_name, supersedes_targets
from recall.supersession import reference_path_key, reference_stem_key, resolve_reference


def is_memo_name(root: Path, path: Path) -> bool:
    """Whether resolved `path`, inside resolved `root`, is a name `memo_files` would list.

    A `.md` file outside every dot directory: never `.git/config`, an `.obsidian` settings file,
    the `.recall` sidecar or a text file that a typed URL names.
    """
    return path.suffix.lower() == ".md" and not any(part.startswith(".") for part in path.relative_to(root).parts)


def memo_path(root: Path, name: str) -> Path | None:
    """The memo `name` names inside `root`, or None: the one rule the dashboard's readers share.

    An anchored name (absolute, drive, UNC) is refused before any filesystem call, then the
    resolved path must stay inside the root, be a file, and be a name `memo_files` lists.
    """
    path = confined(root, name)  # anchored names refused before any filesystem call
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        return path if is_memo_name(root.resolve(), path) else None
    except (OSError, ValueError):  # ValueError: a NUL in a name stand-in
        return None


def already_declared(root: Path, stale: str, replacing: str) -> bool:
    """Whether the newer memo already declares the stale one, by the rule search resolves it with.

    Each declaration is resolved by `recall.supersession.resolve_reference`, search's own rule: a
    reference that names a folder matches by path, a bare name only when no other memo shares it.
    By file name alone, a declaration of `a/notes.md` hid a claim about `b/notes.md` from the
    queue, as "already decided", while search left `b/notes.md` live (DAT-005).
    """
    path = memo_path(root, replacing)
    if path is None:
        return False
    try:
        meta = parse_document(path.read_text(encoding="utf-8-sig")).meta
    except (OSError, ValueError):  # ValueError: a decode failure, or a NUL in a name stand-in
        return False
    wanted = reference_path_key(stale)
    stem = reference_stem_key(stale)
    targets = [t for t in supersedes_targets(meta.get("supersedes")) if reference_stem_key(t) == stem]
    if not targets:
        return False
    names = [encodable_name(p.relative_to(root).as_posix()) for p in memo_files(root)]
    claimant = reference_path_key(replacing)
    # The claimant spelled as the folder lists it, so the resolver leaves it out by name.
    own = next((name for name in names if reference_path_key(name) == claimant), encodable_name(replacing))
    if not any(reference_stem_key(name) == stem and reference_path_key(name) != claimant for name in names):
        return True  # the stale memo is not in this folder: no other memo the name could mean
    for target in targets:
        status, found = resolve_reference(target, names, own)
        if status == "resolved" and [reference_path_key(name) for name in found] == [wanted]:
            return True
    return False


def paths_by_stem(root: Path) -> dict[str, list[str]]:
    """Every memo's folded path, by its folded stem, as search indexes them."""
    by_stem: dict[str, list[str]] = {}
    for path in memo_files(root):
        name = encodable_name(path.relative_to(root).as_posix())
        by_stem.setdefault(reference_stem_key(name), []).append(reference_path_key(name))
    return by_stem


def memo_files(root: Path) -> list[Path]:
    """Every memo under the root, skipping dot directories such as the `.recall` sidecar."""
    return sorted(
        path
        for path in root.rglob("*.md")
        if path.is_file()
        and within(root, path) is not None
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )
