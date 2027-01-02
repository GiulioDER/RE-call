"""Shared storage helpers for staged uploads."""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Sequence
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

from recall.confinement import confined, within
from recall.observability import get_logger

_LOG = get_logger("desktop.uploads")


def _location(source: str, *, resolve: bool = True) -> str:
    """Where a source is, as one comparable string, with local path segments folded by default.

    A `file://` URI becomes the local path it names through `recall.object_access.local_path_for`, the
    one decoder for that question. It keeps a Windows drive letter (`file:///C:/x` is `C:/x`;
    `urlsplit` gave `/C:/x`, so no path prefix ever matched the `as_uri()` sources desktop ingest
    and manifests store) and a UNC host (`file://nas1/share/x` is `//nas1/share/x`, not a local
    `/share/x`). A file URI it refuses stays as written, which matches no path prefix. Any other
    URI is `scheme://netloc/path` with its path unquoted and NOT folded: in an object store `//`
    and `..` are characters of a key, so `s3://b/memory/../x.md` is an object under `memory/`
    (review of PR 935, 2026-10-18; review of PR 946, 2026-10-19).
    """
    if "://" not in source:
        path = Path(source).as_posix()
        return _fold(path) if resolve else path
    parts = urlsplit(source)
    if parts.scheme == "file":
        from recall.object_access import ObjectNotAllowed, local_path_for

        try:
            if resolve:
                return _fold(local_path_for(source).as_posix())
            return local_path_for(source, resolve=False).as_posix()
        except ObjectNotAllowed:
            return source
    return f"{parts.scheme}://{parts.netloc}{unquote(parts.path)}"


def _fold(path: str) -> str:
    """A local `path` with `.` and `..` folded, so a file cannot sit under an admitted prefix by
    spelling alone: `/root/memory/../docs/x.md` is `/root/docs/x.md`. Never an object key's path."""
    return posixpath.normpath(path) if path else path


def _runs_through_uploads(parts: Sequence[str], tenant: str) -> bool:
    """Whether a path passes through `uploads/<tenant>/`, where every `recall_ingest` upload is
    staged below an index root (`recall.uploads._tenant_uploads_root`).

    Compared without case: on a case-insensitive filesystem staging writes into an `Uploads/`
    that already exists, and the indexed path carries that case. It only ever fails closed.
    """
    folded = tenant.casefold()
    return any(
        parts[i].casefold() == "uploads" and parts[i + 1].casefold() == folded
        for i in range(len(parts) - 1)
    )


def source_location(source: str, *, resolve: bool = True) -> str:
    """`source` as one comparable local path or URI (`_location`): a `file://` URI decoded, so
    `my%20notes.md` reads `my notes.md` and ends in the file name a chunk records.

    Pass `resolve=False` to check a local path's spelling without filesystem access.
    Parent segments are preserved so the caller can check them before following links.
    """
    return _location(source, resolve=resolve)


def in_upload_staging(source: str, tenant: str) -> bool:
    """Whether `source` lies under `uploads/<tenant>/`, where `recall_ingest` stages every upload,
    read with the one location decoder (`_location`), as `StatingRule.admits` reads it."""
    return _runs_through_uploads(Path(_location(source)).parts, tenant)


def _tenant_uploads_root(tenant: str, *, create: bool = False) -> Path:
    """Locate an unambiguous tenant directory, including existing legacy names."""
    if tenant in {"", ".", ".."} or "/" in tenant or "\x00" in tenant:
        raise ValueError("tenant ID is not a safe upload directory name")
    # Legacy POSIX staging could write native single components that are invalid on
    # Windows. Keep those exact directories erasable while new staging stays portable.
    if (create or os.name == "nt") and (
        tenant.endswith((".", " "))
        or re.search(r'[\\:*?"<>|\x00-\x1f]', tenant)
        or PureWindowsPath(tenant).is_reserved()
    ):
        raise ValueError("tenant ID is not a safe upload directory name")
    index_root = Path(os.environ.get("RECALL_INDEX_ROOT", ".")).resolve()
    uploads = confined(index_root, "uploads")
    if uploads is None or uploads.parent != index_root or uploads.name.casefold() != "uploads":
        raise ValueError("invalid upload directory")
    root = within(uploads, uploads / tenant)
    if root is None or root.parts != (uploads / tenant).parts:
        raise ValueError("tenant upload directory has a conflicting filesystem identity")
    if create:
        root.mkdir(parents=True, exist_ok=True)
    if root.exists() and not any(entry.name == tenant for entry in uploads.iterdir()):
        raise ValueError("tenant upload directory has a conflicting filesystem identity")
    return root


def delete_staged_sources(tenant: str, sources: Iterable[str]) -> int:
    """Unlink staged files after erasure; report any failed unlink after trying the rest."""
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    uploads_root = _tenant_uploads_root(tenant)
    removed = 0
    failed = False
    touched_dirs: set[Path] = set()
    for source in sources:
        raw = str(source)
        if raw.startswith("file://"):
            raw = url2pathname(urlsplit(raw).path)
        path = within(uploads_root, raw)
        if path is None:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            _LOG.warning("could not remove staged file for a forgotten source: %s", path)
            failed = True
            continue
        removed += 1
        touched_dirs.add(path.parent)
    for directory in touched_dirs:
        try:
            directory.rmdir()
        except OSError:
            pass
    if failed:
        raise OSError("staged upload cleanup incomplete")
    return removed
