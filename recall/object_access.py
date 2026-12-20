"""Decode local object paths and report reader access failures."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from recall.errors import RecallError


class ManifestVerificationError(RuntimeError, RecallError):
    """An object disappeared or no longer matches its immutable manifest entry."""


class ObjectNotAllowed(ManifestVerificationError):
    """An S3 URI lies outside the deployment-owned bucket and prefix allowlist."""


def _unc_supported() -> bool:
    """Whether this platform can address a `\\\\server\\share` path.

    A named seam rather than an inline `os.name` test, so a test can exercise the non-Windows
    refusal branch without patching `os.name` itself — which `pathlib` reads to choose its Path
    class, so patching it breaks every path operation in the process, including the reader's own.
    """
    return os.name == "nt"


def local_path_for(uri: str, *, resolve: bool = True) -> Path:
    """The local filesystem path a `file://` URI names, with no allowlist check.

    ⛔ **The single implementation of this decision.** `LocalObjectReader._resolve` calls it,
    and so does the desktop ingest path in `recall_mcp/service.py`. That second caller used to
    re-derive the answer with `urlparse` plus `unquote`, which the comments below explain is
    the WRONG decoder, and it dropped the UNC authority as well — so the reader and the caller
    deciding which carried-forward files exist gave different answers for a network-share
    corpus and for any percent-literal filename. Two answers to one question is the defect;
    being careful in both places is not a fix for it.

    Pass `resolve=False` when a confinement check must screen the decoded path before resolution.

    Raises `ObjectNotAllowed` for anything that is not a readable local `file://` URI. It never
    raises `ValueError`: a malformed URI is an answer (`no`), not a crash. A URI with an
    unbalanced `[` in the authority made `urlsplit` raise straight out of the desktop ingest's
    carry-forward loop and fail the whole upload, in the code written to make bad URIs
    harmless.
    """
    try:
        parsed = urlsplit(uri)
    except ValueError as exc:
        raise ObjectNotAllowed(f"{uri!r} is not a parseable URI ({exc})") from exc
    if parsed.scheme != "file":
        raise ObjectNotAllowed(f"{uri!r} is not a file:// object")
    # `url2pathname` ALONE. It already percent-decodes, so wrapping it in `unquote` decoded
    # twice and resolved a different file than the manifest named. Measured on 3.14/win32
    # against `Path.as_uri()` output: `hash#tag.md` resolved to `...\hash` and
    # `quest?ion.md` to `...\quest` (truncated at the decoded delimiter), while a file
    # genuinely named `percent%20literal.md` resolved to `percent literal.md` — a DIFFERENT
    # existing file. The containment check below still held, so nothing escaped the allowlist;
    # what broke is that legitimate corpus files became unreadable, reported as a checksum or
    # availability failure that named neither the file nor the cause.
    # The authority is part of the path for a UNC share, and dropping it silently rebased the
    # file onto the current local drive: `file://nas1/share/docs/a.md` resolved to
    # `\share\docs\a.md`, i.e. `C:\share\docs\a.md`. `Path("//nas1/share/...").as_uri()`
    # produces exactly that URI, so a network-share corpus, which is an ordinary thing to have
    # on the platform this targets, was unreadable. `localhost` and the empty authority both
    # mean "this machine" per RFC 8089 and must NOT be re-prefixed.
    # The UNC anchor is built here rather than handed back to `url2pathname` as a
    # `//authority/path` string. On 3.13+ that function re-splits what it is given and takes
    # the LOCAL branch whenever the authority is this machine's own hostname, so
    # `file://MYHOST/share/docs/a.md` — which `Path("//MYHOST/share/docs/a.md").as_uri()`
    # produces for a share on the local machine — collapsed back to `C:\share\docs\a.md`, the
    # exact defect the authority was carried to avoid. Decoding the path alone and prefixing
    # the anchor directly is version-independent.
    authority = unquote(parsed.netloc)
    try:
        local = url2pathname(parsed.path)
    except (OSError, ValueError) as exc:
        # The decode runs BEFORE the authority guard below, so guarding only the authority
        # left this hole open: a URI whose PATH begins with `//` (`file:////share/x.md`,
        # `file://localhost//share/x.md`) reads as an authority to 3.14's POSIX
        # `url2pathname` and raises `URLError`, which is an OSError and would propagate
        # untyped through `verify()` and `generation build`.
        #
        # `recall`'s own inventory cannot emit this form, because it calls `as_uri()` on
        # paths `candidate_files` has already resolved and `resolve()` collapses a POSIX `//`
        # root to `/`. Bare `Path("//share/x.md").as_uri()` DOES produce it on POSIX, so the
        # form is reachable from a hand-written or third-party manifest, and from any caller
        # that skips the resolve.
        raise ObjectNotAllowed(
            f"local object {uri!r} does not name a readable local path "
            f"({type(exc).__name__})."
        ) from exc
    if authority and authority.lower() != "localhost":
        if not _unc_supported():
            # 3.14's POSIX `url2pathname` raises `URLError` here, which is neither
            # `ObjectNotAllowed` nor `ManifestVerificationError` and would propagate untyped
            # through `verify()` and `generation build`. A UNC share is a Windows concept, so
            # this is refused in the reader's own vocabulary instead.
            raise ObjectNotAllowed(
                f"local object {uri!r} names the remote authority {authority!r}. "
                "A UNC share cannot be read on this platform; rewrite the manifest with a "
                "local path."
            )
        path = Path(f"//{authority}{local}")
    else:
        path = Path(local)
    return path.resolve() if resolve else path
