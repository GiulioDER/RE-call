"""One audited implementation of "replace a file the user wrote, or leave it alone".

Two modules in this package now edit a memo in place — `recall/fix.py`, which declares a
`supersedes:` edge a memo already states in prose, and `recall/rewrite.py`, which writes back a
reviewed promotion. Both are writing over a document nobody else has a copy of.

Every step below is load-bearing: a stage (from `mkstemp`, except on Windows) in the target's
own directory so the swap is a same-filesystem rename, `fsync` so the staged bytes are on the
platter before the rename claims they are, ownership preservation and `copymode` (on Windows, the
access list instead) so the swap retains the user's metadata, and `os.replace` so the target is
either the old file or the new one and never a truncation in between. A second copy of that
sequence is how one of them ends up without the `copymode` — so there is one copy,
here, and the callers import it.

**Bytes only, deliberately.** There was an `atomic_write_text` here and it is gone. Text mode
applies the platform's newline translation, so an identical `str` becomes a different file on
Windows than on Linux — which is exactly how `recall/fix.py` came to rewrite every line ending in
a memo it was asked only to add one line to. A caller that has measured a document's existing
terminators must not have them silently replaced on the way out, and the way to guarantee that is
to give callers no text-mode door to walk through.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def atomic_write_bytes(
    path: Path, data: bytes, *, private: bool = False, require_directory_sync: bool = False,
) -> None:
    """Replace `path` atomically, preserving the original on failures before replacement.

    Existing files with multiple hard links are refused. An existing file keeps its owner, group
    and mode, and on Linux its ACL and the other extended attributes this process can list; the
    write is refused if one of them cannot be kept. It is also refused if the file's owner, group
    or mode differs after they have been copied. With ``private=True``, retain the staging
    file's owner and permissions for credentials. On Windows an existing file keeps its access list
    either way; the write is refused, and the file left as it was, if that list cannot be kept,
    does not allow the replacement, or differs when read again after the content is written. With
    ``require_directory_sync=True``, a parent-directory sync error after replacement propagates to
    the caller.

    `Path.write_bytes` opens the target with mode ``'wb'``, which truncates it to zero bytes at
    open — before a single byte of new content is written. A crash / disk-full / I/O error in that
    window leaves the original truncated or half-written and unrecoverable. Instead, stage the new
    content in a sibling temp file and replace the target in a single ``os.replace``. The
    temporary file is cleaned up on exit.

    Bytes rather than text is the whole point of this being the primitive. Text mode applies the
    platform's newline translation, so an identical `str` becomes different files on Windows and
    Linux, and a caller that has just gone to the trouble of measuring a memo's existing line
    endings would have them overwritten on the way out.
    """
    # Resolved BEFORE staging, so both the temp file's directory and the rename act on the real
    # document. `os.replace` does not follow a symlink: pointed at one it destroys the link and
    # leaves a regular file shadowing the memo, which then silently diverges from the file the
    # user is actually editing. Vaults that link notes in from another tree are common enough.
    path = Path(os.path.realpath(path))
    with _staged_bytes(path, data, replacing=True) as (tmp_name, access_list):
        try:
            existing = path.stat()
        except FileNotFoundError:
            existing = None
        if existing is not None:
            _require_single_link(path, existing)
        if existing is not None and not private:
            if sys.platform != "win32":
                # chown can clear special mode bits, so preserve ownership before copymode.
                os.chown(tmp_name, existing.st_uid, existing.st_gid)
            if sys.platform == "linux":
                # Before copymode: the group bits of a file with an ACL are the ACL's mask, so
                # setting them first would open the new content to a group the ACL refuses.
                # The folder's ACL or the umask can deny the owner the write access that setting
                # a user attribute needs.
                os.chmod(tmp_name, 0o600)
                _copy_output_xattrs(path, tmp_name)
            if sys.platform != "win32":
                # Off Windows, mkstemp creates the temp file 0600; carry the original's permission
                # bits over so the atomic swap does not silently tighten the user's memo. Windows
                # has only a read only bit, and refuses to replace a file that has it.
                shutil.copymode(path, tmp_name)
            # The ACL and the mode are read separately, so a change between the readings could mix
            # two versions. A change that is undone before this reading is not seen.
            now = path.stat()
            before = (existing.st_mode, existing.st_uid, existing.st_gid)
            if (now.st_mode, now.st_uid, now.st_gid) != before:
                raise OSError(
                    f"{path} changed owner or permissions while it was being replaced; try again"
                )
        _require_same_access_list(path, tmp_name, access_list)
        os.replace(tmp_name, path)  # atomic on POSIX and on Windows for a same-directory target
    _flush_directory(path.parent, required=require_directory_sync)


def atomic_create_bytes(path: Path, data: bytes) -> None:
    """Publish complete bytes at an unoccupied path without resolving or replacing the leaf."""
    with _staged_bytes(path, data) as (staged, _):
        if os.name == "nt":
            os.rename(staged, path)
        else:
            os.link(staged, path)
    _flush_directory(path.parent)


def atomic_publish_bytes(path: Path, data: bytes) -> None:
    """Publish a regular output with normal file creation permissions.

    Follow symlinks to the output, and require write access to an existing target.
    Hard-linked outputs cannot be replaced without splitting their aliases. Publishers
    coordinate through a stable sibling lock from metadata lookup through replacement.
    On Windows an existing output keeps its access list; the write is refused, and the file left
    as it was, if that list cannot be kept, does not allow the replacement, or differs when read
    again after the content is written.
    """
    target = path.resolve()
    # Off Windows, mkstemp would give a newly published file mode 0600 instead of applying the
    # caller's umask to 0666. The private sibling directory inherits the group
    # policy of the destination directory and keeps the normal-mode stage private.
    with _manifest_output_lock(target), tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".recall-output-", ignore_cleanup_errors=True,
    ) as stage_dir:
        staged = Path(stage_dir) / "output"
        if sys.platform == "win32":
            # UNCONFINED: a fixed name in the private directory created above
            stage = open(staged, "wb", opener=_open_unshared)
        else:
            stage = staged.open("wb")
        with stage as handle:
            access_list = _keep_access_list(target, staged)
            handle.write(data)
            handle.flush()
            _preserve_output_metadata(target, staged, handle.fileno())
            os.fsync(handle.fileno())
        _require_same_access_list(target, staged, access_list)
        os.replace(staged, target)
    _flush_directory(target.parent)


def _open_output_lock(path: str, flags: int) -> int:
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(path, flags, 0o666)


@contextmanager
def _manifest_output_lock(target: Path) -> Iterator[None]:
    from recall.file_lock import wait_for_lock

    name = target.name.rstrip(" .") if os.name == "nt" else target.name
    # Aliases on case-insensitive or normalization-insensitive filesystems take the same lock.
    normalized = unicodedata.normalize("NFC", name.casefold())
    if re.fullmatch(r"\.recall-output-[0-9a-f]{64}\.lock", normalized):
        raise OSError(f"{target} uses a reserved manifest lock name")
    key = hashlib.sha256(os.fsencode(normalized)).hexdigest()
    lock_path = target.with_name(f".recall-output-{key}.lock")
    # Keep the sidecar inode so every waiting publisher acquires the same lock.
    if lock_path.is_symlink():
        raise OSError(f"{lock_path} is not a regular manifest lock file")
    with open(lock_path, "a+b", opener=_open_output_lock) as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise OSError(f"{lock_path} is not a regular manifest lock file")
        with wait_for_lock(lock) as held:
            if not held:
                raise OSError(f"another publisher holds the manifest output lock for {target}; retry")
            yield


def _require_replaceable_output(path: Path, info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path} is not a regular file")
    _require_single_link(path, info)


def _require_single_link(path: Path, info: os.stat_result) -> None:
    if info.st_nlink != 1:
        raise OSError(f"{path} has multiple hard links; choose a different output path")


def _preserve_output_metadata(path: Path, staged: Path, staged_fd: int) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    _require_replaceable_output(path, info)
    flags = os.O_WRONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        _require_replaceable_output(path, info)
        if os.name != "nt":
            staged_info = os.fstat(staged_fd)
            if (staged_info.st_uid, staged_info.st_gid) != (info.st_uid, info.st_gid):
                os.chown(staged, info.st_uid, info.st_gid)
        os.chmod(staged, stat.S_IMODE(info.st_mode))
        if sys.platform == "linux":
            _copy_output_xattrs(fd, staged_fd)
    finally:
        os.close(fd)


def _output_xattr_names(file: Path | str | int) -> set[str]:
    try:
        return set(os.listxattr(file))
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        return set()


def _copy_output_xattrs(source: Path | int, staged: str | int) -> None:
    # Creation can inherit an ACL or label from the directory. Reconcile attributes
    # after chown, which can clear some of them. The ACL goes last: it can take away the
    # owner's write access, which setting a user attribute needs.
    desired = _output_xattr_names(source)
    inherited = _output_xattr_names(staged)
    for name in sorted(inherited - desired):
        os.removexattr(staged, name)
    for name in sorted(desired, key=lambda name: (name == "system.posix_acl_access", name)):
        value = os.getxattr(source, name)
        if name not in inherited or value != os.getxattr(staged, name):
            os.setxattr(staged, name, value)


def _access_list(path: str | Path) -> bytes | None:
    """The file's Windows access list, or None if there is no file or no list to read."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    api = ctypes.WinDLL("advapi32", use_last_error=True)
    api.GetFileSecurityW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD,
    )
    api.GetFileSecurityW.restype = wintypes.BOOL
    dacl_information = 4
    # A self-relative descriptor holding one ACL: a 20 byte header and at most 65,535 bytes.
    descriptor, used = ctypes.create_string_buffer(20 + 0xFFFF), ctypes.c_ulong()
    if api.GetFileSecurityW(
        str(path), dacl_information, descriptor, len(descriptor), ctypes.byref(used)
    ):
        return descriptor.raw[: used.value]
    code = ctypes.get_last_error()
    # The file is missing, or its file system keeps no access lists (WSL's share answers 1).
    if code in (1, 2, 50):
        return None
    raise ctypes.WinError(code, f"cannot read the access list of {path}")


def _keep_access_list(target: Path, staged: str | Path) -> bytes | None:
    """Give an empty stage the Windows access list of the file it will replace, and return it."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    api = ctypes.WinDLL("advapi32", use_last_error=True)
    api.SetFileSecurityW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID)
    api.SetFileSecurityW.restype = wintypes.BOOL
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    dacl_information = 4
    access_list = _access_list(target)
    # Setting a list needs a right that a shared folder can withhold, so set only a different one.
    if access_list is None or access_list == _access_list(staged):
        return access_list
    # A list that withholds deletion also stops the replacement, and on the stage the cleanup.
    delete, share_all, open_existing = 0x00010000, 7, 3
    handle = kernel.CreateFileW(str(target), delete, share_all, None, open_existing, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error(), f"{target} cannot be replaced")
    kernel.CloseHandle(handle)
    descriptor = bytearray(access_list)
    control = int.from_bytes(descriptor[2:4], "little")
    if control & 0x0400:
        # Windows stores SE_DACL_AUTO_INHERITED only when SE_DACL_AUTO_INHERIT_REQ is set too.
        descriptor[2:4] = (control | 0x0100).to_bytes(2, "little")
    if not api.SetFileSecurityW(str(staged), dacl_information, bytes(descriptor)):
        raise ctypes.WinError(ctypes.get_last_error(), f"cannot keep the access list of {target}")
    return access_list


def _require_same_access_list(path: Path, staged: str | Path, before: bytes | None) -> None:
    """Refuse to replace `path` if its Windows access list is not the one read before the write.

    A file that appeared since then, when there was none to read, must have the stage's list.
    """
    now = _access_list(path)
    if now is None:
        return
    if before is None:
        before = _access_list(staged)
    if now != before:
        raise OSError(
            f"{path} appeared or changed permissions while it was being written; try again"
        )


def _open_unshared(path: str, flags: int = 0) -> int:
    """Create `path` on Windows so that, until this handle closes, no other program can read, write
    or delete it. Its attributes and permissions can still be opened, and it can still be hard
    linked.
    """
    if sys.platform != "win32":
        raise NotImplementedError("only Windows opens a file without sharing it")
    if "\0" in path:
        raise ValueError("embedded null character in path")
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    # Windows checks access only at open, so a handle opened before the list is set outlives it.
    generic_write, share_none, create_new = 0x40000000, 0, 1
    handle = kernel.CreateFileW(path, generic_write, share_none, None, create_new, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        code = ctypes.get_last_error()
        raise OSError(0, ctypes.FormatError(code), path, code)
    try:
        return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(handle)
        os.unlink(path)
        raise


def _new_stage(*, dir: Path, prefix: str, suffix: str) -> tuple[int, str]:
    if sys.platform != "win32":
        return tempfile.mkstemp(suffix, prefix, dir)
    name = str(dir / f"{prefix}{secrets.token_hex(4)}{suffix}")
    return _open_unshared(name), name


@contextmanager
def _staged_bytes(
    path: Path, data: bytes, *, replacing: bool = False
) -> Iterator[tuple[str, bytes | None]]:
    prefix = ".1" if path.name.startswith(".0") else ".0"
    tmp_fd, tmp_name = _new_stage(dir=path.parent, prefix=prefix, suffix=".tmp")
    try:
        try:
            handle = os.fdopen(tmp_fd, "wb")
        except BaseException:
            # `fdopen` only takes ownership of the descriptor once it succeeds, and what makes it
            # fail is running out of descriptors — the condition a leak compounds. On Windows the
            # leaked handle also makes the cleanup `unlink` below fail, so the temp file is left
            # sitting beside the user's memo.
            os.close(tmp_fd)
            raise
        with handle as fh:
            access_list = _keep_access_list(path, tmp_name) if replacing else None
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        yield tmp_name, access_list
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _flush_directory(directory: Path, *, required: bool = False) -> None:
    """`fsync` the directory so the RENAME is durable, not just the bytes it points at.

    Fsyncing the file puts its contents on the platter; on ext4 and xfs the directory entry
    created by `os.replace` can still be in the page cache, so a power loss reverts the memo to
    its pre-edit content after the caller has already been told the edit was applied.

    The default is best effort because the swap has already happened and Windows does not
    support this directory flush. A caller that needs a durability barrier can require sync.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        if required:
            raise
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        if required:
            raise
    finally:
        os.close(dir_fd)


__all__ = ["atomic_create_bytes", "atomic_publish_bytes", "atomic_write_bytes"]
