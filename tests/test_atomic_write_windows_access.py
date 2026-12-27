"""Replacing a file on Windows keeps the access list its owner put on it.

Red proof (2026-12-25 and 2026-12-27), in prose because the ledger is replayed on Linux, where these
tests skip. Before `_keep_access_list` existed, the restricted file, added entry and `denied` cases
failed in their own assertions, for all three writers. Each other case failed with one part of it
broken: the stage cases with the call moved below the write, `wsl` and `unsupported` with only code
2 accepted, the list that cannot be set with that result ignored, the folder's list with the
comparison removed, the file the user may not delete with that check removed (`write` and `private`;
a `publish` stage never stayed), and the occupied path with `replacing` true by default. The
unshared stage cases fail with `mkstemp` and a plain `open` creating the stage, the error case with
the path left out of the error, the unreadable stage with the memo named in its error, the missing
descriptor with its cleanup removed, the tightened list before the second reading was added, the
restricted file that appears with a missing first list accepted, the one with the folder's list with
a missing first list counted as a change, the deleted memo with a missing list counted as a change,
the folder name with a NUL with the check for one removed, and the lists that withhold writing
attributes and the read only memo with `copymode` called on Windows. The anonymous user reads b"new"
with `mkstemp` creating the stage; the owner's request is its control and passes either way.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import BinaryIO

import pytest

from recall import atomic_write
from recall.atomic_write import atomic_create_bytes, atomic_publish_bytes, atomic_write_bytes

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")

_WRITERS = [
    pytest.param(atomic_write_bytes, id="write"),
    pytest.param(partial(atomic_write_bytes, private=True), id="private"),
    pytest.param(atomic_publish_bytes, id="publish"),
]
_GUESTS = "*S-1-5-32-546"


def _icacls(path: Path, *arguments: str) -> None:
    icacls = Path(os.environ["SystemRoot"], "System32", "icacls.exe")
    subprocess.run([str(icacls), str(path), *arguments], check=True, capture_output=True, timeout=30)


def _access(path: Path, scratch: Path) -> str:
    """The file's access list and its inheritance flags, as `icacls /save` writes them."""
    saved = scratch / "access.txt"
    _icacls(path, "/save", str(saved))
    return saved.read_text(encoding="utf-16-le").splitlines()[1]


def _me() -> str:
    return f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"


def _restrict_to_me(path: Path) -> None:
    _icacls(path, "/inheritance:r", "/grant:r", f"{_me()}:F")


@pytest.fixture
def memo(tmp_path: Path) -> Path:
    folder = tmp_path / "vault"
    folder.mkdir()
    _icacls(folder, "/grant", f"{_GUESTS}:(OI)(CI)R")
    path = folder / "memo.md"
    path.write_bytes(b"before")
    return path


@pytest.mark.parametrize("write", _WRITERS)
def test_a_restricted_file_stays_restricted(
    memo: Path, tmp_path: Path, write: Callable[[Path, bytes], None]
) -> None:
    _restrict_to_me(memo)
    before = _access(memo, tmp_path)

    write(memo, b"after")

    assert memo.read_bytes() == b"after"
    assert _access(memo, tmp_path) == before, "the replacement took the folder's permissions"


@pytest.mark.parametrize("write", _WRITERS)
def test_an_entry_added_to_the_inherited_ones_is_kept(
    memo: Path, tmp_path: Path, write: Callable[[Path, bytes], None]
) -> None:
    _icacls(memo, "/deny", f"{_GUESTS}:R")
    before = _access(memo, tmp_path)

    write(memo, b"after")

    assert _access(memo, tmp_path) == before, "the replacement lost the entry the user added"


@pytest.mark.parametrize("write", _WRITERS)
def test_the_stage_is_restricted_before_it_holds_the_content(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    keep, sizes = atomic_write._keep_access_list, []

    def record(target: Path, staged: str | Path) -> None:
        sizes.append(os.stat(staged).st_size)
        keep(target, staged)

    monkeypatch.setattr(atomic_write, "_keep_access_list", record)
    write(memo, b"after" * 100_000)

    assert sizes == [0], "the folder's permissions applied to a stage that held the new content"


def _open_code(path: str | Path, access: int) -> int:
    """The error Windows gives a program that opens `path` and shares it fully, 0 for none."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(str(path), access, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error()
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return 0


@pytest.mark.parametrize("write", _WRITERS)
def test_no_other_program_can_open_the_stage_before_it_is_restricted(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    keep, codes = atomic_write._keep_access_list, []

    def probe(target: Path, staged: str | Path) -> None:
        codes.extend(_open_code(staged, access) for access in (0x80000000, 0x40000000, 0x00010000))
        keep(target, staged)

    monkeypatch.setattr(atomic_write, "_keep_access_list", probe)
    write(memo, b"after")

    assert codes == [32, 32, 32], "the stage could be opened to read, write or delete it"
    assert memo.read_bytes() == b"after"
    assert _left_behind(memo) == []


def _open_as(user: str, path: Path) -> BinaryIO | None:
    """Open `path` to read as "anonymous" or "owner", sharing it fully; None when Windows refuses.

    The request is relative to a folder the test already opened, because the anonymous user has no
    access to the folders above it, and CreateFileW takes no such request.
    """
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    folder = kernel.CreateFileW(str(path.parent), 0x80000000, 7, None, 3, 0x02000000, None)
    if folder == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    text = ctypes.create_unicode_buffer(path.name)
    size = len(path.name) * 2
    # UNICODE_STRING and OBJECT_ATTRIBUTES, whose fields each fill one pointer sized slot.
    name = (ctypes.c_void_p * 2)(size | size << 16, ctypes.addressof(text))
    request = (ctypes.c_void_p * 6)(0, folder, ctypes.addressof(name), 0x40, None, None)
    request[0] = ctypes.sizeof(request)
    handle, result = ctypes.c_void_p(), (ctypes.c_void_p * 2)()
    this_thread = ctypes.c_void_p(-2)
    try:
        if user == "anonymous" and not advapi.ImpersonateAnonymousToken(this_thread):
            raise ctypes.WinError(ctypes.get_last_error())
        status = ctypes.WinDLL("ntdll").NtOpenFile(
            ctypes.byref(handle), 0x80100000, request, result, 7, 0x20
        )
    finally:
        advapi.RevertToSelf()
        kernel.CloseHandle(ctypes.c_void_p(folder))
    denied, shared_by_nobody = 0xC0000022, 0xC0000043
    if status & 0xFFFFFFFF in (denied, shared_by_nobody):
        return None
    assert status == 0, f"NtOpenFile answered {status & 0xFFFFFFFF:#x}"
    return os.fdopen(msvcrt.open_osfhandle(handle.value, os.O_RDONLY), "rb")


def _read_by(user: str, path: Path) -> bytes | None:
    opened = _open_as(user, path)
    if opened is None:
        return None
    with opened:
        return opened.read()


def _new_content_read_by(user: str, memo: Path) -> bytes | None:
    """What `user` reads by opening the stage during a write or, if refused, the memo after it."""
    keep = atomic_write._keep_access_list
    stage: BinaryIO | None = None

    def request(target: Path, staged: str | Path) -> None:
        nonlocal stage
        stage = _open_as(user, Path(staged))
        keep(target, staged)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(atomic_write, "_keep_access_list", request)
            atomic_write_bytes(memo, b"new")
        return _read_by(user, memo) if stage is None else stage.read()
    finally:
        if stage is not None:
            stage.close()


def _folder_open_to_anonymous(tmp_path: Path) -> Path:
    """A folder the anonymous user may read and write, holding one memo restricted to its owner."""
    folder = tmp_path / "shared"
    folder.mkdir()
    _icacls(folder, "/grant", "*S-1-5-7:(OI)(CI)(RX,W)")
    for name in ("neighbour.md", "memo.md"):
        (folder / name).write_bytes(b"before")
    _restrict_to_me(folder / "memo.md")
    return folder


def test_the_anonymous_user_cannot_read_the_new_memo(tmp_path: Path) -> None:
    folder = _folder_open_to_anonymous(tmp_path)
    assert _read_by("anonymous", folder / "neighbour.md") == b"before", "the folder admits nobody"
    assert _read_by("anonymous", folder / "memo.md") is None, "the memo is not restricted"

    assert _new_content_read_by("anonymous", folder / "memo.md") is None


def test_the_owner_reads_the_new_memo(tmp_path: Path) -> None:
    folder = _folder_open_to_anonymous(tmp_path)

    assert _new_content_read_by("owner", folder / "memo.md") == b"new"


def test_a_stage_that_cannot_be_created_keeps_the_error_and_its_path(memo: Path) -> None:
    missing = memo.parent / "missing" / "stage.tmp"
    with pytest.raises(FileExistsError) as occupied:
        atomic_write._open_unshared(str(memo))
    with pytest.raises(FileNotFoundError) as absent:
        atomic_write._open_unshared(str(missing))

    assert (occupied.value.filename, absent.value.filename) == (str(memo), str(missing))
    assert memo.read_bytes() == b"before"


@pytest.mark.parametrize("write", [atomic_write_bytes, atomic_create_bytes])
def test_a_folder_name_with_a_nul_leaves_no_file(
    memo: Path, write: Callable[[Path, bytes], None]
) -> None:
    with pytest.raises(ValueError):
        write(memo.parent / "sub\0folder" / "new.md", b"after")

    assert _left_behind(memo) == [], "the path was cut at the NUL and a file created there"
    assert memo.read_bytes() == b"before"


@pytest.mark.parametrize("write", _WRITERS)
def test_a_stage_without_a_descriptor_is_removed(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    def exhausted(handle: int, flags: int) -> int:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr("msvcrt.open_osfhandle", exhausted)

    assert _refused(write, memo)
    assert memo.read_bytes() == b"before"
    assert _left_behind(memo) == []


def _fail(code: int, *args: object) -> int:
    ctypes.set_last_error(code)
    return 0


class _Advapi:
    """The two calls, failing with a chosen code. Every other library stays the real one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, code: int, fails: str) -> None:
        real = ctypes.WinDLL("advapi32", use_last_error=True)
        self.GetFileSecurityW, self.SetFileSecurityW = real.GetFileSecurityW, real.SetFileSecurityW
        setattr(self, fails, partial(_fail, code))
        load = ctypes.WinDLL
        monkeypatch.setattr(
            ctypes, "WinDLL", lambda name, **kw: self if name == "advapi32" else load(name, **kw)
        )


def _refused(write: Callable[[Path, bytes], None], memo: Path) -> bool:
    try:
        write(memo, b"after")
    except OSError:
        return True
    return False


def _left_behind(memo: Path) -> list[str]:
    return [p.name for p in memo.parent.iterdir() if p != memo and p.suffix != ".lock"]


@pytest.mark.parametrize("write", _WRITERS)
@pytest.mark.parametrize(
    ("code", "refused"), [(5, True), (1, False), (50, False)], ids=["denied", "wsl", "unsupported"]
)
def test_only_a_file_system_without_access_lists_may_skip_the_copy(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None],
    code: int, refused: bool,
) -> None:
    """WSL's file share answers 1, ERROR_INVALID_FUNCTION, for every file."""
    _Advapi(monkeypatch, code, "GetFileSecurityW")

    assert _refused(write, memo) is refused
    assert memo.read_bytes() == (b"before" if refused else b"after")
    assert _left_behind(memo) == []


def test_a_stage_whose_list_cannot_be_read_is_the_file_the_error_names(memo: Path) -> None:
    """The stage inherits an OWNER RIGHTS entry that lets its owner write and delete it only."""
    _restrict_to_me(memo)
    _icacls(
        memo.parent, "/inheritance:r", "/grant:r", f"{_me()}:F", "*S-1-3-4:(OI)(CI)(IO)(W,D)"
    )
    _icacls(memo.parent, "/remove", _GUESTS)

    with pytest.raises(PermissionError, match="cannot read the access list of") as refused:
        atomic_write_bytes(memo, b"after")

    assert str(refused.value).endswith(".tmp"), "the error named the memo, whose list is readable"
    assert memo.read_bytes() == b"before"
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS)
def test_a_list_that_cannot_be_set_refuses_the_write(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    _restrict_to_me(memo)
    _Advapi(monkeypatch, 5, "SetFileSecurityW")

    assert _refused(write, memo), "the file was replaced without its access list"
    assert memo.read_bytes() == b"before"
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS[:2])
def test_a_file_with_the_folders_list_needs_no_right_to_change_it(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    """A shared folder can let a user edit files and not change their access lists."""
    _Advapi(monkeypatch, 5, "SetFileSecurityW")

    assert not _refused(write, memo), "the stage already had this list"
    assert memo.read_bytes() == b"after"


def _during_the_write(monkeypatch: pytest.MonkeyPatch, change: Callable[[], None]) -> None:
    """Run `change` after the content is in the stage and before the stage replaces the memo."""
    sync = os.fsync

    def change_then_sync(descriptor: int) -> None:
        change()
        sync(descriptor)

    monkeypatch.setattr(os, "fsync", change_then_sync)


@pytest.mark.parametrize("write", _WRITERS)
def test_a_list_tightened_during_the_write_refuses_it(
    memo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    write: Callable[[Path, bytes], None],
) -> None:
    before, tightened = _access(memo, tmp_path), []

    def tighten() -> None:
        _restrict_to_me(memo)
        tightened.append(_access(memo, tmp_path))

    _during_the_write(monkeypatch, tighten)
    with pytest.raises(OSError, match="appeared or changed permissions"):
        write(memo, b"after")

    assert tightened != [before], "the list was not tightened"
    assert [_access(memo, tmp_path)] == tightened
    assert memo.read_bytes() == b"before"
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS)
def test_a_file_deleted_during_the_write_is_still_written(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    _during_the_write(monkeypatch, memo.unlink)

    assert not _refused(write, memo), "a deleted memo was taken for one whose list changed"
    assert memo.read_bytes() == b"after"
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS)
def test_a_restricted_file_that_appears_during_the_write_refuses_it(
    memo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    write: Callable[[Path, bytes], None],
) -> None:
    memo.unlink()
    restricted = []

    def appear() -> None:
        memo.write_bytes(b"theirs")
        _restrict_to_me(memo)
        restricted.append(_access(memo, tmp_path))

    _during_the_write(monkeypatch, appear)

    with pytest.raises(OSError, match="appeared or changed permissions"):
        write(memo, b"after")

    assert memo.read_bytes() == b"theirs"
    assert [_access(memo, tmp_path)] == restricted
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS[:2])
def test_a_file_that_appears_with_the_folders_list_is_written(
    memo: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, bytes], None]
) -> None:
    """Two first writes of one new file must not refuse each other."""
    memo.unlink()
    _during_the_write(monkeypatch, lambda: memo.write_bytes(b"theirs"))

    assert not _refused(write, memo), "the file has the list the stage already had"
    assert memo.read_bytes() == b"after"
    assert _left_behind(memo) == []


@pytest.mark.parametrize("write", _WRITERS)
def test_a_file_the_user_may_not_delete_leaves_no_stage(
    memo: Path, write: Callable[[Path, bytes], None]
) -> None:
    _icacls(memo, "/inheritance:r", "/grant:r", f"{_me()}:(R,W)")
    _icacls(memo.parent, "/inheritance:r", "/grant:r", f"{_me()}:(OI)(CI)M")
    try:
        assert _refused(write, memo)
        assert _left_behind(memo) == [], "the refused write left a copy of the new content"
    finally:
        _icacls(memo.parent, "/grant:r", f"{_me()}:(OI)(CI)F")


@pytest.mark.parametrize("rights", ["(RX)", "(R,D)", "(R,WD,AD,D)"])
def test_a_list_that_withholds_writing_attributes_is_kept(
    memo: Path, tmp_path: Path, rights: str
) -> None:
    _icacls(memo, "/inheritance:r", "/grant:r", f"{_me()}:{rights}")
    before = _access(memo, tmp_path)

    assert not _refused(atomic_write_bytes, memo), "the folder's owner may replace this memo"
    assert memo.read_bytes() == b"after"
    assert _access(memo, tmp_path) == before
    assert _left_behind(memo) == []


def test_a_read_only_memo_is_refused_and_leaves_no_stage(memo: Path) -> None:
    memo.chmod(0o444)

    assert _refused(atomic_write_bytes, memo)
    assert memo.read_bytes() == b"before"
    assert not os.access(memo, os.W_OK), "the memo lost its read only attribute"
    assert _left_behind(memo) == [], "the refused write left a copy of the new content"


def test_creating_an_occupied_path_does_not_take_its_list(memo: Path) -> None:
    _icacls(memo, "/inheritance:r", "/grant:r", f"{_me()}:(R)")
    _icacls(memo.parent, "/inheritance:r", "/grant:r", f"{_me()}:(OI)(CI)M")
    raised: OSError | None = None
    try:
        atomic_create_bytes(memo, b"after")
    except OSError as exc:
        raised = exc
    left = _left_behind(memo)
    _icacls(memo.parent, "/grant:r", f"{_me()}:(OI)(CI)F")

    assert isinstance(raised, FileExistsError)
    assert left == []
