"""Replacing a file on Windows keeps the access list its owner put on it.

Red proof (2026-12-25), in prose because the ledger is replayed on Linux, where these tests skip.
Before `_keep_access_list` existed, the restricted file, added entry and `denied` cases failed in
their own assertions, for all three writers. Each other case failed with one part of it broken: the
stage cases with the call moved below the write, `wsl` and `unsupported` with only code 2 accepted,
the list that cannot be set with that result ignored, the folder's list with the comparison
removed, the file the user may not delete with that check removed (`write` and `private`; a
`publish` stage never stayed), and the occupied path with `replacing` true by default.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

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
