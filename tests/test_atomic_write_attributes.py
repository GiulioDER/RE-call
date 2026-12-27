"""Replacing a file on Linux keeps its access control list and its other extended attributes."""

from __future__ import annotations

import errno
import os
import stat
import struct
import sys
from pathlib import Path

import pytest

from recall.atomic_write import atomic_write_bytes

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux extended file attributes")

_ACCESS = "system.posix_acl_access"
_DEFAULT = "system.posix_acl_default"
_NOTE = "user.recall-note"
_OTHER_USER = 54321


def _acl(*, owner: int = 6, mask: int = 4) -> bytes:
    """One named user may read if the mask permits it; the group and everyone else may not.

    The layout is Linux's ACL attribute format: a version, then a tag, a permission and an ID each.
    """
    nobody = 0xFFFFFFFF
    entries = (
        (0x01, owner, nobody),
        (0x02, 4, _OTHER_USER),
        (0x04, 0, nobody),
        (0x10, mask, nobody),
        (0x20, 0, nobody),
    )
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)


def _set(path: Path, name: str, value: bytes) -> None:
    try:
        os.setxattr(path, name, value)
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise
        pytest.skip(f"temporary filesystem cannot store {name}")


def _memo(tmp_path: Path) -> Path:
    path = tmp_path / "memo.md"
    path.write_bytes(b"before")
    path.chmod(0o600)
    return path


@pytest.mark.parametrize(
    ("name", "value"), [(_NOTE, b"a note"), (_ACCESS, _acl())], ids=["user-attribute", "access-acl"]
)
def test_a_replacement_keeps_the_files_attributes(tmp_path: Path, name: str, value: bytes) -> None:
    """Red proof: `red_proofs.toml#atomic-write-keeps-linux-attributes`."""
    path = _memo(tmp_path)
    _set(path, name, value)
    mode = stat.S_IMODE(path.stat().st_mode)

    atomic_write_bytes(path, b"after")

    assert path.read_bytes() == b"after"
    assert name in os.listxattr(path), f"the replacement dropped {name}"
    assert os.getxattr(path, name) == value
    assert stat.S_IMODE(path.stat().st_mode) == mode


def test_a_replacement_does_not_take_the_folders_acl(tmp_path: Path) -> None:
    """Red proof: `red_proofs.toml#atomic-write-keeps-linux-attributes`."""
    path = _memo(tmp_path)
    path.chmod(0o640)
    _set(tmp_path, _DEFAULT, _acl())

    atomic_write_bytes(path, b"after")

    assert _ACCESS not in os.listxattr(path), "the folder's ACL admits a user the file did not"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.skipif(sys.platform == "linux" and os.geteuid() == 0, reason="root ignores file modes")
def test_a_read_only_file_keeps_its_acl_and_its_attributes(tmp_path: Path) -> None:
    """Red proof: `red_proofs.toml#atomic-write-sets-the-acl-last`."""
    path = _memo(tmp_path)
    _set(path, _NOTE, b"a note")
    _set(path, _ACCESS, _acl(owner=4))

    try:
        atomic_write_bytes(path, b"after")
    except PermissionError as exc:
        raise AssertionError("a read-only file with an ACL could not be replaced") from exc

    assert path.read_bytes() == b"after"
    assert os.getxattr(path, _NOTE) == b"a note"
    assert os.getxattr(path, _ACCESS) == _acl(owner=4)


@pytest.mark.skipif(sys.platform == "linux" and os.geteuid() == 0, reason="root ignores file modes")
def test_a_folder_acl_that_denies_the_owner_writing_does_not_refuse_the_edit(tmp_path: Path) -> None:
    """Red proof: `red_proofs.toml#atomic-write-lets-the-owner-write-the-stage`."""
    path = _memo(tmp_path)
    _set(path, _NOTE, b"a note")
    _set(tmp_path, _DEFAULT, _acl(owner=4))
    mode = stat.S_IMODE(path.stat().st_mode)

    try:
        atomic_write_bytes(path, b"after")
    except PermissionError as exc:
        raise AssertionError("the folder's ACL refused an edit the file permits") from exc

    assert path.read_bytes() == b"after"
    assert os.getxattr(path, _NOTE) == b"a note"
    assert _ACCESS not in os.listxattr(path)
    assert stat.S_IMODE(path.stat().st_mode) == mode


def test_the_new_content_is_closed_to_the_group_until_the_acl_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: `red_proofs.toml#atomic-write-sets-the-acl-before-the-mode`."""
    path = _memo(tmp_path)
    _set(path, _ACCESS, _acl())
    real, modes = os.setxattr, []

    def record(target: str, name: str, value: bytes) -> None:
        if name == _ACCESS:
            modes.append(stat.S_IMODE(os.stat(target).st_mode))
        real(target, name, value)

    monkeypatch.setattr(os, "setxattr", record)
    atomic_write_bytes(path, b"after")

    assert modes == [0o600], "the group could read the new content before the ACL refused it"


def test_a_replacement_keeps_one_version_of_the_files_owner_permissions_and_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: `red_proofs.toml#atomic-write-refuses-metadata-change`."""
    path = _memo(tmp_path)
    _set(path, _ACCESS, _acl(mask=0))
    real = os.setxattr

    def change_the_file(target: str, name: str, value: bytes) -> None:
        real(target, name, value)
        if name == _ACCESS:
            os.removexattr(path, _ACCESS)
            path.chmod(0o640)

    monkeypatch.setattr(os, "setxattr", change_the_file)
    try:
        atomic_write_bytes(path, b"after")
    except OSError:
        pass  # the assertions below check the file, whether or not the write was refused

    acl = os.getxattr(path, _ACCESS) if _ACCESS in os.listxattr(path) else None
    assert acl != _acl(), "the earlier ACL with the later mode admits a user neither version did"
    assert acl is None
    assert path.read_bytes() == b"before"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert list(tmp_path.iterdir()) == [path]


def test_an_attribute_that_cannot_be_kept_leaves_the_file_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: `red_proofs.toml#atomic-write-keeps-linux-attributes`."""
    path = _memo(tmp_path)
    _set(path, _ACCESS, _acl())

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(errno.EPERM, "refused")

    monkeypatch.setattr(os, "setxattr", refuse)
    refused = False
    try:
        atomic_write_bytes(path, b"after")
    except PermissionError:
        refused = True

    assert refused, "the file was replaced without its ACL"
    assert path.read_bytes() == b"before"
    assert os.getxattr(path, _ACCESS) == _acl()
    assert list(tmp_path.iterdir()) == [path]
