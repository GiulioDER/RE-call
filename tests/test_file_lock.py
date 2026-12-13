"""`recall.file_lock`: contention is a busy lock, any other lock failure is an error."""

from __future__ import annotations

import errno
import sys
import types
from pathlib import Path

import pytest

from recall import file_lock


def _patch_lock_call(monkeypatch: pytest.MonkeyPatch, err: int) -> None:
    def refuse(*_args: object) -> None:
        raise OSError(err, "lock call refused")

    if sys.platform == "win32":
        monkeypatch.setattr(file_lock.msvcrt, "locking", refuse)
    else:
        monkeypatch.setattr(file_lock.fcntl, "flock", refuse)


def test_try_lock_raises_a_lock_call_that_cannot_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EBADF from the OS lock call propagates instead of reading as a busy lock.

    red_proofs.toml#file-lock-non-contention-errno-raises
    """
    _patch_lock_call(monkeypatch, errno.EBADF)
    with open(tmp_path / "lock", "a+b") as fh:
        with pytest.raises(OSError) as raised:
            file_lock.try_lock(fh)
        assert raised.value.errno == errno.EBADF, "a lock call that cannot work read as a busy lock"


def test_try_lock_reports_contention_as_not_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contention errno of this platform still answers False, so waiters keep waiting."""
    _patch_lock_call(monkeypatch, errno.EACCES)
    with open(tmp_path / "lock", "a+b") as fh:
        assert file_lock.try_lock(fh) is False


def test_wait_for_lock_backs_off_and_still_honours_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contended wait doubles its poll interval up to a cap and never sleeps past the deadline.

    red_proofs.toml#file-lock-wait-backs-off
    """
    clock = {"now": 100.0}
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    fake_time = types.SimpleNamespace(monotonic=lambda: clock["now"], sleep=sleep)
    monkeypatch.setattr(file_lock, "time", fake_time)
    monkeypatch.setattr(file_lock, "try_lock", lambda _fh: False)
    with open(tmp_path / "lock", "a+b") as fh:
        with file_lock.wait_for_lock(fh, timeout_s=0.2) as held:
            assert held is False
    assert sleeps[:6] == pytest.approx([0.002, 0.004, 0.008, 0.016, 0.032, 0.05]), sleeps
    assert max(sleeps) <= 0.05, "a poll slept past the backoff cap"
    assert clock["now"] == pytest.approx(100.2), "the wait overran or fell short of its deadline"


def test_wait_for_lock_does_not_retry_after_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#file-lock-refuses-retry-after-deadline."""
    now = 0.0
    timeout_s = 0.01

    def sleep(_seconds: float) -> None:
        nonlocal now
        now = timeout_s + 0.001

    fake_time = types.SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr(file_lock, "time", fake_time)
    probes = []

    def try_lock(fh) -> bool:
        probes.append(fh)
        return now >= timeout_s

    monkeypatch.setattr(file_lock, "try_lock", try_lock)
    monkeypatch.setattr(file_lock, "unlock", lambda _fh: None)
    with open(tmp_path / "lock", "a+b") as fh:
        with file_lock.wait_for_lock(fh, timeout_s=timeout_s) as held:
            assert held is False
            assert probes == [fh]
        with file_lock.wait_for_lock(fh, timeout_s=0) as held:
            assert held is True

def test_wait_for_lock_releases_a_retry_that_finishes_after_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#file-lock-releases-a-late-retry."""
    now = 0.0
    timeout_s = 0.01
    attempts = 0
    releases = []

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    def try_lock(_fh) -> bool:
        nonlocal attempts, now
        attempts += 1
        if attempts == 1:
            return False
        now = timeout_s + 0.001
        return True

    fake_time = types.SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr(file_lock, "time", fake_time)
    monkeypatch.setattr(file_lock, "try_lock", try_lock)
    monkeypatch.setattr(file_lock, "unlock", releases.append)
    with open(tmp_path / "lock", "a+b") as fh:
        with file_lock.wait_for_lock(fh, timeout_s=timeout_s) as held:
            assert held is False
            assert releases == [fh]
