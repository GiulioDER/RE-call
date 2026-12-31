"""Exclusive OS locks on open files on Windows and POSIX.

Shared by the lite store's write lanes (`recall.lite.writer_lock`) and the PostgreSQL atomic
rescue's build lock (`recall.generation_rescue.build_lock`), so neither backend imports the other
to lock a file.

On Windows a byte lock is mandatory, so locking byte 0 would stop others reading the file; the
lock sits at `_WIN_LOCK_OFFSET`, past any content.
"""

from __future__ import annotations

import errno
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

__all__ = ["DEFAULT_LOCK_WAIT_S", "try_lock", "unlock", "wait_for_lock"]

DEFAULT_LOCK_WAIT_S = 30.0

_FIRST_POLL_S = 0.002
_MAX_POLL_S = 0.05

_WIN_LOCK_OFFSET = 1 << 30


def _raise_unless_contention(exc: OSError) -> None:
    """Re-raise `exc` unless its errno says another holder has the lock."""
    if exc.errno not in _CONTENTION_ERRNOS:
        raise exc

if sys.platform == "win32":
    import msvcrt

    _CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EDEADLOCK})

    def try_lock(fh: IO[bytes]) -> bool:
        """Try, without waiting, to take the exclusive OS lock on the open file `fh`; whether it is held."""
        fh.seek(_WIN_LOCK_OFFSET)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            _raise_unless_contention(exc)
            return False
        return True

    def unlock(fh: IO[bytes]) -> None:
        """Release the lock `try_lock` took on `fh`."""
        fh.seek(_WIN_LOCK_OFFSET)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    _CONTENTION_ERRNOS = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES})

    def try_lock(fh: IO[bytes]) -> bool:
        """Try, without waiting, to take the exclusive OS lock on the open file `fh`; whether it is held."""
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            _raise_unless_contention(exc)
            return False
        return True

    def unlock(fh: IO[bytes]) -> None:
        """Release the lock `try_lock` took on `fh`."""
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextmanager
def wait_for_lock(
    fh: IO[bytes], timeout_s: float = DEFAULT_LOCK_WAIT_S, *, absolute_deadline: float | None = None,
) -> Iterator[bool]:
    """Wait for the exclusive lock and release it on exit.

    An absolute deadline caps both the initial probe and polling. Without one, even a zero
    timeout allows the initial nonblocking probe.
    """
    deadline = time.monotonic() + timeout_s
    if absolute_deadline is not None:
        deadline = min(deadline, absolute_deadline)
    delay = _FIRST_POLL_S
    held = (absolute_deadline is None or time.monotonic() < absolute_deadline) and try_lock(fh)
    if held and absolute_deadline is not None and time.monotonic() >= absolute_deadline:
        unlock(fh)
        held = False
    while not held:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(delay, remaining))
        if time.monotonic() >= deadline:
            break
        held = try_lock(fh)
        if held and time.monotonic() >= deadline:
            unlock(fh)
            held = False
            break
        delay = min(delay * 2, _MAX_POLL_S)
    try:
        yield held
    finally:
        if held:
            unlock(fh)
