"""Exclusive OS locks on open files on Windows and POSIX.

Shared by the lite store's write lanes (`recall.lite.writer_lock`) and the PostgreSQL atomic
rescue's build lock (`recall.generation_rescue.build_lock`), so neither backend imports the other
to lock a file.

On Windows a byte lock is mandatory, so locking byte 0 would stop others reading the file; the
lock sits at `_WIN_LOCK_OFFSET`, past any content.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

__all__ = ["DEFAULT_LOCK_WAIT_S", "try_lock", "unlock", "wait_for_lock"]

DEFAULT_LOCK_WAIT_S = 30.0

_WIN_LOCK_OFFSET = 1 << 30

if sys.platform == "win32":
    import msvcrt

    def try_lock(fh: IO[bytes]) -> bool:
        """Try, without waiting, to take the exclusive OS lock on the open file `fh`; whether it is held."""
        fh.seek(_WIN_LOCK_OFFSET)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def unlock(fh: IO[bytes]) -> None:
        """Release the lock `try_lock` took on `fh`."""
        fh.seek(_WIN_LOCK_OFFSET)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def try_lock(fh: IO[bytes]) -> bool:
        """Try, without waiting, to take the exclusive OS lock on the open file `fh`; whether it is held."""
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def unlock(fh: IO[bytes]) -> None:
        """Release the lock `try_lock` took on `fh`."""
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextmanager
def wait_for_lock(fh: IO[bytes], timeout_s: float = DEFAULT_LOCK_WAIT_S) -> Iterator[bool]:
    """Wait for the exclusive lock, yield whether it was acquired, and release it on exit."""
    deadline = time.monotonic() + timeout_s
    while not try_lock(fh):
        if time.monotonic() > deadline:
            yield False
            return
        time.sleep(0.002)
    try:
        yield True
    finally:
        unlock(fh)
