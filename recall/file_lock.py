"""The exclusive OS lock on an open file, taken without waiting, on Windows and on POSIX.

Shared by the lite store's write lanes (`recall.lite.writer_lock`) and the PostgreSQL atomic
rescue's build lock (`recall.generation_rescue.build_lock`), so neither backend imports the other
to lock a file.

On Windows a byte lock is mandatory, so locking byte 0 would stop others reading the file; the
lock sits at `_WIN_LOCK_OFFSET`, past any content.
"""

from __future__ import annotations

import sys
from typing import IO

__all__ = ["try_lock", "unlock"]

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
