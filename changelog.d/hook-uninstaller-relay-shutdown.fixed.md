* The Claude Code hook uninstaller reports failure when it cannot confirm that the write-time
  relays stopped. A retry can finish after a relay exits or a lock becomes available. A reused
  process ID or a record without a confirmed process identity can keep the exit status at 1.
* A write-time relay launch refused by the OS with `EAGAIN` or `ENOMEM` releases its claim, so
  the session can launch a relay again.
