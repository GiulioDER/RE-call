* A `file` probe that cannot be read within 10 seconds, as on a mount that stopped answering, is
  refused instead of holding its request. It reads a regular file only: a directory, a FIFO or a
  device is refused.
* A probe's output that reads as UTF-32 is refused. With a character outside ASCII it was read as
  UTF-8, so a pattern could take one digit for the whole number.
