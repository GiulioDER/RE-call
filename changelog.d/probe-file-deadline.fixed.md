* A `file` probe that cannot be read within 10 seconds, as on a mount that stopped answering, is
  refused instead of holding its request. It reads a regular file only: a directory, a FIFO or a
  device is refused.
