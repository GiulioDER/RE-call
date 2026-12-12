* Preserve the original SQLite card write error when a failed transaction has already rolled back,
  so callers receive the cause of the failed write.
