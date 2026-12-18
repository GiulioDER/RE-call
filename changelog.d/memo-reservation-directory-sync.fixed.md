* On POSIX, RE-call waits for the memo reservation directory to sync before publishing a memo with a
  request ID. A failed sync leaves the request ready to retry.
