* On PostgreSQL, a queued event that still held evidence from before an earlier erase no longer makes
  a later forget of that event, or the erase of the whole tenant, fail with `recall materialization
  event snapshot is immutable`. The erase now brings the queued event up to date. Migration 0042 also
  removes the erased values such events still held, so that no later delivery sends them.
