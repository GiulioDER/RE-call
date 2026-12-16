* A fact dated at the edge of the calendar with a time zone offset, such as a `valid_until` of
  `9999-12-31T23:59:59-05:00`, no longer stops a lite store from rebuilding its current facts. Such
  a fact also rolled back the erasure of unrelated forgotten values. A read at an instant outside
  the years 1 to 9999 in UTC now replays the ledger, where a lite store raised an error and
  PostgreSQL could leave out facts that have no end date. On PostgreSQL,
  `recall provenance rebuild --check --verify` now reports a row an older build stored with such a
  bound, where it ended in a database error, and a rebuild replaces it.
