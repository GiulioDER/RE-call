* Atomic rescue now serializes erasures of the same view store across processes on Lite and
  PostgreSQL, including when a forget overtakes a build. The lock follows the database's resolved
  path so alternate paths share it. A reader that holds a SQLite snapshot can still block the
  truncating checkpoint, and cleanup reports that failure. SQLite URI names retain the
  connection's configured interpretation.
