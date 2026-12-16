* The SQLite materialization outbox delivers events in time order. `SQLiteMaterializationOutbox` sorted
  the stored text of `created_at`, so an event written at 14:00+02:00 was delivered after one written
  at 13:00+00:00, an hour later. It now compares the instants, for rows already queued too.
