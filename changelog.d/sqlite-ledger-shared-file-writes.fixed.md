* A `SQLiteFactLedger` that shares its file with a `SQLiteMaterializationOutbox` or another table no
  longer decodes the tenant's whole fact history on every write. Each delivery the outbox recorded
  made the next write do so, and the cost grew with the history. After its first write, a ledger
  now decodes it again only after another connection added events of its tenant, or after any redaction
  in the file.
