* `SQLiteFactLedger.current` and `events` no longer show one thread an event that another thread has not
  committed yet. If that write then failed, the reader had been given a fact the ledger never held. A
  read now waits for a write in progress on the same ledger, which can itself wait up to SQLite's
  busy timeout (five seconds) for another connection.
