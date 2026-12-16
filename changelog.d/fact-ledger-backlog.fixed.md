* A SQLite evidence card, or an event queued in a `SQLiteMaterializationOutbox`, can no longer be
  rewritten by an `INSERT OR REPLACE`: the statement is skipped and the stored row stays. A file of an
  older release gains this with the next card stored or event queued.
* Forgetting a memo on a lite store whose outbox holds many events no longer decodes each of them
  while it keeps other writers out: checking 20,000 queued events took about a third of the time.
  An event queued with a key the ledger's event does not have is dropped, where that key and its value
  used to stay. `recall provenance erase --yes` reports the events it dropped as `deliveries_dropped`.
* `recall provenance current --sqlite-path` refuses a path that does not exist, or a file without a
  fact ledger. It used to create the file, or the tables, and list no fact.
* An outbox claim or a recovery pass with `limit=True` is refused, where it read as 1, and
  `InMemoryFactLedger` refuses a card of another tenant or generation, as the SQL ledgers do.
* Closing a `SQLiteEvidenceCardStore` from another thread waits for the write in progress, which
  used to fail. A write of the current-facts tables of a SQLite file whose last step fails is rolled
  back, where it kept the file locked for other writers. A PostgreSQL fact connection whose settings
  fail is closed at once.
