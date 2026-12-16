* A SQLite evidence card can no longer be rewritten by an `INSERT OR REPLACE`: the statement is
  skipped and the stored card stays. A file of an older release gains this with its next card.
* Closing a `SQLiteEvidenceCardStore` from another thread waits for the write in progress, which
  used to fail. A write of the current-facts tables of a SQLite file whose last step fails is rolled
  back, where it kept the file locked for other writers. A PostgreSQL fact connection whose settings
  fail is closed at once.
