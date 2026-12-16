* A SQLite fact ledger handle no longer refuses a correction because another handle wrote the fact it
  replaces. `SQLiteFactLedger` computed what a claim supersedes from the events it had loaded, so a
  memo that linked the old one was refused with `CONTRADICTION_WITHOUT_SUPERSESSION`, recorded for
  that request id. The new `SQLiteFactLedger.conflict_history` reads the file as it is now.
