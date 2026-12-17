* `SQLiteFactLedger`, `SQLiteMaterializationOutbox` and `SQLiteEvidenceCardStore` now wait 30 seconds for
  another writer of their file, as the lite store does, before they fail with `database is locked`. They
  waited 5, so a long index or erase of the same file made a fact write fail.
