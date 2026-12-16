* A fact ledger in a SQLite file, a lite store's included, now refuses an `INSERT OR REPLACE` that would
  overwrite a stored event, and a lite store does the same for its fact observations and its redaction
  records. Their triggers refused every `DELETE`, but SQLite fires no delete trigger for
  a row that `REPLACE` removes, so such a statement rewrote the history without an error. The one
  exception is a row at `rowid` -1, which only a file edited outside RE-call can hold. A file made
  before this release gains each table's trigger when RE-call next adds a row to that table, and accepts
  such a statement until then.
