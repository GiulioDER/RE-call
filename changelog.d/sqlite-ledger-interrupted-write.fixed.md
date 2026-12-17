* An interrupted write to a SQLite fact ledger, materialization outbox or evidence card store is
  undone. Ctrl+C inside the transaction left it open: a ledger served events its file did not hold, the
  next write on that handle failed, and every other connection was locked out until it closed. Any
  exception now rolls back.
