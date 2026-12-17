* On PostgreSQL, when a value is erased while `recall provenance rebuild --reconcile` is starting to
  file events that name it, the reconcile reads those events again once it holds its locks. It could
  store a reason that named the erased value's old fact id, and leave the tenant's reads replaying
  the ledger until a rebuild. The transactions that write the fact ledger and its
  current facts now use READ COMMITTED whatever the server's default isolation is.
