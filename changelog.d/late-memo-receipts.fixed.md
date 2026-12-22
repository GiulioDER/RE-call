* `recall_report_use` and `recall_report_stale` no longer keep a replay receipt or Redis copy that
  names a memo forgotten before the receipt was written, unless the store serves the memo again, or,
  on PostgreSQL, one that names any memo while an erasure runs; the caller still gets its answer,
  and the idempotency key can be sent again. A stale report that only the local queue took names its
  memos by file, so the check for a forgotten memo can miss it, and its receipt is then kept unless,
  on PostgreSQL, an erasure is running. When the receipt of a report that names a memo cannot be
  written, its answer is no longer kept in Redis either, so on a server with the shared Redis rate
  limiter a retry is answered `reconciliation_required` while the key stays reserved; before, it
  could be answered from the Redis copy. New receipts of `recall_index` and `recall_ingest` leave
  `ambiguous_references` empty, so an answer replayed from one lists none.
