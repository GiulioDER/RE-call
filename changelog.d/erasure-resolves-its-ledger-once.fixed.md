* With `RECALL_FACT_WRITE_DSN` set, one forget or withdrawal on PostgreSQL opens four connections to
  verify the fact relations before it deletes anything, where it opened six: it resolves the fact
  ledger once, for its erasure lock, and plans the retraction with that same ledger.
