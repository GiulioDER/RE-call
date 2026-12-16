* A learned sparse upsert no longer writes term weights for a chunk id that an erasure has removed.
  An encoder that read chunks before an erasure used to write their weights after it, and nothing
  removed them. `upsert_sparse` now writes a vector only while its chunk exists, and returns the
  number of vectors written. The check is on the chunk id, not its text: when a file is edited, or
  erased, and indexed again, a new chunk can have the same id, and weights encoded from the old
  text are still written under it, including from an artifact `scripts/encode_sparse.py` saved
  earlier. `PgVectorStore.upsert_sparse` and the `PgVectorStore` operations that remove chunks
  (`delete_tenant_data`, `delete_sources`, `delete_sources_across` and `replace_sources`) wait for
  each other through one advisory lock per table and tenant. All of them run in a READ COMMITTED
  transaction whatever the session's default isolation, so that each sees what the other committed
  while it waited.
* `backfill_learned_sparse` commits each batch on its own. On a direct connection it used to write
  inside the transaction of its chunk scan, where the new lock would have made an erasure wait for
  the whole backfill. A failed backfill now keeps the batches written before the failure, and a
  chunk erased during the backfill is not encoded if its batch has not been read yet.
