* Forgetting a source now also erases the learned sparse vectors of its adopted v0.8 chunks.
  `GenerationManager.forget(source, legacy_table=...)`, which `recall forget` uses on an install
  that serves generations, deleted the chunks from the legacy table but left their term weights in
  `recall_sparse_v1`. It affected only tables encoded for learned sparse search. The weights now go
  in the same transaction as the chunks, under every sparse profile, and the forget and a concurrent
  `upsert_sparse` on that table wait for each other. The forget runs in READ COMMITTED whatever the
  session's default isolation. Vectors left by an earlier forget are not removed by this change.
