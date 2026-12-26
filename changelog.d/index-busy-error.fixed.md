* `recall_index` and `recall_ingest` now say when another run is writing the same memory. Such a
  call used to fail with no reason, and on PostgreSQL it kept its idempotency key reserved, so a
  retry was told the write might have happened. Both tools now answer `index_busy`, on PostgreSQL
  and Lite, without naming the other run's process or host, and the same call can be retried with
  the same key. A call refused this way no longer counts against the tenant's byte budget; a call
  over that budget now waits for the other run before it is told so.
