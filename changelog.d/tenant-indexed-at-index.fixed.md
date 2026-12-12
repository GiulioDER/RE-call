* Every search on the PostgreSQL store reads the tenant's newest `indexed_at` to judge staleness,
  and in a table several tenants share that read walked other tenants' rows or every row of the
  tenant. Migration 0037 adds a `(tenant_id, indexed_at DESC)` index to the default `chunks`
  table so the read is one index probe; other legacy tables do not get it. Apply it with
  `recall schema apply` before serving the new version.
