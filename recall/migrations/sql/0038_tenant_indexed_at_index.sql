-- recall:concurrent-index __RECALL_TABLE___tenant_indexed_at_idx
-- Every search reads `max(indexed_at) WHERE tenant_id = %s` (`PgVectorStore._newest_indexed_at`).
-- Neither `(indexed_at DESC)` of 0004 nor `(tenant_id)` of 0007 answers it with one probe: in a
-- table several tenants share, the first walks other tenants' newer rows and the second reads all
-- of this tenant's. With both columns the newest row of a tenant is the first entry of its range.
-- Numbered in the global range (>= 0008), so it is applied once per database, for the default
-- table that global migrations render against; any other legacy table (an evaluation harness
-- table) does not get it, and its freshness read keeps the cost it had before.
CREATE INDEX CONCURRENTLY IF NOT EXISTS __RECALL_TABLE___tenant_indexed_at_idx
    ON __RECALL_TABLE__ (tenant_id, indexed_at DESC);
