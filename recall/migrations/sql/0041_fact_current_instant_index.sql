-- recall:concurrent-index recall_fact_current_instant_idx
CREATE INDEX CONCURRENTLY IF NOT EXISTS recall_fact_current_instant_idx
    ON recall_fact_current (tenant_id, valid_until, valid_from, event_id, fact_id);
