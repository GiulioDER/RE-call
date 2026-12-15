-- recall:concurrent-index recall_fact_observations_probe_cooldown_idx
CREATE INDEX CONCURRENTLY IF NOT EXISTS recall_fact_observations_probe_cooldown_idx
    ON recall_fact_observations (tenant_id, conflict_key, probe, recorded_at);
