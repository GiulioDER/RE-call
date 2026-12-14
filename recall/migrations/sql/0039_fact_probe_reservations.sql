-- recall:transactional
CREATE TABLE IF NOT EXISTS recall_fact_probe_reservations (
    tenant_id TEXT NOT NULL,
    probe TEXT NOT NULL,
    reserved_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id, probe)
);

ALTER TABLE recall_fact_probe_reservations ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_fact_probe_reservations FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS recall_fact_probe_reservations_tenant_isolation ON recall_fact_probe_reservations;
CREATE POLICY recall_fact_probe_reservations_tenant_isolation ON recall_fact_probe_reservations
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));

CREATE OR REPLACE FUNCTION recall_reserve_fact_probe(
    p_tenant_id TEXT, p_probe TEXT, p_key TEXT, p_cooldown INTERVAL, p_history_since TIMESTAMPTZ
) RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp
AS $$
DECLARE
    admitted_at TIMESTAMPTZ;
    reservation_cutoff TIMESTAMPTZ;
BEGIN
    IF current_setting('__RECALL_TENANT_GUC__', true) IS DISTINCT FROM p_tenant_id THEN
        RAISE EXCEPTION 'recall fact probe reservation tenant context mismatch';
    END IF;

    PERFORM pg_advisory_xact_lock(
        hashtextextended(jsonb_build_array('recall_fact_probe_reservations', p_tenant_id, p_probe)::TEXT, 0)
    );
    admitted_at := clock_timestamp();
    reservation_cutoff := admitted_at - p_cooldown;

    INSERT INTO public.recall_fact_probe_reservations AS reservation (tenant_id, probe, reserved_at)
    SELECT p_tenant_id, p_probe, admitted_at
    WHERE NOT EXISTS (
        SELECT 1 FROM public.recall_fact_observations
        WHERE tenant_id = p_tenant_id AND conflict_key = p_key
          AND probe = p_probe AND recorded_at > p_history_since
    )
    ON CONFLICT (tenant_id, probe) DO UPDATE SET reserved_at = EXCLUDED.reserved_at
    WHERE reservation.reserved_at <= reservation_cutoff;
    RETURN FOUND;
END;
$$;

REVOKE ALL ON FUNCTION recall_reserve_fact_probe(TEXT, TEXT, TEXT, INTERVAL, TIMESTAMPTZ)
    FROM PUBLIC;
