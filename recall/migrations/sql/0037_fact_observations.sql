-- recall:transactional
-- Observations of a fact key (recall.fact_observations): the value one key had at one instant,
-- measured by an operator-registered probe the server ran and parsed (recall.fact_probes). A
-- served fact that contradicts a live captured observation is listed as refuted, and a claim
-- that contradicts one is refused. Append-only and tenant-isolated: a `removed` row takes an
-- observation back, and everything it caused is computed from the live rows, so nothing else is
-- ever rewritten. Rows are appended only through recall_append_fact_observation, which the
-- controller role may execute; no runtime role is granted INSERT, UPDATE or DELETE.
CREATE TABLE IF NOT EXISTS recall_fact_observations (
    observation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    row_kind TEXT NOT NULL CHECK (row_kind IN ('observed', 'removed')),
    target_id TEXT,
    namespace TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    context JSONB NOT NULL DEFAULT '{}'::jsonb,
    conflict_key TEXT NOT NULL,
    value JSONB,
    observed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    provenance TEXT NOT NULL CHECK (provenance IN ('captured-server', 'captured-local', 'reported')),
    probe TEXT,
    probe_sha256 TEXT,
    output_sha256 TEXT,
    method TEXT NOT NULL,
    writer TEXT NOT NULL,
    session_id TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT recall_fact_observations_shape CHECK (
        (row_kind = 'removed' AND target_id IS NOT NULL)
        OR (row_kind = 'observed' AND target_id IS NULL AND observed_at IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS recall_fact_observations_key_idx
    ON recall_fact_observations (tenant_id, conflict_key);

ALTER TABLE recall_fact_observations ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_fact_observations FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS recall_fact_observations_tenant_isolation ON recall_fact_observations;
CREATE POLICY recall_fact_observations_tenant_isolation ON recall_fact_observations
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));

CREATE OR REPLACE FUNCTION recall_fact_observations_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'recall fact observations are append-only';
END;
$$;

DROP TRIGGER IF EXISTS recall_fact_observations_no_update ON recall_fact_observations;
CREATE TRIGGER recall_fact_observations_no_update
    BEFORE UPDATE OR DELETE ON recall_fact_observations
    FOR EACH ROW EXECUTE FUNCTION recall_fact_observations_append_only();

CREATE OR REPLACE FUNCTION recall_append_fact_observation(
    p_observation_id TEXT,
    p_tenant_id TEXT,
    p_row_kind TEXT,
    p_target_id TEXT,
    p_namespace TEXT,
    p_subject TEXT,
    p_predicate TEXT,
    p_context JSONB,
    p_conflict_key TEXT,
    p_value JSONB,
    p_observed_at TIMESTAMPTZ,
    p_expires_at TIMESTAMPTZ,
    p_provenance TEXT,
    p_probe TEXT,
    p_probe_sha256 TEXT,
    p_output_sha256 TEXT,
    p_method TEXT,
    p_writer TEXT,
    p_session_id TEXT,
    p_recorded_at TIMESTAMPTZ
) RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp
AS $$
BEGIN
    IF p_observation_id IS NULL OR p_observation_id !~ '^obs_[0-9a-f]{32}$'
       OR p_tenant_id IS NULL OR length(p_tenant_id) = 0
       OR p_conflict_key IS NULL OR p_conflict_key !~ '^conflict_[0-9a-f]{32}$'
       OR p_writer IS NULL OR length(p_writer) = 0
       OR p_recorded_at IS NULL THEN
        RAISE EXCEPTION 'invalid fact observation envelope';
    END IF;
    IF p_row_kind = 'removed' AND NOT EXISTS (
        SELECT 1 FROM public.recall_fact_observations
         WHERE observation_id = p_target_id AND tenant_id = p_tenant_id AND row_kind = 'observed'
    ) THEN
        RAISE EXCEPTION 'a removal must name an observation of its tenant';
    END IF;
    IF current_setting('recall.tenant_id', true) IS DISTINCT FROM p_tenant_id THEN
        RAISE EXCEPTION 'recall fact observation tenant context mismatch';
    END IF;

    INSERT INTO public.recall_fact_observations (
        observation_id, tenant_id, row_kind, target_id, namespace, subject, predicate, context,
        conflict_key, value, observed_at, expires_at, provenance, probe, probe_sha256,
        output_sha256, method, writer, session_id, recorded_at
    ) VALUES (
        p_observation_id, p_tenant_id, p_row_kind, p_target_id, p_namespace, p_subject,
        p_predicate, p_context, p_conflict_key, p_value, p_observed_at, p_expires_at,
        p_provenance, p_probe, p_probe_sha256, p_output_sha256, p_method, p_writer,
        p_session_id, p_recorded_at
    );
END;
$$;

REVOKE ALL ON FUNCTION recall_append_fact_observation(
    TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, JSONB, TEXT, JSONB, TIMESTAMPTZ, TIMESTAMPTZ, TEXT,
    TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, TIMESTAMPTZ
) FROM PUBLIC;
