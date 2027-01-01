-- recall:transactional
-- Serving already has read access to the tenant pointer. Existing roles do not need new grants.
ALTER TABLE recall_tenant_state
    ADD COLUMN team_withdrawal_version BIGINT,
    ADD COLUMN active_team_withdrawal_version BIGINT;

CREATE TABLE recall_team_projects (
    tenant_id TEXT PRIMARY KEY,
    enabled BOOLEAN NOT NULL DEFAULT false,
    approval_version BIGINT NOT NULL DEFAULT 0,
    withdrawal_version BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE recall_team_decisions (
    tenant_id TEXT NOT NULL REFERENCES recall_team_projects(tenant_id),
    revision TEXT NOT NULL,
    decision_key TEXT NOT NULL,
    expected_revision TEXT,
    submitted_by TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'withdrawn')),
    reviewed_by TEXT,
    review_reason TEXT,
    approval_version BIGINT,
    PRIMARY KEY (tenant_id, revision),
    FOREIGN KEY (tenant_id, expected_revision) REFERENCES recall_team_decisions(tenant_id, revision)
);
CREATE INDEX recall_team_decision_inventory
    ON recall_team_decisions (tenant_id, decision_key, approval_version DESC)
    WHERE approval_version IS NOT NULL;

CREATE TABLE recall_team_generations (
    tenant_id TEXT NOT NULL REFERENCES recall_team_projects(tenant_id),
    generation_id TEXT NOT NULL,
    approval_version BIGINT NOT NULL,
    withdrawal_version BIGINT NOT NULL,
    manifest_digest TEXT NOT NULL,
    PRIMARY KEY (tenant_id, generation_id),
    FOREIGN KEY (tenant_id, generation_id) REFERENCES recall_generations(tenant_id, generation_id) ON DELETE CASCADE
);

ALTER TABLE recall_team_projects ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_team_projects FORCE ROW LEVEL SECURITY;
CREATE POLICY recall_team_projects_tenant_isolation ON recall_team_projects
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));
ALTER TABLE recall_team_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_team_decisions FORCE ROW LEVEL SECURITY;
CREATE POLICY recall_team_decisions_tenant_isolation ON recall_team_decisions
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));
ALTER TABLE recall_team_generations ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_team_generations FORCE ROW LEVEL SECURITY;
CREATE POLICY recall_team_generations_tenant_isolation ON recall_team_generations
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));
