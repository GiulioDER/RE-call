-- recall:transactional
CREATE TABLE IF NOT EXISTS recall_pruned_supersession_holds (
    tenant_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    source TEXT NOT NULL,
    file TEXT NOT NULL,
    policy_digest TEXT NOT NULL,
    targets TEXT[] NOT NULL,
    PRIMARY KEY (tenant_id, scope, source, file, policy_digest)
);
CREATE INDEX IF NOT EXISTS recall_pruned_supersession_holds_file
    ON recall_pruned_supersession_holds (scope, tenant_id, file);
ALTER TABLE recall_pruned_supersession_holds ENABLE ROW LEVEL SECURITY;
ALTER TABLE recall_pruned_supersession_holds FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS recall_pruned_supersession_holds_tenant_isolation ON recall_pruned_supersession_holds;
CREATE POLICY recall_pruned_supersession_holds_tenant_isolation ON recall_pruned_supersession_holds
    USING (tenant_id = current_setting('__RECALL_TENANT_GUC__', true))
    WITH CHECK (tenant_id = current_setting('__RECALL_TENANT_GUC__', true));
