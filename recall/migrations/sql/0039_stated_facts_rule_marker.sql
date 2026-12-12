-- recall:transactional
ALTER TABLE recall_tenant_state
    ADD COLUMN IF NOT EXISTS stated_rule_marker TEXT;
