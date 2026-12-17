-- recall:transactional
-- A queued snapshot can hold evidence an earlier redaction erased from the ledger: before
-- 2026-12-16 an event read before the redaction could be queued after it. Migration 0029's trigger
-- refused to bring such a row up to date, because its redacted cards name the earlier redaction,
-- so every later redaction of the event failed, and with it the erase of the whole tenant.
--
-- Under a redaction a snapshot may now change only into what its ledger row holds, which the
-- ledger's own trigger has checked. recall_redact_fact_values writes exactly that.
CREATE OR REPLACE FUNCTION recall_fact_materialization_immutable_event() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    redaction TEXT := CASE
        WHEN current_user = pg_catalog.pg_get_userbyid(
            (SELECT relowner FROM pg_catalog.pg_class WHERE oid = TG_RELID))
        THEN coalesce(current_setting('recall.redaction', true), '')
        ELSE ''
    END;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'recall materialization event snapshot is immutable';
    END IF;
    IF NEW.event_id <> OLD.event_id OR NEW.tenant_id <> OLD.tenant_id OR NEW.event <> OLD.event THEN
        IF redaction = '' OR NEW.tenant_id <> OLD.tenant_id THEN
            RAISE EXCEPTION 'recall materialization event snapshot is immutable';
        END IF;
        PERFORM 1 FROM public.recall_fact_ledger_events AS ledger
          WHERE ledger.tenant_id = NEW.tenant_id AND ledger.event_id = NEW.event_id
            AND NEW.event = OLD.event || jsonb_build_object(
                'event_id', ledger.event_id, 'request_id', ledger.request_id,
                'fact', ledger.fact, 'evidence_cards', ledger.evidence_cards,
                'supersedes_fact_ids', ledger.supersedes_fact_ids);
        IF NOT FOUND THEN
            RAISE EXCEPTION 'recall materialization event snapshot is immutable';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

-- Clean up the snapshots already left behind, for every tenant: as in migration 0008 the owner reads
-- past FORCE ROW LEVEL SECURITY inside this transaction only. With row_security off, a role that
-- row level security still applies to fails here instead of finding no row. The ledger is
-- locked before the outbox, the order every writer takes them in.
SET LOCAL row_security = off;
ALTER TABLE recall_fact_ledger_events NO FORCE ROW LEVEL SECURITY;
ALTER TABLE recall_fact_materialization_outbox NO FORCE ROW LEVEL SECURITY;
ALTER TABLE recall_fact_materialization_outbox DISABLE TRIGGER recall_fact_materialization_immutable_event;
ALTER TABLE recall_fact_materialization_outbox DISABLE TRIGGER recall_fact_materialization_no_delete;

-- The ledger renamed the event when it erased its value, so the old name's snapshot still holds the
-- value. The ledger never deletes a row: an id it lacks, in a tenant with a redacted row, is one.
DELETE FROM recall_fact_materialization_outbox AS outbox
 WHERE outbox.tenant_id IN (
           SELECT tenant_id FROM recall_fact_ledger_events
            WHERE fact ? 'redacted' OR evidence_cards @> '[{"redacted": true}]'::jsonb)
   AND NOT EXISTS (
           SELECT 1 FROM recall_fact_ledger_events AS ledger
            WHERE ledger.tenant_id = outbox.tenant_id AND ledger.event_id = outbox.event_id);

-- The event kept its id and lost a card, or the id of a fact it supersedes. The error of an earlier
-- delivery may quote either, and so may the error of one under way: without its lease that delivery
-- can no longer record one, and the event goes out again as the ledger holds it.
UPDATE recall_fact_materialization_outbox AS outbox
   SET event = outbox.event || current.fields, last_error = NULL,
       status = CASE outbox.status WHEN 'processing' THEN 'pending' ELSE outbox.status END,
       lease_until = NULL, lease_token = NULL
  FROM (
        SELECT tenant_id, event_id, jsonb_build_object(
                   'request_id', request_id, 'fact', fact, 'evidence_cards', evidence_cards,
                   'supersedes_fact_ids', supersedes_fact_ids) AS fields
          FROM recall_fact_ledger_events
         WHERE tenant_id IN (
                   SELECT tenant_id FROM recall_fact_ledger_events
                    WHERE fact ? 'redacted' OR evidence_cards @> '[{"redacted": true}]'::jsonb)
       ) AS current
 WHERE outbox.tenant_id = current.tenant_id AND outbox.event_id = current.event_id
   AND outbox.event <> outbox.event || current.fields;

ALTER TABLE recall_fact_materialization_outbox ENABLE TRIGGER recall_fact_materialization_no_delete;
ALTER TABLE recall_fact_materialization_outbox ENABLE TRIGGER recall_fact_materialization_immutable_event;
ALTER TABLE recall_fact_materialization_outbox FORCE ROW LEVEL SECURITY;
ALTER TABLE recall_fact_ledger_events FORCE ROW LEVEL SECURITY;
