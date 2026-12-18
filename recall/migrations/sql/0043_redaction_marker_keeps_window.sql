-- recall:transactional
-- The redaction marker a forget writes for an erased successor keeps the fact's validity window
-- (owner decision 2026-12-18): `{fact_id, redacted, redaction_id}` plus `valid_from` and
-- `valid_until`, each only when the fact had a value for it. The window bounds what the fact, as a
-- successor, hides; a marker without it hid the fact it superseded at every instant, so a forget
-- changed what was current. A DUPLICATE of that successor keeps it too, since it takes the
-- successor's place if that is withdrawn. A forget writes no window for any other fact, one already
-- withdrawn included. A successor withdrawn after a forget erased it keeps the window, which nothing
-- reads any more, until a tenant erase, which keeps none.
--
-- Migration 0029's ledger trigger and recall_redact_fact_values admitted only the three keys. Both
-- are replaced: the trigger and the function both admit a rewrite to the bare marker or to the
-- marker with the fact's whole window, each kept bound equal to the fact's own, and nothing else.
-- The function also admits a tenant erase rewriting a marker that kept a window to the bare marker
-- of the same fact id, under the erase's redaction id, which the trigger requires of any marker.
-- The outbox follows the ledger row (migration 0042). Nothing else changes; the function keeps its
-- owner and its grants. A marker written before this migration has no window, and it cannot be
-- recovered.

CREATE OR REPLACE FUNCTION recall_fact_ledger_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    redaction TEXT := CASE
        WHEN current_user = pg_catalog.pg_get_userbyid(
            (SELECT relowner FROM pg_catalog.pg_class WHERE oid = TG_RELID))
        THEN coalesce(current_setting('recall.redaction', true), '')
        ELSE ''
    END;
BEGIN
    IF TG_OP = 'UPDATE' AND redaction <> ''
       AND NEW.tenant_id = OLD.tenant_id
       AND NEW.generation_id = OLD.generation_id
       AND NEW.event_type = OLD.event_type
       AND NEW.writer = OLD.writer
       AND NEW.decision_code = OLD.decision_code
       AND NEW.policy_version = OLD.policy_version
       AND NEW.controller_version = OLD.controller_version
       AND NEW.created_at = OLD.created_at
       AND NEW.event_id ~ '^evt_[0-9a-f]{32}(_sup)?$'
       AND length(NEW.request_id) > 0
       AND (
           NEW.fact IS NOT DISTINCT FROM OLD.fact
           OR (
               OLD.fact IS NOT NULL
               AND public.recall_jsonb_sorted_keys(NEW.fact - ARRAY['valid_from', 'valid_until'])
                   = ARRAY['fact_id', 'redacted', 'redaction_id']
               AND NEW.fact - ARRAY['fact_id', 'redacted', 'redaction_id'] IN (
                   '{}'::jsonb,
                   jsonb_strip_nulls(jsonb_build_object(
                       'valid_from', OLD.fact->'valid_from', 'valid_until', OLD.fact->'valid_until')))
               AND NEW.fact->'redacted' = 'true'::jsonb
               AND NEW.fact->>'redaction_id' = redaction
               AND NEW.fact->>'fact_id' IS NOT DISTINCT FROM NEW.fact_id
           )
       )
       AND (NEW.fact_id IS NOT DISTINCT FROM OLD.fact_id OR NEW.fact IS DISTINCT FROM OLD.fact)
       AND public.recall_redacted_cards_ok(OLD.evidence_cards, NEW.evidence_cards, redaction)
       AND jsonb_typeof(NEW.supersedes_fact_ids) = 'array'
       AND jsonb_array_length(NEW.supersedes_fact_ids) = jsonb_array_length(OLD.supersedes_fact_ids)
       AND NOT EXISTS (
           SELECT 1
             FROM jsonb_array_elements_text(OLD.supersedes_fact_ids) WITH ORDINALITY AS o(id, position)
             JOIN jsonb_array_elements_text(NEW.supersedes_fact_ids) WITH ORDINALITY AS n(id, position)
                  USING (position)
            WHERE n.id IS DISTINCT FROM o.id AND n.id !~ '^fact_[0-9a-f]{32}$'
       )
    THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'recall fact ledger is append-only';
END;
$$;

CREATE OR REPLACE FUNCTION recall_redact_fact_values(
    p_tenant_id TEXT,
    p_redaction_id TEXT,
    p_reason TEXT,
    p_writer TEXT,
    p_facts_redacted INTEGER,
    p_events JSONB,
    p_cards JSONB,
    p_receipt_needles JSONB,
    p_all_receipts BOOLEAN
) RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp
AS $$
DECLARE
    item JSONB;
    old_row public.recall_fact_ledger_events%ROWTYPE;
    old_card JSONB;
    new_card JSONB;
    new_fact JSONB;
    expected JSONB;
    fact_map JSONB := '{}'::jsonb;
    card_map JSONB := '{}'::jsonb;
    event_map JSONB := '{}'::jsonb;
    erased_now BOOLEAN;
    holder TEXT;
    want_event TEXT;
    want_request TEXT;
    want_fact_id TEXT;
    slot INTEGER;
    touched INTEGER;
    v_events INTEGER := 0;
    v_cards INTEGER := 0;
    v_outbox INTEGER := 0;
    v_receipts INTEGER := 0;
BEGIN
    IF p_tenant_id IS NULL OR length(p_tenant_id) = 0
       OR p_redaction_id IS NULL OR p_redaction_id !~ '^red_[0-9a-f]{32}$'
       OR p_reason IS NULL OR p_reason NOT IN ('forget', 'tenant_erase')
       OR p_writer IS NULL OR length(p_writer) = 0
       OR p_facts_redacted IS NULL OR p_facts_redacted < 0
       OR p_all_receipts IS NULL
       OR jsonb_typeof(p_events) IS DISTINCT FROM 'array'
       OR jsonb_typeof(p_cards) IS DISTINCT FROM 'array'
       OR jsonb_typeof(p_receipt_needles) IS DISTINCT FROM 'array' THEN
        RAISE EXCEPTION 'invalid fact redaction envelope';
    END IF;
    IF current_setting('recall.tenant_id', true) IS DISTINCT FROM p_tenant_id THEN
        RAISE EXCEPTION 'recall fact redaction tenant context mismatch';
    END IF;

    -- 1. The replacements the plan implies.
    FOR item IN SELECT value FROM jsonb_array_elements(p_events) LOOP
        SELECT * INTO old_row FROM public.recall_fact_ledger_events
         WHERE tenant_id = p_tenant_id AND event_id = item->>'event_id' FOR UPDATE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'fact redaction target event % is not in this tenant', item->>'event_id';
        END IF;
        IF event_map ? old_row.event_id THEN
            RAISE EXCEPTION 'fact redaction lists event % twice', old_row.event_id;
        END IF;
        event_map := event_map || jsonb_build_object(
            old_row.event_id,
            jsonb_build_object('event_id', item->>'new_event_id', 'request_id', item->>'request_id')
        );
        new_fact := CASE WHEN jsonb_typeof(item->'fact') = 'object' THEN item->'fact' END;
        IF old_row.fact IS NOT NULL AND NOT (old_row.fact ? 'redacted') AND new_fact ? 'redacted' THEN
            fact_map := public.recall_redaction_map_put(fact_map, old_row.fact_id, new_fact->>'fact_id');
        END IF;
        IF jsonb_typeof(item->'evidence_cards') IS DISTINCT FROM 'array'
           OR jsonb_array_length(item->'evidence_cards') <> jsonb_array_length(old_row.evidence_cards) THEN
            RAISE EXCEPTION 'fact redaction changes the cards of event %', old_row.event_id;
        END IF;
        FOR slot IN 0 .. jsonb_array_length(old_row.evidence_cards) - 1 LOOP
            old_card := old_row.evidence_cards->slot;
            new_card := item->'evidence_cards'->slot;
            IF new_card IS DISTINCT FROM old_card AND new_card ? 'redacted' AND NOT (old_card ? 'redacted') THEN
                card_map := public.recall_redaction_map_put(card_map, old_card->>'card_id', new_card->>'card_id');
            END IF;
        END LOOP;
    END LOOP;
    FOR item IN SELECT value FROM jsonb_array_elements(p_cards) LOOP
        card_map := public.recall_redaction_map_put(card_map, item->>'card_id', item->>'new_card_id');
    END LOOP;

    -- 2. Every planned row is exactly what those replacements make of it.
    FOR item IN SELECT value FROM jsonb_array_elements(p_events) LOOP
        SELECT * INTO old_row FROM public.recall_fact_ledger_events
         WHERE tenant_id = p_tenant_id AND event_id = item->>'event_id';
        new_fact := CASE WHEN jsonb_typeof(item->'fact') = 'object' THEN item->'fact' END;
        erased_now := old_row.fact IS NOT NULL AND NOT (old_row.fact ? 'redacted')
                      AND new_fact IS DISTINCT FROM old_row.fact;
        expected := jsonb_build_object(
            'fact_id', fact_map->>old_row.fact_id, 'redacted', true, 'redaction_id', p_redaction_id);
        IF erased_now AND new_fact IS DISTINCT FROM expected
           AND new_fact IS DISTINCT FROM expected || jsonb_strip_nulls(jsonb_build_object(
               'valid_from', old_row.fact->'valid_from', 'valid_until', old_row.fact->'valid_until')) THEN
            RAISE EXCEPTION 'fact redaction rewrites the fact of event % into something else', old_row.event_id;
        END IF;
        IF NOT erased_now AND new_fact IS DISTINCT FROM old_row.fact
           AND NOT (p_reason = 'tenant_erase' AND old_row.fact ? 'redacted'
                    AND old_row.fact ?| ARRAY['valid_from', 'valid_until']
                    AND new_fact = jsonb_build_object(
                        'fact_id', old_row.fact->'fact_id', 'redacted', true, 'redaction_id', p_redaction_id)) THEN
            RAISE EXCEPTION 'fact redaction changes the fact of event %', old_row.event_id;
        END IF;
        -- (Computed first: plpgsql's IF reads its condition only up to the first THEN.)
        want_fact_id := CASE
            WHEN old_row.fact_id IS NOT NULL AND fact_map ? old_row.fact_id
            THEN fact_map->>old_row.fact_id ELSE old_row.fact_id END;
        IF item->>'fact_id' IS DISTINCT FROM want_fact_id THEN
            RAISE EXCEPTION 'fact redaction gives event % the wrong fact id', old_row.event_id;
        END IF;
        SELECT coalesce(jsonb_agg(to_jsonb(coalesce(fact_map->>value, value)) ORDER BY position), '[]'::jsonb)
          INTO expected
          FROM jsonb_array_elements_text(old_row.supersedes_fact_ids) WITH ORDINALITY AS ids(value, position);
        IF item->'supersedes_fact_ids' IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'fact redaction changes what event % supersedes', old_row.event_id;
        END IF;
        SELECT coalesce(jsonb_agg(
                   CASE WHEN NOT (card ? 'redacted') AND card_map ? (card->>'card_id')
                   THEN jsonb_build_object(
                       'card_id', card_map->>(card->>'card_id'), 'generation_id', card->'generation_id',
                       'redacted', true, 'redaction_id', p_redaction_id, 'source', card->'source',
                       'tenant_id', card->'tenant_id')
                   ELSE card END ORDER BY position), '[]'::jsonb)
          INTO expected
          FROM jsonb_array_elements(old_row.evidence_cards) WITH ORDINALITY AS cards(card, position);
        IF item->'evidence_cards' IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'fact redaction rewrites the cards of event % into something else', old_row.event_id;
        END IF;
        want_event := old_row.event_id;
        want_request := old_row.request_id;
        IF erased_now THEN
            want_event := NULL;  -- a fresh id: checked by shape below
        ELSIF old_row.event_type = 'retracted' AND old_row.request_id LIKE 'retraction:%' THEN
            holder := substr(old_row.request_id, length('retraction:') + 1);
            IF event_map ? holder THEN
                want_request := 'retraction:' || (event_map->holder->>'event_id');
                want_event := public.recall_decision_event_id(p_tenant_id, want_request, 'retracted');
            END IF;
        ELSIF old_row.event_type = 'withdrawn' AND old_row.request_id LIKE 'withdrawal:%' THEN
            -- Migration 0032's `withdrawn` event names its assertion as a retraction does.
            holder := substr(old_row.request_id, length('withdrawal:') + 1);
            IF event_map ? holder THEN
                want_request := 'withdrawal:' || (event_map->holder->>'event_id');
                want_event := public.recall_decision_event_id(p_tenant_id, want_request, 'withdrawn');
            END IF;
        ELSIF old_row.event_type = 'superseded' AND old_row.event_id LIKE '%\_sup' THEN
            holder := left(old_row.event_id, length(old_row.event_id) - 4);
            IF event_map ? holder THEN
                want_event := (event_map->holder->>'event_id') || '_sup';
                want_request := (event_map->holder->>'request_id') || ':supersession';
            END IF;
        END IF;
        IF erased_now THEN
            IF item->>'new_event_id' !~ '^evt_[0-9a-f]{32}$'
               OR item->>'request_id' !~ '^redacted:[0-9a-f]{32}$' THEN
                RAISE EXCEPTION 'fact redaction gives event % ids of the wrong shape', old_row.event_id;
            END IF;
        ELSIF item->>'new_event_id' IS DISTINCT FROM want_event
              OR item->>'request_id' IS DISTINCT FROM want_request THEN
            RAISE EXCEPTION 'fact redaction renames event %, whose value it does not erase', old_row.event_id;
        END IF;
    END LOOP;

    -- 3. Apply them.
    PERFORM set_config('recall.redaction', p_redaction_id, true);

    FOR item IN SELECT value FROM jsonb_array_elements(p_events) LOOP
        UPDATE public.recall_fact_ledger_events
           SET event_id = item->>'new_event_id',
               request_id = item->>'request_id',
               fact_id = item->>'fact_id',
               fact = CASE WHEN jsonb_typeof(item->'fact') = 'object' THEN item->'fact' END,
               evidence_cards = item->'evidence_cards',
               supersedes_fact_ids = item->'supersedes_fact_ids'
         WHERE tenant_id = p_tenant_id AND event_id = item->>'event_id';
        v_events := v_events + 1;
        -- The snapshot of the event, if one was queued, follows its rewritten row.
        UPDATE public.recall_fact_materialization_outbox AS outbox
           SET event_id = ledger.event_id,
               event = outbox.event || jsonb_build_object(
                   'event_id', ledger.event_id, 'request_id', ledger.request_id,
                   'fact', ledger.fact, 'evidence_cards', ledger.evidence_cards,
                   'supersedes_fact_ids', ledger.supersedes_fact_ids)
          FROM public.recall_fact_ledger_events AS ledger
         WHERE outbox.tenant_id = p_tenant_id AND outbox.event_id = item->>'event_id'
           AND ledger.tenant_id = p_tenant_id AND ledger.event_id = item->>'new_event_id';
        GET DIAGNOSTICS touched = ROW_COUNT;
        v_outbox := v_outbox + touched;
    END LOOP;

    FOR item IN SELECT value FROM jsonb_array_elements(p_cards) LOOP
        SELECT card INTO old_card FROM public.recall_evidence_cards
         WHERE tenant_id = p_tenant_id AND card_id = item->>'card_id' FOR UPDATE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'fact redaction target card % is not in this tenant', item->>'card_id';
        END IF;
        IF item->'card' IS DISTINCT FROM jsonb_build_object(
               'card_id', item->>'new_card_id', 'generation_id', old_card->'generation_id',
               'redacted', true, 'redaction_id', p_redaction_id, 'source', old_card->'source',
               'tenant_id', old_card->'tenant_id') THEN
            RAISE EXCEPTION 'fact redaction rewrites card % into something else', item->>'card_id';
        END IF;
        UPDATE public.recall_evidence_cards
           SET card_id = item->>'new_card_id',
               chunk_id = 'redacted',
               source_digest = 'redacted',
               card = item->'card'
         WHERE tenant_id = p_tenant_id AND card_id = item->>'card_id';
        v_cards := v_cards + 1;
    END LOOP;

    DELETE FROM public.recall_idempotency_receipts AS receipt
     WHERE receipt.tenant_id = p_tenant_id
       AND (
           p_all_receipts
           OR EXISTS (
               SELECT 1 FROM jsonb_array_elements_text(p_receipt_needles) AS needles(needle)
                WHERE length(needles.needle) > 0 AND strpos(receipt.result, needles.needle) > 0
           )
       );
    GET DIAGNOSTICS v_receipts = ROW_COUNT;

    INSERT INTO public.recall_fact_redactions (
        redaction_id, tenant_id, reason, writer, facts_redacted, events_rewritten, cards_redacted,
        receipts_deleted
    ) VALUES (
        p_redaction_id, p_tenant_id, p_reason, p_writer, p_facts_redacted, v_events, v_cards,
        v_receipts
    );

    PERFORM set_config('recall.redaction', '', true);
    RETURN jsonb_build_object(
        'events_rewritten', v_events,
        'cards_redacted', v_cards,
        'outbox_rewritten', v_outbox,
        'receipts_deleted', v_receipts
    );
END;
$$;
