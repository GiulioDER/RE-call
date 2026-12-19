-- recall:transactional
-- `recall provenance erase` erases the observations that measured a value it erases (owner decision
-- 2026-12-16). Until now the append-only trigger of migration 0037 refused every UPDATE, so such a
-- value stayed readable in recall_fact_observations. The trigger now admits one UPDATE: of an
-- `observed` row, by the table's owner, while `recall.redaction` names the redaction, that clears
-- `output_sha256` (the hash of a short output gives it back to anyone who tries the candidates),
-- puts the marker in `value` or leaves it, and changes no other column. It is left on a row that
-- measured another value in the same output. Only recall_erase_tenant_facts makes it, in the same
-- statement as the tenant erase, and a forget or a withdrawal never does.

CREATE OR REPLACE FUNCTION recall_fact_observations_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    redaction TEXT := CASE
        WHEN current_user = pg_catalog.pg_get_userbyid(
            (SELECT relowner FROM pg_catalog.pg_class WHERE oid = TG_RELID))
        THEN coalesce(current_setting('recall.redaction', true), '')
        ELSE ''
    END;
BEGIN
    IF TG_OP = 'UPDATE' AND redaction <> '' THEN
        IF OLD.row_kind = 'observed'
           AND (NEW.value = jsonb_build_object('redacted', true, 'redaction_id', redaction)
                OR NEW.value IS NOT DISTINCT FROM OLD.value)
           AND NEW.output_sha256 IS NULL
           AND to_jsonb(NEW) - ARRAY['value', 'output_sha256'] = to_jsonb(OLD) - ARRAY['value', 'output_sha256']
        THEN
            RETURN NEW;
        END IF;
    END IF;
    RAISE EXCEPTION 'recall fact observations are append-only';
END;
$$;

-- The tenant erase: the planned observations and their output hashes on any other, then
-- recall_redact_fact_values, which checks the rest of the plan and that the erase covers the tenant.
-- Each planned observation must be an unerased `observed` row of the tenant, named once; what is
-- erased is what `Observation.erased` (recall/fact_observations.py) says.
CREATE OR REPLACE FUNCTION recall_erase_tenant_facts(
    p_tenant_id TEXT,
    p_redaction_id TEXT,
    p_writer TEXT,
    p_facts_redacted INTEGER,
    p_events JSONB,
    p_cards JSONB,
    p_observation_ids JSONB
) RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp
AS $$
DECLARE
    v_observations INTEGER;
    v_hashes TEXT[];
BEGIN
    IF p_tenant_id IS NULL OR length(p_tenant_id) = 0
       OR p_redaction_id IS NULL OR p_redaction_id !~ '^red_[0-9a-f]{32}$'
       OR jsonb_typeof(p_observation_ids) IS DISTINCT FROM 'array' THEN
        RAISE EXCEPTION 'invalid tenant erase envelope';
    END IF;
    IF current_setting('recall.tenant_id', true) IS DISTINCT FROM p_tenant_id THEN
        RAISE EXCEPTION 'recall tenant erase context mismatch';
    END IF;

    SELECT array_agg(observation.output_sha256) INTO v_hashes
      FROM public.recall_fact_observations AS observation
     WHERE observation.tenant_id = p_tenant_id
       AND observation.observation_id IN (SELECT jsonb_array_elements_text(p_observation_ids));

    PERFORM set_config('recall.redaction', p_redaction_id, true);
    UPDATE public.recall_fact_observations AS observation
       SET value = jsonb_build_object('redacted', true, 'redaction_id', p_redaction_id),
           output_sha256 = NULL
      FROM jsonb_array_elements_text(p_observation_ids) AS planned(observation_id)
     WHERE observation.tenant_id = p_tenant_id
       AND observation.observation_id = planned.observation_id
       AND observation.row_kind = 'observed'
       AND NOT (observation.output_sha256 IS NULL AND public.recall_is_redaction_marker(observation.value)
                AND observation.value = jsonb_build_object('redacted', true, 'redaction_id', observation.value->'redaction_id')
                AND coalesce(observation.value->>'redaction_id', '') ~ '^red_[0-9a-f]{32}$');
    GET DIAGNOSTICS v_observations = ROW_COUNT;
    UPDATE public.recall_fact_observations
       SET output_sha256 = NULL
     WHERE tenant_id = p_tenant_id AND row_kind = 'observed' AND output_sha256 = ANY (v_hashes);
    PERFORM set_config('recall.redaction', '', true);
    IF v_observations <> jsonb_array_length(p_observation_ids) THEN
        RAISE EXCEPTION 'this tenant erase names an observation that is not an unerased one of the tenant, or names one twice';
    END IF;

    RETURN public.recall_redact_fact_values(
        p_tenant_id, p_redaction_id, 'tenant_erase', p_writer, p_facts_redacted, p_events, p_cards,
        '[]'::jsonb, true
    ) || jsonb_build_object('observations_redacted', v_observations);
END;
$$;

REVOKE ALL ON FUNCTION recall_erase_tenant_facts(TEXT, TEXT, TEXT, INTEGER, JSONB, JSONB, JSONB) FROM PUBLIC;

-- The trigger admits the erase from the table's owner only, and another role may apply this migration.
-- Each erase function runs with its owner's rights alone, so where a later migration made what it
-- reaches under another owner, its owner is granted exactly that.
DO $$
DECLARE
    erase REGPROCEDURE := 'recall_erase_tenant_facts(text, text, text, integer, jsonb, jsonb, jsonb)'::regprocedure;
    table_owner OID := (SELECT relowner FROM pg_catalog.pg_class WHERE oid = 'public.recall_fact_observations'::regclass);
    redact REGPROCEDURE := 'recall_redact_fact_values(text, text, text, text, integer, jsonb, jsonb, jsonb, boolean)'::regprocedure;
    redact_owner OID := (SELECT proowner FROM pg_catalog.pg_proc WHERE oid = redact);
    marker REGPROCEDURE := 'recall_is_redaction_marker(jsonb)'::regprocedure;
    marker_owner OID := (SELECT proowner FROM pg_catalog.pg_proc WHERE oid = marker);
BEGIN
    IF (SELECT proowner FROM pg_catalog.pg_proc WHERE oid = erase) <> table_owner THEN
        EXECUTE format('ALTER FUNCTION %s OWNER TO %I', erase, pg_catalog.pg_get_userbyid(table_owner));
    END IF;
    IF marker_owner <> table_owner THEN
        EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO %I', marker, pg_catalog.pg_get_userbyid(table_owner));
    END IF;
    IF marker_owner <> redact_owner THEN
        EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO %I', marker, pg_catalog.pg_get_userbyid(redact_owner));
    END IF;
    IF redact_owner <> table_owner THEN
        EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO %I', redact, pg_catalog.pg_get_userbyid(table_owner));
        EXECUTE format('GRANT SELECT ON public.recall_fact_observations TO %I', pg_catalog.pg_get_userbyid(redact_owner));
    END IF;
END;
$$;

-- The body of migration 0045 with one check more, a backstop: it refuses a tenant erase that leaves an
-- observation of an equal text, number, boolean or null, or of a number and a text that is the number's
-- own spelling. It does not compare lists, objects or other spellings of a number (5432 and '5432.0'):
-- only the plan of the calling version covers those, and an earlier version plans no observation.
-- The function keeps its owner and its grants.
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
    erased_values JSONB[] := '{}';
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
        IF old_row.fact IS NOT NULL AND NOT public.recall_is_redaction_marker(old_row.fact) AND public.recall_is_redaction_marker(new_fact) THEN
            fact_map := public.recall_redaction_map_put(fact_map, old_row.fact_id, new_fact->>'fact_id');
        END IF;
        IF jsonb_typeof(item->'evidence_cards') IS DISTINCT FROM 'array'
           OR jsonb_array_length(item->'evidence_cards') <> jsonb_array_length(old_row.evidence_cards) THEN
            RAISE EXCEPTION 'fact redaction changes the cards of event %', old_row.event_id;
        END IF;
        FOR slot IN 0 .. jsonb_array_length(old_row.evidence_cards) - 1 LOOP
            old_card := old_row.evidence_cards->slot;
            new_card := item->'evidence_cards'->slot;
            IF new_card IS DISTINCT FROM old_card AND public.recall_is_redaction_marker(new_card) AND NOT public.recall_is_redaction_marker(old_card) THEN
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
        erased_now := old_row.fact IS NOT NULL AND NOT public.recall_is_redaction_marker(old_row.fact)
                      AND new_fact IS DISTINCT FROM old_row.fact;
        expected := jsonb_build_object(
            'fact_id', fact_map->>old_row.fact_id, 'redacted', true, 'redaction_id', p_redaction_id);
        IF erased_now AND new_fact IS DISTINCT FROM expected
           AND new_fact IS DISTINCT FROM expected || jsonb_strip_nulls(jsonb_build_object(
               'valid_from', old_row.fact->'valid_from', 'valid_until', old_row.fact->'valid_until')) THEN
            RAISE EXCEPTION 'fact redaction rewrites the fact of event % into something else', old_row.event_id;
        END IF;
        IF NOT erased_now AND new_fact IS DISTINCT FROM old_row.fact
           AND NOT (p_reason = 'tenant_erase' AND public.recall_is_redaction_marker(old_row.fact)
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
                   CASE WHEN NOT public.recall_is_redaction_marker(card) AND card_map ? (card->>'card_id')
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
            erased_values := array_append(erased_values, coalesce(old_row.fact->'object', 'null'::jsonb));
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

    -- 4. A tenant erase leaves nothing to erase.
    IF p_reason = 'tenant_erase' AND (
           NOT p_all_receipts
           OR EXISTS (
               SELECT 1 FROM public.recall_fact_ledger_events AS ledger
                WHERE ledger.tenant_id = p_tenant_id
                  AND (
                      (jsonb_typeof(ledger.fact) = 'object' AND NOT public.recall_is_redaction_marker(ledger.fact))
                      OR ledger.fact ?| ARRAY['valid_from', 'valid_until']
                      OR EXISTS (
                          SELECT 1 FROM jsonb_array_elements(ledger.evidence_cards) AS cards(card)
                           WHERE NOT public.recall_is_redaction_marker(cards.card)
                      )
                  )
           )
           OR EXISTS (
               SELECT 1 FROM public.recall_evidence_cards AS stored
                WHERE stored.tenant_id = p_tenant_id AND NOT public.recall_is_redaction_marker(stored.card)
           )
       ) THEN
        RAISE EXCEPTION 'this tenant erase does not cover the tenant: it leaves a fact value, an evidence card or a kept window, or keeps the replay receipts'
            USING HINT = 'A fact or a card written while the erase ran is not in its plan. Nothing was erased: run it again.';
    END IF;

    -- Only equalities recall.fact_observations.values_equal also holds: a pair it tells apart is not
    -- in the plan, so refusing it here would refuse every erase of the tenant.
    IF p_reason = 'tenant_erase' AND EXISTS (
        SELECT 1
          FROM public.recall_fact_observations AS observation
         CROSS JOIN LATERAL (
               SELECT CASE WHEN jsonb_typeof(observation.value) = 'object' AND observation.value ? '__recall_json'
                      THEN observation.value->'value' ELSE observation.value END AS value
               ) AS measured
         WHERE observation.tenant_id = p_tenant_id
           AND observation.row_kind = 'observed'
           AND jsonb_typeof(measured.value) NOT IN ('object', 'array')
           AND (
               measured.value = ANY (erased_values)
               OR EXISTS (
                   SELECT 1 FROM unnest(erased_values) AS erased(value)
                    WHERE (jsonb_typeof(measured.value), jsonb_typeof(erased.value))
                          IN (('number', 'string'), ('string', 'number'))
                      AND measured.value #>> '{}' = erased.value #>> '{}'
               )
           )
    ) THEN
        RAISE EXCEPTION 'this tenant erase leaves an observation that measured a value it erases'
            USING HINT = 'An observation recorded while the erase ran is not in its plan, and a version of RE-call before migration 0046 plans none. Nothing was erased: run it again with this version.';
    END IF;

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
