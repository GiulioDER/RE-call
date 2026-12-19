-- recall:transactional
-- The body from migration 0046 with whole JSON string value matching and receipt-only cleanup.
-- Keep the existing function signature, owner and grants.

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
    v_receipt_ids TEXT[];
    v_receipt_names TEXT[];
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

    IF NOT p_all_receipts THEN
        SELECT array_agg(needle) FILTER (WHERE needle <> '' AND left(needle, 1) <> '"'),
               array_agg(
                   CASE WHEN pg_input_is_valid(needle, 'pg_catalog.jsonb') THEN needle::jsonb #>> '{}' END
               ) FILTER (WHERE left(needle, 1) = '"')
          INTO v_receipt_ids, v_receipt_names
          FROM jsonb_array_elements_text(p_receipt_needles) AS needles(needle);
    END IF;

    -- Scan validated JSON so duplicate object entries survive. Decode each string separately:
    -- a JSON Unicode escape PostgreSQL cannot represent in text must not hide another value.
    DELETE FROM public.recall_idempotency_receipts AS receipt
     WHERE receipt.tenant_id = p_tenant_id
       AND (
           p_all_receipts
           OR EXISTS (
               SELECT 1 FROM unnest(v_receipt_ids) AS ids(needle)
                WHERE strpos(receipt.result, ids.needle) > 0
           )
           OR EXISTS (
               SELECT 1 FROM regexp_matches(
                   CASE
                       WHEN v_receipt_names IS NULL THEN NULL
                       WHEN receipt.result IS JSON THEN receipt.result
                       -- Python's JSON decoder also accepts these nonfinite numbers.
                       -- Validate a copy with only those tokens replaced, then scan the original.
                       WHEN receipt.result COLLATE "C" ~ 'NaN|Infinity' AND (
                           SELECT string_agg(coalesce(pieces[1], pieces[2], 'null'), '' ORDER BY token_order)
                             FROM regexp_matches(
                                 receipt.result COLLATE "C",
                                 $python_json$("(?:[^"\\]|\\.)*")|(?:NaN|-?Infinity)|([^"NI-]+|["NI-])$python_json$, 'g'
                             ) WITH ORDINALITY AS tokens(pieces, token_order)
                       ) IS JSON THEN receipt.result
                   END COLLATE "C",
                   $strings$("(?:[^"\\]|\\.)*")([ \t\r\n]*:)?$strings$, 'g'
               ) AS strings(parts)
                WHERE parts[2] IS NULL
                  AND CASE WHEN pg_input_is_valid(parts[1], 'pg_catalog.jsonb')
                           THEN (parts[1]::jsonb #>> '{}') COLLATE "C" = ANY (v_receipt_names)
                           ELSE false END
           )
       );
    GET DIAGNOSTICS v_receipts = ROW_COUNT;

    IF p_all_receipts OR v_events > 0 OR v_cards > 0 THEN
        INSERT INTO public.recall_fact_redactions (
            redaction_id, tenant_id, reason, writer, facts_redacted, events_rewritten, cards_redacted,
            receipts_deleted
        ) VALUES (
            p_redaction_id, p_tenant_id, p_reason, p_writer, p_facts_redacted, v_events, v_cards,
            v_receipts
        );
    END IF;

    PERFORM set_config('recall.redaction', '', true);
    RETURN jsonb_build_object(
        'events_rewritten', v_events,
        'cards_redacted', v_cards,
        'outbox_rewritten', v_outbox,
        'receipts_deleted', v_receipts
    );
END;
$$;
