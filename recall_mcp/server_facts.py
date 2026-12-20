"""The fact tools of the MCP server: current facts and stated facts.

Moved out of `recall_mcp.server` (server split). `recall_mcp.server` re-imports every name, so
`recall_mcp.server.<name>` keeps resolving.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver import Context
from mcp.types import ToolAnnotations

from recall.declared_keys import subject_view
from recall.provenance_controller import decision_ids
from recall.trust_policy import TrustMode, TrustRefusal
from recall_mcp.auth import SCOPE_FACT_WRITE, SCOPE_READ
from recall.application.provenance import apply_fact_memory, current_facts_memory, observe_fact_memory
from recall_mcp.tool_surface import ToolRegistrar
from recall_mcp.server_common import (
    _META_REQUIRED_SCOPE,
    _ToolDeps,
    _mutation_fingerprint,
    _parse_as_of,
    _release_mutation_reservation,
    _release_without_receipt,
    _to_thread_with_settings,
    _tool_error_for_trust_refusal,
    _trust_policy_for,
)


def _register_fact_tools(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _register_recall_current_facts(mcp, deps)
    _register_recall_apply_fact(mcp, deps)
    _register_recall_observe_fact(mcp, deps)


def _register_recall_current_facts(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_current_facts",
        annotations=ToolAnnotations(
            title="Read current structured facts",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_current_facts(
        ctx: Context[dict, object], as_of: str | None = None, subject: str = "", predicate: str = ""
    ) -> str:
        """Return the tenant scoped current projection of the append only fact ledger.

        Facts a memo states in its `recall_graph` frontmatter appear here, with the memo in
        `sources`, once the store has recorded them; a lite store does so whenever it indexes.
        Values that disagree with no supersession between their memos are listed under
        `contested`, not `facts`: memory holds both and says neither is current.
        `served_state` is `degraded` when a check against the served memos failed, naming each in
        `served_lookups_failed`; nothing is settled then. After an `admission` or `content`
        failure stated facts may be missing; after a `presence` or `supersession` failure a
        listed fact may be retired or no longer served.

        With `subject`, only that subject's facts (matched ignoring case and spacing) and, with
        `predicate` too, only that predicate's; `similar_subjects` then names subjects whose names
        contain or are contained in it. Look a subject up before stating a fact about it, and
        repeat an existing subject and predicate exactly to write under the same key.
        """
        return await _read_current_facts(
            deps, ctx, as_of, subject, predicate,
            lambda result: json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        )


async def _read_current_facts(
    deps: _ToolDeps,
    ctx: Context[dict, object],
    as_of: str | None,
    subject: str,
    predicate: str,
    render: Callable[[dict[str, object]], str],
) -> str:
    """Share the freshness check and fact projection across both MCP views."""
    store = await deps.require(SCOPE_READ, ctx)
    instant = _parse_as_of(as_of)
    state = deps.state(ctx)

    def build() -> str:
        refresher = state.get("lite_refresher")
        if refresher is not None and _trust_policy_for(state).mode is TrustMode.STRICT:
            refresher.before_retrieval(require_current=True)
        result = current_facts_memory(
            store, as_of=instant, security_policy=state.get("source_security_policy"),
            access_context=deps.access_context(state, store),
        )
        if subject.strip():
            result = subject_view(result, subject, predicate.strip() or None)
        return render(result)

    try:
        return await _to_thread_with_settings(state, build)
    except TrustRefusal as exc:
        raise _tool_error_for_trust_refusal(exc) from exc


def _register_recall_apply_fact(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _require_mutation = deps.require_mutation
    _record_mutation_result = deps.record_mutation_result
    _state = deps.state
    _access_context = deps.access_context

    @mcp.tool(
        name="recall_apply_fact",
        annotations=ToolAnnotations(
            title="Apply a structured fact",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        meta={_META_REQUIRED_SCOPE: SCOPE_FACT_WRITE},
    )
    async def recall_apply_fact(
        namespace: str,
        subject: str,
        predicate: str,
        object: object,
        evidence_card_ids: list[str],
        request_id: str,
        ctx: Context[dict, object],
        context: dict[str, object] | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> str:
        """Apply one structured atomic fact through the deterministic provenance controller.

        The only evidence input is an opaque list of card identifiers returned by
        ``recall_evidence``. Trust verdicts, timestamps, ranks, generation identifiers, links,
        approval fields, and writer identity are server-owned and cannot be supplied here.
        Unsupported prose claims are refused or trigger one controller-generated fresh search.
        """
        state = _state(ctx)
        operation = "recall_apply_fact"
        fingerprint = _mutation_fingerprint(
            operation,
            {
                "namespace": namespace,
                "subject": subject,
                "predicate": predicate,
                "object": object,
                "evidence_card_ids": evidence_card_ids,
                "context": context,
                "valid_from": valid_from,
                "valid_until": valid_until,
            },
        )
        store, replay = await _require_mutation(
            SCOPE_FACT_WRITE,
            ctx,
            idempotency_key=request_id,
            idempotency_operation=operation,
            idempotency_fingerprint=fingerprint,
        )
        if replay is not None:
            return replay
        assert store is not None
        writer = _writer()
        try:
            result = await _to_thread_with_settings(
                state,
                lambda: apply_fact_memory(
                    store,
                    state["embedder"],
                    claim={
                        "namespace": namespace,
                        "subject": subject,
                        "predicate": predicate,
                        "object": object,
                        "context": context or {},
                        "valid_from": valid_from,
                        "valid_until": valid_until,
                    },
                    evidence_card_ids=evidence_card_ids,
                    request_id=request_id,
                    writer=writer,
                    policy=_trust_policy_for(state),
                    security_policy=state.get("source_security_policy"),
                    access_context=_access_context(state, store),
                )
            )
        except Exception:  # BROAD-CATCH: cleanup-only
            # No answer to keep: the erasure lock could not be taken (a busy lite lane, a
            # PostgreSQL lock timeout) or the call failed. The reservation is released so the same
            # request id can be sent again, which the ledger answers by its own record of the id
            # (a replay or a refusal), so a retry never appends twice (2026-11-04 audit,
            # DEPLOY-002).
            await _release_mutation_reservation(state, store.tenant, request_id)
            raise
        payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
        held_ids = decision_ids(result)
        if held_ids is None:
            # The ledger recorded nothing for the request, so a retry is judged again. A receipt
            # would name a fact id that no event of the request lets an erasure be checked by.
            await _release_without_receipt(state, store.tenant, request_id)
            return payload
        await _record_mutation_result(
            state,
            store.tenant,
            request_id,
            payload,
            idempotency_operation=operation,
            idempotency_fingerprint=fingerprint,
            held_ids=held_ids,
        )
        return payload


def _writer() -> str:
    """The server-owned writer of a fact or an observation: the token's principal, or `stdio`."""
    token = get_access_token()
    if token is None:
        return "stdio"
    claims = token.claims or {}
    return str(claims.get("principal", token.client_id or "authenticated"))


def _register_recall_observe_fact(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _require = deps.require
    _state = deps.state
    _access_context = deps.access_context

    @mcp.tool(
        name="recall_observe_fact",
        annotations=ToolAnnotations(
            title="Check a fact against a registered probe",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
        meta={_META_REQUIRED_SCOPE: SCOPE_FACT_WRITE},
    )
    async def recall_observe_fact(
        ctx: Context[dict, object], probe: str = "", signed: str = ""
    ) -> str:
        """Measure one fact key with a probe the operator registered, and check its facts.

        `probe` is the id of an entry in the server's probe registry; the server runs it, parses
        its output and records the value as a captured observation. You supply nothing else: the
        key, the command and the parser are the operator's. Each fact of that key either fits the
        observation (`fits`) or is refuted by it (`refuted`): a refuted fact leaves
        `recall_current_facts`, which lists it under `refuted` beside the observation, and
        `recall_apply_fact` refuses a claim that contradicts a live, unexpired observation
        (`CONTRADICTS_OBSERVATION`). A claim that fits it needs no supersession link to replace
        the refuted value. A check that can tell competing values apart is the one to choose.
        A probe runs at most once a minute; `recorded` false names why nothing was recorded.

        Give `probe` or `signed`, not both. `signed` is the text `recall observe <id>` printed on
        the owner's workstation, for a probe that runs there: pass it unchanged. The server
        accepts it only if its signature verifies and it was measured in the last five minutes.
        """
        store = await _require(SCOPE_FACT_WRITE, ctx)
        state = _state(ctx)
        writer = _writer()
        result = await _to_thread_with_settings(
            state,
            lambda: observe_fact_memory(
                store, probe_id=probe, signed=signed, writer=writer,
                security_policy=state.get("source_security_policy"),
                access_context=_access_context(state, store),
            )
        )
        return json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
