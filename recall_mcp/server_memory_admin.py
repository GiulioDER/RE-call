"""The memory administration tools of the MCP server.

Moved out of `recall_mcp.server` (server split). `recall_mcp.server` re-imports every name, so
`recall_mcp.server.<name>` keeps resolving.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import PurePath
from typing import Any

import anyio
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from recall.backends import write_session
from recall.embedding_core import profile_lineage_mismatch
from recall.embeddings import FastEmbedEmbedder
from recall.errors import IdempotencyConflict
from recall.generation_store import GenerationStore
from recall.idempotency_receipts import check_result_size
from recall.index_lock import ConcurrentIndex
from recall.lite import LiteStore, LiteWriterBusy
from recall.lite.refresh import client_reason
from recall.lite.refresh import read_state as read_refresh_state
from recall.observability import METRICS
from recall.security_policy import AccessContext, SourceSecurityPolicy, stored_subject
from recall.source_status import source_status
from recall.store import PgVectorStore
from recall.supersession_hold import HeldSupersession, SupersessionNotHeld
from recall_mcp.assistant import WITHDRAW_DESCRIPTION, AssistantMemos, memo_ref
from recall_mcp.auth import SCOPE_FORGET, SCOPE_READ, SCOPE_WRITE
from recall.memory_lifecycle import (
    _erasure_targets,
    _preflight_erasure,
    defer_lite_erasure_upkeep,
    ErasureLockBusy,
    ErasurePreflightRefused,
    forget_memory,
    held_supersessions_named,
    withdraw_memory,
    memory_inventory,
    memory_stats,
    resolve_served_reference,
)
from recall.application.models import ForgetResult, WithdrawResult
from recall_mcp.stores import StoreRegistry
from recall_mcp.threads import _to_thread
from recall_mcp.tool_surface import ToolRegistrar
from recall_mcp.server_common import (
    _META_REQUIRED_SCOPE,
    _ToolDeps,
    _caller_may_read,
    _mutation_fingerprint,
    _quoted,
    _release_mutation_reservation,
    _release_without_receipt,
    _runtime_settings_for,
    shows_form,
)


def _rows_erased(payload: str) -> bool:
    """Whether an erasure's response says it removed rows, or cannot say (a reconciliation
    receipt), so the memory changed and its upkeep is owed."""
    receipt: dict[str, object] = json.loads(payload)
    return receipt.get("chunks_removed", -1) != 0


def _erasure_arguments(
    assistant: AssistantMemos | None, sources: list[str], idempotency_key: str | None
) -> dict[str, object]:
    """The receipt identity of an erasure request: its sources, and the assistant scope it binds."""
    arguments: dict[str, object] = {"sources": sources}
    if assistant is not None and idempotency_key:
        # Bind the scope for possible assistant aliases using syntax only. A receipt replay
        # must not resolve caller-selected filesystem paths. Names that cannot be aliases
        # keep their plain receipt identity.
        for source in sources:
            ref = memo_ref(source)
            if not ref:
                continue
            path = PurePath(ref)
            if assistant.path_of(path.name) is None:
                continue
            arguments["assistant_folder"] = str(assistant.folder)
            if len(path.parts) > 1 and not path.is_absolute():
                arguments["assistant_index_root"] = str(assistant.index_root)
    return arguments


async def _erasure_shadow(
    state: dict, store_tenant: str, registry: StoreRegistry | None, tenant: str | None, idempotency_key: str | None
) -> PgVectorStore | None:
    """The tenant's shadow store, releasing the unused reservation when it cannot be read."""
    try:
        return (
            # get_shadow holds the registry lock across a control-plane read (PERF-002).
            await _to_thread(lambda: registry.get_shadow(tenant))
            if registry is not None and tenant is not None
            else None
        )
    except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: cleanup-only; release the unused reservation
        try:
            await _release_mutation_reservation(state, store_tenant, idempotency_key)
        except Exception as cleanup_error:  # noqa: BLE001  # BROAD-CATCH: cleanup-only; preserve the preflight error
            exc.add_note(f"could not release the erasure reservation ({type(cleanup_error).__name__})")
        raise


def _merged_erasure(
    parts: list[ForgetResult | WithdrawResult],
    done: list[str],
    missing: list[str],
    plain: ForgetResult | WithdrawResult | None,
    operation: str,
) -> str:
    """One response, as JSON, for a request split between folder memos and plain sources."""

    def total(field: str) -> int:
        values = [getattr(part, field) for part in parts]
        return -1 if -1 in values else sum(values)

    removed = "sources_removed" if operation == "recall_forget" else "sources_withdrawn"
    facts = "facts_retracted" if operation == "recall_forget" else "facts_withdrawn"
    values = {
        removed: done + (getattr(plain, removed) if plain is not None else []),
        "sources_not_found": missing + (plain.sources_not_found if plain is not None else []),
        "message": " ".join(part.message for part in parts),
        **{field: total(field) for field in (
            "chunks_removed", "outbox_events_scrubbed", "staged_files_removed", facts, "facts_redacted",
        )},
    }
    return parts[0].model_copy(update=values).model_dump_json(indent=2)


_PARTIAL_ERASURE = "An earlier part completed before this refusal. Check the requested sources before retrying."


def _erasure_reconciliation(operation: str, fingerprint: str, message: str) -> str:
    return json.dumps({
        "status": "reconciliation_required",
        "operation": operation,
        "request_fingerprint": fingerprint,
        "message": message,
    }, sort_keys=True)


def _keyed_lite_erasure(
    lite_store: LiteStore,
    key: str,
    *,
    operation: str,
    fingerprint: str,
    sources: list[str],
    arguments: dict[str, object],
    folder_memos: Callable[[], dict[str, str]],
    erase_request: Callable[[dict[str, str]], str],
) -> tuple[str, bool]:
    """A keyed lite erasure, answered from its receipt or run and recorded, under one write lane."""
    # Cover separate clients/processes sharing this file, not just callers on one server.
    # The initial authorizer could have looked up the receipt before another call won
    # the lane. Check again and store the response before releasing it.
    with write_session(lite_store, "forget"):
        try:
            existing = lite_store.get_operation_receipt(
                key, operation=operation, request_fingerprint=fingerprint
            )
        except IdempotencyConflict as conflict:
            raise ToolError(
                json.dumps({"error": "idempotency_conflict", "message": str(conflict)}, sort_keys=True)
            ) from conflict
        if existing is not None:
            return existing, False
        memos = folder_memos()
        result = erase_request(memos)
        try:
            check_result_size(result)
        except ValueError:
            result = _erasure_reconciliation(
                operation, fingerprint, "the erasure result exceeds the replay limit; inspect the requested sources",
            )
        lite_store.record_operation_receipt(
            key,
            result,
            operation=operation,
            request_fingerprint=fingerprint,
            # Only the confirmed ordinary route may also replay on a server with no
            # assistant. A different assistant scope still presents its own scoped hash.
            ordinary_erasure_fingerprint=(
                _mutation_fingerprint(operation, {"sources": sources})
                if not memos and "assistant_folder" in arguments else None
            ),
        )
        return result, True


def _folder_memos(
    assistant: AssistantMemos | None, sources: list[str], store: PgVectorStore, shadow: PgVectorStore | None,
    **access: Any,
) -> dict[str, str]:
    """The requested sources that name a memo of the assistant folder, with that memo, once every requested source
    is one the erasure may take (`AssistantMemos.check_memo_name`)."""
    if assistant is None:
        return {}
    _preflight_erasure(store, sources, shadow, None, None, verb="deletion")
    memos = {source: memo for source in sources if (memo := assistant.folder_memo(source)) is not None}
    for source, memo in memos.items():
        assistant.check_memo_name(store, source, memo, shadow, **access)
    if memos and (rest := [source for source in sources if source not in memos]):
        _erasure_targets(store, rest, shadow, verb="deletion", **access)
    return memos


async def _erase(
    deps: _ToolDeps,
    ctx: Context[dict, object],
    sources: list[str],
    idempotency_key: str | None,
    *,
    operation: str,
    tool: str,
    eraser: Callable[..., ForgetResult | WithdrawResult],
) -> str:
    """The body `recall_forget` and `recall_withdraw` share; they differ only in these three."""
    state = deps.state(ctx)
    assistant = deps.assistant
    arguments = _erasure_arguments(assistant, sources, idempotency_key)
    fingerprint = _mutation_fingerprint(operation, arguments)
    store, replay = await deps.require_mutation(
        SCOPE_FORGET,
        ctx,
        idempotency_key=idempotency_key,
        idempotency_operation=operation,
        idempotency_fingerprint=fingerprint,
    )
    if replay is not None:
        return replay
    assert store is not None
    registry: StoreRegistry | None = state.get("stores")
    tenant = deps.current_tenant(state)
    shadow = await _erasure_shadow(state, store.tenant, registry, tenant, idempotency_key)
    control = registry.control_plane if registry is not None else None
    try:
        security_context = deps.access_context(state, store, purpose="erasure")
    except PermissionError:
        # An invalid clearance claim is refused before anything is read or deleted.
        await _release_mutation_reservation(state, store.tenant, idempotency_key)
        raise
    policy = state.get("source_security_policy")

    counted_outbox_operations: set[str] = set()

    def erase_sources(names: list[str], exact: bool = False) -> ForgetResult | WithdrawResult:
        return eraser(
            store,
            names,
            shadow,
            control,
            security_policy=policy,
            security_context=security_context,
            # An authenticated server (a store registry) keeps host paths in its log.
            name_rescue_roots=registry is None,
            counted_outbox_operations=counted_outbox_operations,
            exact=exact,
        )

    preparation_failed = False
    part_completed = False

    def folder_memos() -> dict[str, str]:
        nonlocal preparation_failed
        try:
            return _folder_memos(
                assistant, sources, store, shadow, withdraw=operation == "recall_withdraw",
                security_policy=policy, security_context=security_context,
            )
        except Exception:  # noqa: BLE001  # BROAD-CATCH: cleanup-only; mark an unused reservation
            preparation_failed = True
            raise

    def erase_request(memos: dict[str, str]) -> str:
        nonlocal part_completed
        if not memos or assistant is None:
            return erase_sources(sources).model_dump_json(indent=2)

        # Folder memos must lose their files too. Keep the requested names in the response.
        rest = [source for source in sources if source not in memos]
        done: list[str] = []
        missing: list[str] = []
        parts = []
        erase_memo = assistant.forget_result if operation == "recall_forget" else assistant.withdraw
        for memo in dict.fromkeys(memos.values()):
            result = erase_memo(
                store,
                memo,
                security_policy=policy,
                security_context=security_context,
                shadow_store=shadow,
                control_plane=control,
                name_rescue_roots=registry is None,
                counted_outbox_operations=counted_outbox_operations,
            )
            if result is None:  # it has no file
                path = assistant.folder / f"{memo}.md"
                result = erase_sources(sorted(assistant._stored_sources(store, path, shadow)[0]), exact=True)
                missing += result.sources_not_found
            part_completed = True
            # Every spelling of one memo was asked for by the same erasure.
            done += [] if result.sources_not_found else [name for name in memos if memos[name] == memo]
            parts.append(result)

        plain = erase_sources(rest) if rest else None
        if plain is not None:
            parts.append(plain)
        return _merged_erasure(parts, done, missing, plain, operation)

    def erase_for_lite_receipt(memos: dict[str, str]) -> str:
        try:
            return erase_request(memos)
        except (ErasurePreflightRefused, LiteWriterBusy):
            if not part_completed:
                raise
            return _erasure_reconciliation(operation, fingerprint, _PARTIAL_ERASURE)

    def erase_prepared_request() -> str:
        if assistant is None:
            return erase_request({})
        with write_session(store, "forget"):
            return erase_request(folder_memos())

    try:
        with METRICS.timer("recall_tool_latency_ms", tool=tool):
            if registry is None and isinstance(store, LiteStore) and idempotency_key:
                lite_store = store
                key = idempotency_key
                payload, erased = await _to_thread(lambda: _keyed_lite_erasure(
                    lite_store,
                    key,
                    operation=operation,
                    fingerprint=fingerprint,
                    sources=sources,
                    arguments=arguments,
                    folder_memos=folder_memos,
                    erase_request=erase_for_lite_receipt,
                ))
                if erased and _rows_erased(payload):
                    # The receipt is stored and the lane released: the upkeep, which can wait
                    # on the provider, holds neither (#1617).
                    defer_lite_erasure_upkeep(store, state.get("embedder"))
                return payload
            payload = await _to_thread(erase_prepared_request)
    except (ErasurePreflightRefused, LiteWriterBusy) as refused:
        if part_completed:
            raise ToolError(json.dumps({"error": "erasure_incomplete", "message": _PARTIAL_ERASURE},
                                       sort_keys=True)) from refused
        # Refused before the first write (a malformed, ambiguous or unauthorized request, or
        # the lite store's write lane or the tenant's erasure lock busy), so nothing was deleted
        # and a retry may run.
        await _release_mutation_reservation(state, store.tenant, idempotency_key)
        if isinstance(refused, ErasureLockBusy):
            raise ToolError(json.dumps({
                "error": "erasure_lock_busy", "message": f"{refused}; nothing was deleted, so try again",
            }, sort_keys=True)) from refused
        raise
    except Exception:  # BROAD-CATCH: cleanup-only; preserve the original erasure error
        if preparation_failed and idempotency_key:
            with anyio.CancelScope(shield=True):
                await _release_without_receipt(state, store.tenant, idempotency_key)
        raise
    await deps.record_mutation_result(
        state,
        store.tenant,
        idempotency_key,
        payload,
        idempotency_operation=operation,
        idempotency_fingerprint=fingerprint,
    )
    if _rows_erased(payload):
        defer_lite_erasure_upkeep(store, state.get("embedder"))
    return payload


def _register_memory_admin_tools(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _register_recall_forget(mcp, deps)
    _register_recall_withdraw(mcp, deps)
    _register_recall_approve_supersession(mcp, deps)
    _register_recall_source_status(mcp, deps)
    _register_recall_inventory(mcp, deps)
    _register_recall_resolve_reference(mcp, deps)
    _register_recall_stats(mcp, deps)


def _register_recall_forget(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_forget",
        annotations=ToolAnnotations(
            title="Forget agent memory",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_forget(
        sources: list[str], ctx: Context[dict, object], idempotency_key: str | None = None
    ) -> str:
        """Permanently delete indexed memory for the given source(s). IRREVERSIBLE.

        This is the right-to-erasure path: use it to make the agent forget a memory that should
        no longer be recalled (e.g. it indexed something it should not have retained). Deletion
        is scoped to the caller's tenant (this server's tenant on stdio, the token's tenant on an
        authenticated server) and cannot reach another tenant's memory. A source
        that does not exist is reported in `sources_not_found` rather than silently counted as
        "removed" — check that list before assuming a name was actually forgotten. A fact
        applied with `recall_apply_fact` whose only evidence was in these sources is retracted
        with them, so `recall_current_facts` stops listing it, and its value is erased: the fact
        ledger and the evidence cards citing these sources are rewritten in place under fresh ids,
        keeping the shape of the history but not the value, and the receipts naming them are deleted
        (an erased successor keeps its validity window, which bounds what it hides).
        A fact with evidence in a memo that survives stays. On a lite store or the legacy table a
        memo whose file was deleted from disk, and pruned by the next index, counts as surviving:
        its fact is hidden until the file comes back, unless this call names that memo too, by its
        file name if no other memo had that name, otherwise by its full source path (a memo pruned
        before 0.15.0 left no record and counts as forgotten). Named that way, a memo already gone
        still has the facts it supplied erased, so re-run a forget that reported a failure. On a
        generation store a memo that generation gc removed counts as surviving too, for a fact gc
        itself did not retract, unless RE-call 0.19.2 or older collected it, which left no record.
        Whatever a forgotten memory superseded stays retired; for a memory that was a mistake,
        and should give back what it replaced, use `recall_withdraw` instead.

        With the assistant surface, a memo can be absent from both `sources_removed`
        and `sources_not_found` when its file or remaining facts are erased after its
        indexed rows are gone. Check `message`, `facts_retracted`, and `facts_redacted`
        for the cleanup outcome.

        Args:
            sources: one or more source values to forget, exactly as they appear in
                `recall_search` hits (the `source` field).

        Returns:
            JSON of {chunks_removed, sources_removed, sources_not_found, message,
            facts_retracted, facts_redacted}.
        """
        return await _erase(
            deps, ctx, sources, idempotency_key, operation="recall_forget", tool="forget", eraser=forget_memory
        )


def _register_recall_withdraw(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_withdraw",
        # Beside the assistant surface, search names a hit by its memo_id and shows no source.
        description=None if deps.assistant is None else WITHDRAW_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Withdraw a mistaken memory",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_withdraw(
        sources: list[str], ctx: Context[dict, object], idempotency_key: str | None = None
    ) -> str:
        """Withdraw memory that was a MISTAKE, and give back what it replaced. IRREVERSIBLE.

        Use this, not `recall_forget`, when a memory should never have been believed: a wrong
        correction, a mistaken "this replaces that". It erases the memory exactly as
        `recall_forget` does, and then the two differ in one thing. `recall_forget` keeps retired
        whatever the forgotten memory superseded (forgetting "moved to Rome" does not make Paris
        current again); `recall_withdraw` voids its `supersedes:` claims, so what it replaced is
        current again, and whatever superseded IT now supersedes what it replaced instead (in
        A -> B -> C, withdrawing B leaves A retired by C). In the fact ledger, each statement
        accepted on its evidence alone is withdrawn and stops retiring what it superseded, and the
        values it supplied are erased as `recall_forget` erases them. A fact another memory still
        states stays current and can keep retiring that value; naming every memory that states it
        in one call takes them all back. A memory forgotten earlier can be withdrawn by its file name
        if no other memory had that name, otherwise by its full source path. On every store the facts of a
        memory already forgotten are decided by its memory name, so withdrawing any memory that had
        that name, by its full source path too, can also withdraw them, under a source policy only
        when a memory is recorded under that name and the caller may erase each one. Scoped to the
        caller's tenant.

        Args:
            sources: one or more source values to withdraw, exactly as they appear in
                `recall_search` hits (the `source` field).

        Returns:
            JSON of {chunks_removed, sources_withdrawn, sources_not_found, message,
            facts_withdrawn, facts_redacted}.
        """
        return await _erase(
            deps, ctx, sources, idempotency_key, operation="recall_withdraw", tool="withdraw", eraser=withdraw_memory
        )


class SupersessionApproval(BaseModel):
    """What the person answers in `recall_approve_supersession`'s dialog."""

    approve: bool = Field(description="Yes: the newer memory replaces the older one. No: keep both as they are.")


#: How much of the claiming memory the dialog quotes.
_APPROVAL_EXCERPT = 400

#: Fixed text, so the answer never carries the principal this server judged.
_POLICY_OPERATOR_NOTE = (
    "A source policy applies. The command judges its own caller: set the server's "
    "RECALL_SOURCE_POLICY_FILE and a RECALL_PRINCIPAL the policy admits (default `cli`), with "
    "RECALL_CLEARANCE and RECALL_EGRESS_ALLOWED if its rules need them. Set RECALL_EGRESS_ALLOWED "
    "for this command only: it also lets other commands send text the policy covers to hosted models."
)


def _approval_question(
    store: PgVectorStore, claim: HeldSupersession,
    policy: SourceSecurityPolicy | None, access: AccessContext | None,
) -> str:
    """What the dialog asks, then the opening of the text the approval would put in force.

    Under a policy only text indexed under it is quoted: an older generation can hold the same
    revision as it was before a redaction rule.
    """
    excerpt = next((
        quoted for text, metadata in store.texts_for_sources([claim.source])
        if claim.revision
        and metadata.get("content_hash") == claim.revision
        and (policy is None or access is not None
             and policy.allows_stored(*stored_subject(claim.source, metadata), access))
        and (quoted := _quoted(text[:_APPROVAL_EXCERPT]))
    ), "")
    if not excerpt:
        raise ToolError(json.dumps({"error": "approval_excerpt_unavailable"}))
    older = "\n".join(_quoted(target) for target in dict.fromkeys(claim.targets))
    return (
        "Should a newer memory, written through an agent's tool, replace an older one? "
        "If you approve, search stops serving the older memory as current.\n\n"
        "Every line marked > below comes from the newer memory.\n\n"
        f"The newer memory:\n{_quoted(claim.file)}\n\n"
        f"It claims to replace:\n{older}\n\n"
        f"Its text, {_APPROVAL_EXCERPT} characters at most:\n{excerpt}"
    )


def _register_recall_approve_supersession(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_approve_supersession",
        annotations=ToolAnnotations(
            title="Ask the person to approve a memory that replaces another",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def recall_approve_supersession(source: str, ctx: Context[dict, object]) -> str:
        """Ask the person whether a memory may replace the one its `supersedes:` names.

        A `supersedes:` written through `recall_ingest` or `recall_index` has no effect until a
        person approves it. Search answers list it in `held_supersessions`. A trusted local stdio
        client can relay the person's response in a form dialog. For authenticated HTTP or a client
        without a form, give the operator the CLI guidance in `person_runs`. A declined or dismissed
        dialog leaves the declaration held and returns the same guidance.

        Args:
            source: the memory that makes the claim, as `held_supersessions` or a hit names it.

        Returns:
            JSON of {decision: approved | not_approved | not_asked, source, supersedes}.
        """
        state = deps.state(ctx)
        store, _replay = await deps.require_mutation(SCOPE_WRITE, ctx)
        assert store is not None
        if not _caller_may_read(state):
            # The dialog reaches the caller's client with the memory's text in it.
            raise PermissionError(f"this tool also needs the {SCOPE_READ!r} scope")
        policy, access = state.get("source_security_policy"), deps.access_context(state, store)
        claims = await _to_thread(
            lambda: held_supersessions_named(store, source, security_policy=policy, access_context=access)
        )
        if not claims:
            raise ToolError(json.dumps({"error": "no_held_supersession", "source": source}, sort_keys=True))
        if len({claim.source for claim in claims}) > 1:
            raise ToolError(json.dumps(
                {"error": "ambiguous_source", "sources": sorted({claim.source for claim in claims})}, sort_keys=True
            ))
        asked = {
            "source": claims[0].source,
            "supersedes": sorted({target for claim in claims for target in claim.targets}),
        }
        operator_context = {"tenant": store.tenant}
        if not isinstance(store, GenerationStore) and (table := getattr(store, "table", None)) is not None:
            operator_context["table"] = table
        handoff = {"person_runs": "recall supersession list", "operator_context": operator_context}
        if policy is not None:
            handoff["operator_note"] = _POLICY_OPERATOR_NOTE
        if _runtime_settings_for(state).transport != "stdio" or not shows_form(ctx):
            return json.dumps({"decision": "not_asked", **asked, **handoff})
        if len(claims) != 1:
            raise ToolError(json.dumps({"error": "ambiguous_revision"}))
        claim = claims[0]
        question = await _to_thread(lambda: _approval_question(store, claim, policy, access))
        reply = await ctx.elicit(question, SupersessionApproval)
        if reply.action != "accept" or not reply.data.approve:
            return json.dumps({"decision": "not_approved", **asked, **handoff})
        client = getattr(getattr(ctx.session, "client_params", None), "client_info", None)
        approved_by = f"person via {getattr(client, 'name', None) or 'MCP client'} dialog"

        def approve() -> None:
            with write_session(store, "approve"):
                store.approve_supersession(claim, approved_by=approved_by)

        try:
            await _to_thread(approve)
        except SupersessionNotHeld as exc:
            raise ToolError(json.dumps({"error": "no_longer_held", "reason": str(exc)}, sort_keys=True)) from exc
        except (ConcurrentIndex, LiteWriterBusy) as busy:
            raise ToolError(json.dumps({
                "error": "approval_busy",
                "message": "another run is writing this memory, so this call approved nothing; "
                "try again when that run ends",
            }, sort_keys=True)) from busy
        return json.dumps({"decision": "approved", **asked})


def _register_recall_source_status(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_source_status",
        annotations=ToolAnnotations(
            title="Check an exact source's erasure status",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        meta={_META_REQUIRED_SCOPE: SCOPE_FORGET},
    )
    async def recall_source_status(source: str, ctx: Context[dict, object]) -> str:
        """Check one exact stored source identifier in the caller's tenant.

        Returns only a status: remembered, erased, or unknown. Unknown means the store holds
        neither live chunks nor an erasure mark for this identifier. Requires recall:forget.
        Available on Lite and PostgreSQL generation stores without a source security policy.
        """
        store = await deps.require(SCOPE_FORGET, ctx, read_only=True)
        policy = deps.state(ctx).get("source_security_policy")
        status = await _to_thread(lambda: source_status(store, source, security_policy=policy))
        return json.dumps({"status": status})


def _register_recall_inventory(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _require = deps.require
    _state = deps.state
    _access_context = deps.access_context

    @mcp.tool(
        name="recall_inventory",
        annotations=ToolAnnotations(
            title="List what this tenant holds",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_inventory(ctx: Context[dict, object], limit: int = 5000) -> str:
        """List every source in memory with its raw content digest for client-side sync."""
        state = _state(ctx)
        store = await _require(SCOPE_READ, ctx)
        return await _to_thread(
            lambda: memory_inventory(
                store,
                limit=limit,
                security_policy=state.get("source_security_policy"),
                access_context=_access_context(state, store),
            ).model_dump_json(indent=2)
        )


def _register_recall_resolve_reference(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _require = deps.require
    _state = deps.state
    _access_context = deps.access_context

    @mcp.tool(
        name="recall_resolve_reference",
        annotations=ToolAnnotations(
            title="Resolve a supersedes reference before writing it",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_resolve_reference(ctx: Context[dict, object], reference: str, written_in: str = "") -> str:
        """Which memo a `supersedes:` reference names here, by search's own rule, before you write it.

        Set `written_in` to the memo you plan to edit. Use `write` when the response supplies it.
        Inspect `candidates` when the reference is ambiguous or a source policy withholds advice.
        The resolver is read-only.
        """
        state = _state(ctx)
        store = await _require(SCOPE_READ, ctx)
        return await _to_thread(
            lambda: resolve_served_reference(
                store,
                reference,
                written_in=written_in,
                security_policy=state.get("source_security_policy"),
                access_context=_access_context(state, store),
            ).model_dump_json(indent=2)
        )


def _register_recall_stats(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    _require = deps.require
    _state = deps.state

    @mcp.tool(
        name="recall_stats",
        annotations=ToolAnnotations(
            title="Memory freshness & size",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_stats(ctx: Context[dict, object]) -> str:
        """Report how much memory exists and whether it is stale (freshness check).

        `stale` is True when the newest indexed content is older than 2 days. On a lite store,
        `refresh` holds the last refresh of the memo folder (outcome and reason), which explains a
        memo that is not found yet.

        Returns:
            JSON of {chunks, newest_indexed_at, stale, metrics, refresh}.
            Stdio FastEmbed generation stores also report `serving_lineage` as
            `match`, `unverified`, or `LINEAGE_MISMATCH`.
        """
        store = await _require(SCOPE_READ, ctx)
        state = _state(ctx)
        embedder = state["embedder"]

        def stats() -> str:
            if (
                isinstance(store, GenerationStore)
                and isinstance(embedder, FastEmbedEmbedder)
                and state.get("stores") is None
            ):
                with store.snapshot():
                    binding = store.generation_binding()
                    payload = memory_stats(store).model_dump(mode="json")
                expected_model = binding.get("embedder_model")
                expected_dim = binding.get("embedder_dimension")
                profile_id = binding.get("embedder_profile_id")
                fingerprint = binding.get("embedder_profile_fingerprint")
                if (
                    (expected_model is not None and embedder.name != expected_model)
                    or (expected_dim is not None and str(embedder.dim) != expected_dim)
                    or profile_lineage_mismatch(embedder, profile_id, fingerprint) is not None
                ):
                    payload["serving_lineage"] = "LINEAGE_MISMATCH"
                elif profile_id and fingerprint:
                    payload["serving_lineage"] = "match"
                else:
                    payload["serving_lineage"] = "unverified"
                return json.dumps(payload, indent=2)
            result = memory_stats(store, include_metrics=state.get("stores") is None)
            if isinstance(store, LiteStore):
                # The last automatic refresh, so an agent can see why a memo it just wrote is not
                # found yet (failed, over the budget, or a calibration still below its floor).
                last = read_refresh_state(store.path).get("last")
                if isinstance(last, dict):
                    last = {**last, "reason": client_reason(str(last.get("reason", "")), str(last.get("error_type") or ""))}
                    last.pop("proposals", None)
                result.refresh = last
            return result.model_dump_json(indent=2)

        return await _to_thread(stats)
