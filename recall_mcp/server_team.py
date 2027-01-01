"""Opt-in service for proposing and reviewing exact team decision revisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from typing import Literal

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from recall._env import strict_bool
from recall.generation_store import GenerationStore
from recall.lite import is_lite_dsn
from recall.runtime_route import resolve_runtime_route
from recall.security_policy import SourceSecurityPolicy
from recall.team_decisions import DecisionError, TeamDecisions, decision_source
from recall_mcp.auth import SCOPE_TEAM_REVIEW, SCOPE_WRITE
from recall_mcp.server_auth import OidcTokenVerifier
from recall_mcp.server_common import _ToolDeps, _mutation_fingerprint, _release_without_receipt
from recall_mcp.settings import Settings
from recall_mcp.threads import _to_thread
from recall_mcp.tool_surface import ToolRegistrar

ENABLE_VARIABLE = "RECALL_TEAM_DECISIONS"
TEAM_TOOL = "recall_team_decision"
TEAM_SURFACE = frozenset({"recall_search", "recall_evidence", TEAM_TOOL})


def team_enabled(env: Mapping[str, str]) -> bool:
    return strict_bool(env.get(ENABLE_VARIABLE), name=ENABLE_VARIABLE)


def validate_team_profile(settings: Settings, verifier: object) -> None:
    env = settings.env
    if not team_enabled(env):
        return
    route = resolve_runtime_route(env, enterprise=settings.enterprise_control_plane)
    if (
        settings.transport != "streamable-http"
        or not isinstance(verifier, OidcTokenVerifier)
        or not env.get("RECALL_OIDC_SUBJECT_TENANTS", "").strip()
        or route.environment != "production"
        or not settings.trust_policy.strict
        or route.enterprise
        or is_lite_dsn(settings.serving_dsn)
        or settings.multimodal.enabled
        or settings.federation.mode != "off"
        or not env.get("RECALL_SOURCE_POLICY_FILE", "").strip()
        or env.get("RECALL_ATOMIC_RESCUE_MODE", "off").strip().lower() != "off"
        or env.get("RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", "").strip()
    ):
        raise ValueError(
            "RECALL_TEAM_DECISIONS requires strict production PostgreSQL, OIDC subject "
            "bindings, a source policy and streamable HTTP. Use a single database with "
            "federation, multimodal, and atomic rescue disabled."
        )


def _actor(tenant: str) -> str:
    token = get_access_token()
    claims = (token.claims or {}) if token is not None else {}
    issuer, subject, tenants = claims.get("iss"), claims.get("principal"), claims.get("bound_tenants")
    if not isinstance(issuer, str) or not issuer or not isinstance(subject, str) or not subject:
        raise ToolError("team decisions require a verified OIDC subject")
    if not isinstance(tenants, list) or tenant not in tenants:
        raise ToolError("the caller has no explicit subject binding for this project")
    return "oidc:" + json.dumps([issuer, subject], ensure_ascii=True, separators=(",", ":"))


def register_team_tools(mcp: ToolRegistrar, deps: _ToolDeps) -> None:
    @mcp.tool(
        name="recall_team_decision",
        annotations=ToolAnnotations(
            title="Stage or review a team decision",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def recall_team_decision(
        ctx: Context,
        action: Literal["propose", "inspect", "approve", "reject", "withdraw"],
        revision: str,
        key: str | None = None,
        content: str | None = None,
        expected_revision: str | None = None,
        digest: str | None = None,
        reason: str | None = None,
        valid_from: date | None = None,
        valid_until: date | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        """Stage or inspect an exact revision in a reviewed team project.

        Proposals are drafts. For approve, reject or withdraw, relay the authenticated person's
        explicit decision about that revision. Approval queues content for operator publication.
        Withdrawal can make this project's search unavailable until a safe generation is published.
        """
        scope = SCOPE_WRITE if action == "propose" else SCOPE_TEAM_REVIEW
        state = deps.state(ctx)
        if action == "inspect":
            store = await deps.require(scope, ctx, read_only=True)
            fingerprint = None
        else:
            fingerprint = _mutation_fingerprint(TEAM_TOOL, {
                "action": action, "revision": revision, "key": key, "content": content,
                "expected_revision": expected_revision, "digest": digest, "reason": reason,
                "valid_from": valid_from.isoformat() if valid_from else None,
                "valid_until": valid_until.isoformat() if valid_until else None,
            })
            store, replay = await deps.require_mutation(
                scope, ctx, idempotency_key=idempotency_key, idempotency_operation=TEAM_TOOL,
                idempotency_fingerprint=fingerprint,
            )
            if replay is not None:
                return replay
        if not isinstance(store, GenerationStore):
            raise ToolError("team decisions require the PostgreSQL generation store")
        service = TeamDecisions(store.dsn, store.tenant, actor=_actor(store.tenant))
        policy = state.get("source_security_policy")
        access = deps.access_context(state, store, purpose="indexing" if action == "propose" else "retrieval")
        if not isinstance(policy, SourceSecurityPolicy) or access is None:
            raise ToolError("team decisions require an active source security policy")

        def allowed(source: str) -> bool:
            return policy.decide(source, access).allowed

        def run() -> dict[str, object]:
            if action == "propose":
                if key is None or content is None or not allowed(decision_source(store.tenant, key)):
                    raise DecisionError("provide a decision key and text for an authorized source")
                content_for_storage, _ = policy.redact(decision_source(store.tenant, key), content, access)
                decision = service.propose(
                    key, content_for_storage, expected=expected_revision, revision=revision,
                    valid_from=valid_from, valid_until=valid_until,
                )
            elif action == "inspect":
                decision = service.inspect(revision, may_read=allowed)
            elif action == "withdraw":
                service.withdraw(revision, reason=reason or "", may_read=allowed)
                return {"revision": revision, "status": "withdrawn"}
            else:
                decision = service.review(
                    revision, digest or "", approve=action == "approve", reason=reason or "",
                    may_read=allowed,
                )
            result: dict[str, object] = {
                "revision": decision.revision, "status": decision.status, "digest": decision.content_hash,
                "key": decision.decision_key, "expected_revision": decision.expected_revision,
            }
            if action == "inspect":
                result["content"] = decision.content
                result["review_reason"] = decision.review_reason
            return result

        try:
            payload = json.dumps(await _to_thread(run))
        except DecisionError as exc:
            if action != "inspect" and idempotency_key:
                await _release_without_receipt(state, store.tenant, idempotency_key)
            raise ToolError(str(exc)) from None
        if fingerprint is not None:
            await deps.record_mutation_result(
                state, store.tenant, idempotency_key, payload,
                idempotency_operation=TEAM_TOOL, idempotency_fingerprint=fingerprint,
            )
        return payload
