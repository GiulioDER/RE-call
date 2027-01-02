"""Tenant-approved compact evidence for the authenticated MCP retrieval path."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import BoundedSemaphore
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from recall.evidence import (
    EvidenceBundle, EvidencePolicy, admit_evidence, build_evidence_bundle, render_evidence_prompt,
)
from recall.federation import FederationConfig
from recall.relative_dates import relative_dates_enabled
from recall.rerank import (
    EVIDENCE_TOKEN_CAP,
    VOYAGE_ADMISSION_SECONDS,
    voyage_admission_client,
    voyage_admission_order,
    voyage_admission_scores,
)
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceSecurityPolicy
from recall.types import TrustedResult

if TYPE_CHECKING:
    from recall._voyage_http import Client

_SLOTS = BoundedSemaphore(2)
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="recall-evidence-voyage")


def textual_packing_config(env: Mapping[str, str]) -> tuple[str, str]:
    mode = env.get("RECALL_TEXTUAL_EVIDENCE_PACKING", "off").strip().lower() or "off"
    tenant = env.get("RECALL_TEXTUAL_EVIDENCE_TENANT", "").strip()
    if mode not in {"off", "original", "voyage"}:
        raise ValueError("RECALL_TEXTUAL_EVIDENCE_PACKING must be off, original or voyage")
    if mode != "off" and (not tenant or "*" in tenant or "," in tenant):
        raise ValueError("Textual evidence packing requires one exact tenant")
    if mode == "voyage" and not all(
        env.get(name, "").strip() for name in ("VOYAGE_API_KEY", SOURCE_POLICY_ENV)
    ):
        raise ValueError(
            "Voyage evidence packing requires VOYAGE_API_KEY and RECALL_SOURCE_POLICY_FILE"
        )
    return mode, tenant


def textual_packing_warnings(env: Mapping[str, str], served: Iterable[str]) -> list[str]:
    """Configurations that leave compact evidence off on every request, named at startup.

    The tenant is an exact, case-sensitive match on the served store's tenant, and any
    federation mode other than ``off`` skips the stage, so either mistake would otherwise pass
    startup and never say so.
    """
    mode, tenant = textual_packing_config(env)
    if mode == "off":
        return []
    warnings = []
    if tenant not in set(served):
        warnings.append(
            f"RECALL_TEXTUAL_EVIDENCE_TENANT names {tenant!r}, which this server does not serve, "
            "so compact evidence never applies"
        )
    federation = FederationConfig.from_env(env).mode
    if federation != "off":
        warnings.append(
            f"RECALL_FEDERATION_MODE is {federation!r}, so compact evidence never applies; "
            "it runs only with federation off"
        )
    return warnings


class _Encoding(Protocol):
    def encode_ordinary(self, text: str) -> list[int]: ...


@lru_cache(maxsize=1)
def evidence_encoding() -> _Encoding:
    from tiktoken import get_encoding

    encoding: _Encoding = get_encoding("o200k_base")
    return encoding


@lru_cache(maxsize=4)
def _client(api_key: str) -> Client:
    return voyage_admission_client(api_key)


def _rank(query: str, documents: list[str], key: str) -> tuple[list[int], int]:
    scores, tokens = voyage_admission_scores(_client(key), query, documents)
    order = voyage_admission_order(scores, len(documents))
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("invalid Voyage rerank usage")
    return order, tokens


def _can_send(
    result: TrustedResult, security: SourceSecurityPolicy | None, access: AccessContext | None,
) -> bool:
    if (
        security is None or access is None or not access.egress_allowed
        or access.tenant != result.tenant_id
    ):
        return False
    for hit in result.hits:
        if hit.verdict != "ok":
            continue
        if not security.allows_stored_chunk(hit.chunk, access):
            return False
        path = hit.chunk.metadata.get("file")
        if security.decide(path if isinstance(path, str) and path else hit.chunk.source,
                           access).classification != "public":
            return False
    return True


def compact_textual_evidence(
    result: TrustedResult,
    limit: int,
    *,
    env: Mapping[str, str],
    store_tenant: str | None,
    security: SourceSecurityPolicy | None,
    access: AccessContext | None,
    remaining_seconds: float,
) -> tuple[EvidenceBundle | None, dict[str, object]]:
    """Compact evidence for the approved tenant, with its ``textual_packing`` diagnostics.

    Returns ``(None, {})``, the ordinary projection, when the mode is off, the store, result or
    tenant differ from the approved tenant, the result has no generation, abstained, is not
    calibrated or is stale, or federation is on. Otherwise ``status`` is one of:

    * ``no_selection_needed``: voyage mode, and neither the item limit nor the cap binds;
    * ``original``: original mode, or voyage mode with one candidate when a limit binds;
    * ``egress_denied``: the principal or a candidate source may not reach Voyage; nothing sent;
    * ``unavailable``: no provider slot or too little time left; nothing sent;
    * ``voyage``: Voyage ordered admission;
    * ``fallback``: the request was sent and failed, timed out or returned an invalid ranking.

    Every status but ``voyage`` admits in retrieval order.
    """
    mode, tenant = textual_packing_config(env)
    if (
        mode == "off" or store_tenant != tenant or result.tenant_id != tenant
        or not result.generation_id or result.abstained or not result.calibrated
        or result.staleness.stale or FederationConfig.from_env(env).mode != "off"
    ):
        return None, {}

    started = perf_counter()
    candidates = build_evidence_bundle(
        result, EvidencePolicy(max_items=max(1, len(result.hits)), relative_dates=relative_dates_enabled(env))
    )
    encoding = evidence_encoding()
    tokens = 0
    order: list[int] | None = None

    def count(body: str) -> int:
        return len(encoding.encode_ordinary(body))

    needs_selection = candidates.decision == "answer" and (
        len(candidates.items) > limit
        or count(render_evidence_prompt(candidates)[1]) > EVIDENCE_TOKEN_CAP
    )
    status = "original" if mode == "original" or needs_selection else "no_selection_needed"
    wait = min(VOYAGE_ADMISSION_SECONDS, remaining_seconds - (perf_counter() - started))
    if mode == "voyage" and needs_selection and len(candidates.items) > 1:
        if not _can_send(result, security, access):
            status = "egress_denied"
        elif wait < 0.1 or not _SLOTS.acquire(blocking=False):
            status = "unavailable"
        else:
            documents = [item.text for item in candidates.items]
            try:
                future = _POOL.submit(
                    _rank, result.query, documents, env["VOYAGE_API_KEY"].strip()
                )
            except BaseException:
                _SLOTS.release()
                raise
            future.add_done_callback(lambda _: _SLOTS.release())
            try:
                order, tokens = future.result(timeout=wait)
                status = "voyage"
            # An optional provider failure keeps the original bundle.
            except Exception:  # BROAD-CATCH: fail-open
                future.cancel()
                status = "fallback"
    selected = admit_evidence(
        candidates, max_items=limit, max_tokens=EVIDENCE_TOKEN_CAP, count_tokens=count,
        priority=order,
    ) if needs_selection else candidates
    return selected, {
        "status": status,
        "candidate_count": len(candidates.items),
        "item_count": len(selected.items),
        "voyage_tokens": tokens, "elapsed_ms": round((perf_counter() - started) * 1000.0, 3),
    }
