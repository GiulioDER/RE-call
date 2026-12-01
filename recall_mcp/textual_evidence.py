"""Tenant-approved compact evidence for the authenticated MCP retrieval path."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import BoundedSemaphore
from time import perf_counter
from typing import Any

from recall.evidence import (
    EvidenceBundle, EvidencePolicy, admit_evidence, build_evidence_bundle, render_evidence_prompt,
)
from recall.federation import FederationConfig
from recall.rerank import voyage_admission_order
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import TrustedResult

MODEL = "rerank-3-lite"
CAP = 8_000
WAIT_SECONDS = 1.25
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
        env.get(name, "").strip() for name in ("VOYAGE_API_KEY", "RECALL_SOURCE_POLICY_FILE")
    ):
        raise ValueError("Voyage evidence packing requires VOYAGE_API_KEY and RECALL_SOURCE_POLICY_FILE")
    return mode, tenant


@lru_cache(maxsize=1)
def evidence_encoding() -> Any:
    from tiktoken import get_encoding

    return get_encoding("o200k_base")


@lru_cache(maxsize=4)
def _client(api_key: str) -> Any:
    from recall._voyage_http import Client

    return Client(api_key=api_key, timeout=WAIT_SECONDS, connection_retries=0)


def _rank(query: str, documents: list[str], key: str) -> tuple[list[int], int]:
    result = _client(key).rerank(
        query, documents, model=MODEL, top_k=len(documents), truncation=False,
    )
    order = voyage_admission_order(
        [(item.index, item.relevance_score) for item in result.results], len(documents)
    )
    tokens = result.total_tokens
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("invalid Voyage rerank usage")
    return order, tokens


def _can_send(
    result: TrustedResult, security: SourceSecurityPolicy | None, access: AccessContext | None,
) -> bool:
    if security is None or access is None or not access.egress_allowed or access.tenant != result.tenant_id:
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
    mode, tenant = textual_packing_config(env)
    if (
        mode == "off" or store_tenant != tenant or result.tenant_id != tenant
        or not result.generation_id or result.abstained or not result.calibrated
        or result.staleness.stale or FederationConfig.from_env(env).mode != "off"
    ):
        return None, {}

    started = perf_counter()
    candidates = build_evidence_bundle(result, EvidencePolicy(max_items=max(1, len(result.hits))))
    encoding = evidence_encoding()
    status = "original" if mode == "original" else "no_selection_needed"
    tokens = 0
    order: list[int] | None = None

    def count(body: str) -> int:
        return len(encoding.encode_ordinary(body))

    needs_selection = candidates.decision == "answer" and (
        len(candidates.items) > limit or count(render_evidence_prompt(candidates)[1]) > CAP
    )
    wait = min(WAIT_SECONDS, remaining_seconds - (perf_counter() - started))
    if mode == "voyage" and needs_selection and len(candidates.items) > 1:
        if not _can_send(result, security, access):
            status = "egress_denied"
        elif wait < 0.1 or not _SLOTS.acquire(blocking=False):
            status = "unavailable"
        else:
            documents = [item.text for item in candidates.items]
            try:
                future = _POOL.submit(_rank, result.query, documents, env["VOYAGE_API_KEY"].strip())
            except BaseException:
                _SLOTS.release()
                raise
            future.add_done_callback(lambda _: _SLOTS.release())
            try:
                order, tokens = future.result(timeout=wait)
                status = "voyage"
            except Exception:  # BROAD-CATCH: optional provider failure keeps the original bundle
                future.cancel()
                status = "fallback"
    selected = admit_evidence(
        candidates, max_items=limit, max_tokens=CAP, count_tokens=count, priority=order,
    ) if needs_selection else candidates
    return selected, {
        "status": status, "candidate_count": len(candidates.items), "item_count": len(selected.items),
        "voyage_tokens": tokens, "elapsed_ms": round((perf_counter() - started) * 1000.0, 3),
    }
