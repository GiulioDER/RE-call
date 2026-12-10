"""Identify explicitly stated repair rules in a trust-evaluated candidate pool."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import re
from typing import Literal

from recall.federation import FederationConfig
from recall.observability import METRICS, get_logger
from recall.trust import is_trusted
from recall.types import TrustedHit, TrustedResult

_LOG = get_logger("mcp.repair_rules")
_REPAIR_QUERY = re.compile(r"\b(?:bug|fail(?:ed|ing|ure)?|fix(?:ed|ing)?|patch|regression|repair|retry)\b", re.I)
_RULE = re.compile(
    r"(?:^[ \t]*|(?<=[.!?])[ \t]+)(?:[-*>][ \t]+)?(?:\*\*)?"
    r"(?:(?:final[ \t]+)?decision|rule|contract|invariant|required[ \t]+behavior)"
    r"(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*",
    re.I | re.M,
)
_END = re.compile(r"\r?\n[ \t]*(?:\r?\n|#{1,6}[ \t])")
_TERM = re.compile(r"[a-z][a-z0-9_]{2,}")
_CODE_ANCHOR = re.compile(r"\b[a-z0-9_][a-z0-9_-]*\.(?:py|js|ts|sh|go|rs|java|sql|json|ya?ml|toml)\b")
_GENERIC = frozenset(
    "and apply are can change could decision does fix for from had has have how into "
    "must only our patch repair retry should that the their there these this use using "
    "was were what when where which who will with would you your".split()
)
_MAX_CANDIDATES = 50
_MAX_CHUNK_CHARS = 8192
_MAX_RULE_CHARS = 1200
_MIN_SHARED_TERMS = 2
_Status = Literal["selected", "no_rule", "ambiguous", "ineligible", "trace_unavailable"]


@dataclass(frozen=True)
class RuleReference:
    """Offsets into the original chunk text, plus a digest of the exact source span."""

    chunk_id: str
    rank: int
    start: int
    end: int
    digest: str


def repair_rule_shadow_tenant(env: Mapping[str, str]) -> str | None:
    """The tenant to observe, or None when `RECALL_REPAIR_RULES` is off or blank.

    The mode is case-insensitive; the tenant is returned without surrounding whitespace, case
    kept, and matched exactly against the served store's tenant. Raises ValueError for a mode other than
    off or shadow, or a shadow mode without one tenant (blank, `*` or a list).
    """
    mode = env.get("RECALL_REPAIR_RULES", "off").strip().casefold() or "off"
    if mode == "off":
        return None
    if mode != "shadow":
        raise ValueError("RECALL_REPAIR_RULES must be off or shadow")
    tenant = env.get("RECALL_REPAIR_RULES_TENANT", "").strip()
    if not tenant or any(char in tenant for char in "*,"):
        raise ValueError("RECALL_REPAIR_RULES=shadow requires one exact RECALL_REPAIR_RULES_TENANT")
    return tenant


def repair_rule_shadow_warnings(env: Mapping[str, str], served: Iterable[str]) -> list[str]:
    """Configurations that leave shadow selection off on every request, named at startup.

    The exact tenant match and the federation check in `_retrieve_trusted` would otherwise
    skip every request with no event to say so.
    """
    tenant = repair_rule_shadow_tenant(env)
    if tenant is None:
        return []
    warnings = []
    if tenant not in set(served):
        warnings.append(
            f"RECALL_REPAIR_RULES_TENANT names {tenant!r}, which this server does not serve, "
            "so repair rule shadow selection never runs"
        )
    federation = FederationConfig.from_env(env).mode
    if federation != "off":
        warnings.append(
            f"RECALL_FEDERATION_MODE is {federation!r}, so repair rule shadow selection never "
            "runs; it runs only with federation off"
        )
    return warnings


def is_repair_query(query: str) -> bool:
    return _REPAIR_QUERY.search(query) is not None


def _terms(text: str) -> set[str]:
    return set(_TERM.findall(text.casefold())) - _GENERIC


def _ineligible(result: TrustedResult) -> bool:
    return result.abstained or not result.calibrated or result.staleness.stale


def select_repair_rule(candidates: TrustedResult) -> tuple[_Status, RuleReference | None]:
    """Select the one labelled rule the trusted pool states for the query.

    Returns ``selected`` with a reference into the source chunk; ``ineligible`` for an
    abstained, uncalibrated or stale pool; ``ambiguous`` when distinct applicable rules remain;
    otherwise ``no_rule``.
    """
    if _ineligible(candidates):
        return "ineligible", None
    return _select_eligible_rule(candidates.query, candidates.hits)


def _select_eligible_rule(query: str, hits: Sequence[TrustedHit]) -> tuple[_Status, RuleReference | None]:
    query_terms = _terms(query)
    query_anchors = set(_CODE_ANCHOR.findall(query.casefold()))
    if len(query_terms) < _MIN_SHARED_TERMS and not query_anchors:
        return "no_rule", None
    chosen: RuleReference | None = None
    canonical = ""
    for rank, hit in enumerate(hits[:_MAX_CANDIDATES], start=1):
        body = hit.chunk.text
        if not is_trusted(hit) or len(body) > _MAX_CHUNK_CHARS:
            continue
        markers = list(_RULE.finditer(body))
        for index, marker in enumerate(markers):
            start = marker.end()
            boundary = _END.search(body, start)
            end = boundary.start() if boundary else len(body)
            if index + 1 < len(markers):
                end = min(end, markers[index + 1].start())
            text = body[start:end].rstrip()
            if not text or len(text) > _MAX_RULE_CHARS:
                continue
            anchors = query_anchors.intersection(_CODE_ANCHOR.findall(text.casefold()))
            if not anchors and len(query_terms & _terms(text)) < _MIN_SHARED_TERMS:
                continue
            normalized = " ".join(text.split())
            if chosen is not None:
                if normalized != canonical:
                    return "ambiguous", None
                continue
            canonical = normalized
            chosen = RuleReference(
                hit.chunk.id, rank, start, start + len(text), sha256(text.encode("utf-8")).hexdigest(),
            )
    return ("selected", chosen) if chosen is not None else ("no_rule", None)


def observe_repair_rule(served: TrustedResult, candidates: TrustedResult | None) -> None:
    """Count one shadow decision and log a selected rule's location; the response is untouched.

    Increments `recall_repair_rule_shadow_total` with ``decision`` and ``in_returned_hits``.
    The log line carries hashes, a rank and offsets, never query or corpus text.
    """
    decision: _Status
    reference = None
    if _ineligible(served):
        decision = "ineligible"
    elif candidates is None:
        decision = "trace_unavailable"
    elif (candidates.tenant_id, candidates.generation_id, candidates.calibration_id) != (
        served.tenant_id, served.generation_id, served.calibration_id,
    ):
        decision = "ineligible"
    else:
        decision, reference = select_repair_rule(candidates)
    in_returned_hits = reference is not None and any(
        is_trusted(hit) and hit.chunk.id == reference.chunk_id for hit in served.hits
    )
    METRICS.increment("recall_repair_rule_shadow_total", decision=decision, in_returned_hits=str(in_returned_hits).lower())
    if reference is not None:
        _LOG.info(
            "repair rule shadow selected chunk_id_sha256=%s rank=%d start=%d end=%d "
            "span_sha256=%s in_returned_hits=%s",
            sha256(reference.chunk_id.encode("utf-8")).hexdigest(),
            reference.rank, reference.start, reference.end, reference.digest, in_returned_hits,
        )
