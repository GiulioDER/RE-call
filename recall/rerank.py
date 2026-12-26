"""Public reranker interface and model selection.

Model implementations live in focused modules. Names remain re-exported here for compatibility.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping

from recall.observability import METRICS
from recall.security_policy import AccessContext, SourceSecurityPolicy, caller_may_egress, on_host_part
from recall.types import ScoredChunk

from recall.rerank_base import (
    COREB_CODE_RERANKER_MODEL,
    COREB_CODE_RERANKER_REVISION,
    NoOpReranker,
    Reranker,
)
from recall.rerank_cross_encoder import (
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RERANKER_REVISION,
    PINNED_RERANKER_MODEL,
    PINNED_RERANKER_REVISION,
    PINNED_RERANKER_SHA256,
    CrossEncoderReranker,
    verify_artifact,
)
from recall.rerank_late_interaction import (
    DEFAULT_LATE_INTERACTION_MODEL,
    LATE_INTERACTION_MODELS,
    PERMISSIVE_LICENCES,
    LateInteractionEncoder,
    LateInteractionReranker,
    late_interaction_licence,
    maxsim,
    maxsim_or_last,
)
from recall.rerank_qwen import QwenYesNoReranker
from recall.rerank_voyage import (
    DEFAULT_VOYAGE_RERANK_MODEL,
    EVIDENCE_TOKEN_CAP,
    VOYAGE_ADMISSION_MODEL,
    VOYAGE_ADMISSION_SECONDS,
    VoyageReranker,
    voyage_admission_client,
    voyage_admission_order,
    voyage_admission_scores,
)

RERANKER_MODEL_ALIASES = {"coreb-code": COREB_CODE_RERANKER_MODEL}
KNOWN_RERANKER_REVISIONS = {
    DEFAULT_RERANKER_MODEL: DEFAULT_RERANKER_REVISION,
    COREB_CODE_RERANKER_MODEL: COREB_CODE_RERANKER_REVISION,
}


__all__ = [
    "COREB_CODE_RERANKER_MODEL",
    "COREB_CODE_RERANKER_REVISION",
    "CrossEncoderReranker",
    "DEFAULT_LATE_INTERACTION_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RERANKER_REVISION",
    "DEFAULT_VOYAGE_RERANK_MODEL",
    "EVIDENCE_TOKEN_CAP",
    "FallbackReranker",
    "KNOWN_RERANKER_REVISIONS",
    "LATE_INTERACTION_MODELS",
    "LateInteractionEncoder",
    "LateInteractionReranker",
    "NoOpReranker",
    "PINNED_RERANKER_MODEL",
    "PINNED_RERANKER_REVISION",
    "PINNED_RERANKER_SHA256",
    "PERMISSIVE_LICENCES",
    "QwenYesNoReranker",
    "RERANKER_MODEL_ALIASES",
    "Reranker",
    "VOYAGE_ADMISSION_MODEL",
    "VOYAGE_ADMISSION_SECONDS",
    "VoyageReranker",
    "caller_reranker",
    "late_interaction_licence",
    "maxsim",
    "maxsim_or_last",
    "reranker_from_name",
    "reranker_kind",
    "verify_artifact",
    "voyage_admission_client",
    "voyage_admission_order",
    "voyage_admission_scores",
]

class FallbackReranker:
    """Run the primary reranker and report every fallback to the local reranker."""

    def __init__(self, primary: Reranker, fallback: Reranker) -> None:
        self.primary = primary
        self.fallback = fallback
        self.fallback_count = 0
        self.served_by: str | None = None
        # `+=` is a non-atomic read-modify-write and this instance is cached process-wide
        # (`_RERANKERS`) while tool bodies run on worker threads — the same reason
        # `recall.pool` guards `reset_discards` with its own lock. A Voyage outage burst is
        # exactly when the counter matters and exactly when it raced.
        self._counter_lock = threading.Lock()

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        try:
            out = self.primary.rerank(query, hits)
            with self._counter_lock:
                self.served_by = "primary"
            return out
        except Exception as exc:  # BROAD-CATCH: fail-open
            from recall.observability import get_logger

            with self._counter_lock:
                self.fallback_count += 1
                count = self.fallback_count
                self.served_by = "fallback"
            get_logger("rerank").warning(
                "primary reranker failed, falling back (%d so far on this instance): %s",
                count,
                exc,
            )
            return self.fallback.rerank(query, hits)

    def on_host(self) -> Reranker | None:
        """The halves that stay on the host; this same cached object when both do."""
        primary, fallback = on_host_part(self.primary), on_host_part(self.fallback)
        if primary is None:
            return fallback
        if fallback is None:
            return primary
        if primary is not self.primary or fallback is not self.fallback:
            return FallbackReranker(primary, fallback)
        return self


def caller_reranker(
    reranker: Reranker | None,
    env: Mapping[str, str],
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
) -> Reranker | None:
    """`reranker` for one caller's search, without its hosted part when this caller's text must stay
    here, which includes a configured source policy the caller did not pass. A withheld part is counted."""
    allowed = reranker if caller_may_egress(env, policy, context) else on_host_part(reranker)
    if allowed is not reranker:
        METRICS.increment("recall_rerank_withheld_total")
    return allowed


def reranker_kind(name: str) -> tuple[str, str]:
    """Route a reranker name without constructing a model."""
    if name == "voyage" or name.startswith("voyage:"):
        model = name[len("voyage:") :] if name.startswith("voyage:") else DEFAULT_VOYAGE_RERANK_MODEL
        return ("voyage", model)
    return ("cross-encoder", name)


def reranker_from_name(name: str, *, api_key: str | None = None) -> Reranker:
    """Build a Voyage reranker or a plain cross-encoder from a model name.

    A ``voyage`` or ``voyage:<model>`` name builds `VoyageReranker`. Any other name is loaded as
    a cross-encoder at that name: `DEFAULT_RERANKER_MODEL` at its pinned revision, any other model
    unpinned. It does not resolve the ``RECALL_RERANK_MODEL`` aliases such as ``coreb-code``:
    the MCP factory resolves them with `recall.model_factories.resolve_reranker` before it calls
    this, and a direct caller must pass a resolved model name.
    """
    kind, model = reranker_kind(name)
    if kind == "voyage":
        return VoyageReranker(model=model, api_key=api_key)
    return CrossEncoderReranker(model=model)
