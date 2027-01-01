"""Optional framework integrations for RE-call.

Each submodule targets one host framework and imports that framework at module load, so it raises
a clear error when the corresponding extra is not installed. Importing ``recall.integrations``
itself pulls in nothing heavy — pick the submodule you need, e.g. ``recall.integrations.langchain``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from recall._env import runtime_environment
from recall.evidence import EvidencePolicy
from recall.relative_dates import SAID_AT_KEY, relative_dates_enabled, served_dates
from recall.rule_scope import RULE_SCOPE_KEY
from recall.types import TrustedHit, TrustedResult


#: Result-level diagnostics that travel with every document but are not text for a model: a
#: framework that renders metadata into the prompt or the embedding text leaves these out, since
#: they repeat the same nested report on every node and say nothing about the passage.
UNRENDERED_METADATA_KEYS = ("recall_query_support", "recall_calibration_coverage")
#: The metadata key an adapter puts a hit's `dates` under when RECALL_RELATIVE_DATES is on.
RELATIVE_DATES_KEY = "recall_dates"


def embedding_excluded_keys(metadata: Mapping[str, object]) -> list[str]:
    """The metadata keys an adapter leaves out of the text its framework embeds.

    A memo's scope, its `said_at` and its worked-out dates are for the reader and change no vector, so
    each is left out where there is one.
    """
    keys = list(UNRENDERED_METADATA_KEYS)
    if RULE_SCOPE_KEY in metadata:
        keys.append(RULE_SCOPE_KEY)
    if SAID_AT_KEY in metadata:
        keys.append(SAID_AT_KEY)
    if RELATIVE_DATES_KEY in metadata:
        keys.append(RELATIVE_DATES_KEY)
    return keys


def default_evidence_policy() -> EvidencePolicy:
    """The evidence policy an adapter uses when its caller gives none."""
    return EvidencePolicy(relative_dates=relative_dates_enabled(runtime_environment()))


def result_trust_metadata(result: TrustedResult) -> dict[str, Any]:
    """Result-level trust and lineage identity, shared by the framework adapters.

    Separate from `trust_metadata`, which is per hit. These keys answer "what produced this
    answer, and may I rely on it", and they have to travel with every document or node because a
    framework will happily hand a single document to a chain that never sees the result object.

    `recall_trust_state` and `recall_failure_code` are the load-bearing pair. Without them a
    degraded result is indistinguishable from a trusted one once the hits are unpacked, which is
    the exact boundary at which the trust signal used to be lost.
    """
    return {
        "recall_trust_state": result.trust_state,
        "recall_query_support": asdict(result.query_support),
        "recall_calibration_coverage": asdict(result.calibration_coverage),
        "recall_failure_code": result.failure_code,
        "recall_calibrated": result.calibrated,
        "recall_calibration_id": result.calibration_id,
        "recall_calibration_status": result.calibration_status,
        "recall_tenant_id": result.tenant_id,
        "recall_generation_id": result.generation_id,
        "recall_pipeline_fingerprint": result.pipeline_fingerprint,
        "recall_corpus_fingerprint": result.corpus_fingerprint,
        "recall_query_set_digest": result.query_set_digest,
    }


def trust_metadata(hit: TrustedHit) -> dict[str, Any]:
    """The ``recall_*`` + provenance metadata contract shared by the framework integrations.

    Defined once so the LangChain and LlamaIndex adapters cannot drift — they previously built
    near-identical dicts inline and had already diverged on ``chunk_id`` (present under LangChain,
    absent under LlamaIndex). ``chunk_id`` is now included for both; the LlamaIndex node also
    carries it as its native ``id_``, harmless redundancy in exchange for one contract.
    """
    prov = hit.provenance
    val = hit.validity
    dates = (
        served_dates(hit.chunk.metadata, hit.chunk.text)
        if relative_dates_enabled(runtime_environment()) else None
    )
    return {
        "recall_verdict": hit.verdict,
        "recall_confidence": hit.confidence,
        "recall_cosine": hit.cosine,
        "chunk_id": hit.chunk.id,
        "source": prov.source,
        "file": prov.file,
        "ord": prov.ord,
        "indexed_at": prov.indexed_at.isoformat() if prov.indexed_at is not None else None,
        "superseded_by": val.superseded_by,
        "valid_from": val.valid_from.isoformat() if val.valid_from is not None else None,
        "valid_until": val.valid_until.isoformat() if val.valid_until is not None else None,
        **({RELATIVE_DATES_KEY: dates} if dates else {}),
    }
