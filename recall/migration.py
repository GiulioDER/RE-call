"""Generation parity validation performed before an enterprise cutover."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.store import PgVectorStore


@dataclass(frozen=True)
class GenerationParity:
    valid: bool
    active_chunks: int
    shadow_chunks: int
    missing_sources: tuple[str, ...]
    extra_sources: tuple[str, ...]
    hash_mismatches: tuple[str, ...]
    failures: tuple[str, ...]


def generation_host_failures(
    active: PgVectorStore, shadow: PgVectorStore
) -> tuple[str, ...]:
    """Catalog facts about the generations that no corpus divergence can excuse.

    An invalid index and a table without forced row level security are properties of the
    generation, not of the corpus it holds: a changed corpus never makes either acceptable, and
    the SERVING store refuses to open such a generation (`recall_mcp/stores.py`). The stores
    this function receives validate identifiers and scalars only, so at cutover time these
    facts are what `ControlPlane` refuses here, before the swap. `ControlPlane.cutover` calls
    this apart from the corpus comparison because `--allow-divergent-corpus` waives that
    comparison.
    """
    active_facts = active.readiness_facts()
    shadow_facts = shadow.readiness_facts()
    failures: list[str] = []
    if not active_facts["indexes_valid"] or not shadow_facts["indexes_valid"]:
        failures.append("one or more generation indexes are invalid")
    if not active_facts["rls_enabled"] or not shadow_facts["rls_enabled"]:
        failures.append("row level security is not forced on both generations")
    return tuple(failures)


def validate_generation_parity(
    active: PgVectorStore,
    shadow: PgVectorStore,
    *,
    host_failures: tuple[str, ...] | None = None,
) -> GenerationParity:
    """Verdict on whether a shadow may replace the active generation: the corpus and host facts
    a cutover may not change are compared, and embeddings and chunk metadata other than
    `content_hash` deliberately are not.

    Both stores must be for the same tenant, else `ValueError`. A verdict fails, one string per
    cause, when:

    - `missing_sources` names a source the ACTIVE generation holds and the shadow does not, or
      `extra_sources` names a source only the shadow holds;
    - `hash_mismatches` names a source both hold whose stored `content_hash` strings differ.
      Only the stored strings are compared, so two generations whose rows both carry none
      compare `''` with `''` and agree: the blind spot `docs/ENTERPRISE_RETRIEVAL.md` covers;
    - the total chunk counts differ, or the per-source counts differ for a source both hold,
      which catches a chunking change whose totals cancel;
    - `generation_host_failures` reports a catalog fact from `readiness_facts()`: an expected
      index missing or invalid (`indexes_valid`), or row level security not both enabled and
      forced (`rls_enabled`).

    A new embedder is a reason to build a shadow generation, so embeddings may differ, and so
    may chunk metadata except `content_hash`, which is compared per source and fails the
    verdict; chunk boundaries may not. `host_failures` lets a caller that already read the
    catalog facts pass them in, so the rule is not evaluated twice; when omitted they are read
    here, keeping every existing caller's result unchanged.
    """
    if active.tenant != shadow.tenant:
        raise ValueError("generation parity requires stores for the same tenant")
    active_hashes = active.source_raw_hashes()
    shadow_hashes = shadow.source_raw_hashes()
    active_sources = set(active_hashes)
    shadow_sources = set(shadow_hashes)
    missing = tuple(sorted(active_sources - shadow_sources))
    extra = tuple(sorted(shadow_sources - active_sources))
    mismatches = tuple(
        sorted(
            source for source in active_sources & shadow_sources
            if active_hashes[source] != shadow_hashes[source]
        )
    )
    failures: list[str] = []
    if host_failures is None:
        host_failures = generation_host_failures(active, shadow)
    failures.extend(host_failures)
    if missing:
        failures.append("shadow generation is missing sources")
    if extra:
        failures.append("shadow generation contains extra sources")
    if mismatches:
        failures.append("raw content hashes differ between generations")
    active_chunks = active.count()
    shadow_chunks = shadow.count()
    if active_chunks != shadow_chunks:
        failures.append("chunk counts differ between generations")
    active_by_source = active.source_chunk_counts()
    shadow_by_source = shadow.source_chunk_counts()
    rechunked = sum(
        1
        for source in active_sources & shadow_sources
        if active_by_source.get(source, 0) != shadow_by_source.get(source, 0)
    )
    if rechunked:
        failures.append(f"per-source chunk counts differ for {rechunked} sources")
    return GenerationParity(
        valid=not failures,
        active_chunks=active_chunks,
        shadow_chunks=shadow_chunks,
        missing_sources=missing,
        extra_sources=extra,
        hash_mismatches=mismatches,
        failures=tuple(failures),
    )
