"""Inspect stored memory and resolve served supersession references."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from recall.guards import staleness
from recall.hidden_sources import hidden_from_reader
from recall.observability import METRICS
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession import ReferenceIndex, reference_stem_key, stored_supersession_graph
from recall.memory_lifecycle_results import (
    AmbiguousReference,
    InventoryEntry,
    InventoryResult,
    MemoryStatsResult,
    ReferenceCandidate,
    ReferenceResolution,
)

if TYPE_CHECKING:
    from recall.store import PgVectorStore
    from recall.supersession_hold import HeldSupersession


def memory_stats(
    store: PgVectorStore, max_age: timedelta = timedelta(days=2), *, include_metrics: bool = True,
) -> MemoryStatsResult:
    """Report memory size and freshness."""
    newest = store.newest_indexed_at()
    stale = staleness(newest, datetime.now(UTC), max_age).stale
    return MemoryStatsResult(
        chunks=store.count(),
        newest_indexed_at=newest.isoformat() if newest else None,
        stale=stale,
        metrics=METRICS.snapshot() if include_metrics else {},
    )


def _check_access(
    store: object, security_policy: SourceSecurityPolicy | None, access_context: AccessContext | None
) -> None:
    """Refuse a policy without a context, or a context for another tenant, as `memory_inventory` does."""
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    if getattr(store, "tenant", None) != access_context.tenant:
        raise PermissionError("access context tenant does not match the store")


def _readable_keys(
    index: ReferenceIndex,
    keys: list[str],
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> list[str]:
    """The keys among `keys` whose memo the caller may read; all of them when no policy is set.

    Matching stays on the served index, so an answer is search's own; only what is SHOWN is
    narrowed, and a memo the caller cannot read is never named or counted (2026-11-04 hunt,
    SEC-001). A memo with no source cannot be asked about, so a policy never admits it.
    """
    if security_policy is None or access_context is None:
        return keys
    return [
        key
        for key in keys
        if (source := index.nodes[key][2]) is not None and security_policy.decide(source, access_context).allowed
    ]


def resolve_served_reference(
    store: object,
    reference: str,
    *,
    written_in: str = "",
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> ReferenceResolution:
    """Which memo a `supersedes:` reference names in this tenant, by search's own rule, before it is written.

    The rule is `ReferenceIndex.match`, the one search resolves every stored reference with: a
    reference that names a folder is matched by path, a bare name only when no other memo shares
    it. `written_in` is the memo the reference will be written in, so a reference to itself says so.

    Under a policy the answer names only readable memos. Write advice requires a view of the
    full served index and is available only without a source policy.
    """
    _check_access(store, security_policy, access_context)
    graph = stored_supersession_graph(store)
    index = graph.references if graph is not None else None
    if index is None:
        return ReferenceResolution(
            reference=reference, status="dangling",
            message="this store resolves no supersedes references, so none can be checked",
        )
    if security_policy is not None and (
        written_in not in index.nodes
        or not _readable_keys(index, [written_in], security_policy, access_context)
    ):
        written_in = ""
    status, keys = index.match(reference, written_in)
    alone = status == "resolved"
    keys = [key for key in keys if key in index.nodes]
    hidden = hidden_from_reader(store)
    shown = [key for key in _readable_keys(index, keys, security_policy, access_context) if index.nodes[key][2] not in hidden]
    if (security_policy is not None or hidden) and status in ("resolved", "ambiguous"):
        status = "dangling" if not shown else "resolved" if len(shown) == 1 else "ambiguous"
    candidates = [ReferenceCandidate(file=index.nodes[key][0], source=index.nodes[key][2]) for key in sorted(shown)]
    write = None
    if security_policy is None and status == "resolved" and len(shown) == 1:
        file = candidates[0].file
        stem = reference_stem_key(file)
        namesakes = sum(1 for named, _root, _source in index.nodes.values() if reference_stem_key(named) == stem)
        suggested = file.rsplit("/", 1)[-1] if namesakes == 1 else file
        names_it = index.match(suggested, written_in) == ("resolved", shown)
        write = suggested if names_it else reference if alone else None
    message = {
        "resolved": f"it names one memo. Write `supersedes: {write}`" if write is not None
        else "it names one readable memo. The source policy withholds write advice" if security_policy is not None
        else "it names one readable memo, and no reference names it alone",
        "ambiguous": f"it names {len(candidates)} memos",
        "dangling": "it names no memo in this tenant",
        "self": "it names the memo it would be written in",
    }.get(status, status)
    return ReferenceResolution(reference=reference, status=status, candidates=candidates, write=write, message=message)


def ambiguous_references(
    store: object,
    *,
    limit: int = 50,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    held: Sequence[HeldSupersession] | None = None,
) -> list[AmbiguousReference]:
    """The tenant's `supersedes:` references that name more than one memo, which search resolves to none.

    Under a policy a reference is listed only when the caller may read the memo it is written in
    and every memo it names: one ambiguous only because of a memo the caller cannot read would
    otherwise say that memo exists. A reference a person has not approved yet is listed too, while
    its writer can still fix it.
    """
    _check_access(store, security_policy, access_context)
    graph = stored_supersession_graph(store)
    index = graph.references if graph is not None else None
    if graph is None or index is None:
        return []
    waiting: Sequence[HeldSupersession] = held if held is not None else getattr(store, "held_supersessions", list)()
    hidden = hidden_from_reader(store)
    found = []
    for claimant, references in [
        *sorted(graph.ambiguous_claims.items()), *((graph.key(held.file, held.source), held.targets) for held in waiting)
    ]:
        if claimant not in index.nodes:
            continue
        for reference in references:
            status, keys = index.match(reference, claimant)
            named = [claimant, *keys]
            if any(index.nodes[key][2] in hidden for key in named if key in index.nodes):
                continue
            if status == "ambiguous" and _readable_keys(index, named, security_policy, access_context) == named:
                found.append(AmbiguousReference(memo=index.nodes[claimant][0], reference=reference))
    return found[:limit]


def memory_inventory(
    store: PgVectorStore,
    *,
    limit: int = 5000,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> InventoryResult:
    """Return a bounded, ordered inventory keyed by raw source content digests."""
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    ordered = sorted(store.source_raw_hashes().items())
    if security_policy is not None:
        if access_context is None:
            raise ValueError("access_context is required when security_policy is configured")
        if getattr(store, "tenant", None) != access_context.tenant:
            raise PermissionError("access context tenant does not match the store")
        ordered = [
            item for item in ordered if security_policy.decide(item[0], access_context).allowed
        ]
    return InventoryResult(
        entries=[
            InventoryEntry(source=source, sha256=digest) for source, digest in ordered[:limit]
        ],
        truncated=len(ordered) > limit,
    )
