"""Inspect stored memory and resolve served supersession references."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from recall.frontmatter import reference_path_key
from recall.guards import staleness
from recall.observability import METRICS
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession import ReferenceIndex, reference_stem_key, stored_supersession_graph
from recall.supersession_hold import HeldSupersession, claims_named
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


def _may_read(
    index: ReferenceIndex, key: str, security_policy: SourceSecurityPolicy, access_context: AccessContext
) -> bool:
    """Whether the current rules let the caller read the memo at `key`, judged by its file.

    Unlike retrieval, it does not check which policy the memo was indexed under.
    """
    return security_policy.decide(index.nodes[key][0], access_context).allowed


def _readable_keys(
    index: ReferenceIndex,
    keys: list[str],
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> list[str]:
    """The keys among `keys` whose memo the caller may read; all of them when no policy is set.

    A memo the policy denies is left out (2026-11-04 hunt, SEC-001).
    Under a policy `resolve_served_reference` matches among the keys left, so search, which matches
    among all of them, can resolve the reference differently.
    """
    if security_policy is None or access_context is None:
        return keys
    return [key for key in keys if _may_read(index, key, security_policy, access_context)]


def _matched_by_path(index: ReferenceIndex, reference: str, keys: list[str]) -> bool:
    """Whether `reference` names a folder and each memo it matched, `keys`, is at that path.

    Paths are compared as `reference_path_key` folds them: letter case and a markdown extension
    do not count.

    `ReferenceIndex.match` falls back to the name when no memo is at the path, so under a policy a
    match by name alone can depend on a memo the caller may not read.
    """
    path = reference_path_key(reference)
    return "/" in path and all(reference_path_key(index.nodes[key][0]) == path for key in keys)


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

    Under a policy the reference is matched among the readable memos only, and one that names a
    folder is dangling when no readable memo is at that path. Which removed memos can still be named
    is decided before that, over every memo, unreadable ones included. Search can resolve the
    reference differently, so write advice is withheld.
    """
    _check_access(store, security_policy, access_context)
    graph = stored_supersession_graph(store)
    index = graph.references if graph is not None else None
    if index is None:
        return ReferenceResolution(
            reference=reference, status="dangling",
            message="this store resolves no supersedes references, so none can be checked",
        )
    if security_policy is not None:
        readable = _readable_keys(index, list(index.nodes), security_policy, access_context)
        pairs = {key: (index.nodes[key][0], index.nodes[key][2]) for key in readable}
        ghosts = [pair for key, pair in pairs.items() if key in index.ghosts]
        staged = [pair for key, pair in pairs.items() if key in index.staged]
        index = ReferenceIndex(pairs.values(), ghosts, staged)
        written_in = written_in if written_in in index.nodes else ""
    status, shown = index.match(reference, written_in)
    names_folder = "/" in reference_path_key(reference)
    if security_policy is not None and names_folder and not _matched_by_path(index, reference, shown):
        status, shown = "dangling", []
    candidates = [ReferenceCandidate(file=index.nodes[key][0], source=index.nodes[key][2]) for key in sorted(shown)]
    write = None
    if security_policy is None and status == "resolved" and len(shown) == 1:
        file = candidates[0].file
        stem = reference_stem_key(file)
        namesakes = sum(1 for named, _root, _source in index.nodes.values() if reference_stem_key(named) == stem)
        suggested = file.rsplit("/", 1)[-1] if namesakes == 1 else file
        write = suggested if index.match(suggested, written_in) == ("resolved", shown) else reference
    message = {
        "resolved": f"it names one memo. Write `supersedes: {write}`" if write is not None
        else "it names one readable memo. The source policy withholds write advice",
        "ambiguous": f"it names {len(candidates)} memos",
        "dangling": "it names no memo in this tenant",
        "self": "it names the memo it would be written in",
    }.get(status, status)
    return ReferenceResolution(reference=reference, status=status, candidates=candidates, write=write, message=message)


def reviewable_supersessions(
    store: PgVectorStore,
    *,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> list[HeldSupersession]:
    """The held `supersedes:` declarations the caller may decide on.

    Under a policy, only a declaration whose every indexed row the caller may read, as retrieval
    decides it, and whose every target is indexed and readable to them: approving it would retire
    that memo, now or once it is indexed. A removed target whose own `supersedes:` was in effect when
    it was removed left a record and still counts as indexed. A target matched by name alone, not by its folder and name,
    counts only for a caller the policy lets read every source its rules name: for anyone else the
    answer could change with an unreadable memo of the same name. One left out is not mentioned,
    because saying so could say that an unreadable memo exists.
    """
    _check_access(store, security_policy, access_context)
    claims = store.held_supersessions()
    if not claims or security_policy is None or access_context is None:
        return claims
    graph = stored_supersession_graph(store)
    if graph is None or graph.references is None:
        return []
    index = graph.references

    reads_every_source = all(
        security_policy.decide(rule.prefix, access_context).allowed for rule in security_policy.rules
    )

    def may_retire(target: str, claimant: str) -> bool:
        keys = index.match(target, claimant)[1]
        return bool(keys) and (_matched_by_path(index, target, keys) or reads_every_source) and all(
            _may_read(index, key, security_policy, access_context) for key in keys
        )

    def readable(claim: HeldSupersession) -> bool:
        claimant = graph.key(claim.file, claim.source)
        return (
            bool(claim.subjects)
            and all(security_policy.allows_stored(name, digest, access_context) for name, digest in claim.subjects)
            and all(may_retire(target, claimant) for target in claim.targets)
        )

    return [claim for claim in claims if readable(claim)]


def held_supersessions_named(
    store: PgVectorStore,
    name: str,
    *,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> list[HeldSupersession]:
    """The `supersedes:` declarations of the source `name` spells that the caller may decide on."""
    return claims_named(
        reviewable_supersessions(store, security_policy=security_policy, access_context=access_context), name
    )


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
    found = []
    for claimant, references in [
        *sorted(graph.ambiguous_claims.items()), *((graph.key(held.file, held.source), held.targets) for held in waiting)
    ]:
        if claimant not in index.nodes:
            continue
        for reference in references:
            status, keys = index.match(reference, claimant)
            named = [claimant, *keys]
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
