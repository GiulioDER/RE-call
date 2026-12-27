"""Deterministic authority and source dependency invalidation.

The dependency graph is deliberately separate from the semantic graph.  Semantic relations are
useful for discovery, while this module answers the stricter question: may a memory still be
served when an explicitly named prerequisite is no longer trustworthy?
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from types import MappingProxyType
from typing import Any, Literal, cast

from psycopg.types.json import Jsonb

from recall.frontmatter import authority_from_metadata, dependencies_from_metadata
from recall.identity_json import canonical_sha256
from recall.source_identity import source_identity
from recall.uploads import in_upload_staging
from recall.types import Authority, Chunk, DependencyCause, InvalidationReason

AUTHORITY_VALUES: tuple[Authority, ...] = (
    "policy",
    "user_confirmed_decision",
    "tool_observation",
    "model_inference",
    "unknown",
)
AUTHORITY_RANK: dict[Authority, int] = {
    "policy": 4,
    "user_confirmed_decision": 3,
    "tool_observation": 2,
    "model_inference": 1,
    "unknown": 0,
}

INVALIDATING_STATES: frozenset[str] = frozenset(
    {
        "superseded",
        "expired",
        "not_yet_valid",
        "not_yet_known",
        "ambiguous",
        "invalid",
    }
)
MAX_INVALIDATION_DEPTH = 64
MAX_INVALIDATION_CHAIN = 16


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def source_file(chunk: Chunk) -> str:
    value = chunk.metadata.get("file")
    return value if isinstance(value, str) and value else chunk.source


def _source_root(source: str, file: str) -> str | None:
    return source_identity(source, file).root


def dependency_key(chunk: Chunk, collided: frozenset[str]) -> str:
    """The node a chunk belongs to: its root-relative file, or its absolute source when two roots
    hold that file (`collided`), so each root's copy is a document of its own, as
    `recall.supersession.SupersessionGraph.key` keys it."""
    file = source_file(chunk)
    return chunk.source if file in collided and file != chunk.source else file


@dataclass(frozen=True)
class DependencyEdge:
    id: str
    tenant_id: str
    generation_id: str
    dependent: str
    prerequisite: str
    asserting_chunk_id: str
    authority: Authority
    asserted_at: datetime | None = None


@dataclass(frozen=True)
class DependencyDiagnostic:
    kind: Literal[
        "malformed_metadata",
        "inconsistent_authority",
        "duplicate_dependency",
        "self_dependency",
        "unresolved_dependency",
        "dependency_cycle",
    ]
    source: str
    message: str
    dependency: str | None = None


def _reachable(start: Iterable[str], links: Mapping[str, Iterable[str]]) -> frozenset[str]:
    """`start`, and every node `links` lead to from it."""
    found = set(start)
    pending = list(found)
    while pending:
        new = set(links.get(pending.pop(), ())) - found
        found |= new
        pending.extend(new)
    return frozenset(found)


@dataclass(frozen=True)
class DependencyProjection:
    schema_version: int
    projection_id: str
    tenant_id: str
    generation_id: str
    authorities: Mapping[str, Authority]
    dependencies: Mapping[str, tuple[str, ...]]
    edges: tuple[DependencyEdge, ...]
    invalidations: Mapping[str, InvalidationReason]
    reverse: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    diagnostics: tuple[DependencyDiagnostic, ...] = ()
    max_depth: int = MAX_INVALIDATION_DEPTH
    as_of: datetime | None = None
    known_as_of: datetime | None = None
    corpus_fingerprint: str | None = None
    #: The files two roots hold, each copy its own node (`dependency_key`).
    collided: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "authorities",
            MappingProxyType({key: self.authorities[key] for key in sorted(self.authorities)}),
        )
        object.__setattr__(
            self,
            "dependencies",
            MappingProxyType(
                {key: tuple(self.dependencies[key]) for key in sorted(self.dependencies)}
            ),
        )
        object.__setattr__(self, "edges", tuple(sorted(self.edges, key=lambda edge: edge.id)))
        object.__setattr__(
            self,
            "invalidations",
            MappingProxyType(
                {key: self.invalidations[key] for key in sorted(self.invalidations)}
            ),
        )
        object.__setattr__(
            self,
            "reverse",
            MappingProxyType(
                {key: tuple(sorted(self.reverse[key])) for key in sorted(self.reverse)}
            ),
        )
        object.__setattr__(self, "diagnostics", tuple(sorted(self.diagnostics, key=lambda d: (d.source, d.kind, d.dependency or ""))))

    def reason_for(self, source: str) -> InvalidationReason | None:
        return self.invalidations.get(source)

    @cached_property
    def bad_now(self) -> frozenset[str]:
        """Every node that is invalid for a cause other than a period that has not started, or that
        has such a prerequisite, direct or transitive, even behind one that has not started.

        It can miss a cycle member `_find_cycles` did not mark, and a chain longer than `max_depth`.
        `reason_for` finds both in a projection where every one of those periods has started."""
        own = {
            source for source, reason in self.invalidations.items()
            if reason.path == (source,) and reason.cause != "not_yet_valid"
        }
        unresolved = {item.source for item in self.diagnostics if item.kind == "unresolved_dependency"}
        return _reachable(own | unresolved, self.reverse)

    def key_for(self, chunk: Chunk) -> str:
        """The node `chunk` belongs to in this projection (`dependency_key`)."""
        return dependency_key(chunk, self.collided)


def write_dependency_projection(conn: Any, projection: DependencyProjection) -> None:
    """Replace the derived dependency rows for one generation inside a transaction."""
    conn.execute(
        "DELETE FROM recall_dependency_edges_v1 WHERE tenant_id = %s AND generation_id = %s",
        (projection.tenant_id, projection.generation_id),
    )
    conn.execute(
        "DELETE FROM recall_dependency_diagnostics_v1 WHERE tenant_id = %s AND generation_id = %s",
        (projection.tenant_id, projection.generation_id),
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO recall_dependency_edges_v1 "
            "(tenant_id, generation_id, edge_id, dependent_source, prerequisite_source, "
            "asserting_chunk_id, authority, asserted_at, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    edge.tenant_id,
                    edge.generation_id,
                    edge.id,
                    edge.dependent,
                    edge.prerequisite,
                    edge.asserting_chunk_id,
                    edge.authority,
                    edge.asserted_at,
                    Jsonb({}),
                )
                for edge in projection.edges
            ],
        )
        cursor.executemany(
            "INSERT INTO recall_dependency_diagnostics_v1 "
            "(tenant_id, generation_id, diagnostic_id, kind, source, dependency, message) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    projection.tenant_id,
                    projection.generation_id,
                    "depdiag_" + canonical_sha256(
                        {
                            "kind": diagnostic.kind,
                            "source": diagnostic.source,
                            "dependency": diagnostic.dependency,
                        }
                    )[:24],
                    diagnostic.kind,
                    diagnostic.source,
                    diagnostic.dependency,
                    diagnostic.message,
                )
                for diagnostic in projection.diagnostics
            ],
        )


def _edge_id(
    tenant_id: str,
    generation_id: str,
    dependent: str,
    prerequisite: str,
    asserting_chunk_id: str,
    asserted_at: datetime | None,
) -> str:
    return "dep_" + canonical_sha256(
        {
            "schema_version": 1,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "dependent": dependent,
            "prerequisite": prerequisite,
            "asserting_chunk_id": asserting_chunk_id,
            "asserted_at": asserted_at.isoformat() if asserted_at else None,
        }
    )[:24]

@dataclass(frozen=True)
class _Nodes:
    """One projection's nodes (`dependency_key`), and what resolving a reference reads of each."""

    chunks: Mapping[str, list[Chunk]]
    by_file: Mapping[str, list[str]]
    roots: Mapping[str, frozenset[str | None]]
    staged: Mapping[str, bool]


def _index_nodes(chunks: Sequence[Chunk], tenant_id: str, collided: frozenset[str]) -> _Nodes:
    chunks_by_source: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_source[dependency_key(chunk, collided)].append(chunk)
    nodes_by_file: dict[str, list[str]] = defaultdict(list)
    # Every root a node's copies sit under, and whether all of them are uploads: a node holds one
    # copy when `collided` names its path, and every copy otherwise, so it is classified by all of
    # them, never by whichever sorts first. A root is read on the decoded location, so an escaped
    # `file://` source ends in the file it records (2026-10-22 review of this rule, R1 and R2).
    node_roots: dict[str, frozenset[str | None]] = {}
    node_staged: dict[str, bool] = {}
    for node in sorted(chunks_by_source):
        members = chunks_by_source[node]
        file = source_file(members[0])
        nodes_by_file[file].append(node)
        sources = {member.source for member in members}
        node_roots[node] = frozenset(_source_root(source, file) for source in sources)
        node_staged[node] = all(in_upload_staging(source, tenant_id) for source in sources)
    return _Nodes(chunks_by_source, nodes_by_file, node_roots, node_staged)


def _resolve(nodes: _Nodes, dependent: str, reference: str) -> tuple[str | None, str]:
    """``(node, "")``, or ``(None, why)`` for a reference that names no single document."""
    holders = nodes.by_file.get(reference, [])
    own = [node for node in holders if nodes.roots[node] & nodes.roots[dependent]]
    if len(own) == 1:
        return own[0], ""
    eligible = [node for node in holders if not nodes.staged[node]]
    if len(eligible) == 1:
        return eligible[0], ""
    if eligible:
        return None, "dependency names a copy in several roots and none in the dependent's"
    if holders:
        return None, "dependency resolves only to an upload outside the dependent's root"
    return None, "dependency does not resolve to exactly one canonical source"


@dataclass
class _Declarations:
    """What the nodes declare, in the order it was found: the projection id hashes that order."""

    #: dependent -> its references, each with the node it resolves to (None: unresolved)
    resolved: dict[str, tuple[tuple[str, str | None], ...]] = field(default_factory=dict)
    authorities: dict[str, Authority] = field(default_factory=dict)
    dependencies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    diagnostics: list[DependencyDiagnostic] = field(default_factory=list)
    edges: list[DependencyEdge] = field(default_factory=list)
    hard_failures: dict[str, Literal["invalid", "ambiguous", "cycle"]] = field(default_factory=dict)


def _read_metadata(
    source: str, source_chunks: Sequence[Chunk], declared: _Declarations
) -> tuple[Authority, tuple[str, ...]]:
    """One node's authority and its distinct references, read from every chunk of it."""
    diagnostics = declared.diagnostics
    hard_failures = declared.hard_failures
    source_authorities: set[Authority] = set()
    source_dependencies: list[str] = []
    for chunk in source_chunks:
        authority: Authority = "unknown"
        try:
            authority = authority_from_metadata(chunk.metadata)
        except ValueError as exc:
            diagnostics.append(
                DependencyDiagnostic("malformed_metadata", source, str(exc))
            )
            hard_failures[source] = "invalid"
        else:
            source_authorities.add(authority)
        try:
            declared_references = dependencies_from_metadata(chunk.metadata)
        except ValueError as exc:
            diagnostics.append(
                DependencyDiagnostic("malformed_metadata", source, str(exc))
            )
            if authority not in {"model_inference"}:
                hard_failures[source] = "invalid"
        else:
            source_dependencies.extend(declared_references)
    if len(source_authorities) > 1:
        diagnostics.append(
            DependencyDiagnostic(
                "inconsistent_authority",
                source,
                "chunks from one source declare different authority tiers",
            )
        )
        hard_failures[source] = "ambiguous"
    authority = sorted(source_authorities)[0] if source_authorities else "unknown"
    unique_dependencies = tuple(sorted(set(source_dependencies)))
    if len(source_dependencies) != len(unique_dependencies):
        diagnostics.append(
            DependencyDiagnostic(
                "duplicate_dependency",
                source,
                "duplicate dependency declarations were collapsed",
            )
        )
    return authority, unique_dependencies


def _link(
    source: str,
    references: tuple[str, ...],
    *,
    nodes: _Nodes,
    declared: _Declarations,
    authority: Authority,
    asserting_chunk: Chunk,
    asserted_at: datetime | None,
    tenant_id: str,
    generation_id: str,
) -> tuple[tuple[str, str | None], ...]:
    """Resolve one node's references, recording an edge for each that names another node."""
    links: list[tuple[str, str | None]] = []
    for reference in references:
        prerequisite, why = _resolve(nodes, source, reference)
        links.append((reference, prerequisite))
        if prerequisite == source:
            declared.diagnostics.append(
                DependencyDiagnostic("self_dependency", source, "a source cannot depend on itself", reference)
            )
            declared.hard_failures[source] = "cycle"
            continue
        if prerequisite is None:
            declared.diagnostics.append(DependencyDiagnostic("unresolved_dependency", source, why, reference))
            continue
        declared.edges.append(
            DependencyEdge(
                id=_edge_id(
                    tenant_id,
                    generation_id,
                    source,
                    prerequisite,
                    asserting_chunk.id,
                    asserted_at,
                ),
                tenant_id=tenant_id,
                generation_id=generation_id,
                dependent=source,
                prerequisite=prerequisite,
                asserting_chunk_id=asserting_chunk.id,
                authority=authority,
                asserted_at=asserted_at,
            )
        )
    return tuple(sorted(links))


def _declare(
    nodes: _Nodes,
    *,
    tenant_id: str,
    generation_id: str,
    asserted_at_by_source: Mapping[str, datetime | None] | None,
) -> _Declarations:
    declared = _Declarations()
    for source in sorted(nodes.chunks):
        source_chunks = sorted(nodes.chunks[source], key=lambda item: item.id)
        authority, references = _read_metadata(source, source_chunks, declared)
        declared.authorities[source] = authority
        declared.dependencies[source] = references
        declared.resolved[source] = _link(
            source,
            references,
            nodes=nodes,
            declared=declared,
            authority=authority,
            asserting_chunk=source_chunks[0],
            asserted_at=_utc((asserted_at_by_source or {}).get(source)),
            tenant_id=tenant_id,
            generation_id=generation_id,
        )
    return declared


def _find_cycles(
    resolved: Mapping[str, tuple[tuple[str, str | None], ...]],
    known_sources: set[str],
    diagnostics: list[DependencyDiagnostic],
) -> set[str]:
    """Every node on a cycle of resolved references, each reported once."""
    adjacency: dict[str, tuple[str, ...]] = {
        source: tuple(sorted(node for _reference, node in links if node is not None))
        for source, links in resolved.items()
    }
    cycle_members: set[str] = set()
    visiting: list[str] = []
    active: set[str] = set()
    visited: set[str] = set()

    def find_cycles(source: str) -> None:
        if source in active:
            try:
                cycle_members.update(visiting[visiting.index(source) :])
            except ValueError:
                cycle_members.add(source)
            return
        if source in visited:
            return
        active.add(source)
        visiting.append(source)
        for prerequisite in adjacency.get(source, ()):
            if prerequisite in known_sources:
                find_cycles(prerequisite)
        visiting.pop()
        active.remove(source)
        visited.add(source)

    for source in sorted(known_sources):
        find_cycles(source)
    for source in sorted(cycle_members):
        diagnostics.append(
            DependencyDiagnostic("dependency_cycle", source, "dependency graph contains a cycle")
        )
    return cycle_members


@dataclass(frozen=True)
class _Walk:
    """What deciding a node's invalidation reads; `healthy_dag_states` fills as the walk runs."""

    states: Mapping[str, str]
    declared: _Declarations
    cycle_members: set[str]
    generation_id: str
    as_of: datetime | None
    known_as_of: datetime | None
    #: Every node on a cycle, and any that lies between two. Only there can a prerequisite already be
    #: on the path, so the healthy verdict of any other node does not depend on how it was reached.
    on_cycles: frozenset[str]
    # Depth is part of the key so reuse cannot bypass the traversal limit. A failure reason
    # carries the caller's path, so it is not memoized.
    healthy_dag_states: set[tuple[str, int]] = field(default_factory=set)

    def reason(
        self, dependency: str, cause: DependencyCause, path: tuple[str, ...], authority: Authority
    ) -> InvalidationReason:
        return InvalidationReason(
            dependency, cause, path, authority, self.generation_id, self.as_of, self.known_as_of
        )


def _root_reason(walk: _Walk, source: str, path: tuple[str, ...]) -> InvalidationReason | None:
    """Why `source`, reached by `path`, may not be served, before any prerequisite is read."""
    state = str(walk.states.get(source, "current"))
    authority = walk.declared.authorities.get(source, "unknown")
    hard_failures = walk.declared.hard_failures
    if source in hard_failures:
        return walk.reason(source, hard_failures[source], path, authority)
    if source in walk.cycle_members and authority != "model_inference":
        return walk.reason(source, "cycle", path, authority)
    if state in INVALIDATING_STATES and authority != "model_inference":
        return walk.reason(source, cast(DependencyCause, state), path, authority)
    return None


def _walk(walk: _Walk, source: str, path: tuple[str, ...], depth: int) -> InvalidationReason | None:
    """The first reason, depth first in reference order, that `source` or a prerequisite fails.

    `path` runs from the node the walk started at to `source`, each hop once, and every reason
    carries it extended to the node that failed: a reason is complete where it is made, so no
    caller adds to it on the way back."""
    authorities = walk.declared.authorities
    key = (source, depth)
    if key in walk.healthy_dag_states:
        return None
    if depth > MAX_INVALIDATION_DEPTH:
        return walk.reason(source, "cycle", path, authorities.get(source, "unknown"))
    direct = _root_reason(walk, source, path)
    if direct is not None:
        return direct
    for reference, prerequisite in walk.declared.resolved.get(source, ()):
        if prerequisite is None:
            return walk.reason(
                reference, "unresolved", path + (reference,), authorities.get(reference, "unknown")
            )
        if prerequisite in path:
            cycle = set(path[path.index(prerequisite) :])
            if all(authorities.get(member, "unknown") == "model_inference" for member in cycle):
                continue
            return walk.reason(
                prerequisite, "cycle", path + (prerequisite,), authorities.get(prerequisite, "unknown")
            )
        reason = _walk(walk, prerequisite, path + (prerequisite,), depth + 1)
        if reason is not None:
            return reason
    if source not in walk.on_cycles:
        walk.healthy_dag_states.add(key)
    return None


def _invalidations(walk: _Walk, known_sources: set[str]) -> dict[str, InvalidationReason]:
    invalidations: dict[str, InvalidationReason] = {}
    for source in sorted(known_sources):
        reason = _walk(walk, source, (source,), 0)
        if reason is not None:
            invalidations[source] = reason
        elif source in walk.cycle_members and walk.declared.authorities.get(source, "unknown") != "model_inference":
            invalidations[source] = walk.reason(
                source, "cycle", (source,), walk.declared.authorities.get(source, "unknown")
            )
    return invalidations


def _projection_id(
    *,
    schema_version: int,
    tenant_id: str,
    generation_id: str,
    as_of: datetime | None,
    known_as_of: datetime | None,
    corpus_fingerprint: str | None,
    declared: _Declarations,
    reverse: Mapping[str, list[str]],
    invalidations: Mapping[str, InvalidationReason],
) -> str:
    """The hash of everything the projection decided, edges and diagnostics in found order."""
    payload = {
        "schema_version": schema_version,
        "tenant_id": tenant_id,
        "generation_id": generation_id,
        "as_of": as_of.isoformat() if as_of else None,
        "known_as_of": known_as_of.isoformat() if known_as_of else None,
        "corpus_fingerprint": corpus_fingerprint,
        "authorities": declared.authorities,
        "dependencies": declared.dependencies,
        "edges": [edge.id for edge in declared.edges],
        "reverse": {
            prerequisite: tuple(sorted(dependents))
            for prerequisite, dependents in sorted(reverse.items())
        },
        "invalidations": {
            source: {
                "dependency": reason.dependency,
                "cause": reason.cause,
                "path": reason.path,
                "authority": reason.authority,
                "generation": reason.generation,
                "as_of": reason.as_of.isoformat() if reason.as_of else None,
                "known_as_of": reason.known_as_of.isoformat() if reason.known_as_of else None,
            }
            for source, reason in invalidations.items()
        },
        "diagnostics": [
            {
                "kind": diagnostic.kind,
                "source": diagnostic.source,
                "dependency": diagnostic.dependency,
            }
            for diagnostic in declared.diagnostics
        ],
    }
    return "dip_" + canonical_sha256(payload)[:24]


def build_dependency_projection(
    chunks: Sequence[Chunk],
    *,
    tenant_id: str,
    generation_id: str,
    base_states: Mapping[str, str] | None = None,
    schema_version: int = 1,
    as_of: datetime | None = None,
    known_as_of: datetime | None = None,
    asserted_at_by_source: Mapping[str, datetime | None] | None = None,
    corpus_fingerprint: str | None = None,
    collided: frozenset[str] = frozenset(),
) -> DependencyProjection:
    """Build an immutable dependency projection from one generation's chunks.

    ``base_states`` is supplied by the current state projection or a trust caller.  The function
    never guesses a state from retrieval scores.  Missing states are treated as current, which
    keeps this pure builder useful for authoring and lint tests while callers that have temporal
    state can provide the complete map.

    **One node per copy.** A file named in `collided` (two roots hold it) is one node per root,
    keyed by its absolute source (`dependency_key`); every other file is keyed by its path.
    ``base_states`` and ``asserted_at_by_source`` are keyed the same way. **Own root first.** A
    ``depends_on`` reference names a root-relative path, and resolves to the dependent's own
    root's copy when that root holds one; else to the one copy outside an upload staging root
    (`recall.uploads.in_upload_staging`). Several such copies are ambiguous and none (only
    an upload holds it, or nothing does) is unresolved, and both invalidate the dependent. Merging
    the copies under their path gave either answer for both: a dependent of a copy superseded
    in one root stayed current, or a current copy was refused for its sibling (2026-10-21
    supersession audit, STAKES-004 and BUG-005).
    """
    as_of = _utc(as_of)
    known_as_of = _utc(known_as_of)
    nodes = _index_nodes(chunks, tenant_id, collided)
    known_sources = set(nodes.chunks)
    declared = _declare(
        nodes,
        tenant_id=tenant_id,
        generation_id=generation_id,
        asserted_at_by_source=asserted_at_by_source,
    )
    cycle_members = _find_cycles(declared.resolved, known_sources, declared.diagnostics)
    reverse: dict[str, list[str]] = defaultdict(list)
    for edge in declared.edges:
        reverse[edge.prerequisite].append(edge.dependent)
    # Every cycle has a marked member, so each of its nodes both reaches one and is reached from one.
    forward: dict[str, list[str]] = defaultdict(list)
    for edge in declared.edges:
        forward[edge.dependent].append(edge.prerequisite)
    on_cycles = _reachable(cycle_members, reverse) & _reachable(cycle_members, forward)
    walk = _Walk(
        base_states or {}, declared, cycle_members, generation_id, as_of, known_as_of, on_cycles
    )
    invalidations = _invalidations(walk, known_sources)
    return DependencyProjection(
        schema_version=schema_version,
        projection_id=_projection_id(
            schema_version=schema_version,
            tenant_id=tenant_id,
            generation_id=generation_id,
            as_of=as_of,
            known_as_of=known_as_of,
            corpus_fingerprint=corpus_fingerprint,
            declared=declared,
            reverse=reverse,
            invalidations=invalidations,
        ),
        tenant_id=tenant_id,
        generation_id=generation_id,
        authorities=declared.authorities,
        dependencies=declared.dependencies,
        edges=tuple(declared.edges),
        invalidations=invalidations,
        reverse={
            prerequisite: tuple(sorted(dependents))
            for prerequisite, dependents in reverse.items()
        },
        diagnostics=tuple(declared.diagnostics),
        max_depth=MAX_INVALIDATION_DEPTH,
        as_of=as_of,
        known_as_of=known_as_of,
        corpus_fingerprint=corpus_fingerprint,
        collided=collided,
    )


__all__ = [
    "AUTHORITY_RANK",
    "AUTHORITY_VALUES",
    "Authority",
    "DependencyDiagnostic",
    "DependencyEdge",
    "DependencyProjection",
    "InvalidationReason",
    "MAX_INVALIDATION_CHAIN",
    "build_dependency_projection",
    "authority_from_metadata",
    "dependencies_from_metadata",
    "source_file",
    "write_dependency_projection",
]
