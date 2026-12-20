"""MCP graph projection cache and response boundary."""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from recall.dependency_invalidation import source_file
from recall.observability import current_performance_trace
from recall.reasoning_graph import ReasoningGraphProjection, project_store_graph
from recall.application.models import ReasoningProjectionResult
from recall.index_graph import relation_coverage

if TYPE_CHECKING:
    from datetime import datetime

    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore
    from recall.types import Chunk


class _GraphProjectionFlight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: ReasoningGraphProjection | None = None
        self.error: BaseException | None = None


_GraphProjectionKey = tuple[str, str, str | None, bool, str | None, str | None, str | None]
_GRAPH_PROJECTION_LOCK = threading.Lock()
_GRAPH_PROJECTIONS: OrderedDict[_GraphProjectionKey, ReasoningGraphProjection] = OrderedDict()
_GRAPH_PROJECTION_INFLIGHT: dict[_GraphProjectionKey, _GraphProjectionFlight] = {}
_GRAPH_PROJECTION_CACHE_MAX = 4
#: Security-filtered views of cached projections, keyed on the unfiltered projection's identity
#: and the caller's authorisation scope. The weak reference confirms the identity: an id is only
#: unique while its object lives, and a projection evicted above must not answer for a new one.
_AUTHORIZED_GRAPHS: OrderedDict[
    tuple[int, str], tuple[weakref.ref[ReasoningGraphProjection], ReasoningGraphProjection]
] = OrderedDict()
_AUTHORIZED_GRAPH_CACHE_MAX = 16


def _corpus_fingerprint(store: PgVectorStore, generation_id: str) -> str | None:
    """The generation's current corpus fingerprint, for keying caches of its content.

    An erasure deletes a source's rows from a generation in place and changes only this value,
    so a projection keyed without it would keep serving the erased text. Stores without the
    hook (legacy and test stores) key on None, which is their previous behaviour.
    """
    identity = getattr(store, "_serving_identity", None)
    return str(identity(generation_id)[1]) if callable(identity) else None


def _policy_graph_chunks(
    store: PgVectorStore,
    policy: SourceSecurityPolicy,
    access: AccessContext,
) -> Iterator[tuple[Chunk, datetime | None]]:
    scope = policy.scope_for(access)
    if not scope.source_prefixes:
        return
    timed_reader = getattr(store, "iter_scoped_chunks_with_times", None)
    if callable(timed_reader):
        rows = timed_reader(scope)
        timed_rows = rows
    else:
        scoped_reader = getattr(store, "iter_scoped_chunks", None)
        rows = scoped_reader(scope) if callable(scoped_reader) else store.iter_chunks()
        timed_rows = ((chunk, None) for chunk in rows)
    with ExitStack() as cleanup:
        close = getattr(rows, "close", None)
        if callable(close):
            cleanup.callback(close)
        for chunk, first_write in timed_rows:
            if scope.matches_source_policy(
                source_file(chunk), chunk.metadata.get("security_policy_digest")
            ) and policy.allows_stored_chunk(chunk, access):
                yield chunk, first_write


def _project_store_graph(
    store: PgVectorStore,
    *,
    include_text: bool,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> ReasoningGraphProjection:
    if security_policy is None:
        return project_store_graph(store, include_text=include_text)
    assert access_context is not None
    return project_store_graph(
        store,
        include_text=include_text,
        chunk_reader=partial(_policy_graph_chunks, store, security_policy, access_context),
    )


def _reset_graph_projection_cache() -> None:
    with _GRAPH_PROJECTION_LOCK:
        _GRAPH_PROJECTIONS.clear()
        _GRAPH_PROJECTION_INFLIGHT.clear()
        _AUTHORIZED_GRAPHS.clear()


def _combined_graph_policy_fingerprint(
    *,
    security_policy: SourceSecurityPolicy | None = None,
    graph_policy_fingerprint: str | None = None,
) -> str | None:
    security_fingerprint = getattr(security_policy, "digest", None)
    if not isinstance(security_fingerprint, str):
        security_fingerprint = None
    if security_fingerprint is None and graph_policy_fingerprint is None:
        return None
    if security_fingerprint is None:
        return graph_policy_fingerprint
    if graph_policy_fingerprint is None:
        return security_fingerprint
    return hashlib.sha256(
        f"security:{security_fingerprint}|graph:{graph_policy_fingerprint}".encode("utf-8")
    ).hexdigest()


def _store_graph_with_readiness(
    store: PgVectorStore,
    *,
    include_text: bool,
    policy_fingerprint: str | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> tuple[ReasoningGraphProjection, Any]:
    """Project immutable generations once while leaving mutable legacy stores uncached."""
    _validate_security_context(store, security_policy, access_context)
    project = partial(
        _project_store_graph,
        store,
        include_text=include_text,
        security_policy=security_policy,
        access_context=access_context,
    )
    snapshot = getattr(store, "snapshot", None)
    lookup = getattr(store, "active_generation_id", None)
    if not callable(snapshot) and not callable(lookup):
        return project(), None
    scope: AbstractContextManager[Any] = snapshot() if callable(snapshot) else nullcontext(None)
    with scope as pinned:
        if pinned is not None:
            generation_id = str(pinned)
        elif not callable(lookup):
            return project(), None
        else:
            generation_id = str(lookup())
        readiness_reader = getattr(store, "graph_readiness", None)
        readiness = readiness_reader() if callable(readiness_reader) else None
        fingerprint = getattr(readiness, "graph_fingerprint", None) if readiness else None
        authorization_scope = None
        if security_policy is not None:
            if not isinstance(getattr(security_policy, "digest", None), str):
                return project(), readiness
            authorization_scope = _authorization_scope(security_policy, access_context)
        key = (
            store.tenant,
            generation_id,
            _corpus_fingerprint(store, generation_id),
            include_text,
            fingerprint,
            authorization_scope,
            policy_fingerprint,
        )
        with _GRAPH_PROJECTION_LOCK:
            cached = _GRAPH_PROJECTIONS.get(key)
            if cached is not None:
                _GRAPH_PROJECTIONS.move_to_end(key)
                performance = current_performance_trace()
                if performance is not None:
                    performance.add("projection_cache_hits")
                return cached, readiness
            flight = _GRAPH_PROJECTION_INFLIGHT.get(key)
            owner = flight is None
            if owner:
                flight = _GraphProjectionFlight()
                _GRAPH_PROJECTION_INFLIGHT[key] = flight
        assert flight is not None
        performance = current_performance_trace()
        if performance is not None:
            performance.add("projection_cache_misses")
            performance.add(
                "projection_single_flight_owners" if owner else "projection_single_flight_waiters"
            )
        if not owner:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result, readiness
        try:
            graph = project()
        except BaseException as exc:
            with _GRAPH_PROJECTION_LOCK:
                flight.error = exc
                _GRAPH_PROJECTION_INFLIGHT.pop(key, None)
                flight.done.set()
            raise
        with _GRAPH_PROJECTION_LOCK:
            if graph.generation_id == generation_id:
                while len(_GRAPH_PROJECTIONS) >= _GRAPH_PROJECTION_CACHE_MAX:
                    _GRAPH_PROJECTIONS.popitem(last=False)
                _GRAPH_PROJECTIONS[key] = graph
            flight.result = graph
            _GRAPH_PROJECTION_INFLIGHT.pop(key, None)
            flight.done.set()
        return graph, readiness


def _store_graph(
    store: PgVectorStore,
    *,
    include_text: bool,
    policy_fingerprint: str | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> ReasoningGraphProjection:
    return _store_graph_with_readiness(
        store,
        include_text=include_text,
        policy_fingerprint=policy_fingerprint,
        security_policy=security_policy,
        access_context=access_context,
    )[0]


def _validate_security_context(
    store: PgVectorStore,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    store_tenant = getattr(store, "tenant", None)
    if isinstance(store_tenant, str) and store_tenant != access_context.tenant:
        raise PermissionError("access context tenant does not match the serving store")


def _authorized_graph(
    store: PgVectorStore,
    graph: ReasoningGraphProjection,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> ReasoningGraphProjection:
    _validate_security_context(store, security_policy, access_context)
    if security_policy is None:
        return graph
    assert access_context is not None
    # Only a view of a CACHED projection is worth keeping: a per-request graph (the one built for
    # a `source=` scope) would only churn the entries. A policy with no digest cannot be told
    # apart from another, so its views are never cached.
    key: tuple[int, str] | None = None
    if isinstance(getattr(security_policy, "digest", None), str):
        with _GRAPH_PROJECTION_LOCK:
            if any(cached is graph for cached in _GRAPH_PROJECTIONS.values()):
                key = (id(graph), _authorization_scope(security_policy, access_context))
                entry = _AUTHORIZED_GRAPHS.get(key)
                if entry is not None and entry[0]() is graph:
                    _AUTHORIZED_GRAPHS.move_to_end(key)
                    return entry[1]
    authorized = _filter_graph(graph, security_policy, access_context)
    if key is not None:
        with _GRAPH_PROJECTION_LOCK:
            while len(_AUTHORIZED_GRAPHS) >= _AUTHORIZED_GRAPH_CACHE_MAX:
                _AUTHORIZED_GRAPHS.popitem(last=False)
            _AUTHORIZED_GRAPHS[key] = (weakref.ref(graph), authorized)
    return authorized


def _authorization_scope(
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> str:
    """A stable partition for one authorisation view: the policy digest and every access context
    field `SourceSecurityPolicy.decide` reads, so two callers who could see different sources
    never share a key."""
    payload = {
        "policy_digest": getattr(security_policy, "digest", None),
        "access_context": (
            {
                "principal": access_context.principal,
                "tenant": access_context.tenant,
                "purpose": access_context.purpose,
                "clearance": access_context.clearance,
                "egress_allowed": access_context.egress_allowed,
            }
            if access_context is not None
            else None
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _filter_graph(
    graph: ReasoningGraphProjection,
    security_policy: SourceSecurityPolicy,
    access_context: AccessContext,
) -> ReasoningGraphProjection:
    visible_node_ids = {
        node.id
        for node in graph.nodes
        if security_policy.decide(node.file or node.source, access_context).allowed
    }

    def visible_edge(edge: object) -> bool:
        from_node_id = getattr(edge, "from_node_id", None)
        to_node_id = getattr(edge, "to_node_id", None)
        return from_node_id in visible_node_ids and (
            to_node_id is None or to_node_id in visible_node_ids
        )

    authored_edges = tuple(edge for edge in graph.authored_edges if visible_edge(edge))
    inferred_edges = tuple(edge for edge in graph.inferred_candidate_edges if visible_edge(edge))
    dependency_edges = tuple(edge for edge in graph.authored_dependency_edges if visible_edge(edge))
    visible_edge_ids = {edge.id for edge in (*authored_edges, *inferred_edges, *dependency_edges)}
    diagnostics = tuple(
        diagnostic
        for diagnostic in graph.diagnostics
        if (diagnostic.node_ids or diagnostic.edge_ids)
        and set(diagnostic.node_ids) <= visible_node_ids
        and set(diagnostic.edge_ids) <= visible_edge_ids
    )
    return replace(
        graph,
        nodes=tuple(node for node in graph.nodes if node.id in visible_node_ids),
        authored_edges=authored_edges,
        inferred_candidate_edges=inferred_edges,
        authored_dependency_edges=dependency_edges,
        diagnostics=diagnostics,
        semantic_graph=None,
    )


def reasoning_projection(
    store: PgVectorStore,
    *,
    include_text: bool = False,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> ReasoningProjectionResult:
    """Return the reasoning graph projection for this tenant.

    Set ``include_text`` to include source chunk text in projected nodes. When a
    ``security_policy`` is configured, ``access_context`` is required. A missing
    context raises ``ValueError``; a context for another tenant raises
    ``PermissionError``. The result reports the projection and generation
    identities, trust and readiness state, and graph counts and diagnostics.
    """
    graph, readiness = _store_graph_with_readiness(
        store,
        include_text=include_text,
        policy_fingerprint=_combined_graph_policy_fingerprint(security_policy=security_policy),
        security_policy=security_policy,
        access_context=access_context,
    )
    graph = _authorized_graph(store, graph, security_policy, access_context)
    semantic = graph.semantic_graph
    return ReasoningProjectionResult(
        schema_version=graph.schema_version,
        graph_id=graph.graph_id,
        tenant_id=graph.tenant_id,
        generation_id=graph.generation_id,
        pipeline_fingerprint=graph.pipeline_fingerprint,
        corpus_fingerprint=graph.corpus_fingerprint,
        node_count=len(graph.nodes),
        authored_edge_count=len(graph.authored_edges),
        inferred_candidate_edge_count=len(graph.inferred_candidate_edges),
        diagnostic_count=len(graph.diagnostics),
        trust_state="trusted" if graph.generation_id != "legacy" else "degraded",
        semantic_graph_ready=bool(readiness.ready)
        if readiness is not None
        else semantic is not None,
        semantic_graph_reason=getattr(readiness, "reason", None) if readiness is not None else None,
        semantic_entity_count=len(semantic.entities) if semantic is not None else 0,
        semantic_mention_count=len(semantic.mentions) if semantic is not None else 0,
        semantic_relation_count=len(semantic.relations) if semantic is not None else 0,
        semantic_relation_coverage=relation_coverage(semantic) if semantic is not None else {},
        semantic_diagnostic_count=len(semantic.diagnostics) if semantic is not None else 0,
    )
