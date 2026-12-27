"""Immutable graph projection for reasoning over indexed evidence.

This module derives a graph from chunks and metadata. It does not change corpus metadata,
generation state, trust verdicts, or retrieval ranking.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol, cast

from recall.dependency_invalidation import (
    authority_from_metadata,
    build_dependency_projection,
    dependencies_from_metadata,
    source_file,
)
from recall.frontmatter import supersedes_key, validity_bounds
from recall.lineage import canonical_sha256
from recall.reasoning_graph_model import (
    GRAPH_SCHEMA_VERSION,
    GraphDiagnosticKind,
    GraphEdgeKind,
    GraphNodeKind,
    ReasoningGraphDiagnostic,
    ReasoningGraphEdge,
    ReasoningGraphNode,
    ReasoningGraphProjection,
    _fingerprint_value,
)
from recall.hidden_sources import WITHHELD, hidden_from_reader, hidden_names
from recall.index_graph import SemanticGraphProjection, without_hidden_sources
from recall.supersession import (
    EdgeCandidates,
    SupersessionGraph,
    _dangling_key,
    chunk_supersedes_targets,
    parse_window,
    reference_stem_key,
    resolve_supersession_graph,
)
from recall.supersession_model import supersession_approval_time
from recall.types import AtomicFact, Chunk, authored_facts

EVIDENCE_TEXT_METADATA_KEY = "_recall_evidence_text"

class ChunkIterable(Protocol):
    """Chunk source contract for graph projection.

    Beyond the required members, ``project_store_graph`` probes three optional extension
    points with ``getattr`` and uses each only when it is present and callable:

    - ``snapshot()``: a context manager pinning the view for the whole projection. If it
      yields no generation id, the projection reads ``generation_id`` within that view.
    - ``generation_binding()``: a mapping that may carry ``pipeline_fingerprint`` and
      ``corpus_fingerprint`` strings for the bound generation.
    - ``load_semantic_graph(generation_id)``: returns the persisted
      ``SemanticGraphProjection`` for that generation, or ``None`` when none was built.

    Implementers that lack these members are still valid; the projection simply proceeds
    without a snapshot, without binding fingerprints, or without a semantic graph.
    """

    @property
    def tenant(self) -> str: ...

    @property
    def generation_id(self) -> str: ...

    def iter_chunks(self, batch_size: int = 1000) -> Any:
        ...

    def supersession_all(self) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]:
        ...


def _identity(kind: str, payload: dict[str, Any]) -> str:
    return f"rg_{kind}_{canonical_sha256(payload)[:24]}"


def _node_id(
    *, tenant_id: str, generation_id: str, kind: GraphNodeKind, source: str, chunk_id: str | None
) -> str:
    return _identity(
        "node",
        {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "kind": kind,
            "source": source,
            "chunk_id": chunk_id,
        },
    )


def _edge_id(
    *,
    tenant_id: str,
    generation_id: str,
    kind: GraphEdgeKind,
    from_file: str,
    to_file: str | None,
    authored_reference: str | None,
    asserted_at: datetime | None,
) -> str:
    return _identity(
        "edge",
        {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "kind": kind,
            "from_file": from_file,
            "to_file": to_file,
            "authored_reference": authored_reference,
            "asserted_at": asserted_at.isoformat() if asserted_at is not None else None,
        },
    )


def _diagnostic_id(
    *,
    tenant_id: str,
    generation_id: str,
    kind: GraphDiagnosticKind,
    node_ids: tuple[str, ...] = (),
    edge_ids: tuple[str, ...] = (),
    reference: str | None = None,
) -> str:
    return _identity(
        "diag",
        {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "kind": kind,
            "node_ids": node_ids,
            "edge_ids": edge_ids,
            "reference": reference,
        },
    )


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _graph_metadata(chunk: Chunk) -> Mapping[str, Any]:
    value = chunk.metadata.get("recall_graph", {})
    return value if isinstance(value, Mapping) else {}


def _structured_facts(chunk: Chunk) -> tuple[AtomicFact, ...]:
    graph = _graph_metadata(chunk)
    return authored_facts(graph.get("facts", chunk.metadata.get("facts", ())))


def structured_facts_of(chunk: Chunk) -> tuple[AtomicFact, ...]:
    """The facts a chunk's memo states in `recall_graph`, as this projection reads them."""
    return _structured_facts(chunk)


def _authored_refs(chunk: Chunk, key: str) -> tuple[str, ...]:
    graph = _graph_metadata(chunk)
    raw = graph.get(key, ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str) and item.strip())


def _source_nodes(
    chunks: list[Chunk], *, tenant_id: str, generation_id: str
) -> tuple[list[ReasoningGraphNode], dict[str, str]]:
    by_source: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_source.setdefault(chunk.source, []).append(chunk)

    nodes: list[ReasoningGraphNode] = []
    source_node_by_source: dict[str, str] = {}
    for source in sorted(by_source):
        first = sorted(by_source[source], key=lambda item: item.id)[0]
        file = source_file(first)
        try:
            authority = authority_from_metadata(first.metadata)
            dependencies = dependencies_from_metadata(first.metadata)
        except ValueError:
            authority = "unknown"
            dependencies = ()
        node_id = _node_id(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="source",
            source=source,
            chunk_id=None,
        )
        source_node_by_source[source] = node_id
        nodes.append(
            ReasoningGraphNode(
                id=node_id,
                kind="source",
                tenant_id=tenant_id,
                generation_id=generation_id,
                source=source,
                file=file,
                provenance={"source": source, "file": file},
                authority=authority,
                dependencies=dependencies,
            )
        )
    return nodes, source_node_by_source


def _chunk_nodes(
    chunks: list[Chunk],
    *,
    tenant_id: str,
    generation_id: str,
    supersession: SupersessionGraph,
    include_text: bool = False,
) -> tuple[list[ReasoningGraphNode], list[ReasoningGraphDiagnostic]]:
    nodes: list[ReasoningGraphNode] = []
    diagnostics: list[ReasoningGraphDiagnostic] = []
    for chunk in sorted(chunks, key=lambda item: item.id):
        file = source_file(chunk)
        reference = supersession.key(file, chunk.source)
        valid_from: datetime | None = None
        valid_until: datetime | None = None
        authority = "unknown"
        dependencies: tuple[str, ...] = ()
        try:
            valid_from, valid_until = validity_bounds(chunk.metadata)
        except ValueError as exc:
            node_id = _node_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="chunk",
                source=chunk.source,
                chunk_id=chunk.id,
            )
            diagnostics.append(
                ReasoningGraphDiagnostic(
                    id=_diagnostic_id(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind="malformed_metadata",
                        node_ids=(node_id,),
                        reference=reference,
                    ),
                    kind="malformed_metadata",
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    node_ids=(node_id,),
                    reference=reference,
                    message=str(exc),
                )
            )
        try:
            authority = authority_from_metadata(chunk.metadata)
            dependencies = dependencies_from_metadata(chunk.metadata)
        except ValueError as exc:
            node_id = _node_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="chunk",
                source=chunk.source,
                chunk_id=chunk.id,
            )
            diagnostics.append(
                ReasoningGraphDiagnostic(
                    id=_diagnostic_id(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind="malformed_metadata",
                        node_ids=(node_id,),
                        reference=f"{reference}:recall_graph",
                    ),
                    kind="malformed_metadata",
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    node_ids=(node_id,),
                    reference=f"{reference}:recall_graph",
                    message=str(exc),
                )
            )
        metadata = dict(sorted(chunk.metadata.items()))
        if include_text:
            metadata[EVIDENCE_TEXT_METADATA_KEY] = chunk.text
        nodes.append(
            ReasoningGraphNode(
                id=_node_id(
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    kind="chunk",
                    source=chunk.source,
                    chunk_id=chunk.id,
                ),
                kind="chunk",
                tenant_id=tenant_id,
                generation_id=generation_id,
                source=chunk.source,
                chunk_id=chunk.id,
                file=file,
                ord=_as_int(chunk.metadata.get("ord")),
                provenance={
                    "source": chunk.source,
                    "file": file,
                    "ord": _as_int(chunk.metadata.get("ord")),
                },
                validity={"valid_from": valid_from, "valid_until": valid_until},
                calibration=dict(chunk.metadata.get("calibration", {}))
                if isinstance(chunk.metadata.get("calibration"), dict)
                else {},
                metadata=metadata,
                authority=authority,
                dependencies=dependencies,
                structured_facts=_structured_facts(chunk),
                authored_support_refs=_authored_refs(chunk, "support_refs"),
                authored_contradiction_refs=_authored_refs(chunk, "authored_contradicts"),
                authored_supersession_refs=_authored_refs(chunk, "authored_supersedes"),
            )
        )
    return nodes, diagnostics


def _supersession_rows(
    chunks: list[Chunk],
    first_writes: Mapping[str, datetime] | None = None,
) -> list[tuple[str | None, str | None, datetime | None, str, object, object]]:
    # Approved references carry their own dates. The rest use first writes when available.
    # Preserve distinct raw validity windows for the resolver's parsed comparison.
    pairs: dict[tuple[str | None, str | None, str, str], tuple[datetime | None, object, object]] = {}
    for chunk in chunks:
        file = chunk.metadata.get("file")
        if not isinstance(file, str):
            file = None
        # One row per declared reference, as the store's scan yields; a memo declaring none
        # still yields its (file, None) row, because every file must reach the resolver.
        targets = chunk_supersedes_targets(chunk.metadata)
        bounds = (chunk.metadata.get("valid_from"), chunk.metadata.get("valid_until"))
        window_key = canonical_sha256(_fingerprint_value(bounds))
        first_write = first_writes.get(chunk.id) if first_writes is not None else None
        for supersedes in targets or (None,):
            key = (file, supersedes, chunk.source, window_key)
            approved = supersession_approval_time(chunk.metadata, supersedes) if supersedes is not None else None
            claim_time = approved or first_write
            previous = pairs.get(key)
            if previous is None or (
                claim_time is not None and (previous[0] is None or claim_time < previous[0])
            ):
                pairs[key] = (claim_time, *bounds)
    ordered = sorted(pairs, key=lambda key: (key[0] or "", key[1] or "", key[2], key[3]))
    rows = []
    for file, supersedes, source, window_key in ordered:
        first_write, valid_from, valid_until = pairs[(file, supersedes, source, window_key)]
        rows.append((file, supersedes, first_write, source, valid_from, valid_until))
    return rows


def _authored_edges(
    *,
    tenant_id: str,
    generation_id: str,
    chunks: list[Chunk],
    candidates: EdgeCandidates,
    source_node_by_file: dict[str, str],
    supersession: SupersessionGraph,
) -> tuple[list[ReasoningGraphEdge], list[ReasoningGraphDiagnostic]]:
    refs_by_claim: dict[tuple[str, str], str] = {}
    seen_claims: set[tuple[str, str]] = set()
    references = supersession.references
    files_by_key: dict[str, str] = {}
    temporal_by_file: dict[str, tuple[datetime | None, datetime | None] | None] = {}

    def remember_reference(claimant: str, reference: str) -> None:
        claim = (claimant, reference)
        if references is None or claim in seen_claims:
            return
        seen_claims.add(claim)
        kind, found = references.match(reference, claimant)
        if kind in {"resolved", "dangling"}:
            target = found[0] if kind == "resolved" else _dangling_key(reference)
            refs_by_claim.setdefault((claimant, target), reference)

    # Include chunks without metadata claims: a caller can supply authored candidates directly.
    # Parsing and disagreement stay conservative for every copy, including malformed bounds.
    for chunk in chunks:
        file = chunk.metadata.get("file")
        if isinstance(file, str):
            key = supersession.key(file, chunk.source)
            files_by_key[key] = file
            window = parse_window(chunk.metadata.get("valid_from"), chunk.metadata.get("valid_until"))
            if key not in temporal_by_file:
                temporal_by_file[key] = window
            elif temporal_by_file[key] != window:
                temporal_by_file[key] = None
            for reference in chunk_supersedes_targets(chunk.metadata):
                remember_reference(key, reference)

    edges: list[ReasoningGraphEdge] = []
    diagnostics: list[ReasoningGraphDiagnostic] = []
    for target in sorted(candidates):
        for superseding, asserted_at in sorted(
            candidates[target],
            key=lambda item: (
                item[1] is None,
                item[1].isoformat() if item[1] is not None else "",
                item[0],
            ),
        ):
            authored_reference = refs_by_claim.get((superseding, target), target)
            valid_from, valid_until = temporal_by_file.get(superseding) or (None, None)
            empty_window = (
                valid_from is not None and valid_until is not None and valid_from > valid_until
            )
            edge_id = _edge_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="authored_supersedes",
                from_file=target,
                to_file=superseding,
                authored_reference=authored_reference,
                asserted_at=asserted_at,
            )
            edges.append(
                ReasoningGraphEdge(
                    id=edge_id,
                    kind="authored_supersedes",
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    from_node_id=source_node_by_file.get(target, ""),
                    to_node_id=source_node_by_file.get(superseding),
                    from_file=target,
                    to_file=superseding,
                    authored_reference=authored_reference,
                    asserted_at=asserted_at,
                    provenance={
                        "authored_in_file": files_by_key.get(superseding, superseding),
                        "authored_reference": authored_reference,
                    },
                    metadata={"empty_validity_window": True} if empty_window else {},
                    effective_at=valid_from,
                    valid_from=valid_from,
                    valid_until=valid_until,
                )
            )
    by_target = Counter(edge.from_file for edge in edges)
    for target, count in sorted(by_target.items()):
        if count > 1:
            edge_ids = tuple(edge.id for edge in edges if edge.from_file == target)
            diagnostics.append(
                ReasoningGraphDiagnostic(
                    id=_diagnostic_id(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind="conflicting_authored_claim",
                        edge_ids=edge_ids,
                        reference=target,
                    ),
                    kind="conflicting_authored_claim",
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    edge_ids=edge_ids,
                    reference=target,
                    message=f"{target} has {count} authored supersession claims",
                )
            )
    return edges, diagnostics


def _dependency_edges(
    *,
    tenant_id: str,
    generation_id: str,
    chunks: list[Chunk],
    source_node_by_file: dict[str, str],
    corpus_fingerprint: str | None,
) -> tuple[list[ReasoningGraphEdge], list[ReasoningGraphDiagnostic]]:
    projection = build_dependency_projection(
        chunks,
        tenant_id=tenant_id,
        generation_id=generation_id,
        corpus_fingerprint=corpus_fingerprint,
    )
    edges = [
        ReasoningGraphEdge(
            id=edge.id,
            kind="authored_depends_on",
            tenant_id=tenant_id,
            generation_id=generation_id,
            from_node_id=source_node_by_file.get(edge.dependent, ""),
            to_node_id=source_node_by_file.get(edge.prerequisite),
            from_file=edge.dependent,
            to_file=edge.prerequisite,
            authored_reference=edge.prerequisite,
            provenance={"chunk_id": edge.asserting_chunk_id},
            metadata={"authority": edge.authority},
        )
        for edge in projection.edges
    ]
    diagnostics: list[ReasoningGraphDiagnostic] = []
    for diagnostic in projection.diagnostics:
        if diagnostic.kind == "dependency_cycle":
            kind: GraphDiagnosticKind = "dependency_cycle"
        elif diagnostic.kind in {"malformed_metadata", "inconsistent_authority"}:
            kind = "dependency_malformed"
        else:
            kind = "dependency_unresolved"
        diagnostics.append(
            ReasoningGraphDiagnostic(
                id=_diagnostic_id(
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    kind=kind,
                    reference=diagnostic.dependency or diagnostic.source,
                ),
                kind=kind,
                tenant_id=tenant_id,
                generation_id=generation_id,
                reference=diagnostic.dependency or diagnostic.source,
                message=diagnostic.message,
            )
        )
    return edges, diagnostics


def _graph_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    source_nodes: tuple[ReasoningGraphNode, ...],
    authored_edges: tuple[ReasoningGraphEdge, ...],
    unresolved: frozenset[str],
    supersession: SupersessionGraph,
) -> list[ReasoningGraphDiagnostic]:
    return [
        *_ambiguous_reference_diagnostics(
            tenant_id=tenant_id,
            generation_id=generation_id,
            source_nodes=source_nodes,
            unresolved=unresolved,
            supersession=supersession,
        ),
        *_unresolved_reference_diagnostics(
            tenant_id=tenant_id, generation_id=generation_id, authored_edges=authored_edges
        ),
        *_cycle_diagnostics(
            tenant_id=tenant_id, generation_id=generation_id, authored_edges=authored_edges
        ),
        *_orphaned_node_diagnostics(
            tenant_id=tenant_id,
            generation_id=generation_id,
            source_nodes=source_nodes,
            authored_edges=authored_edges,
        ),
        *_duplicate_entity_diagnostics(
            tenant_id=tenant_id, generation_id=generation_id, source_nodes=source_nodes
        ),
    ]


def _ambiguous_reference_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    source_nodes: tuple[ReasoningGraphNode, ...],
    unresolved: frozenset[str],
    supersession: SupersessionGraph,
) -> list[ReasoningGraphDiagnostic]:
    node_by_file = {
        supersession.key(node.file, node.source): node.id
        for node in source_nodes if node.file is not None
    }
    return [
        ReasoningGraphDiagnostic(
            id=_diagnostic_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="ambiguous_reference",
                node_ids=(node_by_file[file],) if file in node_by_file else (),
                reference=file,
            ),
            kind="ambiguous_reference",
            tenant_id=tenant_id,
            generation_id=generation_id,
            node_ids=(node_by_file[file],) if file in node_by_file else (),
            reference=file,
            message=f"supersession reference to {file} is ambiguous",
        )
        for file in sorted(unresolved)
    ]


def _unresolved_reference_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    authored_edges: tuple[ReasoningGraphEdge, ...],
) -> list[ReasoningGraphDiagnostic]:
    return [
        ReasoningGraphDiagnostic(
            id=_diagnostic_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="unresolved_reference",
                edge_ids=(edge.id,),
                reference=edge.from_file,
            ),
            kind="unresolved_reference",
            tenant_id=tenant_id,
            generation_id=generation_id,
            edge_ids=(edge.id,),
            reference=edge.from_file,
            message=f"supersession target {edge.from_file} is not a projected source node",
        )
        for edge in authored_edges
        if edge.from_node_id == ""
    ]


def _supersession_adjacency(
    authored_edges: tuple[ReasoningGraphEdge, ...],
) -> tuple[dict[str, list[str]], dict[tuple[str, str], list[str]]]:
    """Each file's sorted distinct successors, and the sorted edge ids behind each pair."""
    outgoing: dict[str, list[str]] = {}
    edge_ids_by_pair: dict[tuple[str, str], list[str]] = {}
    for edge in authored_edges:
        if edge.to_file is None or edge.from_file == edge.to_file:
            continue
        outgoing.setdefault(edge.from_file, []).append(edge.to_file)
        edge_ids_by_pair.setdefault((edge.from_file, edge.to_file), []).append(edge.id)
    for from_file in outgoing:
        outgoing[from_file] = sorted(set(outgoing[from_file]))
    for pair in edge_ids_by_pair:
        edge_ids_by_pair[pair].sort()
    return outgoing, edge_ids_by_pair


def _cycle_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    authored_edges: tuple[ReasoningGraphEdge, ...],
) -> list[ReasoningGraphDiagnostic]:
    diagnostics: list[ReasoningGraphDiagnostic] = []
    outgoing, edge_ids_by_pair = _supersession_adjacency(authored_edges)
    state: dict[str, str] = {}
    emitted_cycles: set[tuple[str, ...]] = set()

    def walk_cycle(start: str, path: list[str], path_index: dict[str, int]) -> None:
        # Iterative depth first search over an explicit stack. An authored supersession
        # chain can be thousands of files long, and the recursive form of this walk hit
        # the interpreter recursion limit; the visit order, canonical cycle dedup and
        # diagnostic output are byte for byte those of the recursive version.
        state[start] = "visiting"
        path_index[start] = len(path)
        path.append(start)
        stack: list[tuple[str, Iterator[str]]] = [(start, iter(outgoing.get(start, [])))]
        while stack:
            node, neighbors = stack[-1]
            descended = False
            for nxt in neighbors:
                if state.get(nxt) == "visiting":
                    cycle = tuple(path[path_index[nxt] :])
                    canonical_cycle = min(
                        (cycle[index:] + cycle[:index] for index in range(len(cycle))),
                        default=cycle,
                    )
                    if canonical_cycle not in emitted_cycles:
                        emitted_cycles.add(canonical_cycle)
                        diagnostics.append(
                            _cycle_diagnostic(
                                tenant_id=tenant_id,
                                generation_id=generation_id,
                                canonical_cycle=canonical_cycle,
                                edge_ids_by_pair=edge_ids_by_pair,
                            )
                        )
                elif state.get(nxt) is None:
                    state[nxt] = "visiting"
                    path_index[nxt] = len(path)
                    path.append(nxt)
                    stack.append((nxt, iter(outgoing.get(nxt, []))))
                    descended = True
                    break
            if not descended:
                stack.pop()
                path.pop()
                path_index.pop(node)
                state[node] = "visited"

    for start in sorted(outgoing):
        if state.get(start) is None:
            walk_cycle(start, [], {})
    return diagnostics


def _cycle_diagnostic(
    *,
    tenant_id: str,
    generation_id: str,
    canonical_cycle: tuple[str, ...],
    edge_ids_by_pair: dict[tuple[str, str], list[str]],
) -> ReasoningGraphDiagnostic:
    pairs = zip(canonical_cycle, (*canonical_cycle[1:], canonical_cycle[0]), strict=True)
    edge_ids = tuple(
        edge_id
        for pair in pairs
        for edge_id in edge_ids_by_pair.get(pair, [])
    )
    return ReasoningGraphDiagnostic(
        id=_diagnostic_id(
            tenant_id=tenant_id,
            generation_id=generation_id,
            kind="cycle",
            edge_ids=edge_ids,
            reference=canonical_cycle[0],
        ),
        kind="cycle",
        tenant_id=tenant_id,
        generation_id=generation_id,
        edge_ids=edge_ids,
        reference=canonical_cycle[0],
        message=f"authored supersession cycle includes {', '.join(canonical_cycle)}",
    )


def _orphaned_node_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    source_nodes: tuple[ReasoningGraphNode, ...],
    authored_edges: tuple[ReasoningGraphEdge, ...],
) -> list[ReasoningGraphDiagnostic]:
    touched = {edge.from_node_id for edge in authored_edges if edge.from_node_id}
    touched.update(edge.to_node_id for edge in authored_edges if edge.to_node_id)
    return [
        ReasoningGraphDiagnostic(
            id=_diagnostic_id(
                tenant_id=tenant_id,
                generation_id=generation_id,
                kind="orphaned_node",
                node_ids=(node.id,),
                reference=node.file,
            ),
            kind="orphaned_node",
            tenant_id=tenant_id,
            generation_id=generation_id,
            node_ids=(node.id,),
            reference=node.file,
            message=f"{node.file or node.source} has no authored graph edges",
        )
        for node in source_nodes
        if node.id not in touched
    ]


def _duplicate_entity_diagnostics(
    *,
    tenant_id: str,
    generation_id: str,
    source_nodes: tuple[ReasoningGraphNode, ...],
) -> list[ReasoningGraphDiagnostic]:
    diagnostics: list[ReasoningGraphDiagnostic] = []
    # Grouped the way the resolver matches a reference (case-folded, NFC), so files that collide
    # for it are reported here too; the reference stays the stem as the first file spells it.
    stems: dict[str, list[tuple[str, str]]] = {}
    for node in source_nodes:
        if node.file:
            stems.setdefault(reference_stem_key(node.file), []).append((node.file, node.id))
    for copies in (stems[key] for key in sorted(stems)):
        stem = supersedes_key(min(file for file, _node_id in copies))
        # Copies of one path are distinct, source-qualified documents. The resolver can select
        # the claimant's own root; only different paths sharing a stem remain ambiguous here.
        if len({file for file, _node_id in copies}) > 1:
            node_ids = tuple(node_id for _file, node_id in sorted(copies))
            diagnostics.append(
                ReasoningGraphDiagnostic(
                    id=_diagnostic_id(
                        tenant_id=tenant_id,
                        generation_id=generation_id,
                        kind="duplicate_entity_candidate",
                        node_ids=node_ids,
                        reference=stem,
                    ),
                    kind="duplicate_entity_candidate",
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    node_ids=node_ids,
                    reference=stem,
                    message=f"{stem} resolves to multiple source candidates",
                )
            )
    return diagnostics


def build_reasoning_graph(
    chunks: list[Chunk],
    *,
    tenant_id: str,
    generation_id: str,
    pipeline_fingerprint: str | None = None,
    corpus_fingerprint: str | None = None,
    authored_edge_candidates: EdgeCandidates | None = None,
    unresolved_references: frozenset[str] | None = None,
    inferred_candidate_edges: tuple[ReasoningGraphEdge, ...] = (),
    include_text: bool = False,
    semantic_graph: SemanticGraphProjection | None = None,
    first_writes: Mapping[str, datetime] | None = None,
) -> ReasoningGraphProjection:
    """Project chunks and authored metadata into an immutable graph value."""
    ordered_chunks = sorted(chunks, key=lambda item: item.id)
    # Match the stores' per-copy keys even when they supply candidates below.
    supersession = resolve_supersession_graph(_supersession_rows(ordered_chunks, first_writes))
    source_nodes, source_node_by_source = _source_nodes(
        ordered_chunks, tenant_id=tenant_id, generation_id=generation_id
    )
    source_node_by_file = {
        node.file: source_node_by_source[node.source]
        for node in source_nodes
        if node.file is not None
    }
    source_node_by_key = {
        supersession.key(node.file, node.source): source_node_by_source[node.source]
        for node in source_nodes if node.file is not None
    }
    chunk_nodes, metadata_diagnostics = _chunk_nodes(
        ordered_chunks,
        tenant_id=tenant_id,
        generation_id=generation_id,
        supersession=supersession,
        include_text=include_text,
    )
    if authored_edge_candidates is None or unresolved_references is None:
        _winner, unresolved, candidates = supersession.parts()
    else:
        unresolved = unresolved_references
        candidates = authored_edge_candidates
    edges, edge_diagnostics = _authored_edges(
        tenant_id=tenant_id,
        generation_id=generation_id,
        chunks=ordered_chunks,
        candidates=candidates,
        source_node_by_file=source_node_by_key,
        supersession=supersession,
    )
    dependency_edges, dependency_diagnostics = _dependency_edges(
        tenant_id=tenant_id,
        generation_id=generation_id,
        chunks=ordered_chunks,
        source_node_by_file=source_node_by_file,
        corpus_fingerprint=corpus_fingerprint,
    )
    authored_edges = tuple(sorted(edges, key=lambda edge: edge.id))
    source_nodes_tuple = tuple(sorted(source_nodes, key=lambda node: node.id))
    diagnostics = tuple(
        sorted(
            [
                *metadata_diagnostics,
                *edge_diagnostics,
                *dependency_diagnostics,
                *_graph_diagnostics(
                    tenant_id=tenant_id,
                    generation_id=generation_id,
                    source_nodes=source_nodes_tuple,
                    authored_edges=authored_edges,
                    unresolved=unresolved,
                    supersession=supersession,
                ),
            ],
            key=lambda diag: diag.id,
        )
    )
    nodes = tuple(sorted([*source_nodes_tuple, *chunk_nodes], key=lambda node: node.id))
    inferred = tuple(sorted(inferred_candidate_edges, key=lambda edge: edge.id))
    structured_facts_payload = _structured_facts_payload(nodes)
    graph_id = _identity(
        "graph",
        {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "pipeline_fingerprint": pipeline_fingerprint,
            "corpus_fingerprint": corpus_fingerprint,
            "nodes": [node.id for node in nodes],
            "authored_edges": [edge.id for edge in authored_edges],
            "authored_dependency_edges": [edge.id for edge in dependency_edges],
            "inferred_candidate_edges": [edge.id for edge in inferred],
            "diagnostics": [diag.id for diag in diagnostics],
            "semantic_graph_id": semantic_graph.graph_id if semantic_graph is not None else None,
            **({"structured_facts": structured_facts_payload} if structured_facts_payload else {}),
        },
    )
    return ReasoningGraphProjection(
        schema_version=GRAPH_SCHEMA_VERSION,
        graph_id=graph_id,
        tenant_id=tenant_id,
        generation_id=generation_id,
        pipeline_fingerprint=pipeline_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        nodes=nodes,
        authored_edges=authored_edges,
        inferred_candidate_edges=inferred,
        diagnostics=diagnostics,
        authored_dependency_edges=tuple(sorted(dependency_edges, key=lambda edge: edge.id)),
        semantic_graph=semantic_graph,
    )


def _structured_facts_payload(nodes: tuple[ReasoningGraphNode, ...]) -> list[dict[str, Any]]:
    """The authored structure of each node that carries any, in node order, for the graph id."""
    return [
        {
            "node_id": node.id,
            "facts": [fact.to_payload() for fact in node.structured_facts],
            "support_refs": node.authored_support_refs,
            "contradiction_refs": node.authored_contradiction_refs,
            "supersession_refs": node.authored_supersession_refs,
        }
        for node in nodes
        if node.structured_facts
        or node.authored_support_refs
        or node.authored_contradiction_refs
        or node.authored_supersession_refs
    ]


def _store_binding_fingerprints(
    store: ChunkIterable,
    *,
    pipeline_fingerprint: str | None,
    corpus_fingerprint: str | None,
) -> tuple[str | None, str | None]:
    if pipeline_fingerprint is not None and corpus_fingerprint is not None:
        return pipeline_fingerprint, corpus_fingerprint
    generation_binding = getattr(store, "generation_binding", None)
    if not callable(generation_binding):
        return pipeline_fingerprint, corpus_fingerprint
    binding = generation_binding()
    if pipeline_fingerprint is None:
        value = binding.get("pipeline_fingerprint")
        if isinstance(value, str):
            pipeline_fingerprint = value
    if corpus_fingerprint is None:
        value = binding.get("corpus_fingerprint")
        if isinstance(value, str):
            corpus_fingerprint = value
    return pipeline_fingerprint, corpus_fingerprint


def project_store_graph(
    store: ChunkIterable,
    *,
    pipeline_fingerprint: str | None = None,
    corpus_fingerprint: str | None = None,
    include_text: bool = False,
    chunk_reader: Callable[[], Iterable[tuple[Chunk, datetime | None]]] | None = None,
) -> ReasoningGraphProjection:
    """Project the chunks visible through a store into a graph without mutating the store.

    A custom reader runs inside the store snapshot. It supplies chunks and their first
    writes for supersession because persisted graphs describe the full corpus.
    """

    def project(generation_id: str | None = None) -> ReasoningGraphProjection:
        pipeline, corpus = _store_binding_fingerprints(
            store,
            pipeline_fingerprint=pipeline_fingerprint,
            corpus_fingerprint=corpus_fingerprint,
        )
        unresolved = None
        candidates = None
        first_writes: dict[str, datetime] = {}
        reader = chunk_reader
        part_hidden = reader is None and bool(hidden_from_reader(store))
        if part_hidden:
            reader = cast(Any, store).iter_chunks_with_times
        if reader is None:
            _edges, unresolved, candidates = store.supersession_all()
            chunks = list(store.iter_chunks())
        else:
            chunks = []
            for chunk, first_write in reader():
                chunks.append(chunk)
                if first_write is not None:
                    first_writes[chunk.id] = first_write
        if part_hidden:
            visible = resolve_supersession_graph(_supersession_rows(chunks, first_writes))
            unresolved = visible.unresolved
            candidates = _without_hidden_claimants(store, store.supersession_all()[2], chunks, visible)
        generation = store.generation_id if generation_id is None else generation_id
        return build_reasoning_graph(
            chunks,
            tenant_id=store.tenant,
            generation_id=generation,
            pipeline_fingerprint=pipeline,
            corpus_fingerprint=corpus,
            authored_edge_candidates=candidates,
            unresolved_references=unresolved,
            include_text=include_text,
            semantic_graph=_load_semantic_graph(store, generation) if chunk_reader is None else None,
            first_writes=first_writes or None,
        )

    snapshot = getattr(store, "snapshot", None)
    if callable(snapshot):
        with snapshot() as pinned:
            generation_id = store.generation_id if pinned is None else str(pinned)
            return project(generation_id)
    return project()


def _without_hidden_claimants(
    store: ChunkIterable, candidates: EdgeCandidates, chunks: list[Chunk], visible: SupersessionGraph
) -> EdgeCandidates:
    """A memory a hidden one replaced stays replaced, without saying by what.

    The keys are the visible graph's: two memories of one file are each known by their source only
    while both are there.
    """
    keys = {chunk.source: visible.key(chunk.metadata.get("file") or chunk.source, chunk.source) for chunk in chunks}
    named = {name for target, claims in candidates.items() for name in (target, *(claim[0] for claim in claims))}
    hidden = hidden_names(store, named)
    return {
        keys.get(target, target): [
            (WITHHELD if claimant in hidden else keys.get(claimant, claimant), at) for claimant, at in claims
        ]
        for target, claims in candidates.items() if target not in hidden
    }


def _load_semantic_graph(store: ChunkIterable, generation_id: str) -> SemanticGraphProjection | None:
    loader = getattr(store, "load_semantic_graph", None)
    if not callable(loader):
        return None
    graph = cast(SemanticGraphProjection | None, loader(generation_id))
    return None if graph is None else without_hidden_sources(graph, store)
