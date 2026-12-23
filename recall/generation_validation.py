"""Validate PostgreSQL generation rows and maintain their graph projections."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg.types.json import Jsonb

from recall.dependency_invalidation import build_dependency_projection, write_dependency_projection, dependency_key
from recall.frontmatter import SUPERSEDES, SUPERSEDES_HELD_KEY
from recall.generation_lifecycle import (
    REBUILD_GRAPH,
    VALIDATE,
    GenerationState,
)
from recall.generation_repository import GenerationRepository
from recall.generation_types import (
    GenerationError,
    GenerationRecord,
    InvalidGenerationTransition,
    ValidationResult,
)
from recall.lineage import (
    IndexManifestV1,
    PipelineIdentity,
)
from recall.observability import METRICS
from recall.index_graph import (
    GraphReadiness,
    SemanticGraphProjection,
    build_semantic_graph,
    marker_schema_version,
    semantic_graph_marker as _semantic_graph_marker,
    write_semantic_graph,
)
from recall.supersession_hold import (
    HeldSupersession,
    SupersessionStanding,
    held_claims,
    hold_unapproved,
    pg_approve,
    standing_of,
)
from recall.supersession_records import pg_records
from recall.supersession import resolve_supersession_graph, supersession_rows_sql
from recall.types import Chunk
from recall.uploads import in_upload_staging
from recall.generation_types import _StepPrecondition, _failure


class GenerationValidationMixin:
    if TYPE_CHECKING:
        tenant_id: str
        actor: str

        def _connect(self) -> AbstractContextManager[psycopg.Connection]: ...

        def _lock_tenant_state(self, conn: psycopg.Connection) -> tuple[Any, ...] | None: ...

        @staticmethod
        def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None: ...

        def _require_generation(
            self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
        ) -> GenerationRecord: ...

        def _audit(
            self,
            conn: psycopg.Connection,
            event_type: str,
            *,
            generation_id: str | None = None,
            source_uri: str | None = None,
            payload: Mapping[str, Any] | None = None,
            event_id: str | None = None,
        ) -> str: ...

        def fail(self, generation_id: str, reason: str) -> None: ...

    def _generation_chunks(self, conn: psycopg.Connection, generation_id: str) -> list[Chunk]:
        """Every chunk of one generation, in chunk-id order, as the graph builders read them.

        One read for the build's graph step, validation and a graph rebuild: validation compares
        its graph's fingerprint with the build's, so two copies of this read that decoded rows
        differently would fail validation for nothing (CCA CODE-016).
        """
        rows = conn.execute(
            "SELECT chunk_id, source_uri, text, metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s ORDER BY chunk_id",
            (self.tenant_id, generation_id),
        ).fetchall()
        return [
            Chunk(str(row[0]), str(row[1]), str(row[2]), row[3] if isinstance(row[3], dict) else {})
            for row in rows
        ]

    def _persist_dependency_projection(
        self, conn: psycopg.Connection, generation_id: str,
        corpus_fingerprint: str, chunks: Sequence[Chunk],
    ) -> dict[str, Any]:
        """Persist dependency rows and return their marker in the caller's transaction."""
        rows = conn.execute(
            supersession_rows_sql(
                "recall_chunks_v1", source_column="source_uri",
                scope="c.tenant_id = %s AND c.generation_id = %s",
            ), (self.tenant_id, generation_id),
        ).fetchall()
        supersession = resolve_supersession_graph(
            rows, pg_records(conn, self.tenant_id, "recall_chunks_v1"), self.tenant_id,
        )
        timed_rows = conn.execute(
            "SELECT chunk_id, COALESCE(first_indexed_at, indexed_at) FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s", (self.tenant_id, generation_id),
        ).fetchall()
        times = {str(row[0]): row[1] for row in timed_rows}
        asserted_at: dict[str, datetime | None] = {}
        for chunk in chunks:
            key = dependency_key(chunk, supersession.collided)
            moment = times.get(chunk.id)
            previous = asserted_at.get(key)
            if key not in asserted_at or (moment is not None and (previous is None or moment < previous)):
                asserted_at[key] = moment
        projection = build_dependency_projection(
            chunks, tenant_id=self.tenant_id, generation_id=generation_id,
            asserted_at_by_source=asserted_at, corpus_fingerprint=corpus_fingerprint,
            collided=supersession.collided,
        )
        write_dependency_projection(conn, projection)
        return {
            "projection_id": projection.projection_id, "edge_count": len(projection.edges),
            "diagnostic_count": len(projection.diagnostics), "ready": True,
        }

    def _build_semantic_graph(
        self, generation_id: str, pipeline: PipelineIdentity
    ) -> tuple[SemanticGraphProjection, dict[str, Any]]:
        """Build and store both graphs over the chunks this build wrote."""
        with self._connect() as conn, conn.transaction():
            graph_started = time.perf_counter()
            current = self._require_generation(conn, generation_id)
            graph_chunks = self._generation_chunks(conn, generation_id)
            try:
                semantic_graph = build_semantic_graph(
                    graph_chunks,
                    tenant_id=self.tenant_id,
                    generation_id=generation_id,
                    pipeline_fingerprint=pipeline.fingerprint,
                    corpus_fingerprint=current.corpus_fingerprint,
                )
                write_semantic_graph(conn, semantic_graph)
                dependency_marker = self._persist_dependency_projection(
                    conn, generation_id, current.corpus_fingerprint, graph_chunks,
                )
            except BaseException:
                METRICS.increment("recall_graph_build_failure_total")
                METRICS.observe(
                    "recall_graph_latency_ms",
                    (time.perf_counter() - graph_started) * 1000.0,
                )
                raise
            METRICS.increment("recall_graph_build_total")
            METRICS.observe(
                "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
            )
        return semantic_graph, dependency_marker

    def _validate(self, generation_id: str) -> ValidationResult:
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := VALIDATE.refused(current.state)) is not None:
                raise _StepPrecondition(refusal)
            row = conn.execute(
                "SELECT manifest, validation_summary FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            ).fetchone()
            if row is None or not isinstance(row[0], Mapping) or not isinstance(row[1], Mapping):
                raise GenerationError("generation has no build summary")
            manifest = IndexManifestV1.from_dict(row[0])
            expected = set(str(item) for item in row[1].get("indexed_sources", []))
            actual_rows = conn.execute(
                "SELECT source_uri, min(source_sha256), min(object_version_id), count(*) "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "GROUP BY source_uri",
                (self.tenant_id, generation_id),
            ).fetchall()
            actual = {str(item[0]) for item in actual_rows}
            if actual != expected:
                # A forget that landed after the build wrote a source erases its rows here too,
                # so the build's own record no longer matches. Still a failure, but one that a
                # re-run fixes, and the operator should be told so rather than handed a diff.
                forgotten = sorted(
                    str(item[0]) for item in conn.execute(
                        "SELECT source_uri FROM recall_source_tombstones "
                        "WHERE tenant_id = %s AND source_uri = ANY(%s)",
                        (self.tenant_id, sorted(expected - actual)),
                    ).fetchall()
                )
                # Only when the forget explains the WHOLE mismatch: an extra row or another
                # missing source is a different fault, and the plain diff below names it.
                if forgotten and actual <= expected and set(forgotten) == expected - actual:
                    raise GenerationError(
                        f"source(s) {forgotten} were forgotten while this generation was being "
                        "built, so its build record no longer matches its rows; re-run the build "
                        "(a new generation from the same manifest) to produce one without them"
                    )
                raise GenerationError(
                    f"generation source mismatch: expected={sorted(expected)}, "
                    f"actual={sorted(actual)}"
                )
            by_uri = {item.uri: item for item in manifest.objects}
            for source_uri, source_hash, version_id, _count in actual_rows:
                entry = by_uri.get(str(source_uri))
                if entry is None or str(source_hash) != entry.sha256 or str(version_id) != entry.version_id:
                    raise GenerationError(f"generation lineage mismatch for {source_uri}")
            chunks = sum(int(item[3]) for item in actual_rows)
            summary = dict(row[1])
            graph_marker = summary.get("semantic_graph")
            if not isinstance(graph_marker, Mapping) or graph_marker.get("ready") is not True:
                raise GenerationError("generation semantic graph is not ready")
            graph_chunks = self._generation_chunks(conn, generation_id)
            graph = build_semantic_graph(
                graph_chunks,
                tenant_id=self.tenant_id,
                generation_id=generation_id,
                pipeline_fingerprint=current.pipeline_fingerprint,
                corpus_fingerprint=current.corpus_fingerprint,
            )
            built_version = marker_schema_version(graph_marker)
            if built_version > graph.schema_version:
                raise GenerationError(
                    "generation semantic graph was built by a newer builder "
                    f"(schema {built_version}, this code {graph.schema_version})"
                )
            if built_version < graph.schema_version:
                # Built by an older builder (a deploy between build and validate): its rows
                # cannot match the current build, and the generation is not corrupt. Replace
                # the graph and its marker in this transaction instead of failing the build.
                write_semantic_graph(conn, graph)
                summary["semantic_graph"] = _semantic_graph_marker(graph)
                self._audit(
                    conn,
                    "generation_graph_upgraded",
                    generation_id=generation_id,
                    payload={
                        "from_schema_version": built_version,
                        "to_schema_version": graph.schema_version,
                    },
                )
            elif (
                graph_marker.get("graph_id") != graph.graph_id
                or graph_marker.get("graph_fingerprint") != graph.fingerprint
            ):
                raise GenerationError("generation semantic graph fingerprint mismatch")
            # Not a repeat of the build's write. A forget between build and validate can change
            # this generation's corpus fingerprint (a manifest source with no rows passes the
            # source check) and the tenant's supersession records, and both feed the projection.
            summary["dependency_projection"] = self._persist_dependency_projection(
                conn, generation_id, current.corpus_fingerprint, graph_chunks,
            )
            summary.update({"validated_sources": len(actual), "validated_chunks": chunks})
            conn.execute(
                "UPDATE recall_generations SET state = 'ready', ready_at = clock_timestamp(), "
                "validation_summary = %s WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_validated",
                generation_id=generation_id,
                payload={"sources": len(actual), "chunks": chunks},
            )
            return ValidationResult(generation_id, len(actual), chunks, GenerationState.READY)

    def validate(self, generation_id: str) -> ValidationResult:
        try:
            return self._validate(generation_id)
        except _StepPrecondition:
            raise
        except BaseException as exc:
            try:
                self.fail(generation_id, _failure(exc))
            except InvalidGenerationTransition:
                pass
            raise

    def _hold_staged_supersession(self, generation_id: str) -> None:
        """Hold what the uploads of this build declare and no person approved
        (`recall.supersession_hold`), for rows built from text and rows reused alike.

        A build has no write channel, so the upload path decides, and what is in effect already is
        read from the active and READY generations. The tenant lock orders this with an approval:
        one that commits first is read here, one that commits after finds these rows held and
        approves them.
        """
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            staged = [
                (str(chunk_id), str(source), metadata)
                for chunk_id, source, metadata in conn.execute(
                    "SELECT chunk_id, source_uri, metadata FROM recall_chunks_v1 "
                    "WHERE tenant_id = %s AND generation_id = %s "
                    f"AND (metadata ? '{SUPERSEDES}' OR metadata ? '{SUPERSEDES_HELD_KEY}')",
                    (self.tenant_id, generation_id),
                ).fetchall()
                if in_upload_staging(str(source), self.tenant_id)
            ]
            if not staged:
                return
            sources = sorted({source for _chunk_id, source, _metadata in staged})
            rows = conn.execute(
                "SELECT c.source_uri, c.metadata FROM recall_chunks_v1 AS c "
                "JOIN recall_generations AS g "
                "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
                "WHERE c.tenant_id = %s AND g.state IN ('active', 'ready') AND c.source_uri = ANY(%s)",
                (self.tenant_id, sources),
            ).fetchall()
            absent = sorted(set(sources) - {str(source) for source, _metadata in rows})
            standing = standing_of(rows, pg_records(conn, self.tenant_id, "recall_chunks_v1", absent))
            for chunk_id, source, metadata in staged:
                before = dict(metadata)
                hold_unapproved(metadata, standing.get(source, SupersessionStanding()), hold_new=True)
                if metadata != before:
                    conn.execute(
                        "UPDATE recall_chunks_v1 SET metadata = %s "
                        "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                        (Jsonb(metadata), self.tenant_id, generation_id, chunk_id),
                    )

    def held_supersessions(self) -> list[HeldSupersession]:
        """The declarations held in the active generation, and in a READY one an upload has built
        and nobody has promoted yet, which is where a new upload's declaration waits first."""
        with self._connect() as conn:
            return held_claims(conn.execute(
                "SELECT c.source_uri, c.metadata FROM recall_chunks_v1 AS c "
                "JOIN recall_generations AS g "
                "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
                f"WHERE c.tenant_id = %s AND g.state IN ('active', 'ready') AND c.metadata ? '{SUPERSEDES_HELD_KEY}'",
                (self.tenant_id,),
            ).fetchall())

    def approve_supersession(self, claim: HeldSupersession) -> None:
        """Put a held declaration into effect in every generation that holds it as shown, then
        rebuild the semantic graph of each one that is or can be served."""
        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, claim.source)
            self._lock_tenant_state(conn)
            changed = pg_approve(
                conn, claim, tenant=self.tenant_id, table="recall_chunks_v1",
                id_columns=("generation_id", "chunk_id"), source_column="source_uri", approved_by=self.actor,
            )
            generations = [str(row[0]) for row in conn.execute(
                "SELECT generation_id FROM recall_generations WHERE tenant_id = %s "
                "AND generation_id = ANY(%s) AND state IN ('active', 'ready') ORDER BY generation_id",
                (self.tenant_id, sorted({str(generation_id) for generation_id, _chunk_id in changed})),
            ).fetchall()]
        for generation_id in generations:
            self.rebuild_graph(generation_id)

    def rebuild_graph(self, generation_id: str) -> GraphReadiness:
        """Build only the deterministic semantic graph for an existing v1 generation."""
        with self._connect() as conn, conn.transaction():
            current = self._require_generation(conn, generation_id, lock=True)
            if current.state == GenerationState.LEGACY_UNVERIFIED:
                raise GenerationError(
                    "legacy_unverified generations have no v1 chunk projection; rebuild the "
                    "generation before building its semantic graph"
                )
            if (refusal := REBUILD_GRAPH.refused(current.state)) is not None:
                raise InvalidGenerationTransition(refusal)
            graph_chunks = self._generation_chunks(conn, generation_id)
            graph_started = time.perf_counter()
            try:
                graph = build_semantic_graph(
                    graph_chunks,
                    tenant_id=self.tenant_id,
                    generation_id=generation_id,
                    pipeline_fingerprint=current.pipeline_fingerprint,
                    corpus_fingerprint=current.corpus_fingerprint,
                )
                write_semantic_graph(conn, graph)
            except BaseException:
                METRICS.increment("recall_graph_build_failure_total")
                METRICS.observe(
                    "recall_graph_latency_ms",
                    (time.perf_counter() - graph_started) * 1000.0,
                )
                raise
            METRICS.increment("recall_graph_build_total")
            METRICS.observe(
                "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
            )
            summary_row = conn.execute(
                "SELECT validation_summary FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            ).fetchone()
            summary = dict(summary_row[0]) if summary_row and isinstance(summary_row[0], Mapping) else {}
            summary["semantic_graph"] = _semantic_graph_marker(graph)
            summary["dependency_projection"] = self._persist_dependency_projection(
                conn, generation_id, current.corpus_fingerprint, graph_chunks,
            )
            conn.execute(
                "UPDATE recall_generations SET validation_summary = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_graph_rebuilt",
                generation_id=generation_id,
                payload=summary["semantic_graph"],
            )
            return graph.readiness()


class GenerationApprovals(GenerationRepository, GenerationValidationMixin):
    """What `GenerationStore` needs to list and approve held supersession, without the build and
    promotion engines of `GenerationManager`, which import the store."""
