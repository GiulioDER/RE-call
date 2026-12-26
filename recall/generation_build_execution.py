"""Build generation contents using GenerationManager's connections, locks, and state updates."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg

from recall.build_progress import BuildCounters, BuildProgressSink
from recall.cache import EmbeddingCache, embed_with_cache, open_default_cache, text_digest
from recall.embeddings import Embedder, embed_document_groups
from recall.generation_lifecycle import BUILD
from recall.generation_source_build import (
    Chunker,
    GenerationSourceBuildMixin,
    _BuildInputs,
    _PreparedSource,
    _context_groups,
    manifest_relative_paths,
)
from recall.generation_types import (
    BuildStats,
    GenerationError,
    GenerationRecord,
    InvalidGenerationTransition,
    _StepPrecondition,
    _failure,
)
from recall.generation_validation import SUPERSESSION_HOLD_REVISION, GenerationValidationMixin
from recall.image_evidence import IMAGE_MEDIA_TYPES, generation_image
from recall.object_readers import ObjectReader
from recall.multimodal import MultimodalError, MultimodalTenantConfig
from recall.observability import get_logger
from recall.security_policy import AccessContext, PolicyDecision, SourceSecurityPolicy
from recall.index_graph import semantic_graph_marker as _semantic_graph_marker

if TYPE_CHECKING:
    from recall.lineage import IndexManifestV1, ManifestObjectV1, PipelineIdentity

_log = get_logger("generations")

#: The statistics refresh a finished build issues. Column-limited on purpose: a new generation
#: changes the distribution of exactly the two columns every generation-scoped predicate filters
#: on, and sampling `embedding` or `text` would read tens of thousands of TOASTed values to refresh
#: statistics that one more generation of the same corpus barely moves. See
#: `GenerationManager._refresh_chunk_statistics`.
CHUNK_STATISTICS_SQL = "ANALYZE recall_chunks_v1 (tenant_id, generation_id)"
#: The same refresh for the graph tables `_build_semantic_graph` writes. `entity_kind` too, since
#: the dashboard's corpus graph filters entities on it.
GRAPH_STATISTICS_SQL = (
    "ANALYZE recall_graph_entities_v1 (tenant_id, generation_id, entity_kind)",
    "ANALYZE recall_graph_mentions_v1 (tenant_id, generation_id)",
    "ANALYZE recall_graph_relations_v1 (tenant_id, generation_id)",
    "ANALYZE recall_graph_relation_evidence_v1 (tenant_id, generation_id)",
)


@dataclass
class _BuildRun:
    """What one build carries from step to step: its counts, its cache, and its queue of sources."""

    progress: BuildProgressSink | None
    multimodal_config: MultimodalTenantConfig | None
    cache: EmbeddingCache | None = None
    total_objects: int = 0
    chunks_written: int = 0
    reused_objects: int = 0
    reused_chunks: int = 0
    tombstoned: int = 0
    empty: int = 0
    embedded_objects: int = 0
    indexed_sources: list[str] = field(default_factory=list)
    #: The digests of the source being embedded, erased from the cache if the build fails.
    pending_cache_digests: set[str] = field(default_factory=set)
    work: list[tuple[int, ManifestObjectV1]] = field(default_factory=list)
    unreused_groups: set[str] = field(default_factory=set)
    reused_members: dict[str, list[tuple[int, ManifestObjectV1, int]]] = field(default_factory=dict)
    pending_grouped: dict[str, list[_PreparedSource]] = field(default_factory=dict)

    def counters(self, done: int) -> BuildCounters:
        return BuildCounters(
            total=self.total_objects,
            done=done,
            reused=self.reused_objects,
            embedded=self.embedded_objects,
            empty=self.empty,
            tombstoned=self.tombstoned,
            chunks_written=self.chunks_written,
            cache_hits=self.cache.hits if self.cache is not None else None,
            cache_misses=self.cache.misses if self.cache is not None else None,
        )

    def report(self, done: int, stage: str, current: str | None = None) -> None:
        """Tell the progress sink, if there is one; without one, no counters are computed."""
        if self.progress is not None:
            self.progress.update(self.counters(done), stage=stage, current=current)


class GenerationBuildExecutionMixin(GenerationSourceBuildMixin, GenerationValidationMixin):
    if TYPE_CHECKING:
        def _load_identity(
            self, conn: psycopg.Connection, generation_id: str
        ) -> tuple[IndexManifestV1, PipelineIdentity]: ...

        def _mark_validating(
            self, generation_id: str, summary: dict[str, Any], *,
            expected_corpus_fingerprint: str | None = None,
        ) -> None: ...

    def build(
        self,
        generation_id: str,
        reader: ObjectReader,
        embedder: Embedder,
        chunker: Chunker,
        provenance: dict | None = None,
        security_policy: SourceSecurityPolicy | None = None,
        security_context: AccessContext | None = None,
        progress: BuildProgressSink | None = None,
        *,
        policy_source_root: Path | None = None,
        multimodal_config: MultimodalTenantConfig | None = None,
    ) -> BuildStats:
        """Build a BUILDING generation from its manifest.

        With `policy_source_root`, all objects must be local and confined to that root.
        Their paths relative to it are the stored file keys and source policy inputs.
        Otherwise the build derives those keys from the manifest's common directory.

        `multimodal_config` supplies the image settings for this build. When omitted, the
        process settings are resolved once, when an image is first embedded.

        `progress`, when given, receives a plan before any embedding, an update at every stage of
        every object, and a final count (see `recall.build_progress`). It observes the build and
        never steers it: without one, nothing below is computed or printed.
        """
        run = _BuildRun(progress, multimodal_config)
        try:
            run.cache = open_default_cache()
            record, manifest, pipeline, grouped_passages, tombstones = self._load_build_target(
                generation_id, embedder
            )
            inputs, fts_language = self._resolve_build_inputs(
                run, manifest, pipeline, embedder, chunker, provenance, security_policy,
                security_context, policy_source_root, grouped_passages, tombstones,
            )
            self._build_sources(run, generation_id, reader, embedder, manifest, inputs, fts_language)
            self._encode_context_groups(run, generation_id, record, embedder, manifest, fts_language)
            return self._finish_build(run, generation_id, record, manifest, pipeline, grouped_passages)
        except _StepPrecondition:
            raise
        except BaseException as exc:
            self._fail_build(run, generation_id, exc)
            raise
        finally:
            if run.cache is not None:
                run.cache.close()

    def _load_build_target(
        self, generation_id: str, embedder: Embedder
    ) -> tuple[GenerationRecord, IndexManifestV1, PipelineIdentity, bool, set[str]]:
        """The BUILDING generation, its identity, and the tombstones a grouped build excludes."""
        with self._connect() as conn:
            record = self._require_generation(conn, generation_id)
            if (refusal := BUILD.refused(record.state)) is not None:
                raise _StepPrecondition(refusal)
            manifest, pipeline = self._load_identity(conn, generation_id)
            grouped_passages = callable(getattr(embedder, "embed_document_groups", None))
            tombstones = (
                {
                    str(row[0]) for row in conn.execute(
                        "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s",
                        (self.tenant_id,),
                    ).fetchall()
                }
                if grouped_passages else set()
            )
        return record, manifest, pipeline, grouped_passages, tombstones

    def _resolve_build_inputs(
        self,
        run: _BuildRun,
        manifest: IndexManifestV1,
        pipeline: PipelineIdentity,
        embedder: Embedder,
        chunker: Chunker,
        provenance: dict | None,
        security_policy: SourceSecurityPolicy | None,
        security_context: AccessContext | None,
        policy_source_root: Path | None,
        grouped_passages: bool,
        tombstones: set[str],
    ) -> tuple[_BuildInputs, str]:
        """Check the build identity, derive the source keys and groups, and announce the plan."""
        runtime_profile, context_policy, fts_language, security_policy_digest = (
            self._check_build_identity(pipeline, embedder, security_policy, security_context)
        )
        relative_paths = manifest_relative_paths(manifest, local_root=policy_source_root)
        group_keys, group_fingerprints = _context_groups(
            manifest, runtime_profile, grouped_passages, tombstones
        )
        run.total_objects = len(manifest.objects)
        if run.progress is not None:
            run.progress.planned(
                self._build_plan(
                    manifest,
                    pipeline.fingerprint,
                    security_policy_digest=security_policy_digest,
                    security_policy_build_digest=(
                        None if security_policy is None else security_policy.build_digest
                    ),
                    group_fingerprints=(
                        {
                            entry.uri: group_fingerprints[group_keys[entry.uri]]
                            for entry in manifest.objects
                        }
                        if grouped_passages
                        else None
                    ),
                    cache_enabled=run.cache is not None,
                )
            )
        inputs = _BuildInputs(
            pipeline=pipeline,
            chunker=chunker,
            context_policy=context_policy,
            provenance=provenance,
            relative_paths=relative_paths,
            security_policy_digest=security_policy_digest,
            security_policy_build_digest=(
                None if security_policy is None else security_policy.build_digest
            ),
            security_policy=security_policy,
            security_context=security_context,
            grouped_passages=grouped_passages,
            group_keys=group_keys,
            group_fingerprints=group_fingerprints,
        )
        return inputs, fts_language

    def _build_sources(
        self,
        run: _BuildRun,
        generation_id: str,
        reader: ObjectReader,
        embedder: Embedder,
        manifest: IndexManifestV1,
        inputs: _BuildInputs,
        fts_language: str,
    ) -> None:
        """Reuse, embed and write each source in manifest order, queueing grouped ones.

        A context group is reused or encoded WHOLE. Reuse is decided per source, but a grouped
        vector depends on every member encoded beside it, so a group whose members split (one
        copied from an older generation, another re-encoded alone) stored vectors stamped with
        the full group's fingerprint that no full-group encoding produced, and later builds
        reused them as such (CCA BUG-001). Once one member cannot be reused, the members already
        copied are taken back out and queued again (`run.work` grows while it is walked), and no
        later member of the group is reused: one more embedding call rather than a mixed group,
        as the Indexer already decides (`recall.index`, "complete_context_groups").
        """
        run.work = list(enumerate(manifest.objects))
        for done, entry in run.work:
            run.report(done, "reading", entry.uri)
            relative_source = inputs.relative_paths.get(entry.uri, entry.uri)
            decision = None
            if inputs.security_policy is not None:
                assert inputs.security_context is not None
                decision = inputs.security_policy.decide(relative_source, inputs.security_context)
                if not decision.allowed:
                    raise GenerationError(
                        f"source {relative_source!r} denied by source security policy: "
                        f"{decision.reason}"
                    )
            fetch_original = getattr(reader, "_fetch_original", None)
            if entry.media_type in IMAGE_MEDIA_TYPES:
                self._build_image_source(
                    run, generation_id, reader, embedder, done, entry, relative_source, decision,
                    fetch_original, inputs, fts_language,
                )
                continue
            self._build_text_source(
                run, generation_id, reader, embedder, done, entry, relative_source,
                fetch_original, inputs, fts_language,
            )

    def _build_image_source(
        self,
        run: _BuildRun,
        generation_id: str,
        reader: ObjectReader,
        embedder: Embedder,
        done: int,
        entry: ManifestObjectV1,
        relative_source: str,
        decision: PolicyDecision | None,
        fetch_original: object,
        inputs: _BuildInputs,
        fts_language: str,
    ) -> None:
        """Embed one image object as one row, under its source lock, unless it was erased."""
        with self._connect() as conn, ExitStack() as source_transaction:
            source_transaction.enter_context(conn.transaction())
            self._source_lock(conn, self.tenant_id, entry.uri)
            if self._is_tombstoned(conn, entry.uri):
                run.tombstoned += 1
                return
            try:
                if decision is not None and decision.redactions:
                    raise GenerationError(
                        f"image source {relative_source!r} requires redaction"
                    )
                fetch_image = fetch_original if callable(fetch_original) else reader.fetch
                payload = fetch_image(entry).data
                if run.multimodal_config is None:
                    run.multimodal_config = MultimodalTenantConfig.from_env()
                if run.progress is not None:
                    source_transaction.close()
                    run.report(done, "embedding", entry.uri)
                    source_transaction.enter_context(conn.transaction())
                    self._source_lock(conn, self.tenant_id, entry.uri)
                    if self._is_tombstoned(conn, entry.uri):
                        run.tombstoned += 1
                        return
                image_row, image_vector = generation_image(
                    payload, entry.media_type, entry.uri, embedder, self.tenant_id,
                    config=run.multimodal_config,
                )
            except MultimodalError as exc:
                raise GenerationError(str(exc)) from exc
            image_row.metadata.update(
                file=relative_source,
                ord=0,
                content_hash=entry.sha256,
                object_version_id=entry.version_id,
            )
            if inputs.security_policy_digest is not None:
                image_row.metadata["security_policy_digest"] = inputs.security_policy_digest
            run.chunks_written += self._write_source(
                conn,
                generation_id,
                entry.uri,
                entry.version_id,
                entry.sha256,
                [image_row],
                [image_vector],
                fts_language,
            )
            run.embedded_objects += 1
            run.indexed_sources.append(entry.uri)

    def _build_text_source(
        self,
        run: _BuildRun,
        generation_id: str,
        reader: ObjectReader,
        embedder: Embedder,
        done: int,
        entry: ManifestObjectV1,
        relative_source: str,
        fetch_original: object,
        inputs: _BuildInputs,
        fts_language: str,
    ) -> None:
        """Reuse a text source, count it empty, queue it in its group, or embed and write it."""
        preparation = self._prepare_or_reuse_source(
            generation_id, reader, entry, relative_source, fetch_original, inputs,
            run.unreused_groups,
        )
        if preparation.tombstoned:
            run.tombstoned += 1
            return
        reused = preparation.reused_chunks
        if reused:
            run.reused_objects += 1
            run.reused_chunks += reused
            run.chunks_written += reused
            run.indexed_sources.append(entry.uri)
            if inputs.grouped_passages:
                run.reused_members.setdefault(inputs.group_keys[entry.uri], []).append(
                    (done, entry, reused)
                )
            return
        source_chunks = preparation.source_chunks
        del preparation
        if source_chunks is None:
            run.empty += 1
            return
        chunks, embedding_texts = source_chunks
        # PASSAGE encoding: these vectors are what a query is matched against. With an
        # asymmetric model the query encoder produces a different vector for the same
        # text, and a generation built with the wrong one is the right width, scores in
        # range, and silently retrieves worse. Falls back to `embed` for an embedder
        # that only implements the symmetric interface.
        if inputs.grouped_passages:
            # Only a member that contributes text breaks its group's reuse: one that
            # chunks to nothing has no rows to copy on any build, and the group encoding
            # never saw it either, so it must not send its siblings back every time.
            member_group = inputs.group_keys[entry.uri]
            run.unreused_groups.add(member_group)
            self._take_back_reused_members(run, generation_id, member_group)
            run.pending_grouped.setdefault(member_group, []).append(
                _PreparedSource(entry, chunks, embedding_texts, member_group)
            )
            return
        run.report(done, "embedding", entry.uri)
        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, entry.uri)
            if self._is_tombstoned(conn, entry.uri):
                run.tombstoned += 1
                return
            # A forget must wait for cache publication before erasing these vectors.
            run.pending_cache_digests = (
                {text_digest(text) for text in embedding_texts} if run.cache is not None else set()
            )
            embeddings = embed_with_cache(embedder, embedding_texts, run.cache, purpose="passage")
            run.chunks_written += self._write_source(
                conn,
                generation_id,
                entry.uri,
                entry.version_id,
                entry.sha256,
                chunks,
                embeddings,
                fts_language,
            )
            run.embedded_objects += 1
            run.indexed_sources.append(entry.uri)
        run.pending_cache_digests.clear()

    def _take_back_reused_members(self, run: _BuildRun, generation_id: str, member_group: str) -> None:
        """Delete the rows copied for a group's reused members and queue those members again."""
        taken_back = run.reused_members.pop(member_group, [])
        if not taken_back:
            return
        with self._connect() as conn, conn.transaction():
            for position, sibling, copied in taken_back:
                self._source_lock(conn, self.tenant_id, sibling.uri)
                conn.execute(
                    "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s "
                    "AND generation_id = %s AND source_uri = %s",
                    (self.tenant_id, generation_id, sibling.uri),
                )
                run.reused_objects -= 1
                run.reused_chunks -= copied
                run.chunks_written -= copied
                run.indexed_sources.remove(sibling.uri)
                run.work.append((position, sibling))

    def _encode_context_groups(
        self,
        run: _BuildRun,
        generation_id: str,
        record: GenerationRecord,
        embedder: Embedder,
        manifest: IndexManifestV1,
        fts_language: str,
    ) -> None:
        """Encode each queued group whole, in the order its first member was queued."""
        manifest_order = {entry.uri: position for position, entry in enumerate(manifest.objects)}
        group_count = len(run.pending_grouped)
        for group_number, group_key in enumerate(tuple(run.pending_grouped), start=1):
            # Members queued again by the whole-group rule arrive late; encode in manifest
            # order, which is the order a group with no reused member is encoded in. Each
            # group's prepared data and encoding scratch are released when its call returns,
            # before the next group or the graph build.
            self._encode_context_group(
                run, generation_id, record, embedder, fts_language,
                f"embedding context group {group_number}/{group_count}", group_key,
                sorted(
                    run.pending_grouped.pop(group_key),
                    key=lambda prepared: manifest_order[prepared.entry.uri],
                ),
            )

    def _encode_context_group(
        self,
        run: _BuildRun,
        generation_id: str,
        record: GenerationRecord,
        embedder: Embedder,
        fts_language: str,
        stage: str,
        group_key: str,
        prepared_sources: list[_PreparedSource],
    ) -> None:
        """Refuse a group whose corpus moved, encode it in one call, and write each member."""
        run.report(run.total_objects, stage, group_key)
        # A source can be erased after it was prepared. Do not send a group known
        # to have changed to the provider; the final locked transition also catches
        # erasure during encoding or graph construction, including all-reused builds.
        with self._connect() as conn:
            current = self._require_generation(conn, generation_id)
            if current.corpus_fingerprint != record.corpus_fingerprint:
                raise GenerationError(
                    "corpus changed during grouped build; retry the generation"
                )
        group_texts = [
            text
            for prepared in prepared_sources
            for text in prepared.embedding_texts
        ]
        group_vectors = embed_document_groups(embedder, [group_texts])[0]
        offset = 0
        for prepared in prepared_sources:
            count = len(prepared.chunks)
            vectors = group_vectors[offset : offset + count]
            offset += count
            with self._connect() as conn, conn.transaction():
                self._source_lock(conn, self.tenant_id, prepared.entry.uri)
                if self._is_tombstoned(conn, prepared.entry.uri):
                    run.tombstoned += 1
                    continue
                run.chunks_written += self._write_source(
                    conn,
                    generation_id,
                    prepared.entry.uri,
                    prepared.entry.version_id,
                    prepared.entry.sha256,
                    prepared.chunks,
                    vectors,
                    fts_language,
                )
                run.embedded_objects += 1
                run.indexed_sources.append(prepared.entry.uri)
        if offset != len(group_vectors):
            raise GenerationError(
                f"context group {group_key!r} returned unconsumed embeddings"
            )

    def _finish_build(
        self,
        run: _BuildRun,
        generation_id: str,
        record: GenerationRecord,
        manifest: IndexManifestV1,
        pipeline: PipelineIdentity,
        grouped_passages: bool,
    ) -> BuildStats:
        """Build the semantic graph, record the summary as VALIDATING, and refresh statistics."""
        hold_revision = self._hold_staged_supersession(generation_id)
        run.report(run.total_objects, "building semantic graph")
        semantic_graph, dependency_marker = self._build_semantic_graph(generation_id, pipeline)
        summary = {
            "objects": len(manifest.objects),
            "chunks": run.chunks_written,
            "reused_objects": run.reused_objects,
            "reused_chunks": run.reused_chunks,
            "tombstoned_objects": run.tombstoned,
            "empty_objects": run.empty,
            "indexed_sources": sorted(run.indexed_sources),
            "semantic_graph": _semantic_graph_marker(semantic_graph),
            "dependency_projection": dependency_marker,
            SUPERSESSION_HOLD_REVISION: hold_revision,
        }
        if grouped_passages:
            self._mark_validating(
                generation_id, summary,
                expected_corpus_fingerprint=record.corpus_fingerprint,
            )
        else:
            self._mark_validating(generation_id, summary)
        self._refresh_chunk_statistics()
        if run.progress is not None:
            run.progress.finished(run.counters(run.total_objects))
        return BuildStats(
            generation_id,
            len(manifest.objects),
            run.chunks_written,
            run.reused_objects,
            run.reused_chunks,
            run.tombstoned,
            run.empty,
        )

    def _fail_build(self, run: _BuildRun, generation_id: str, exc: BaseException) -> None:
        """Erase the failed source's cached vectors, then mark the generation FAILED."""
        try:
            # A failed source transaction leaves no committed rows for forget to discover.
            if run.cache is not None and run.pending_cache_digests:
                try:
                    run.cache.erase_digests(run.pending_cache_digests)
                except Exception:  # BROAD-CATCH: fail-open  # the build's own failure is what is raised
                    # A cache that cannot erase (read only, no digest column, a reader blocking
                    # its checkpoint) would otherwise replace the failure that stopped the build
                    # (CCA DAT-001).
                    _log.exception("erasing the failed build's cached embeddings failed for tenant %r", self.tenant_id)
        finally:
            try:
                self.fail(generation_id, _failure(exc))
            except InvalidGenerationTransition:
                pass

    def _refresh_chunk_statistics(self) -> bool:
        """Refresh the planner's view of the generation just written. Best-effort; never raises.

        A finished build has just added a whole generation to `recall_chunks_v1`, a table every
        tenant and every retained generation share. Autovacuum re-analyzes only once about 10% of
        that table has changed, and one generation is usually far less: measured read-only on
        the serving host on 2026-09-23, the active memory generation held 11,825 rows of about 410,000
        (57 generations), `n_mod_since_analyze` was exactly 11,825, and the planner estimated 41
        rows for it. Until unrelated churn crosses the threshold, every query scoped to the new
        generation (validation, calibration, and then every search after promotion) is planned
        against statistics that do not know it exists.

        `PgVectorStore.analyze_if_stale` is deliberately not reused: it mirrors autovacuum's own
        threshold, so it would decline here for the same reason autovacuum does. A fresh
        generation is unanalyzed by construction, so the refresh is unconditional.

        Best-effort for the same reasons as `PgVectorStore.analyze`: every row is already written
        and validated state is recorded, so a statistics refresh that did not land must not turn a
        correct build into a failed one, and autovacuum still refreshes in the background. A role
        that does not own the table gets `WARNING: permission denied` and a normal return, which
        is the pre-existing behaviour and leaves nothing broken. The ordinary statement timeout
        stays in force, since ANALYZE samples a bounded number of rows whatever the table's size.

        The graph tables have the same problem and get the same refresh, each statement on its
        own so one failure does not skip the rest. Measured on the serving host on 2026-11-27: the code and
        docs generations went live after the last autoanalyze of `recall_graph_entities_v1`,
        the planner estimated 1 entity row for each (they held 4,538 and 3,144), and the
        dashboard's corpus graph statement ran past 300 s on code; after this ANALYZE, 1.5 s.
        """
        refreshed = True
        for statement in (CHUNK_STATISTICS_SQL, *GRAPH_STATISTICS_SQL):
            try:
                with self._connect() as conn:
                    conn.execute(statement)
            except psycopg.Error as exc:
                _log.warning("could not refresh planner statistics (%s): %s", statement, exc)
                refreshed = False
        return refreshed
