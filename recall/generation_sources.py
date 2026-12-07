"""`GenerationManager`'s build sources: whether a source's chunks can be reused, the build plan,
writing a source, chunking and embedding one, and the dependency and graph projections a build
writes.

A mixin of `recall.generations.GenerationManager`, split out as a pure move with the rule
versions and helpers these methods read. It never imports `recall.generations`.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import psycopg
from psycopg.types.json import Jsonb

from recall.build_progress import BuildPlan
from recall.cache import (
    EMBEDDING_TEXT_DIGEST_KEY,
    text_digest,
)
from recall.context import ContextPolicy, StructuredChunk, contextual_passages
from recall.dependency_invalidation import (
    build_dependency_projection,
    dependency_key,
    write_dependency_projection,
)
from recall.document import parse_document
from recall.extraction import (
    ExtractedDocument,
    chunk_extracted_document,
)
from recall.frontmatter import (
    validity_bounds,
    with_provenance,
)
from recall.generation_lifecycle import (
    READABLE_GENERATION_STATES,
)
from recall.generation_types import (
    GenerationError,
    GenerationRecord,
)
from recall.lineage import (
    IndexManifestV1,
    PipelineIdentity,
    canonical_json,
)
from recall.manifest import ManifestObjectV1, VerifiedObject
from recall.observability import METRICS
from recall.records import admit_record
from recall.semantic_graph import (
    SemanticGraphProjection,
    build_semantic_graph,
    write_semantic_graph,
)
from recall.supersession import resolve_supersession_graph, supersession_rows_sql
from recall.supersession_records import pg_records
from recall.types import Chunk

Chunker = Callable[[str], list[str]]


DEFAULT_TABLE_MAX_CHARS = 800
DEFAULT_TABLE_OVERLAP = 80


def _context_source(uri: str) -> str:
    """Turn an immutable object URI into the safe root relative label used in passages."""
    parsed = urlsplit(uri)
    if parsed.scheme == "s3":
        return parsed.path.lstrip("/")
    if parsed.scheme == "file":
        return PurePosixPath(parsed.path).name
    return uri


@dataclass(frozen=True)
class _BuildInputs:
    """What every source of one build shares, resolved and checked once before the first."""

    pipeline: PipelineIdentity
    chunker: Chunker
    context_policy: ContextPolicy
    provenance: dict | None
    relative_paths: dict[str, str]
    security_policy_digest: str | None
    grouped_passages: bool
    group_keys: dict[str, str]
    group_fingerprints: dict[str, str]


#: The media types whose body is derived by `parse_frontmatter`. Anything else is chunked as it
#: arrived, so the frontmatter pairing rule cannot have moved its body.
_MARKDOWN_MEDIA_TYPES = frozenset({"text/markdown", "text/x-markdown"})
_BODY_RULE_VERSION_KEY = "body_rule_version"
_BODY_RULE_VERSION = "body-evidence-2026-11-01"
_METADATA_RULE_VERSION_KEY = "metadata_rule_version"
#: Bump whenever the code that derives chunk metadata from a document changes, so sources whose
#: bytes are unchanged are re-derived instead of reused. "recall-record-2026-10-21": the parser
#: learned `recall_record` (`recall.records`), the previous value being
#: "relative-file-paths-2026-08-29".
_METADATA_RULE_VERSION = "recall-record-2026-10-21"
#: The rule before `recall_record`. Two changes since it move derived metadata without moving
#: any reuse term (pipeline fingerprint, body rule, policy digest, context group, sha256): the
#: record parser (#977) and the reading of `supersedes` (#864, 2026-10-02, which bumped nothing:
#: a block sequence, a repeated key or a flow list stored under this rule reads differently now).
#: Both act only on a markdown document whose front matter declares the key, so every other
#: source's chunks stamped with this version are still what this code derives: `_reuse_source`
#: accepts them and restamps them. The global bump re-derived, and re-embedded through any cache
#: miss, every source of every tenant. A later bump narrows the same way only after checking,
#: as here, every un-fingerprinted derivation change since the rule it accepts.
_PRE_RECORD_METADATA_RULE_VERSION = "relative-file-paths-2026-08-29"


class GenerationSourceMixin:
    if TYPE_CHECKING:  # what this mixin uses of the manager it is mixed into
        tenant_id: str

        def _connect(self) -> AbstractContextManager[psycopg.Connection]: ...

        def _generation_chunks(self, conn: psycopg.Connection, generation_id: str) -> list[Chunk]: ...

        def _require_generation(
            self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
        ) -> GenerationRecord: ...

    def _reuse_source(
        self,
        conn: psycopg.Connection,
        generation_id: str,
        pipeline_fingerprint: str,
        source_uri: str,
        source_sha256: str,
        object_version_id: str,
        *,
        expected_file: str,
        require_body_rule_version: str | None = None,
        accepted_metadata_rules: Sequence[str] = (_METADATA_RULE_VERSION,),
        security_policy_digest: str | None = None,
        context_group_fingerprint: str | None = None,
        require_code_anchor_repo: bool = False,
        code_anchor_repo: str | None = None,
        provenance: dict | None = None,
    ) -> int:
        source = conn.execute(
            "SELECT c.generation_id FROM recall_chunks_v1 c "
            "JOIN recall_generations g "
            "ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
            "WHERE c.tenant_id = %s AND c.source_uri = %s AND c.source_sha256 = %s "
            # A manifest's common root can change while this source's bytes and pipeline do
            # not. Every copied chunk must carry the current derived identity, including when
            # an older generation contains inconsistent file metadata within one source.
            "AND NOT EXISTS (SELECT 1 FROM recall_chunks_v1 prior "
            "WHERE prior.tenant_id = c.tenant_id AND prior.generation_id = c.generation_id "
            "AND prior.source_uri = c.source_uri "
            "AND prior.metadata ->> 'file' IS DISTINCT FROM %s) "
            "AND ((%s::text IS NULL AND c.metadata ->> %s IS NULL) "
            "OR (%s::text IS NOT NULL AND c.metadata ->> %s = %s)) "
            "AND c.metadata ->> %s = ANY(%s) "
            "AND ((%s::text IS NULL AND c.metadata ->> %s IS NULL) "
            "OR (%s::text IS NOT NULL AND c.metadata ->> %s = %s)) "
            "AND (%s::text IS NULL OR c.metadata ->> %s = %s) "
            "AND (NOT %s OR c.metadata -> 'code_anchor' ->> 'repo' "
            "IS NOT DISTINCT FROM %s::text) "
            "AND g.pipeline_fingerprint = %s AND g.state = ANY(%s) "
            "ORDER BY g.activated_at DESC NULLS LAST, g.created_at DESC LIMIT 1",
            (
                self.tenant_id,
                source_uri,
                source_sha256,
                expected_file,
                require_body_rule_version,
                _BODY_RULE_VERSION_KEY,
                require_body_rule_version,
                _BODY_RULE_VERSION_KEY,
                require_body_rule_version,
                _METADATA_RULE_VERSION_KEY,
                list(accepted_metadata_rules),
                security_policy_digest,
                "security_policy_digest",
                security_policy_digest,
                "security_policy_digest",
                security_policy_digest,
                context_group_fingerprint,
                "context_group_fingerprint",
                context_group_fingerprint,
                require_code_anchor_repo,
                code_anchor_repo,
                pipeline_fingerprint,
                list(READABLE_GENERATION_STATES),
            ),
        ).fetchone()
        if source is None:
            return 0
        copied = conn.execute(
            "INSERT INTO recall_chunks_v1 "
            "(tenant_id, generation_id, chunk_id, source_uri, object_version_id, "
            "source_sha256, chunk_ordinal, text, metadata, embedding, indexed_at, "
            "first_indexed_at, tsv) "
            "SELECT tenant_id, %s, chunk_id, source_uri, %s, source_sha256, chunk_ordinal, "
            # Restamped with the current rule: a chunk set reused under an earlier rule that the
            # change could not reach is what this rule derives, and a later narrowed bump must
            # see it as such.
            "text, metadata || %s::jsonb || jsonb_build_object('reused_from_generation', generation_id, "
            "%s::text, %s::text), "
            # `tsv` is derived again, never copied: it is this server's stemming of the text, and
            # PostgreSQL 19 stems some words differently from 18 (19 release notes, E.1.3.5).
            "embedding, clock_timestamp(), COALESCE(first_indexed_at, indexed_at), "
            "to_tsvector((SELECT (g.pipeline_identity #>> '{fts_configuration,language}')::regconfig "
            "FROM recall_generations g WHERE g.tenant_id = recall_chunks_v1.tenant_id "
            "AND g.generation_id = recall_chunks_v1.generation_id), text) "
            "FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (
                generation_id,
                object_version_id,
                Jsonb(provenance or {}),
                _METADATA_RULE_VERSION_KEY,
                _METADATA_RULE_VERSION,
                self.tenant_id,
                str(source[0]),
                source_uri,
            ),
        )
        return copied.rowcount

    def _build_plan(
        self,
        manifest: IndexManifestV1,
        pipeline_fingerprint: str,
        *,
        security_policy_digest: str | None,
        group_fingerprints: Mapping[str, str] | None,
        cache_enabled: bool,
    ) -> BuildPlan:
        """Estimate, before anything is embedded, how much of this build `_reuse_source` can save.

        Read-only, one connection, and bounded by the generation index: it reads only the
        generations that already carry this pipeline fingerprint, which is the first thing
        `_reuse_source` requires. It then applies the other reuse conditions per object, except
        the current manifest file identity and the markdown body and narrowed metadata rules.
        Those rules need each document's text: a memo declaring `recall_record` or `supersedes`
        is counted reusable under the rule
        before them, which `_reuse_source` refuses), so the count is an upper bound.

        Best-effort by design: a failure is reported in the plan and never fails the build,
        because the plan only describes the work.
        """
        total = len(manifest.objects)
        active_id: str | None = None
        active_fingerprint: str | None = None
        generations: list[str] = []
        try:
            with self._connect() as conn:
                active = conn.execute(
                    "SELECT s.active_generation_id, g.pipeline_fingerprint "
                    "FROM recall_tenant_state s LEFT JOIN recall_generations g "
                    "ON g.tenant_id = s.tenant_id AND g.generation_id = s.active_generation_id "
                    "WHERE s.tenant_id = %s",
                    (self.tenant_id,),
                ).fetchone()
                if active is not None and active[0] is not None:
                    active_id = str(active[0])
                    active_fingerprint = None if active[1] is None else str(active[1])
                generations = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT generation_id FROM recall_generations "
                        "WHERE tenant_id = %s AND pipeline_fingerprint = %s "
                        "AND state = ANY(%s)",
                        (self.tenant_id, pipeline_fingerprint, list(READABLE_GENERATION_STATES)),
                    ).fetchall()
                ]
                rows = (
                    conn.execute(
                        "SELECT DISTINCT source_uri, source_sha256, metadata ->> %s, "
                        "metadata ->> 'security_policy_digest', "
                        "metadata ->> 'context_group_fingerprint' "
                        "FROM recall_chunks_v1 "
                        "WHERE tenant_id = %s AND generation_id = ANY(%s)",
                        (_METADATA_RULE_VERSION_KEY, self.tenant_id, generations),
                    ).fetchall()
                    if generations
                    else []
                )
        except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: fail-open (the plan describes the build and must never gate it)
            return BuildPlan(
                total=total,
                reusable=None,
                pipeline_fingerprint=pipeline_fingerprint,
                generations_with_fingerprint=len(generations),
                active_generation_id=active_id,
                active_pipeline_fingerprint=active_fingerprint,
                cache_enabled=cache_enabled,
                estimate_error=f"{type(exc).__name__}: {exc}",
            )
        available: dict[tuple[str, str], list[tuple[Any, Any, Any]]] = {}
        for uri, sha, rule, digest, group in rows:
            available.setdefault((str(uri), str(sha)), []).append((rule, digest, group))
        reusable = 0
        for entry in manifest.objects:
            wanted_group = group_fingerprints.get(entry.uri) if group_fingerprints else None
            if any(
                rule in (_METADATA_RULE_VERSION, _PRE_RECORD_METADATA_RULE_VERSION)
                and digest == security_policy_digest
                and (wanted_group is None or group == wanted_group)
                for rule, digest, group in available.get((entry.uri, entry.sha256), [])
            ):
                reusable += 1
        return BuildPlan(
            total=total,
            reusable=reusable,
            pipeline_fingerprint=pipeline_fingerprint,
            generations_with_fingerprint=len(generations),
            active_generation_id=active_id,
            active_pipeline_fingerprint=active_fingerprint,
            cache_enabled=cache_enabled,
        )

    def _first_indexed_by_ordinal(
        self, conn: psycopg.Connection, source_uri: str, source_sha256: str
    ) -> tuple[dict[int, datetime], datetime | None]:
        """The earliest `first_indexed_at` any live generation holds for each chunk of a source,
        and the earliest any of them holds for the source at these exact bytes.

        `first_indexed_at` is the FIRST write, preserved across re-indexing (`recall.trust`,
        `PgVectorStore.replace_sources`), and `_reuse_source` keeps it. A source written here
        instead, because it changed or because the pipeline fingerprint moved, used to take the
        column default, so a rebuild that reused nothing re-stamped the whole tenant with the build
        time: on 2026-09-23 one such build dated 1,663 memory sources to that afternoon.

        Keyed on `(source_uri, chunk_ordinal)`, not `chunk_id`, because a generation chunk id
        hashes the source digest and the pipeline fingerprint and so never survives an edit or a
        pipeline change. That is the identity the legacy indexer's `md5(path:ordinal)` ids carry,
        so an edited source keeps its dates and an ordinal it never had before is new. An erased
        source has no rows left in any generation, so nothing is carried back into it.

        An ordinal is new only when the TEXT is: a source whose bytes never changed but which a
        changed chunker now splits into more chunks had all of that text at its first write, so its
        new ordinals take the earliest date held for those same bytes, the second value returned
        (owner decision 2026-10-28, CCA BUG-001 of #835). Any edit leaves it None, so appended
        text is still dated by the build that first saw it. One query either way.
        """
        by_ordinal: dict[int, datetime] = {}
        unchanged: datetime | None = None
        for ordinal, first, same_bytes in conn.execute(
            "SELECT chunk_ordinal, min(COALESCE(first_indexed_at, indexed_at)), "
            "min(COALESCE(first_indexed_at, indexed_at)) FILTER (WHERE source_sha256 = %s) "
            "FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND source_uri = %s AND generation_id = ANY(ARRAY("
            "SELECT generation_id FROM recall_generations WHERE tenant_id = %s "
            "AND state = ANY(%s))) "
            "GROUP BY chunk_ordinal",
            (
                source_sha256, self.tenant_id, source_uri, self.tenant_id,
                list(READABLE_GENERATION_STATES),
            ),
        ).fetchall():
            if first is not None:
                by_ordinal[int(ordinal)] = first
            if same_bytes is not None and (unchanged is None or same_bytes < unchanged):
                unchanged = same_bytes
        return by_ordinal, unchanged

    def _write_source(
        self,
        conn: psycopg.Connection,
        generation_id: str,
        source_uri: str,
        object_version_id: str,
        source_sha256: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        fts_language: str,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise GenerationError("chunk and embedding counts do not match")
        first_seen, unchanged_first = self._first_indexed_by_ordinal(conn, source_uri, source_sha256)
        # One `executemany` rather than one round trip per chunk: psycopg pipelines it, and the
        # statement and rows are exactly those the per-chunk loop sent.
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO recall_chunks_v1 "
                "(tenant_id, generation_id, chunk_id, source_uri, object_version_id, "
                "source_sha256, chunk_ordinal, text, metadata, embedding, first_indexed_at, tsv) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                "LEAST(%s::timestamptz, clock_timestamp()), to_tsvector(%s::regconfig, %s))",
                [
                    (
                        self.tenant_id,
                        generation_id,
                        chunk.id,
                        source_uri,
                        object_version_id,
                        source_sha256,
                        int(chunk.metadata["ord"]),
                        chunk.text,
                        Jsonb(chunk.metadata),
                        embedding,
                        first_seen.get(int(chunk.metadata["ord"]), unchanged_first),
                        fts_language,
                        chunk.text,
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
        return len(chunks)

    def _chunks_for_source(
        self,
        inputs: _BuildInputs,
        entry: ManifestObjectV1,
        verified: VerifiedObject,
        text: str,
        redacted_blocks: Any,
        body_rule_changed: bool,
    ) -> tuple[list[Chunk], list[str]] | None:
        """The chunks of one fetched source and the texts to embed for them; None when empty."""
        pipeline = inputs.pipeline
        chunker = inputs.chunker
        context_policy = inputs.context_policy
        provenance = inputs.provenance
        relative_paths = inputs.relative_paths
        security_policy_digest = inputs.security_policy_digest
        grouped_passages = inputs.grouped_passages
        group_keys = inputs.group_keys
        group_fingerprints = inputs.group_fingerprints
        metadata: dict[str, Any] = dict(verified.metadata)
        body = text
        if entry.media_type in _MARKDOWN_MEDIA_TYPES:
            # Not optional. `recall index` is refused under RECALL_ENV=production
            # (`resolve_runtime_route` forces the generation route there, which `_cmd_index` in
            # `recall.cli_commands.index_search` refuses), so hooking only the index path would
            # leave the one build path that runs in production reading derived blocks as evidence.
            document = parse_document(text)
            metadata = {**metadata, **admit_record(document.meta, entry.uri)}
            body = document.human_body
            try:
                validity_bounds(metadata)
            except ValueError as exc:
                raise GenerationError(f"{entry.uri}: {exc}") from exc
        # Stamped here, after frontmatter has been read and before any chunk is built,
        # so every chunk of every document carries it and no document can override it.
        metadata = with_provenance(metadata, provenance or {})
        metadata[_METADATA_RULE_VERSION_KEY] = _METADATA_RULE_VERSION
        piece_metadata: list[dict[str, Any]] = []
        has_structured_tables = (
            entry.media_type not in _MARKDOWN_MEDIA_TYPES
            and bool(verified.blocks)
            and any(block.kind == "table" for block in verified.blocks)
        )
        if has_structured_tables:
            configuration = pipeline.chunker.configuration
            max_chars = configuration.get("max_chars", DEFAULT_TABLE_MAX_CHARS)
            overlap = configuration.get("overlap", DEFAULT_TABLE_OVERLAP)
            if type(max_chars) is not int or type(overlap) is not int:
                raise GenerationError("chunker configuration has non integer table bounds")
            extracted_document = ExtractedDocument(
                text,
                str(metadata.get("media_type", entry.media_type)),
                metadata,
                redacted_blocks,
            )
            typed_chunks = chunk_extracted_document(
                extracted_document,
                max_chars=max_chars,
                overlap=overlap,
            )
            pieces = [piece for piece, _ in typed_chunks]
            piece_metadata = [chunk_meta for _, chunk_meta in typed_chunks]
        elif callable(getattr(chunker, "pieces", None)):
            # The anchored code chunker needs the file and the repository, which the text does
            # not carry. The path is the one stored as `file` below, decoded, since a manifest URI
            # is percent-encoded and an anchor names the path as the repository spells it.
            typed_pieces = chunker.pieces(  # type: ignore[attr-defined]
                body,
                file=unquote(relative_paths[entry.uri]),
                repo=(provenance or {}).get("project"),
            )
            pieces = [piece for piece, _ in typed_pieces]
            piece_metadata = [piece_meta for _, piece_meta in typed_pieces]
        else:
            pieces = chunker(body)
            piece_metadata = [{} for _ in pieces]
        if not pieces:
            return None
        structured: list[StructuredChunk] = []
        embedding_texts = list(pieces)
        if entry.media_type in _MARKDOWN_MEDIA_TYPES:
            structured, embedding_texts = contextual_passages(
                text,
                body,
                pieces,
                _context_source(entry.uri),
                context_policy,
            )
        chunks: list[Chunk] = []
        for ordinal, piece in enumerate(pieces):
            structured_chunk = structured[ordinal] if structured else None
            chunk_id = hashlib.sha256(
                canonical_json(
                    {
                        "source_uri": entry.uri,
                        "source_sha256": entry.sha256,
                        "pipeline_fingerprint": pipeline.fingerprint,
                        "ordinal": ordinal,
                        "text": piece,
                    }
                )
            ).hexdigest()
            chunks.append(
                Chunk(
                    id=chunk_id,
                    source=entry.uri,
                    text=piece,
                    metadata={
                        **metadata,
                        **piece_metadata[ordinal],
                        **(
                            {_BODY_RULE_VERSION_KEY: _BODY_RULE_VERSION}
                            if body_rule_changed
                            else {}
                        ),
                        "file": relative_paths[entry.uri],
                        "ord": ordinal,
                        "content_hash": entry.sha256,
                        **(
                            {"security_policy_digest": security_policy_digest}
                            if security_policy_digest is not None
                            else {}
                        ),
                        "object_version_id": entry.version_id,
                        "context_mode": context_policy.mode,
                        "context_version": pipeline.embedder.context_version,
                        "text_start": (
                            structured_chunk.start if structured_chunk is not None else None
                        ),
                        "text_end": (
                            structured_chunk.end if structured_chunk is not None else None
                        ),
                        "heading_hierarchy": (
                            list(structured_chunk.headings)
                            if structured_chunk is not None
                            else []
                        ),
                        # What a forget erases the cache entry by, when the vector was not
                        # embedded from the chunk text (`recall.cache.EMBEDDING_TEXT_DIGEST_KEY`).
                        **(
                            {EMBEDDING_TEXT_DIGEST_KEY: text_digest(embedding_texts[ordinal])}
                            if embedding_texts[ordinal] != piece
                            else {}
                        ),
                        **(
                            {"embedding_profile": pipeline.embedder.profile_id}
                            if pipeline.embedder.profile_id is not None
                            else {}
                        ),
                        **(
                            {
                                "context_group_id": group_keys[entry.uri],
                                "context_group_fingerprint": group_fingerprints[
                                    group_keys[entry.uri]
                                ],
                            }
                            if grouped_passages
                            else {}
                        ),
                    },
                )
            )
        return chunks, embedding_texts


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
