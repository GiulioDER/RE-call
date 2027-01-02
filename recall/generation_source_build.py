"""Prepare, reuse, and write sources for a PostgreSQL generation build."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast, get_args
from urllib.parse import unquote, urlsplit

import psycopg
from psycopg.types.json import Jsonb

from recall.context import ContextMode, ContextPolicy, StructuredChunk, contextual_passages
from recall.build_progress import BuildPlan
from recall.cache import (
    EMBEDDING_TEXT_DIGEST_KEY,
    text_digest,
)
from recall.document import parse_document
from recall.derived_fences import has_legacy_derived_block
from recall.records import admit_record
from recall.relative_dates import admit_said_at, said_at_by_piece
from recall.rule_scope import RULE_SCOPE_KEY, SCOPE_KEY, admit_rule_scope
from recall.embedding_registry import CONTEXT_POLICY_VERSION, context_version_for
from recall.embeddings import (
    Embedder,
    EmbeddingProfile,
    embedding_profile,
    embedding_profile_id,
)
from recall.generation_lifecycle import (
    READABLE_GENERATION_STATES,
)
from recall.generation_types import (
    GenerationError,
)
from recall.extraction import (
    ExtractedBlock,
    ExtractedDocument,
    _decode_text,
    chunk_extracted_document,
    strip_nul_from_blocks,
)
from recall.frontmatter import (
    RECORD_KEY,
    SUPERSEDES,
    legacy_pairing_differs,
    validity_bounds,
    with_provenance,
)
from recall.index_fingerprint import METADATA_RULE_VERSION
from recall.lineage import (
    IndexManifestV1,
    PipelineIdentity,
    canonical_json,
    canonical_sha256,
)
from recall.manifest_types import ManifestObjectV1
from recall.object_readers import ObjectReader, VerifiedObject
from recall.observability import get_logger
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import Chunk

_log = get_logger("generations")


def lock_generation_publication(conn: psycopg.Connection, tenant_id: str, *, shared: bool) -> None:
    """Lock a publisher's transaction or GC's dedicated autocommit connection for one tenant."""
    key = f"recall-generation-publication\x1f{tenant_id}"
    if shared:
        conn.execute("SELECT pg_advisory_xact_lock_shared(hashtextextended(%s, 0))", (key,))
    else:
        # The ledger writes through another connection. Keep this dedicated session alive until
        # it closes, without leaving an idle transaction open while the ledger commits.
        conn.execute("SET idle_session_timeout = 0; SET lock_timeout = '20s'")
        conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))

Chunker = Callable[[str], list[str]]

DEFAULT_TABLE_MAX_CHARS = 800
DEFAULT_TABLE_OVERLAP = 80


def _context_policy_for_pipeline(pipeline: PipelineIdentity) -> ContextPolicy:
    """Resolve and validate the contextual passage policy recorded in a pipeline."""
    mode = pipeline.embedder.context_mode
    # The registry's own vocabulary and derivation, not a copy: this was the last inline copy of
    # `context_version_for` (the Indexer's was removed for the same reason), so a bump of
    # `CONTEXT_POLICY_VERSION` would have refused every context-profile build here (CCA CODE-001).
    if mode not in get_args(ContextMode):
        raise GenerationError(f"pipeline context mode is unsupported: {mode!r}")
    expected = context_version_for(cast(ContextMode, mode))
    if pipeline.embedder.context_version != expected:
        raise GenerationError(
            f"pipeline context version {pipeline.embedder.context_version!r} does not match "
            f"context mode {mode!r}"
        )
    return ContextPolicy(mode=cast(ContextMode, mode), version=CONTEXT_POLICY_VERSION)


def _context_source(uri: str) -> str:
    """Turn an immutable object URI into the safe root relative label used in passages."""
    parsed = urlsplit(uri)
    if parsed.scheme == "s3":
        return parsed.path.lstrip("/")
    if parsed.scheme == "file":
        return PurePosixPath(parsed.path).name
    return uri


def _secure_generation_text(
    source: str,
    text: str,
    blocks: tuple[ExtractedBlock, ...],
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
) -> tuple[str, tuple[ExtractedBlock, ...]]:
    """Apply the generation write boundary before parsing, chunking, or embedding."""

    if policy is None:
        return text, blocks
    if context is None:
        raise GenerationError("source security policy requires an access context")
    decision = policy.decide(source, context)
    secured_text, _ = policy.redact_with_decision(text, decision)
    secured_blocks = tuple(
        replace(block, text=policy.redact_with_decision(block.text, decision)[0]) for block in blocks
    )
    return secured_text, secured_blocks


def _decoded_secure_text(
    entry: ManifestObjectV1,
    relative_source: str,
    verified: VerifiedObject,
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
    *,
    preserve_bom: bool = False,
) -> tuple[str, tuple[ExtractedBlock, ...]]:
    """A fetched object's text as generation build reads it: UTF 8, NUL free, then secured."""
    try:
        text = verified.data.decode("utf-8" if preserve_bom else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GenerationError(f"{entry.uri} is not valid UTF-8 text") from exc
    # The blocks too: a document with table blocks is chunked from them rather than from `text`,
    # so an unstripped NUL there failed the build at the database.
    blocks, removed = strip_nul_from_blocks(verified.blocks)
    if removed:
        _log.warning(
            "stripped %d NUL byte(s) from the extracted blocks of %s: PostgreSQL text columns "
            "cannot store them",
            removed, entry.uri,
        )
    return _secure_generation_text(
        relative_source, text.replace("\x00", ""), blocks, policy, context
    )


@dataclass(frozen=True)
class _PreparedSource:
    entry: Any
    chunks: list[Chunk]
    embedding_texts: list[str]
    group_key: str


@dataclass(frozen=True)
class _SourceBuildPreparation:
    tombstoned: bool = False
    reused_chunks: int = 0
    source_chunks: tuple[list[Chunk], list[str]] | None = None


@dataclass(frozen=True)
class _BuildInputs:
    """What every source of one build shares, resolved and checked once before the first."""

    pipeline: PipelineIdentity
    chunker: Chunker
    context_policy: ContextPolicy
    provenance: dict | None
    relative_paths: dict[str, str]
    security_policy_digest: str | None
    security_policy_build_digest: str | None
    security_policy: SourceSecurityPolicy | None
    security_context: AccessContext | None
    grouped_passages: bool
    group_keys: dict[str, str]
    group_fingerprints: dict[str, str]


def _context_groups(
    manifest: "IndexManifestV1", runtime_profile: EmbeddingProfile, grouped_passages: bool,
    excluded_sources: set[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Each object's context group, and each group's fingerprint when the embedder groups passages."""
    group_keys = {
        entry.uri: (entry.context_group_id or entry.uri) for entry in manifest.objects
    }
    group_fingerprints: dict[str, str] = {}
    if grouped_passages:
        grouping_policy = str(
            dict(runtime_profile.dependencies).get(
                "grouping_policy", "manifest-context-group-v1"
            )
        )
        members: dict[str, list[Any]] = {}
        for entry in manifest.objects:
            values = members.setdefault(group_keys[entry.uri], [])
            if excluded_sources is None or entry.uri not in excluded_sources:
                values.append(entry)
        group_fingerprints = {
            key: canonical_sha256(
                {
                    "grouping_policy": grouping_policy,
                    "group_id": key,
                    "members": [
                        {"uri": item.uri, "version_id": item.version_id, "sha256": item.sha256}
                        for item in values
                    ],
                }
            )
            for key, values in members.items()
        }
    return group_keys, group_fingerprints


#: The media types whose body is derived by `parse_frontmatter`. Anything else is chunked as it
#: arrived, so the frontmatter pairing rule cannot have moved its body.
_MARKDOWN_MEDIA_TYPES = frozenset({"text/markdown", "text/x-markdown"})
_BODY_RULE_VERSION_KEY = "body_rule_version"
_BODY_RULE_VERSION = "body-evidence-2026-11-01"
_METADATA_RULE_VERSION_KEY = "metadata_rule_version"
#: `SourceSecurityPolicy.build_digest` the chunk was built under. Reuse requires it, not the read
#: side `security_policy_digest` alone, so text an older redaction rule stored is rebuilt.
_POLICY_BUILD_DIGEST_KEY = "security_policy_build_digest"
#: Bump whenever the code that derives chunk metadata from a document changes, so sources whose
#: bytes are unchanged are re-derived instead of reused.
_METADATA_RULE_VERSION = METADATA_RULE_VERSION
_SCOPE_METADATA_RULE_VERSION = "rule-scope-2026-12-16"
#: The rule before `scope`, under which the parser learned `recall_record` (`recall.records`).
#: Two changes since it moved derived metadata without moving any reuse term (pipeline
#: fingerprint, body rule, policy digests, context group, sha256). Which `recall_record` is
#: admitted (#1064, 2026-10-29): a repeated key is refused, an integer written `1.0` accepted.
#: And which `supersedes` references name one memo (#1766, 2026-12-10): `a/notes.md` and `b/notes.md`
#: were stored as the first alone.
_RECORD_METADATA_RULE_VERSION = "recall-record-2026-10-21"
#: The rule before `recall_record`. Two changes between it and the next moved derived metadata
#: the same way: the record parser (#977) and the reading of `supersedes` (#864, 2026-10-02: a
#: block sequence, a repeated key or a flow list stored under this rule reads differently now).
_PRE_RECORD_METADATA_RULE_VERSION = "relative-file-paths-2026-08-29"
#: Every change named above acts only on a markdown document whose front matter declares the key,
#: so every other source's chunks stamped with an earlier version are still what this code
#: derives: `_reuse_source` accepts them and restamps them. Refusing them would re-derive, and
#: re-embed through any cache miss, every source of every tenant. A later bump narrows the same
#: way only after checking every un-fingerprinted derivation change since the rule it accepts.
_METADATA_RULE_VERSIONS = (
    _METADATA_RULE_VERSION, _SCOPE_METADATA_RULE_VERSION,
    _RECORD_METADATA_RULE_VERSION, _PRE_RECORD_METADATA_RULE_VERSION,
)
#: The front matter keys those changes read, as written and as `parse_document` returns them.
_REREAD_KEYS = {SCOPE_KEY: RULE_SCOPE_KEY, RECORD_KEY: RECORD_KEY, SUPERSEDES: SUPERSEDES}


def manifest_relative_paths(
    manifest: "IndexManifestV1", *, local_root: Path | None = None,
) -> dict[str, str]:
    """Name manifest sources relative to a fixed local root or the manifest's common directory."""
    if local_root is not None:
        from recall.confinement import within
        from recall.object_access import local_path_for

        root = local_root.resolve()
        paths: dict[str, str] = {}
        for entry in manifest.objects:
            local_path = within(root, local_path_for(entry.uri))
            if local_path is None:
                raise ValueError("manifest source is outside the configured upload root")
            paths[entry.uri] = local_path.relative_to(root).as_posix()
        return paths
    parts = [urlsplit(entry.uri) for entry in manifest.objects]
    if not parts:
        return {}
    origins = {(part.scheme, part.netloc) for part in parts}
    names = {entry.uri: PurePosixPath(urlsplit(entry.uri).path).name for entry in manifest.objects}
    if len(origins) != 1:
        return names
    directories = [PurePosixPath(part.path).parent.parts for part in parts]
    shared: list[str] = []
    for segments in zip(*directories):
        if len(set(segments)) != 1:
            break
        shared.append(segments[0])
    prefix = PurePosixPath(*shared) if shared else None
    if prefix is None:
        return names
    relative: dict[str, str] = {}
    for entry, part in zip(manifest.objects, parts):
        path = PurePosixPath(part.path)
        try:
            relative[entry.uri] = path.relative_to(prefix).as_posix()
        except ValueError:
            relative[entry.uri] = path.name
    return relative


def _metadata_rules_accepted(media_type: str, text: str | None) -> tuple[str, ...]:
    """The metadata rule versions a source's earlier chunks may carry and still be reused.

    Scoped memos and unread markdown require the current rule. Memos with only records or
    supersession references can also reuse the first scope rule, which already read those keys
    the current way. Everything else can reuse any recognized version.
    """
    if media_type not in _MARKDOWN_MEDIA_TYPES:
        return _METADATA_RULE_VERSIONS
    if text is None:
        return (_METADATA_RULE_VERSION,)
    if any(key in text for key in _REREAD_KEYS):
        keys = parse_document(text).meta.keys() & _REREAD_KEYS.values()
        if RULE_SCOPE_KEY in keys:
            return (_METADATA_RULE_VERSION,)
        if keys:
            return (_METADATA_RULE_VERSION, _SCOPE_METADATA_RULE_VERSION)
    return _METADATA_RULE_VERSIONS


def _body_rule_changed(media_type: str, text: str) -> bool:
    """True when this object's body moved because the frontmatter pairing rule changed.

    A second freshness guard lives in this module and `recall.index`'s trigger does not reach
    it. `_reuse_source` copies an earlier generation's chunks whenever tenant, URI, object
    sha256 and pipeline fingerprint all match, and it returns BEFORE `parse_frontmatter` runs.
    None of those four terms moved when the pairing rule changed, and `PipelineIdentity` covers
    only the schema version, embedder, chunker and FTS configuration, so an object indexed
    before the fix would carry its truncated chunk set into every generation built after it:
    exactly the "stale forever" outcome the index side trigger exists to prevent.

    Narrow, but NOT symmetric with `recall.index._body_derivation_hash`, and the difference is
    worth stating rather than discovering. That one stores its perturbed fingerprint, so an
    affected file rebuilds once and is skipped afterwards. This is a pure function of the
    object's text with nowhere to record that the rebuild already happened, because reuse is
    keyed on tenant, URI, sha256 and pipeline fingerprint and none of those can carry a body
    rule term. The generation path therefore persists a marker in chunk metadata and requires it
    only for this affected subset, so the first post-fix rebuild runs once and later generations
    can reuse that repaired source.

    Fixed by that marker rather than by a new term in `PipelineIdentity`, which would re-embed
    every corpus, or by a body rule column on the reuse path, which would be a schema change; only
    objects that actually contain the defect pay one rebuild.
    """
    return media_type in _MARKDOWN_MEDIA_TYPES and (
        legacy_pairing_differs(text) or has_legacy_derived_block(text)
    )


def _source_metadata(
    inputs: _BuildInputs, entry: ManifestObjectV1, verified: VerifiedObject, text: str
) -> tuple[dict[str, Any], str]:
    """The metadata every chunk of a source carries, and the body its pieces are cut from."""
    metadata: dict[str, Any] = dict(verified.metadata)
    body = text
    if entry.media_type in _MARKDOWN_MEDIA_TYPES:
        # Not optional. `recall index` is refused under RECALL_ENV=production
        # (`resolve_runtime_route` forces the generation route there, which `_cmd_index` in
        # `recall.cli_commands.index_cmd` refuses), so hooking only the index path would
        # leave the one build path that runs in production reading derived blocks as evidence.
        document = parse_document(text)
        admitted = admit_rule_scope(admit_record(document.meta, entry.uri), entry.uri)
        body = document.human_body
        metadata = {**metadata, **admit_said_at(admitted, body, entry.uri)}
        try:
            validity_bounds(metadata)
        except ValueError as exc:
            raise GenerationError(f"{entry.uri}: {exc}") from exc
    # Stamped here, after frontmatter has been read and before any chunk is built,
    # so every chunk of every document carries it and no document can override it.
    metadata = with_provenance(metadata, inputs.provenance or {})
    metadata[_METADATA_RULE_VERSION_KEY] = _METADATA_RULE_VERSION
    return metadata, body


def _source_pieces(
    inputs: _BuildInputs,
    entry: ManifestObjectV1,
    verified: VerifiedObject,
    text: str,
    body: str,
    metadata: dict[str, Any],
    redacted_blocks: Any,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Cut a source into pieces: by its tables, by the anchored chunker, or by the plain one."""
    chunker = inputs.chunker
    has_structured_tables = (
        entry.media_type not in _MARKDOWN_MEDIA_TYPES
        and bool(verified.blocks)
        and any(block.kind == "table" for block in verified.blocks)
    )
    if has_structured_tables:
        configuration = inputs.pipeline.chunker.configuration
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
        return [piece for piece, _ in typed_chunks], [chunk_meta for _, chunk_meta in typed_chunks]
    if callable(getattr(chunker, "pieces", None)):
        # The anchored code chunker needs the file and the repository, which the text does
        # not carry. The path is the one `_source_chunk` stores as `file`, decoded, since a
        # manifest URI is percent-encoded and an anchor names the path as the repository
        # spells it.
        typed_pieces = chunker.pieces(  # type: ignore[attr-defined]
            body,
            file=unquote(inputs.relative_paths[entry.uri]),
            repo=(inputs.provenance or {}).get("project"),
        )
        return [piece for piece, _ in typed_pieces], [piece_meta for _, piece_meta in typed_pieces]
    pieces = chunker(body)
    return pieces, [{} for _ in pieces]


def _source_chunk(
    inputs: _BuildInputs,
    entry: ManifestObjectV1,
    ordinal: int,
    piece: str,
    piece_metadata: dict[str, Any],
    structured_chunk: StructuredChunk | None,
    embedding_text: str,
    body_rule_changed: bool,
) -> Chunk:
    """One chunk of a source: its content-addressed id and the metadata the build stamps on it."""
    pipeline = inputs.pipeline
    security_policy_digest = inputs.security_policy_digest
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
    return Chunk(
        id=chunk_id,
        source=entry.uri,
        text=piece,
        metadata={
            **piece_metadata,
            **(
                {_BODY_RULE_VERSION_KEY: _BODY_RULE_VERSION}
                if body_rule_changed
                else {}
            ),
            "file": inputs.relative_paths[entry.uri],
            "ord": ordinal,
            "content_hash": entry.sha256,
            **(
                {
                    "security_policy_digest": security_policy_digest,
                    _POLICY_BUILD_DIGEST_KEY: inputs.security_policy_build_digest,
                }
                if security_policy_digest is not None
                else {}
            ),
            "object_version_id": entry.version_id,
            "context_mode": inputs.context_policy.mode,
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
                {EMBEDDING_TEXT_DIGEST_KEY: text_digest(embedding_text)}
                if embedding_text != piece
                else {}
            ),
            **(
                {"embedding_profile": pipeline.embedder.profile_id}
                if pipeline.embedder.profile_id is not None
                else {}
            ),
            **(
                {
                    "context_group_id": inputs.group_keys[entry.uri],
                    "context_group_fingerprint": inputs.group_fingerprints[
                        inputs.group_keys[entry.uri]
                    ],
                }
                if inputs.grouped_passages
                else {}
            ),
        },
    )


class GenerationSourceBuildMixin:
    if TYPE_CHECKING:
        tenant_id: str

        def _connect(self) -> AbstractContextManager[psycopg.Connection]: ...

        @staticmethod
        def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None: ...

        def _is_tombstoned(self, conn: psycopg.Connection, source_uri: str) -> bool: ...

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
        security_policy_build_digest: str | None = None,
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
                security_policy_build_digest,
                _POLICY_BUILD_DIGEST_KEY,
                security_policy_build_digest,
                _POLICY_BUILD_DIGEST_KEY,
                security_policy_build_digest,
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
        return self._copy_reused_chunks(
            conn, generation_id, object_version_id, str(source[0]), source_uri, provenance
        )

    def _copy_reused_chunks(
        self,
        conn: psycopg.Connection,
        generation_id: str,
        object_version_id: str,
        source_generation: str,
        source_uri: str,
        provenance: dict | None,
    ) -> int:
        """Copy one source's chunks from `source_generation` into `generation_id`."""
        lock_generation_publication(conn, self.tenant_id, shared=True)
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
                source_generation,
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
        security_policy_build_digest: str | None,
        group_fingerprints: Mapping[str, str] | None,
        cache_enabled: bool,
    ) -> BuildPlan:
        """Estimate, before anything is embedded, how much of this build `_reuse_source` can save.

        Read-only, one connection, and bounded by the generation index: it reads only the
        generations that already carry this pipeline fingerprint, which is the first thing
        `_reuse_source` requires. It then applies the other reuse conditions per object, except
        the current manifest file identity and the markdown body and narrowed metadata rules.
        Those rules need each document's text: a memo declaring one of `_REREAD_KEYS` is counted
        reusable under an earlier rule, which `_reuse_source` refuses, so the count is an upper
        bound.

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
                        "metadata ->> 'security_policy_digest', metadata ->> %s, "
                        "metadata ->> 'context_group_fingerprint' "
                        "FROM recall_chunks_v1 "
                        "WHERE tenant_id = %s AND generation_id = ANY(%s)",
                        (
                            _METADATA_RULE_VERSION_KEY,
                            _POLICY_BUILD_DIGEST_KEY,
                            self.tenant_id,
                            generations,
                        ),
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
        available: dict[tuple[str, str], list[tuple[Any, Any, Any, Any]]] = {}
        for uri, sha, rule, digest, build_digest, group in rows:
            available.setdefault((str(uri), str(sha)), []).append((rule, digest, build_digest, group))
        reusable = 0
        for entry in manifest.objects:
            wanted_group = group_fingerprints.get(entry.uri) if group_fingerprints else None
            if any(
                rule in _METADATA_RULE_VERSIONS
                and digest == security_policy_digest
                and build_digest == security_policy_build_digest
                and (wanted_group is None or group == wanted_group)
                for rule, digest, build_digest, group in available.get((entry.uri, entry.sha256), [])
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
        lock_generation_publication(conn, self.tenant_id, shared=True)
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

    def _check_build_identity(
        self,
        pipeline: PipelineIdentity,
        embedder: Embedder,
        security_policy: SourceSecurityPolicy | None,
        security_context: AccessContext | None,
    ) -> tuple[EmbeddingProfile, ContextPolicy, str, str | None]:
        """Refuse a build whose embedder, context or security inputs do not match the pipeline."""
        if embedder.dim != pipeline.embedder.dimension:
            raise GenerationError(
                f"embedder dimension {embedder.dim} does not match pipeline identity "
                f"{pipeline.embedder.dimension}"
            )
        if embedder.name != pipeline.embedder.model:
            raise GenerationError(
                f"embedder implementation {embedder.name!r} does not match pipeline model "
                f"{pipeline.embedder.model!r}"
            )
        runtime_profile = embedding_profile(embedder)
        if pipeline.embedder.profile_id is not None:
            if embedding_profile_id(embedder) != pipeline.embedder.profile_id:
                raise GenerationError(
                    f"embedder profile {embedding_profile_id(embedder)!r} does not match "
                    f"pipeline profile {pipeline.embedder.profile_id!r}"
                )
            if runtime_profile.context_version != pipeline.embedder.context_version:
                raise GenerationError(
                    f"embedder context {runtime_profile.context_version!r} does not match "
                    f"pipeline context {pipeline.embedder.context_version!r}"
                )
            if (
                pipeline.embedder.profile_fingerprint is not None
                and runtime_profile.fingerprint() != pipeline.embedder.profile_fingerprint
            ):
                raise GenerationError(
                    "embedder profile fingerprint does not match the pipeline identity"
                )
        context_policy = _context_policy_for_pipeline(pipeline)
        fts_language = pipeline.fts_configuration.get("language")
        if not isinstance(fts_language, str):
            raise GenerationError("pipeline FTS language is malformed")
        if security_policy is not None:
            if security_context is None:
                raise GenerationError(
                    "source security policy requires an access context for generation builds"
                )
            if security_context.tenant != self.tenant_id:
                raise GenerationError("source security context tenant does not match generation")
        security_policy_digest = security_policy.digest if security_policy is not None else None
        return runtime_profile, context_policy, fts_language, security_policy_digest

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
        metadata, body = _source_metadata(inputs, entry, verified, text)
        pieces, piece_metadata = _source_pieces(
            inputs, entry, verified, text, body, metadata, redacted_blocks
        )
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
                inputs.context_policy,
            )
        source_metadata = said_at_by_piece(metadata, body, pieces)
        chunks: list[Chunk] = []
        for ordinal, piece in enumerate(pieces):
            chunks.append(
                _source_chunk(
                    inputs,
                    entry,
                    ordinal,
                    piece,
                    {**source_metadata[ordinal], **piece_metadata[ordinal]},
                    structured[ordinal] if structured else None,
                    embedding_texts[ordinal],
                    body_rule_changed,
                )
            )
        return chunks, embedding_texts

    def _prepare_or_reuse_source(
        self,
        generation_id: str,
        reader: ObjectReader,
        entry: ManifestObjectV1,
        relative_source: str,
        fetch_original: object,
        inputs: _BuildInputs,
        unreused_groups: set[str],
    ) -> _SourceBuildPreparation:
        """Verify the source, try locked reuse, and prepare new chunks when needed."""
        # Reuse is decided from the verified manifest bytes; only markdown also needs
        # its text first (`_body_rule_changed`). So for any other type, on a reader that
        # can separate the two, extraction (pdfplumber, for a PDF) waits until the source
        # is known NOT to be reused. The bytes are verified before reuse either way.
        extract = getattr(reader, "_extract", None)
        anchored_python = (
            callable(getattr(inputs.chunker, "pieces", None))
            and PurePosixPath(unquote(relative_source)).suffix == ".py"
        )
        extract_after_reuse = (
            entry.media_type not in _MARKDOWN_MEDIA_TYPES
            and callable(fetch_original)
            and callable(extract)
        )
        if extract_after_reuse:
            assert callable(fetch_original)
            original = fetch_original(entry)
        else:
            verified = reader.fetch(entry)
            text, redacted_blocks = _decoded_secure_text(
                entry, relative_source, verified, inputs.security_policy, inputs.security_context,
                preserve_bom=anchored_python,
            )

        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, entry.uri)
            if self._is_tombstoned(conn, entry.uri):
                return _SourceBuildPreparation(tombstoned=True)
            body_rule_changed = not extract_after_reuse and _body_rule_changed(
                entry.media_type, text
            )
            reused = 0
            if not (inputs.grouped_passages and inputs.group_keys[entry.uri] in unreused_groups):
                reused = self._reuse_source(
                    conn,
                    generation_id,
                    inputs.pipeline.fingerprint,
                    entry.uri,
                    entry.sha256,
                    entry.version_id,
                    expected_file=relative_source,
                    require_body_rule_version=(
                        _BODY_RULE_VERSION if body_rule_changed else None
                    ),
                    accepted_metadata_rules=_metadata_rules_accepted(
                        entry.media_type, None if extract_after_reuse else text
                    ),
                    security_policy_digest=inputs.security_policy_digest,
                    security_policy_build_digest=inputs.security_policy_build_digest,
                    context_group_fingerprint=(
                        inputs.group_fingerprints[inputs.group_keys[entry.uri]]
                        if inputs.grouped_passages
                        else None
                    ),
                    require_code_anchor_repo=anchored_python,
                    code_anchor_repo=(inputs.provenance or {}).get("project"),
                    provenance=inputs.provenance,
                )
            if reused:
                return _SourceBuildPreparation(reused_chunks=reused)

        if extract_after_reuse:
            assert callable(extract)
            # Code anchors describe the verified source, whose outer whitespace and BOM
            # extraction would discard. Authorization and redaction still run below.
            verified = extract(entry, original)
            if anchored_python:
                # Keep extraction's validation, bounds and metadata, but hash the source.
                try:
                    source_text = original.data.decode("utf-8")
                except UnicodeDecodeError:
                    # The extracting reader also accepts legacy text encodings. Decode
                    # as it does, without the document-level whitespace trimming.
                    source_text = _decode_text(original.data)
                verified = replace(verified, data=source_text.encode("utf-8"))
            text, redacted_blocks = _decoded_secure_text(
                entry, relative_source, verified, inputs.security_policy, inputs.security_context,
                preserve_bom=anchored_python,
            )
        source_chunks = self._chunks_for_source(
            inputs, entry, verified, text, redacted_blocks, body_rule_changed
        )
        return _SourceBuildPreparation(source_chunks=source_chunks)
