"""Fingerprint inputs used to decide whether an indexed source needs rebuilding."""

from __future__ import annotations

import hashlib

from recall.context import ContextPolicy
from recall.derived_block import has_legacy_derived_block
from recall.document import parse_document
from recall.embeddings import Embedder, embedding_profile
from recall.extraction import STRUCTURED_DOCUMENT_VERSION
from recall.frontmatter import (
    RECORD_KEY,
    SUPERSEDES,
    legacy_pairing_differs,
    reference_path_key,
    supersedes_targets,
)
from recall.rule_scope import RULE_SCOPE_KEY, SCOPE_KEY

#: The version of the rules that derive chunk metadata from a document. The reuse check in
#: `recall.generation_source_build` stamps and compares it.
METADATA_RULE_VERSION = "rule-scope-2026-12-17"


def _body_derivation_hash(raw: str, content_hash: str) -> str:
    """The identity `_index_fingerprint` uses for a file, covering its BODY and not just its bytes.

    Normally `content_hash` itself, returned unchanged. The exception is a file whose leading
    ``---`` used to be paired as a frontmatter fence and no longer is: its bytes are identical,
    but the body `parse_frontmatter` hands to the chunker gained back a whole section. Nothing
    else would ever tell the skip guard to rebuild it, so an existing index would go on serving
    a chunk with that section missing, indefinitely and silently.

    Deliberately NOT another term in `_index_fingerprint`. Widening that tuple changes the
    joined string for EVERY file and re-embeds every corpus, which charges a full re-embed to
    every user for a defect most corpora never contain, and `recall_mcp.service` builds its
    shadow indexer without an embedding cache, so on that path it is a real metered cost. This
    is the narrowest trigger that reaches the affected files: `legacy_pairing_differs` is false
    for everything else, so every other file hashes bit-identically to before.

    `content_hash` itself stays truthful and is what lands in chunk metadata. Perturbing the
    stored value would make `source_raw_hashes()` report a hash that is not the file's.

    The same narrow trigger carries the `recall_record` parser (2026-10-21): a memo declaring one
    re-derives once, so a memo written with a record before this parser was installed gains it
    on the next run instead of being skipped as unchanged. It carries the `scope` parser
    (2026-12-16) in the same way, and the reading of `supersedes` (#1766, 2026-12-10) for a memo
    that names two files of one name in different folders. The generation path's equivalent is
    `recall.generation_source_build._metadata_rules_accepted`.
    """
    if legacy_pairing_differs(raw):
        content_hash = hashlib.sha256(
            f"{content_hash}\x00frontmatter-pairing-2026-08-11".encode()
        ).hexdigest()
    if _declares_record(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00recall-record-2026-10-21".encode()).hexdigest()
    if _declares_scope(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00{METADATA_RULE_VERSION}".encode()).hexdigest()
    if _supersedes_namesakes(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00supersedes-path-2026-12-10".encode()).hexdigest()
    # Unchanged bytes can still carry chunks made before legacy blocks were excluded.
    if has_legacy_derived_block(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00derived-evidence-2026-11-01".encode()).hexdigest()
    return content_hash


def _declares_record(raw: str) -> bool:
    """Whether the front matter declares `recall_record`. A substring test first: this runs on
    every file of every run, and a full parse of files that cannot match would be waste."""
    return RECORD_KEY in raw and RECORD_KEY in parse_document(raw).meta


def _declares_scope(raw: str) -> bool:
    """Whether the front matter declares a top-level `scope`, valid or not: the parser keeps a
    marker for a malformed one. The substring test comes first, as in `_declares_record`."""
    return SCOPE_KEY in raw and RULE_SCOPE_KEY in parse_document(raw).meta


def _supersedes_namesakes(raw: str) -> bool:
    """Whether two `supersedes` references share a file name, as `a/notes.md` and `b/notes.md` do.

    Until #1766 such references were compared by file name alone, so every one after the first was
    dropped. No other memo lost a reference, so no other one is read again. Older changes to the
    reading of `supersedes` and `recall_record` need no term here: `STRUCTURED_DOCUMENT_VERSION`
    moved after them (2026-11-01), and that re-indexed every file.
    """
    if SUPERSEDES not in raw:
        return False
    targets = supersedes_targets(parse_document(raw).meta.get(SUPERSEDES))
    return len({reference_path_key(target).rpartition("/")[2] for target in targets}) < len(targets)


def _index_fingerprint(
    content_hash: str,
    embedder: Embedder,
    context_policy: ContextPolicy,
    security_policy_digest: str | None = None,
    context_group_id: str | None = None,
) -> str:
    """What "this file is already indexed under this configuration" means, in one place.

    It covers the file's bytes plus the COMPLETE embedding identity that produced the vector and
    the context mode and version that built its passage. A fingerprint omitting any of those
    would let a profile switch look like a no-op.

    ⚠️ **This hashes `EmbeddingProfile.fingerprint()`, not `embedding_profile_id()`, and that
    changed in 2026-08.** The id is one field of an identity, and the skip guard was treating it
    as the whole of it, so any two embedders sharing an id were indistinguishable here. That was
    not hypothetical: until `92619999` the no-identity path minted `bge-small-symmetric-v1` for
    every unregistered model, and a 384-dimension corpus and a 1024-dimension corpus produced
    EQUAL fingerprints for the same file, so a model swap read as a no-op and the stale vectors
    stayed. Fixing the id closed the reachable case; it left the guard still trusting one field.
    `cache_key` in `recall/cache.py` has always keyed on the whole profile for exactly this
    reason, and its docstring says why: "The ID alone is not an identity".

    What this now inherits, deliberately, is every field of that identity, INCLUDING
    `dependencies`. So an inference-library upgrade or an ONNX execution-provider change
    (CPU to CUDA) re-fingerprints the corpus and re-embeds it. That is the same trade
    `EmbeddingProfile.fingerprint` already makes for the cache, made for the same reason:
    a runtime change is free to move the last bits of a vector and neither a cache nor a skip
    guard can tell. The two now agree rather than disagreeing.

    `ContextPolicy.max_tokens` is covered too, as of the same change. It selects a different rung
    of `contextual_passages`' degradation ladder, so two policies differing only in it build
    different passages, and they used to hash equal and skip the second. It was carried as a known
    gap for one reason only, that fixing it re-fingerprints every corpus; that cost is being paid
    here anyway, and deferring it again would have charged a SECOND full re-embed later for a
    one-term change. It is stringified, so `None` (the shipped value everywhere, since
    `context_policy_for_profile` never sets it) stays distinct from any integer.

    ⚠️ `ContextPolicy.tokenizer` is still NOT covered, and this one is deliberate rather than
    deferred. It changes the passage exactly as `max_tokens` does, but it is a CALLABLE with no
    identity that is stable across processes: `__qualname__` collides for closures and lambdas,
    and `id()` differs on every run. A term that is merely unstable would be far worse than a
    missing one, because the fingerprint would differ from itself and re-embed the whole corpus on
    every single run, silently and forever. A stable tokenizer identity has to be supplied by the
    caller before this can be closed.

    One derivation because it is consumed twice, in two methods: the skip guard in `_index_path`
    reads it to decide whether to do the work, and `_queue_chunks` stores it so the NEXT run's skip
    guard can. When the shadow's copy of this was inline in the write path only, the skip
    guard had no shadow term at all and an attached shadow was never filled.
    """
    fields = [
        content_hash,
        STRUCTURED_DOCUMENT_VERSION,
        embedding_profile(embedder).fingerprint(),
        context_policy.mode,
        context_policy.version,
        str(context_policy.max_tokens),
    ]
    if security_policy_digest is not None:
        fields.extend(("security-policy", security_policy_digest))
    if callable(getattr(embedder, "embed_document_groups", None)):
        fields.extend(("context-group", context_group_id or ""))
    return hashlib.sha256("\x00".join(fields).encode("utf-8")).hexdigest()
