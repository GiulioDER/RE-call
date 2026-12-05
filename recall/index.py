from __future__ import annotations

import errno
import hashlib
import os
import stat as stat_module
from collections.abc import Callable, Iterable, Mapping, Set as AbstractSet
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from itertools import accumulate
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import uuid4

from recall.anchors import code_sha, normalize, resolve_symbols
from recall.cache import EMBEDDING_TEXT_DIGEST_KEY, EmbeddingCache, embed_with_cache, text_digest
from recall.confinement import within
from recall.context import ContextPolicy, StructuredChunk, contextual_passages
from recall.embedding_registry import context_version_for
from recall.control_plane import ControlPlane
from recall.document import parse_document
from recall.derived_block import has_legacy_derived_block
from recall.embeddings import (
    LEGACY_UNVERIFIED_DIGEST,
    Embedder,
    embed_document_groups,
    embedding_profile,
    embedding_profile_id,
)
from recall.extraction import (
    DOCUMENT_EXTENSIONS,
    STRUCTURED_DOCUMENT_VERSION,
    ExtractedBlock,
    chunk_extracted_document,
    extract_document,
    strip_nul_from_blocks,
)
from recall.frontmatter import (
    INDEXED_VIA_KEY,
    MARKDOWN_SUFFIXES,
    RECORD_KEY,
    legacy_pairing_differs,
    validity_bounds,
    with_provenance,
)
from recall.index_lock import single_writer
from recall.observability import get_logger
from recall.records import admit_record
from recall.sparse import SparseEncoderProtocol, store_sparse_vectors
from recall.store import PgVectorStore
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.types import TEXT_SPANS_KEY, Chunk
from recall.errors import RecallError

DEFAULT_MAX_CHARS = 800  # target chunk size in characters; paragraphs are packed up to this
DEFAULT_OVERLAP_CHARS = 80  # chars shared between adjacent pieces of a force-split oversized block
DEFAULT_INDEX_GLOB = "**/*"
_DEFAULT_INDEX_EXCLUDED_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "site-packages", "__pycache__"}
)
_DEFAULT_INDEX_EXCLUDED_NAMES = frozenset(
    {
        ".env",
        ".env.local",
        "tokens.json",
        "credentials.json",
        "secrets.json",
        "queries.json",
    }
)
_DEFAULT_INDEX_EXCLUDED_SUFFIXES = frozenset({".json", ".toml", ".yaml", ".yml"})

#: Which of the two chunkers below a caller wants, named once so nobody writes the pair out again.
#: It lived as a literal in three places (`recall.generation_build`'s annotation and its branches,
#: and argparse's `choices`), which meant adding a chunker left them free to disagree: the builder
#: would accept a value the CLI still rejected with exit 2.
#:
#: Here rather than in `recall.generation_build` because this module defines the two functions it
#: names, and because `recall.cli_commands.generation_cmd`, which `recall.cli` imports only when the
#: `generation` command is dispatched, already imports this module at its top level while it
#: reaches the builder lazily, so `argparse` can read the vocabulary without that import becoming
#: eager. Measured, since an earlier version of this comment claimed the saving was psycopg and
#: that was simply false: `import recall.cli` already pulls in psycopg and pgvector through
#: `recall.store`. What stays lazy is `recall.generations` and `recall.generation_build`, which
#: that module imports inside its handlers.
ChunkerKind = Literal["text", "code"]
#: Overlap may repeat at most a quarter of a chunk. Beyond that, consecutive pieces are mostly
#: duplicated context: the index inflates and near-identical chunks crowd the top-k.
MAX_OVERLAP_DIVISOR = 4
#: A forced cut closer than max_chars/this to the piece start is ignored in favour of the cap —
#: it would emit a sliver whose embedding row carries almost no content. The same bound floors
#: how far the overlap step-back may rewind, so the walk always makes real progress.
MIN_PIECE_DIVISOR = 8
#: Chunks accumulated before a batch is embedded and written. Bounds peak memory to
#: roughly one batch of chunks plus their vectors, instead of the whole corpus, and
#: makes progress visible in the database while a long index is still running.
DEFAULT_BATCH_CHUNKS = 64
#: Hard ceiling for one embedding run. The default is also the largest value accepted because
#: the host bound must remain a bound when a caller overrides the environment.
MAX_BATCH_CHUNKS = DEFAULT_BATCH_CHUNKS
#: Machine-wide override for the above, read per-Indexer so a host can bound EVERY embedding run
#: on it without every caller having to pass the argument.
#:
#: Two bounds, and both are read. This one caps the OUTER batch the Indexer hands the embedder.
#: `RECALL_FASTEMBED_BATCH` caps fastembed's INNER batch, the one it pads to the LONGEST member
#: (`recall.embedding_providers.local._batch_size_from_env`). 🔁 Corrected 2026-10-31 (CCA DOC-001):
#: this comment said `RECALL_FASTEMBED_BATCH` was read nowhere and exporting it was a no-op, which
#: stopped being true when its reader landed on 2026-08-22. The default of 64 keeps the outer
#: batch bounded before fastembed performs its own batching. Measured
#: 2026-08-22 on this project's memory corpus: the 987-memo store died at a 2.44 GB request while
#: the 211-memo one completed, and 64 chunks per batch survived the longest documents in the
#: corpus.
ENV_BATCH_CHUNKS = "RECALL_INDEX_BATCH_CHUNKS"
#: Refuse to prune when a single run would delete at least this fraction of the sources already
#: indexed under the root. Re-indexing deletes rows for files that are gone from disk, which is
#: correct when a memo was really deleted and catastrophic when the corpus merely wasn't there:
#: an unmounted volume, a half-finished sync, a path that still resolves. Those cases are
#: indistinguishable from "the author deleted everything" at the filesystem level, so the only
#: safe reading of a mass disappearance is that something is wrong. Overridable per-run.
DEFAULT_MAX_PRUNE_FRACTION = 0.5
#: ...but only once the corpus is big enough for a fraction to mean anything. Deleting one of two
#: memos is 50% and entirely routine; the guard must not make small corpora unusable. Below this
#: many known sources, pruning proceeds unguarded — the blast radius is a handful of files that a
#: re-index restores.
PRUNE_GUARD_MIN_SOURCES = 5

_log = get_logger("index")


def _prune_fraction_from_env(env: Mapping[str, str] | None = None) -> float:
    """`RECALL_MAX_PRUNE_FRACTION`, bounded to (0, 1]; anything malformed falls back to default.

    Read per-Indexer rather than at import so a test (or a long-lived process) can change it
    without reloading the module. Values outside the range are ignored rather than clamped: a
    caller who wrote `50` meant 50 percent, and silently treating it as "never guard" would
    disable the protection at exactly the moment someone was trying to configure it.
    """
    source = os.environ if env is None else env
    raw = source.get("RECALL_MAX_PRUNE_FRACTION")
    if raw is None:
        return DEFAULT_MAX_PRUNE_FRACTION
    try:
        value = float(raw)
    except ValueError:
        _log.warning("ignoring malformed RECALL_MAX_PRUNE_FRACTION=%r", raw)
        return DEFAULT_MAX_PRUNE_FRACTION
    if not (0.0 < value <= 1.0) or value != value:  # NaN fails the range test too, explicitly
        _log.warning(
            "ignoring out-of-range RECALL_MAX_PRUNE_FRACTION=%r (expected 0 < f <= 1)", raw
        )
        return DEFAULT_MAX_PRUNE_FRACTION
    return value


def _batch_chunks_from_env(env: Mapping[str, str] | None = None) -> int:
    """`RECALL_INDEX_BATCH_CHUNKS`, positive; anything malformed falls back to the default.

    Read per-Indexer rather than at import, for the reason `_prune_fraction_from_env` is: a
    long-lived process (and a test) can change it without reloading the module.

    Malformed values are IGNORED rather than clamped, and logged. A host that sets this is bounding
    an allocation, and silently substituting a different bound for the one that was configured is
    how a machine ends up OOM-killed by a setting somebody believed was in force.
    """
    source = os.environ if env is None else env
    raw = source.get(ENV_BATCH_CHUNKS)
    if raw is None:
        return DEFAULT_BATCH_CHUNKS
    try:
        value = int(raw)
    except ValueError:
        _log.warning("ignoring malformed %s=%r", ENV_BATCH_CHUNKS, raw)
        return DEFAULT_BATCH_CHUNKS
    if not 1 <= value <= MAX_BATCH_CHUNKS:
        _log.warning(
            "ignoring out-of-range %s=%r (expected 1 <= value <= %s)",
            ENV_BATCH_CHUNKS,
            raw,
            MAX_BATCH_CHUNKS,
        )
        return DEFAULT_BATCH_CHUNKS
    return value


def _looks_like_allocation_failure(exc: BaseException) -> bool:
    """Recognise backend allocation failures without relabelling ordinary embedder errors."""
    messages: list[str] = []
    visited: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        messages.append(str(current).lower())
        current = current.__cause__ or current.__context__
    text = " ".join(messages)
    return (
        "out of memory" in text
        or "bad allocation" in text
        or ("allocat" in text and ("memory" in text or "buffer" in text))
    )


class PruneGuardTripped(RuntimeError, RecallError):
    """A re-index would have deleted most of the corpus, so nothing was deleted.

    Deliberately NOT a ValueError: the caller passed a perfectly valid path. What is wrong is the
    state of the filesystem it points at, and the two deserve different handling.
    """

# A chunker turns one document's text into a list of chunk strings.
Chunker = Callable[[str], list[str]]


def effective_overlap(max_chars: int, overlap: int) -> int:
    """The overlap a split will actually use, after clamping.

    Exported because a caller that RECORDS the chunking configuration has to record this and not
    what it asked for. `recall.generation_build` writes the chunker configuration into a
    `PipelineIdentity`, whose fingerprint is defined as covering "every input that can change
    chunks", and a calibration binds to that fingerprint. So an unclamped value there produces two
    generations with byte-identical chunks and different fingerprints, and a calibration measured
    against one is `CALIBRATION_STALE` against the other.

    Not a hypothetical, and not confined to odd inputs: the clamp is `max_chars // 4`, so at
    `--max-chars 200` the DEFAULT overlap of 80 already runs at 50. Measured: `chunk_text(t, 200,
    80)` and `chunk_text(t, 200, 50)` return identical chunks while the two recorded
    configurations fingerprint differently.
    """
    return max(0, min(overlap, max_chars // MAX_OVERLAP_DIVISOR))


def _split_oversized(block: str, max_chars: int, overlap: int) -> list[str]:
    """Force-split a single block that exceeds max_chars into <=max_chars pieces.

    A block with no blank line (a log dump, a table, a wall of prose) would otherwise become one
    chunk larger than the embedder's token window and be SILENTLY truncated, losing its tail.

    Cuts land on whitespace. A fixed-stride window is simpler but slices through words, so the
    embedder sees fragments ("wor" + "d18") that mean nothing and loses the token that did. A
    run with no whitespace at all (a base64 blob, a minified line) is still cut at the cap:
    exceeding it is worse, because the model truncates the tail silently.

    ``overlap`` repeats tail context at the head of the next piece so a fact straddling a cut
    survives in both neighbours. It is clamped, and TWO independent floors keep the walk sane:
    one bounds how short an emitted piece may be, the other how little the walk advances.
    Without the second, an overlap near max_chars re-emits a near-identical window per step and
    the index inflates many-fold (a fixed stride of ``max_chars - overlap`` collapses to 1 and
    does exactly that).
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(block) <= max_chars:
        return [block]
    overlap = effective_overlap(max_chars, overlap)
    min_piece = max_chars // MIN_PIECE_DIVISOR
    pieces: list[str] = []
    start, n = 0, len(block)
    while start < n:
        end = start + max_chars
        if end >= n:
            pieces.append(block[start:])
            break
        cut = max(block.rfind(" ", start, end), block.rfind("\n", start, end))
        # `cut <= start` is checked EXPLICITLY, not folded into the piece floor: for a small
        # max_chars the floor rounds to 0, and a cut sitting exactly on `start` would slip
        # through it and stall the walk forever.
        if cut <= start or cut - start < min_piece:
            cut = end  # no usable boundary, or one so close it would emit a sliver
        pieces.append(block[start:cut])
        nxt = cut
        if overlap:
            # Seek FORWARD from the target step-back point: the first boundary at or after
            # `cut - overlap` repeats about `overlap` characters. Seeking backward from `cut`
            # would find the boundary NEAREST it — one word — making the knob inert.
            lo = max(start + 1, cut - overlap)
            cands = [i for i in (block.find(" ", lo, cut), block.find("\n", lo, cut)) if i != -1]
            back = min(cands) if cands else -1
            if back > start and cut - back <= overlap and back - start >= min_piece:
                nxt = back + 1
        start = nxt
    return [p for p in (p.strip() for p in pieces) if p]


_BLOCK_SEP = "\n\n"


def _pack_groups(blocks: list[str], max_chars: int) -> list[list[int]]:
    """Indices of ``blocks``, greedily grouped into chunks of at most max_chars once joined by
    `_BLOCK_SEP`. A block larger than max_chars on its own is kept whole in a group of one."""
    groups: list[list[int]] = []
    size = 0
    for index, b in enumerate(blocks):
        if groups and size + len(_BLOCK_SEP) + len(b) <= max_chars:
            groups[-1].append(index)
            size += len(_BLOCK_SEP) + len(b)
        else:
            groups.append([index])
            size = len(b)
    return groups


def _pack(blocks: list[str], max_chars: int, overlap: int = DEFAULT_OVERLAP_CHARS) -> list[str]:
    """Greedily pack pre-split blocks into chunks no larger than max_chars.

    Blocks are kept whole when they fit. A block that is itself larger than max_chars is
    force-split (with overlap) before packing, so no single chunk can exceed the cap.
    """
    prepared: list[str] = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(b) > max_chars:
            prepared.extend(_split_oversized(b, max_chars, overlap))
        else:
            prepared.append(b)
    return [
        _BLOCK_SEP.join(prepared[i] for i in group) for group in _pack_groups(prepared, max_chars)
    ]


def chunk_text(
    text: str, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP_CHARS
) -> list[str]:
    """Split prose/markdown into chunks on blank lines, packing paragraphs up to max_chars.

    A paragraph longer than max_chars on its own is force-split with overlap so it is never
    handed to the embedder oversized (which would truncate it silently)."""
    return _pack(text.split("\n\n"), max_chars, overlap=overlap)


def chunk_code(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Chunk source code at top-level ``def`` / ``class`` (and decorator) boundaries.

    A heuristic, not an AST parse: a line at column 0 starting a new ``def``/``class``/``@``
    begins a new block, so a function keeps its whole body (and methods stay with their class).
    Module preamble (imports, constants) forms the first block. Blocks are then packed up to
    max_chars. Better retrieval than blank-line packing on code, without a language-specific parser.
    """
    return [chunk for chunk, _ in _code_chunks_with_spans(text, max_chars)]


def _code_chunks_with_spans(text: str, max_chars: int) -> list[tuple[str, list[list[int]]]]:
    """`chunk_code`'s chunks, each with its `TEXT_SPANS_KEY` entries over ``text``.

    Each block is stripped, an empty one dropped, and the rest grouped by `_pack_groups`, so an
    oversized block (a long function) is kept whole rather than force-split.
    """
    blocks: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_start = position = 0
    for line in text.split("\n"):
        starts_block = line[:1] not in (" ", "\t") and (
            line.startswith(("def ", "class ", "@", "async def "))
        )
        if cur and starts_block:
            blocks.append((cur_start, "\n".join(cur)))
            cur, cur_start = [line], position
        else:
            cur.append(line)
        position += len(line) + 1
    if cur:
        blocks.append((cur_start, "\n".join(cur)))
    kept = [
        (start + len(block) - len(block.lstrip()), block.strip())
        for start, block in blocks
        if block.strip()
    ]
    chunks: list[tuple[str, list[list[int]]]] = []
    for group in _pack_groups([text for _, text in kept], max_chars):
        spans: list[list[int]] = []
        offset = 0
        for at, piece in (kept[i] for i in group):
            spans.append([at, at + len(piece), offset])
            offset += len(piece) + len(_BLOCK_SEP)
        chunks.append((_BLOCK_SEP.join(piece for _, piece in (kept[i] for i in group)), spans))
    return chunks


#: The version recorded in the code chunker's `ChunkerIdentity`. Version 3 preserves the original
#: Python source through generation readers so anchors retain outer whitespace and a BOM.
#: Version 2 introduced the anchored chunker:
#: a Python file splits on the symbols `ast` reports and every chunk carries a `code_anchor`. The
#: identity is part of the pipeline fingerprint and generation reuse is keyed on that, so raising
#: this makes the next build of every code tenant re-chunk every source. Text tenants are untouched.
#: Version 4 records `recall.types.TEXT_SPANS_KEY` on every chunk, with the chunk text unchanged.
CODE_CHUNKER_VERSION = 4
#: The chunk metadata key holding a Python chunk's anchor, `{"repo", "file", "symbol", "code_sha"}`:
#: the triple a `recall_record` anchor carries, plus the repository, so a record joins to the
#: current code by equality (`docs/AUDIT_MEMORY_DESIGN.md`, "Code join").
CODE_ANCHOR_KEY = "code_anchor"


def _code_anchor(repo: str | None, file: str, symbol: str | None, sha: str) -> dict[str, Any]:
    return {"repo": repo, "file": file, "symbol": symbol, "code_sha": sha}


_LINE_SEP = "\n"


def _line_spans(lines: list[tuple[int, str]], starts: list[int]) -> list[list[int]]:
    """`TEXT_SPANS_KEY` entries for lines joined by `_LINE_SEP`: one per run of consecutive line
    indices, since a run is a slice of the text whose line ``i`` begins at ``starts[i]``."""
    spans: list[list[int]] = []
    previous: int | None = None
    for index, line in lines:
        end = starts[index] + len(line)
        if previous is not None and index == previous + 1:
            spans[-1][1] = end
        else:
            offset = spans[-1][2] + spans[-1][1] - spans[-1][0] + len(_LINE_SEP) if spans else 0
            spans.append([starts[index], end, offset])
        previous = index
    return spans


def _pack_lines(
    owned: list[tuple[int, str]], max_chars: int, starts: list[int]
) -> list[tuple[int, str, list[list[int]]]]:
    """One symbol's lines, as pieces of at most max_chars that cut only between lines.

    `owned` is `(line index, line)` in source order. A single line longer than the cap is
    force-split on whitespace, as `chunk_text` does, because exceeding the cap means the embedder
    truncates the tail silently. Blank lines never open a piece and never repeat, so the gaps left
    where another symbol's lines were taken out read as one blank line. Returns
    `(first line index, piece, spans)`, the spans over the text whose line ``i`` begins at
    ``starts[i]``.
    """
    pieces: list[tuple[int, str, list[list[int]]]] = []
    buf: list[tuple[int, str]] = []
    size = 0

    def flush() -> None:
        nonlocal size
        # A blank line never opens a piece, so only trailing ones are dropped from it.
        while buf and not buf[-1][1]:
            buf.pop()
        if buf:
            text = _LINE_SEP.join(line for _, line in buf)
            pieces.append((buf[0][0], text, _line_spans(buf, starts)))
        buf.clear()
        size = 0

    for index, line in owned:
        if not line and (not buf or not buf[-1][1]):
            continue
        if len(line) > max_chars:
            flush()
            cursor = 0
            for part in _split_oversized(line, max_chars, 0):
                at = line.index(part, cursor)
                begin = starts[index] + at
                pieces.append((index, part, [[begin, begin + len(part), 0]]))
                cursor = at + len(part)
            continue
        if buf and size + len(_LINE_SEP) + len(line) > max_chars:
            flush()
        size += len(line) + (len(_LINE_SEP) if buf else 0)
        buf.append((index, line))
    flush()
    return pieces


def code_pieces(
    text: str, *, file: str, repo: str | None, max_chars: int = DEFAULT_MAX_CHARS
) -> list[tuple[str, dict[str, Any]]]:
    """The chunks of one source file, each with the metadata it adds to its chunk.

    A file whose name does not end in ``.py`` gets exactly `chunk_code`'s chunks and no anchor.
    Every chunk carries `recall.types.TEXT_SPANS_KEY`, over the normalised lines with a leading
    byte order mark removed for a parsed Python file, and over ``text`` as given otherwise.

    A Python file gets one chunk per symbol `recall.anchors.resolve_symbols` reports, plus the
    module-level lines, and every chunk carries `CODE_ANCHOR_KEY`. Each line belongs to the
    innermost symbol containing it, so a class's chunk holds its header, docstring and attributes
    while each method has a chunk of its own, and no line is in two chunks. The anchor's
    `code_sha` is nonetheless `recall.anchors.symbol_sha` of the WHOLE symbol, methods included:
    that is the key CCA computes for a finding in the class body, and the key is what has to
    match, not the chunk text. Module-level lines carry `symbol: None` and the whole-file hash,
    which is what a `None` symbol means there. A symbol larger than `max_chars` splits into
    several chunks that all carry the same anchor.

    A ``.py`` file that does not parse keeps `chunk_code`'s chunks, each anchored to the whole
    file, so a record anchored at file level still finds it unchanged.

    `file` is the repository-relative path with forward slashes, and `repo` the repository's
    identity, both written into the anchor as given. Neither is derived here.
    """
    if PurePosixPath(file).suffix != ".py":
        return [
            (piece, {TEXT_SPANS_KEY: runs})
            for piece, runs in _code_chunks_with_spans(text, max_chars)
        ]
    try:
        spans = resolve_symbols(text)
    except (SyntaxError, ValueError, RecursionError):
        whole_file = _code_anchor(repo, file, None, code_sha(text))
        return [
            (piece, {CODE_ANCHOR_KEY: dict(whole_file), TEXT_SPANS_KEY: runs})
            for piece, runs in _code_chunks_with_spans(text, max_chars)
        ]
    # The same normalised lines `recall.anchors` slices and hashes, so a span's line numbers index
    # them directly. The chunk text drops a leading byte order mark; the hash does not.
    lines = normalize(text).split("\n")
    shown = [lines[0].removeprefix("﻿"), *lines[1:]]
    starts = list(accumulate((len(line) + 1 for line in shown[:-1]), initial=0))
    owners: list[int | None] = [None] * len(lines)
    for index, span in enumerate(spans):  # parents precede children, so the innermost one wins
        owners[span.start_line - 1 : span.end_line] = [index] * (span.end_line - span.start_line + 1)
    owned: dict[int | None, list[tuple[int, str]]] = {}
    for index, owner in enumerate(owners):
        owned.setdefault(owner, []).append((index, shown[index]))
    placed: list[tuple[int, str, dict[str, Any], list[list[int]]]] = []
    for owner, owner_lines in owned.items():
        if owner is None:
            anchor = _code_anchor(repo, file, None, code_sha(text))
        else:
            span = spans[owner]
            body = "\n".join(lines[span.start_line - 1 : span.end_line])
            anchor = _code_anchor(repo, file, span.symbol, code_sha(body))
        placed.extend(
            (first, piece, anchor, runs)
            for first, piece, runs in _pack_lines(owner_lines, max_chars, starts)
        )
    placed.sort(key=lambda item: item[0])
    return [
        (piece, {CODE_ANCHOR_KEY: dict(anchor), TEXT_SPANS_KEY: runs})
        for _, piece, anchor, runs in placed
    ]


@dataclass(frozen=True)
class CodeChunker:
    """The `code` chunker a generation build binds.

    A class rather than a `functools.partial` of `chunk_code`, because a `Chunker` sees only the
    text and an anchor needs the file and the repository too. Calling it with the text gives
    `chunk_code`'s chunks, which is what every caller without a file has always had. `pieces` is
    the form the generation build uses, and anything that must chunk exactly as the build does
    (the wizard's query set) has to use it as well, since for a ``.py`` file the two differ.
    """

    max_chars: int = DEFAULT_MAX_CHARS

    def __call__(self, text: str) -> list[str]:
        return chunk_code(text, self.max_chars)

    def pieces(
        self, text: str, *, file: str, repo: str | None
    ) -> list[tuple[str, dict[str, Any]]]:
        return code_pieces(text, file=file, repo=repo, max_chars=self.max_chars)


def _strip_nul(text: str, source: Path) -> str:
    """Remove NUL bytes, which PostgreSQL text columns cannot store at all.

    Found by indexing a real corpus: **one** file out of 792 carried two stray NUL bytes, and
    psycopg aborted the whole run with `PostgreSQL text fields cannot contain NUL (0x00) bytes` —
    an error that names neither the file nor the chunk. 0.13% of the corpus took down 100% of the
    indexing, and with batching it also discards every batch after the bad one.

    Stripping is right here because a NUL in a markdown memo is corruption rather than content;
    nothing is silently lost that a reader would have seen. But it is LOGGED with the file and the
    count, because quietly rewriting a user's document is its own kind of wrong.
    """
    if "\x00" not in text:
        return text
    _log.warning(
        "stripped %d NUL byte(s) from %s — PostgreSQL text columns cannot store them",
        text.count("\x00"), source,
    )
    return text.replace("\x00", "")


def _strip_nul_from_blocks(
    blocks: tuple[ExtractedBlock, ...], source: Path
) -> tuple[ExtractedBlock, ...]:
    """`_strip_nul` for an extracted document's blocks, which is what a non-markdown file is
    chunked from. Logged with the file and the count for the same reason."""
    cleaned, removed = strip_nul_from_blocks(blocks)
    if removed:
        _log.warning(
            "stripped %d NUL byte(s) from the extracted blocks of %s: PostgreSQL text columns "
            "cannot store them",
            removed, source,
        )
    return cleaned


def _confined_to(root: Path, paths: Iterable[Path]) -> list[Path]:
    """Keep only the paths that REALLY live under `root` once symlinks are resolved.

    A caller that confines a path argument to an allowed root (as the MCP server does with
    ``RECALL_INDEX_ROOT``) has checked the argument, not the walk. The walk is a glob, and
    ``pathlib`` only gained ``recurse_symlinks`` — defaulting to False — in **3.13**, while this
    package supports **3.11+**. On 3.11 and 3.12 ``**`` follows directory symlinks, so a symlink
    planted inside an otherwise-confined root yields files from anywhere on the filesystem: the
    confinement check passes and the read happens anyway.

    Filtering on the RESOLVED path fixes it on every supported version and needs no version
    check, which is the point — a fix conditioned on the interpreter version is one refactor away
    from being wrong on the version nobody tests. It also covers the plain file symlink, which
    ``recurse_symlinks`` does not.

    Escapes are dropped silently rather than raising: a symlink out of the tree is a corpus
    layout choice, not an attack in progress, and a single stray link should not make the whole
    corpus unindexable.
    """
    return [p for p, _stat in _confined_with_stats(root, paths)]


#: The stat failures `Path.is_file` reads as "not a file" (pathlib's own list, Python 3.11 to 3.13);
#: any other error (permission, I/O) raised from it and must still raise here.
_NOT_A_FILE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})
_NOT_A_FILE_WINERRORS = frozenset({21, 123, 1921})  # not ready, invalid name, link loop


def _confined_with_stats(root: Path, paths: Iterable[Path]) -> list[tuple[Path, os.stat_result]]:
    """`_confined_to`, keeping the stat each regular-file check already took.

    `is_file()` stats the file and discards the answer; a caller that needs size and mtime would
    then stat it again. Same filter, same order, same errors: a missing or looping file is "not a
    file", and a permission or I/O error raises, exactly as `is_file` behaves.
    """
    kept: list[tuple[Path, os.stat_result]] = []
    for p in paths:
        resolved = within(root, p)
        if resolved is None:
            continue
        try:
            found = resolved.stat()
        except ValueError:  # an embedded NUL; `is_file` reads it as "not a file"
            continue
        except OSError as exc:
            if exc.errno in _NOT_A_FILE_ERRNOS or getattr(exc, "winerror", None) in _NOT_A_FILE_WINERRORS:
                continue
            raise
        if stat_module.S_ISREG(found.st_mode):
            kept.append((p, found))
    return kept


def _default_walk(root: Path) -> Iterable[Path]:
    """Walk the safe default corpus while pruning hidden and tool directories early."""
    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in _DEFAULT_INDEX_EXCLUDED_DIRS and not name.startswith(".")
        ]
        yield from (Path(directory) / name for name in filenames)


def _glob_walk(root: Path, glob: str) -> Iterable[Path]:
    """`root.glob(glob)`, without the tool directories the default walk prunes.

    The wizard's corpora walk `**/*.py` and `**/*.md`, not the default glob, and a code folder that
    is a repository root holds a `.venv` or `node_modules`: every vendored file was read, hashed,
    chunked and embedded three times over (measured 2026-11-04: listing 31,391 `.py` files of one
    site-packages took 22.4s before any was opened). The common `**/<pattern>` form is walked with
    those directories pruned before they are entered; any other glob is filtered afterwards. Hidden
    directories are NOT pruned here, as before: only the default scan treats them as private.
    """
    tail = glob.removeprefix("**/")
    if glob.startswith("**/") and "/" not in tail:
        for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            dirnames[:] = [name for name in dirnames if name not in _DEFAULT_INDEX_EXCLUDED_DIRS]
            yield from (Path(directory) / name for name in filenames if fnmatch(name, tail))
        return
    for path in root.glob(glob):
        if not any(part in _DEFAULT_INDEX_EXCLUDED_DIRS for part in path.relative_to(root).parts[:-1]):
            yield path


def _matches_glob(file: Path, glob: str) -> bool:
    """Whether a directory walk under `glob` would have yielded `file`.

    Compared against the glob's LAST component (`**/*.md` -> `*.md`), because that is the only
    part that constrains the file itself — the leading `**/` says where to look, not what to
    accept, and a file named directly has no walk root to anchor it against. `PurePath.match` is
    deliberately not used: its handling of a leading `**` differs across the supported 3.11-3.13
    range, and a confinement rule that means different things on different interpreters is the
    kind of fix that is one upgrade away from being wrong.
    """
    return fnmatch(file.name, glob.rsplit("/", 1)[-1])


def _safe_default_file(root: Path, path: Path, glob: str) -> bool:
    if glob != DEFAULT_INDEX_GLOB:
        return True
    relative = path.relative_to(root)
    if any(part in _DEFAULT_INDEX_EXCLUDED_DIRS or part.startswith(".") for part in relative.parts[:-1]):
        return False
    return (
        not path.name.startswith(".")
        and path.name.casefold() not in _DEFAULT_INDEX_EXCLUDED_NAMES
        and path.suffix.lower() not in _DEFAULT_INDEX_EXCLUDED_SUFFIXES
    )


def _safe_link_target(root: Path, path: Path, glob: str) -> bool:
    """Whether the file a link in the walk READS passes the default scan's own file rules.

    The walk lists a file symlink under the link's name, and every rule above judges that name,
    while the read follows the link. So `notes.md -> .env` passed as `notes.md` and indexed the
    `.env` it points at, searchable under the innocent name (CCA SEC-001). The single-file branch
    of `candidate_files` already judges the resolved file; this holds the walk to the same rule.

    The target's name and suffix, and the tool directories, are checked; a plain dot-directory
    above the target is not, because an in-root link into one is a supported layout (the lite
    refresh keys such a memo by the link: `tests/test_lite_refresh.py`). Under a source security
    policy the indexer also requires that one rule govern both the link and its target.
    """
    if glob != DEFAULT_INDEX_GLOB:
        return True
    target = path.resolve()
    if target == path:
        return True
    relative = target.relative_to(root)
    if any(part in _DEFAULT_INDEX_EXCLUDED_DIRS for part in relative.parts[:-1]):
        return False
    return (
        not target.name.startswith(".")
        and target.name.casefold() not in _DEFAULT_INDEX_EXCLUDED_NAMES
        and target.suffix.lower() not in _DEFAULT_INDEX_EXCLUDED_SUFFIXES
        and target.suffix.lower() in DOCUMENT_EXTENSIONS
    )


def _governing_rule(policy: SourceSecurityPolicy, source: str) -> SourceRule | None:
    """The rule that decides `source`: the longest matching prefix, as `SourceSecurityPolicy.decide`.

    Two paths under one rule share its principals, purposes, egress and redactions, which is the
    only condition under which a link may store one file under the other's path (CCA SEC-001).
    """
    normalized = source.replace("\\", "/").strip("/")
    matches = [
        rule for rule in policy.rules
        if normalized == rule.prefix or normalized.startswith(rule.prefix + "/")
    ]
    return max(matches, key=lambda rule: (len(rule.prefix), rule.prefix), default=None)


def _directory_candidates(root: Path, glob: str) -> list[tuple[Path, os.stat_result]]:
    """The directory branch of `candidate_files`, each path with the stat its check took."""
    paths = _default_walk(root) if glob == DEFAULT_INDEX_GLOB else _glob_walk(root, glob)
    return sorted(
        (
            (p, found) for p, found in _confined_with_stats(root, paths)
            if (glob != DEFAULT_INDEX_GLOB or p.suffix.lower() in DOCUMENT_EXTENSIONS)
            and _safe_default_file(root, p, glob)
            and _safe_link_target(root, p, glob)
        ),
        key=lambda pair: pair[0],
    )


def candidate_files_with_stats(root: str | Path, glob: str = DEFAULT_INDEX_GLOB) -> list[tuple[Path, os.stat_result]]:
    """`candidate_files` for a directory, each file with its stat: the same list, walked once.

    For a caller that measures the tree (the lite refresh's snapshot) and would otherwise stat
    every file a second time. A directory only: a single-file root goes through `candidate_files`.
    """
    resolved = Path(root).resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"{str(resolved)!r} is not a directory")
    return _directory_candidates(resolved, glob)


def candidate_files(path: str | Path, glob: str = DEFAULT_INDEX_GLOB) -> list[Path]:
    """Return the confined, sorted supported file list that `index_path(path, glob)` indexes.

    A pure filesystem walk: it only `stat`s and `resolve`s paths — no file is opened, no chunker
    runs, no embedding is requested. This is what lets a caller MEASURE a tree (file count, total
    bytes) and refuse to index it before spending anything, using the exact same walk `index_path`
    uses, so the measurement can never diverge from what would actually be indexed.

    A SINGLE FILE is held to the same glob as a directory walk, and that is a security boundary
    rather than a consistency nicety. This branch used to return the file unconditionally, so the
    `**/*.md` filter that a walk applies simply did not exist for a path naming one file — while
    the caller that most needs it (`recall_index`, whose `RECALL_INDEX_ROOT` defaults to the
    server's own working directory) can only ever name one path. `.env` and a relative
    `tokens.json` both live in exactly that directory, the latter holding plaintext bearer tokens
    for OTHER tenants, and both were indexable and therefore searchable.

    Refused LOUDLY, not filtered to an empty list: `index_path` would report "indexed 0 file(s)"
    and exit 0, which is the same silence the prune guard exists to break — and here it would be
    reporting success for a request that was actually blocked. The message names `--glob`, so the
    legitimate case it also catches (`recall index somefile.py`) has an obvious way forward.
    """
    root = Path(path).resolve()
    if root.is_dir():
        return [p for p, _stat in _directory_candidates(root, glob)]
    if not _matches_glob(root, glob):
        raise ValueError(
            f"{str(root)!r} does not match the glob {glob!r}, so it is not part of this corpus. "
            f"Indexing a file reads it into memory that `recall_search` can return verbatim, so "
            f"a path is admitted only when the corpus pattern claims it. Pass an explicit glob "
            f"(CLI: --glob) if this file type really is your corpus."
        )
    if not _safe_default_file(root.parent, root, glob):
        raise ValueError(
            f"{str(root)!r} is excluded from the safe default document scan "
            f"(glob {glob!r}); "
            "pass an explicit --glob if it is intentionally part of the corpus"
        )
    if glob == DEFAULT_INDEX_GLOB and root.suffix.lower() not in DOCUMENT_EXTENSIONS:
        raise ValueError(
            f"{str(root)!r} has unsupported suffix {root.suffix or '<none>'!r}; "
            "the indexer accepts text, code, PDF, Office, spreadsheet, presentation, email, "
            "HTML, CSV, and TSV sources"
        )
    return [root]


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
    on the next run instead of being skipped as unchanged. The generation path's equivalent is
    `recall.generations._metadata_rules_accepted`.
    """
    if legacy_pairing_differs(raw):
        content_hash = hashlib.sha256(
            f"{content_hash}\x00frontmatter-pairing-2026-08-11".encode()
        ).hexdigest()
    if _declares_record(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00recall-record-2026-10-21".encode()).hexdigest()
    # Unchanged bytes can still carry chunks made before legacy blocks were excluded.
    if has_legacy_derived_block(raw):
        content_hash = hashlib.sha256(f"{content_hash}\x00derived-evidence-2026-11-01".encode()).hexdigest()
    return content_hash


def _declares_record(raw: str) -> bool:
    """Whether the front matter declares `recall_record`. A substring test first: this runs on
    every file of every run, and a full parse of files that cannot match would be waste."""
    return RECORD_KEY in raw and RECORD_KEY in parse_document(raw).meta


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


@dataclass(frozen=True)
class IndexStats:
    files: int    # files actually (re)indexed
    chunks: int   # chunks written
    skipped: int = 0   # files unchanged since last index, so not re-embedded or rewritten
    deleted: int = 0   # files gone from disk whose rows were pruned
    undecodable: int = 0   # files whose contents are not valid UTF-8, so not read
    unrepresentable: int = 0   # files whose name is not valid UTF-8, so not stored
    forgotten: int = 0   # files a person forgot, left out of this walk of their folder


@dataclass(frozen=True)
class ShadowIndexTarget:
    store: PgVectorStore
    embedder: Embedder
    control_plane: ControlPlane
    context_policy: ContextPolicy = ContextPolicy()


def head_commit(path: str | Path) -> str | None:
    """The short HEAD sha of the repository containing `path`, or None outside one.

    None rather than a placeholder. "unknown" stored as a value is indistinguishable later from a
    commit that happened to be named that, and it makes an absent record look like a taken one.
    """
    import subprocess

    path = Path(path)
    path = path.parent if path.is_file() else path
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            # A short SHA is ASCII, so this is belt and braces rather than a fix. It is here so the
            # rule reads the same at every call site: `text=True` without an explicit codec decodes
            # with the platform default, and on Windows that fails silently rather than loudly.
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


@dataclass(frozen=True)
class _StoredHashes:
    """`Indexer._known_hashes`: three of these are `dict[str, str]`, so they travel by name."""

    known: dict[str, str]
    project: str | None
    known_by_file: dict[str, str]
    known_shadow: dict[str, str]
    known_sparse: AbstractSet[str]


class Indexer:
    def __init__(
        self,
        store: PgVectorStore,
        embedder: Embedder,
        chunker: Chunker = chunk_text,
        cache: EmbeddingCache | None = None,
        batch_chunks: int | None = None,
        allow_prune: bool = False,
        context_policy: ContextPolicy = ContextPolicy(),
        shadow: ShadowIndexTarget | None = None,
        sparse_encoder: "SparseEncoderProtocol | None" = None,
        project: str | None = None,
        indexed_commit: str | None = None,
        security_policy: SourceSecurityPolicy | None = None,
        security_context: AccessContext | None = None,
        env: Mapping[str, str] | None = None,
        context_group_for_file: Callable[[Path], str] | None = None,
        indexed_via: str | None = None,
    ) -> None:
        self._store = store
        #: The write channel (`recall index`, `recall_index`, `recall_ingest`, ...) stamped on each
        #: chunk as `indexed_via` when its source enters the index; a re-index keeps the first one
        #: (`_flush`), so a person re-indexing a file an agent wrote does not relabel it.
        self._indexed_via = indexed_via
        self._embedder = embedder
        self._env = dict(os.environ if env is None else env)
        self._chunker = chunker
        self._cache = cache
        #: `None` means "whatever this host allows" (`ENV_BATCH_CHUNKS`, else the default), so a
        #: caller that never heard of the variable still gets the host's bound. An explicit value
        #: WINS over the environment: a caller who names a batch is describing a run they have
        #: sized, and having the environment silently override that would make the argument a
        #: suggestion.
        if batch_chunks is None:
            batch_chunks = _batch_chunks_from_env(self._env)
        elif not 1 <= batch_chunks <= MAX_BATCH_CHUNKS:
            raise ValueError(f"batch_chunks must be between 1 and {MAX_BATCH_CHUNKS}")
        self._batch_chunks = batch_chunks
        #: Set by a caller who has confirmed the files really are gone. Bypasses the guard for
        #: this Indexer only — there is no global off switch, because the run that needs one is
        #: always the run you are not watching.
        self._allow_prune = allow_prune
        #: Where this run's material came from, stamped onto every chunk it writes.
        #:
        #: Needed because chunk metadata is built from `document.meta`, the document's own
        #: frontmatter, and CODE FILES HAVE NONE. Once one corpus holds several repositories, a hit
        #: that cannot name its origin is a hit the reader has to go and verify by hand.
        #:
        #: Absent stays ABSENT rather than being guessed from the path: a directory name is not a
        #: project any more than it is a branch, and an inferred value reads as authoritative while
        #: being wrong in every worktree.
        self.provenance: dict[str, str] = {
            k: v
            for k, v in (("project", project), ("indexed_commit", indexed_commit))
            if v is not None
        }
        self._max_prune_fraction = _prune_fraction_from_env(self._env)
        self._context_policy = context_policy
        self._shadow = shadow
        #: Optional learned sparse (SPLADE) sidecar write, driven from `_flush`. Deliberately at
        #: the same site as the dense write rather than in the file loop: `shadow` sits in that
        #: loop, past a `continue` whose predicate did not know about it, and wrote nothing for a
        #: period (b0e74e5, PR #218). A second write hooked into that loop inherits the shape.
        self._sparse_encoder = sparse_encoder
        if security_policy is not None and security_context is None:
            raise ValueError("security_context is required when security_policy is configured")
        if (
            security_policy is not None
            and security_context is not None
            and isinstance(getattr(store, "tenant", None), str)
            and getattr(store, "tenant") != security_context.tenant
        ):
            raise PermissionError("source security context tenant does not match the indexing store")
        self._security_policy = security_policy
        self._security_context = security_context
        self._context_group_for_file = context_group_for_file
        # One derivation, in `recall.embedding_registry`. This used to be a third inline copy of
        # the same f-string; a registry that spelled a context version differently from the two
        # copies here would have made every context profile unindexable, and only an integration
        # test would have noticed.
        expected_context = context_version_for(context_policy.mode, context_policy.version)
        profile = embedding_profile(embedder)
        # ⚠️ The comparison is against the LEGACY literal alone, and deliberately NOT against
        # `recall.embeddings.artifact_is_pinned` or any other "this profile is unverified"
        # predicate, even though a hosted profile is also unverified. The two questions are
        # different:
        #
        #   readiness asks  "is the artifact immutably pinned?"   -> legacy no, hosted no
        #   this site asks  "does this profile CLAIM a context?"  -> legacy no, hosted YES
        #
        # A legacy profile is exempt because its `context_version` is a constructor default that
        # nobody chose, so enforcing it would refuse every legacy embedder under any non-raw
        # policy. A REGISTERED hosted profile derives its context version from a `context_mode` it
        # declares, so the claim is real and must be checked exactly as a local profile's is.
        # Widening this to a shared unverified-ness predicate is what sank an earlier attempt at
        # hosted support: it exempted hosted profiles from this check, and a hosted identity
        # declaring `raw-v1` was then accepted under a `section` policy where a local one raises.
        if profile.artifact_digest != LEGACY_UNVERIFIED_DIGEST and profile.context_version != expected_context:
            raise ValueError(
                f"embedding profile context {profile.context_version!r} does not match "
                f"index context {expected_context!r}"
            )
        if shadow is not None:
            shadow_expected = context_version_for(
                shadow.context_policy.mode, shadow.context_policy.version
            )
            shadow_profile = embedding_profile(shadow.embedder)
            if shadow_profile.context_version != shadow_expected:
                raise ValueError("shadow embedding profile does not match its context policy")

    def apply_provenance(self, meta: dict) -> dict:
        """Frontmatter first, provenance LAST, so a document cannot relabel its own origin.

        Chunk metadata merges the document's frontmatter. If frontmatter won, any indexed file
        could claim to come from another project, and provenance would be an assertion made by the
        data rather than a record made by the indexer. The rule lives in
        `recall.frontmatter.with_provenance`, shared with the generation build.
        """
        return with_provenance(meta, self.provenance)

    def index_path(
        self,
        path: str | Path,
        glob: str | None = None,
        files: list[Path] | None = None,
        key_root: str | Path | None = None,
    ) -> IndexStats:
        """Index `path` while holding this corpus's single-writer lock. See `_index_path`.

        `key_root` names the folder the stored file names are relative to, when it is not `path`
        itself: a lite server keys every file to RECALL_INDEX_ROOT, so `recall_index` on a subfolder
        and the automatic refresh of the whole folder store one name for one file, whichever ran
        first (owner decision, 2026-10-13). It must contain `path`.

        The lock is taken HERE rather than at each entry point, because the callers that most
        need it are the ones nobody is watching: the `SessionEnd` hook
        (`recall.setup.index_memory_directory`), a scheduled refresh, a script that builds its own
        `Indexer`. Every one of them arrives through this method, and a guard that each caller has
        to remember to take is a guard that protects whichever call site was written first.

        `recall.index_lock.single_writer` states what it does not cover: an embedding run that
        writes to no corpus shares the host's memory rather than the corpus, and is bounded by a
        host-level lock instead.
        """
        with single_writer(self._store, env=self._env):
            return self._index_path(path, glob=glob, files=files, key_root=key_root)

    def _index_path(
        self,
        path: str | Path,
        glob: str | None = None,
        files: list[Path] | None = None,
        key_root: str | Path | None = None,
    ) -> IndexStats:
        """Index one supported source, or a directory of supported sources, into the vector store.

        Re-indexing REPLACES each file's rows completely (delete then insert), so a file that
        shrinks — or withdraws a frontmatter claim like ``supersedes`` — leaves no stale
        chunks behind to poison retrieval or the supersession map.

        `files` accepts an already-walked candidate list, and exists so a caller that had to
        measure the tree first can hand over the SAME set it measured. A caller that re-walks
        instead is asking the filesystem the same question twice and getting two answers: the
        window between them is a full directory walk wide, and anything appearing in it is
        indexed without having been counted — which matters when the count was a budget check or
        a bill.

        `files` is re-confined to `path` here rather than trusted. A precondition stated only in
        a docstring is not enforced, and this one guards the root confinement: for a directory
        root an escape happens to raise from `relative_to` below, but for a single-file root the
        `rel` fallback is the bare basename, so an out-of-root path would be read and embedded
        with nothing to stop it. Re-filtering costs one stat per file and cannot reintroduce the
        double-walk this parameter exists to remove — `_confined_to` opens nothing and walks
        nothing, it only checks the paths it is handed.

        `glob` and `files` are mutually exclusive: passing both is a caller bug, because the set
        that gets indexed would silently be the one the glob did not describe. `glob` defaults to
        None rather than to `DEFAULT_INDEX_GLOB` so that this check tests whether the argument was
        passed, not whether its value happens to differ from the default.
        """
        root, files, dropped = self._resolve_candidates(path, glob, files)
        # A memo a person forgot stays out of every walk of its folder (a refresh, a folder index);
        # indexing its file by name brings it back (owner decision, 2026-11-25). Only a lite store
        # records the mark, so a store without these methods indexes as before.
        held = getattr(self._store, "forgotten_sources", None)
        forgotten = held([str(f) for f in files]) if callable(held) and files else set()
        if forgotten and root.is_dir():
            files = [f for f in files if str(f) not in forgotten]
        elif forgotten:
            getattr(self._store, "restore_forgotten")(sorted(forgotten))
        # Identify each file by its ROOT-RELATIVE path, not its bare basename: two files with the
        # same basename in different directories (a/notes.md, b/notes.md) must not collide in the
        # supersession map or in provenance. Mirrors recall.lint's `rel` keying. A single-file
        # index has no root to relativize against, so it falls back to the basename.
        # One stat, hoisted: evaluated inside the comprehension it was N syscalls for a
        # loop-invariant answer, and a root vanishing mid-comprehension could split one corpus
        # across both keying schemes — the exact collision this comment exists to prevent.
        root_is_dir = root.is_dir()
        if key_root is not None:
            keys = Path(key_root).resolve()
            # Compares two configured roots to pick the key root; no file is read.
            # ast-grep-ignore: containment-via-confined
            if not root.is_relative_to(keys):
                raise ValueError(f"key_root {str(keys)!r} does not contain {str(root)!r}")
            # `root` is resolved and every file was walked from it, so each is under `keys` too.
            rel = {f: f.relative_to(keys).as_posix() for f in files}
        else:
            rel = {f: (f.relative_to(root).as_posix() if root_is_dir else f.name) for f in files}

        self._enforce_source_policy(root, root_is_dir, rel, key_root)

        stored = self._known_hashes(root, root_is_dir)
        known, project, known_by_file = stored.known, stored.project, stored.known_by_file
        known_shadow, known_sparse = stored.known_shadow, stored.known_sparse
        # Pruning stays keyed on the ACTIVE generation, deliberately and incompletely.
        #
        # `_prune_vanished` asks which sources have left the DISK, which is a property of the
        # corpus rather than of a generation, and its delete does reach both tables. But its
        # CANDIDATE set is `known`, so a source the shadow holds and the active does not is
        # never considered at all: it survives the prune and rides the cutover into the
        # promoted generation. That is reachable (index with a shadow, then run once WITHOUT
        # one while the file is deleted) and it predates this change.
        #
        # Not widened here. Passing the union would also change `indexed_here`, which is the
        # denominator of the prune-fraction guard, so it moves the meaning of a safety limit
        # on a delete path — that belongs in its own change with its own test, not as a
        # side effect of fixing the skip predicate.
        deleted = self._prune_vanished(
            root, files, known, key_root=keys if key_root is not None else root
        ) if root.is_dir() else 0

        pending_sources: list[str] = []
        pending_chunks: list[Chunk] = []
        pending_embedding_texts: list[str] = []
        pending_shadow_chunks: list[Chunk] = []
        pending_shadow_texts: list[str] = []
        indexed = skipped = written = vanished_before_read = undecodable = 0
        unrepresentable = 0

        group_for_file, complete_context_groups, last_file_of_group = self._group_files(files, rel)

        for file_index, f in enumerate(files):
            raw: str | None = None
            is_markdown = f.suffix.lower() in MARKDOWN_SUFFIXES
            try:
                str(f).encode("utf-8")
            except UnicodeEncodeError:
                _log.warning(
                    "skipping %r: its name is not valid UTF-8, so it cannot be stored", str(f)
                )
                unrepresentable += 1
                continue
            try:
                if is_markdown:
                    raw = _strip_nul(f.read_text(encoding="utf-8-sig"), f)
                    source_bytes = raw.encode("utf-8")
                else:
                    source_bytes = f.read_bytes()
                # A hard link gives these bytes a second path that another policy rule may
                # govern, and no path check can see it. The root's writers are trusted
                # (docs/SECURITY_MODEL.md), so this is reported, not refused.
                if f.stat().st_nlink > 1:
                    _log.warning("indexing %s, which has more than one hard link", f)
            except (FileNotFoundError, NotADirectoryError) as exc:
                # A file that DISAPPEARED between the walk and this read must not take the rest
                # of the run down with it: the caller may already have debited a byte budget for
                # the whole measured set, and earlier batches may already be committed, so
                # aborting here leaves a partial index AND a spent quota.
                #
                # Only ENOENT/ENOTDIR are absorbed — the same classification `gone_from_disk`
                # uses below, and for the same reason. A permission or I/O error is NOT a file
                # that went away; swallowing those would turn "I could not read your corpus"
                # into "indexed 0 files", exit 0. Logged, because the file WAS paid for.
                _log.warning("skipping %s: it vanished before it could be read (%s)", f, exc)
                vanished_before_read += 1
                continue
            except UnicodeDecodeError as exc:
                _log.warning("skipping %s: it is not valid UTF-8 (%s)", f, exc)
                undecodable += 1
                continue
            if is_markdown:
                assert raw is not None
                content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            else:
                content_hash = hashlib.sha256(source_bytes).hexdigest()
            # Empty source files are valid corpus members but have no searchable content. Treat
            # them as a zero chunk replacement so an empty file cannot abort a whole refresh, and
            # so rows from a previously non-empty version are removed rather than left stale.
            if not source_bytes.replace(b"\x00", b"").strip():
                pending_sources.append(str(f))
                indexed += 1
                _log.info("indexed empty source %s as zero chunks", f)
                continue
            # What the FINGERPRINT is derived from, which is not always what is stored: a file
            # whose leading `---` stopped being read as a fence has the same bytes and a bigger
            # body. See `_body_derivation_hash`.
            derived_hash = (
                _body_derivation_hash(raw, content_hash) if is_markdown and raw is not None
                else content_hash
            )
            context_group_id = group_for_file[str(f)]
            index_fingerprint = _index_fingerprint(
                derived_hash,
                self._embedder,
                self._context_policy,
                None if self._security_policy is None else self._security_policy.digest,
                context_group_id,
            )
            shadow_fingerprint = (
                None if self._shadow is None
                else _index_fingerprint(
                    derived_hash,
                    self._shadow.embedder,
                    self._shadow.context_policy,
                    None if self._security_policy is None else self._security_policy.digest,
                    context_group_id,
                )
            )
            # Up to date in EVERY generation being written, not just the active one.
            #
            # Keyed on the active fingerprint alone, this short-circuited the one sequence an
            # operator actually performs: index the corpus, register a candidate profile, attach
            # it as a shadow, re-index. The corpus has not changed, so every active fingerprint
            # matches, so every file is skipped — and the shadow write lives further down this
            # loop body, past the `continue`. The shadow stayed empty and the run reported
            # success with a skipped count. Cutover then refused the empty shadow, which is the
            # only reason this was survivable: the guard downstream held while the feature
            # underneath it did nothing.
            #
            # Cost of the repair, stated honestly: when only the shadow is stale, the active
            # generation's rows are rewritten identically alongside it, because `_flush`
            # replaces sources in both stores together. That is wasted work, not wrong work.
            #
            # 🔁 It used to be wasted SPEND as well: `recall_mcp/service.py` built the shadow
            # Indexer without a cache and `_flush` passed `None` for the shadow embed, so on the
            # one production path that attaches a shadow this re-embedded the whole corpus
            # through the active embedder AND the shadow one. Both now take the shared
            # content-addressed cache, so a re-flush of unchanged text costs a lookup on either
            # side, except for a grouped (contextualized) embedder: its vectors depend on the
            # whole document group, so it bypasses the cache and its side is re-embedded. What
            # remains is the database write, which is the part splitting the flush
            # per generation would buy back, and that is still a much larger change to a path
            # that writes two tables in one transaction.
            #
            # The learned sparse sidecar is the same bug wearing a different name. Its write
            # lives in `_write_sparse`, past this same `continue`, hooked from `_flush` rather
            # than from this loop. A predicate blind to the sidecar would report success with a
            # skipped count and an empty sidecar, exactly as the shadow did before it gained a
            # term here. `known_sparse` is a set rather than a fingerprint map because coverage
            # is a per-source yes/no from `sparse_covered_sources`, not a value to compare for
            # equality: there is no sparse fingerprint, only "is every chunk of this source in
            # the sidecar yet".
            # Either key recognising the file is enough: this can only skip MORE than before,
            # never less, and only within a declared project.
            already_indexed = known.get(str(f)) == index_fingerprint or (
                project is not None and known_by_file.get(rel[f]) == index_fingerprint
            )
            if (
                not complete_context_groups
                and already_indexed
                and (
                    shadow_fingerprint is None
                    or known_shadow.get(str(f)) == shadow_fingerprint
                )
                and (self._sparse_encoder is None or str(f) in known_sparse)
            ):
                skipped += 1
                continue
            raw, meta, body, content_blocks = self._admitted_document(f, raw, source_bytes, rel)
            pending_sources.append(str(f))
            indexed += 1
            self._queue_chunks(
                f=f, rel=rel, raw=raw, body=body, meta=meta, content_blocks=content_blocks,
                content_hash=content_hash, context_group_id=context_group_id,
                index_fingerprint=index_fingerprint, shadow_fingerprint=shadow_fingerprint,
                pending_chunks=pending_chunks, pending_embedding_texts=pending_embedding_texts,
                pending_shadow_chunks=pending_shadow_chunks,
                pending_shadow_texts=pending_shadow_texts,
            )
            # Flush on a whole-file boundary once the batch is big enough. A file's chunks are
            # never split across batches: `replace_sources` deletes the file's rows before
            # inserting, so a half-written file would land as a partial replace.
            if len(pending_chunks) >= self._batch_chunks and all(
                last_file_of_group.get(group, -1) <= file_index
                for group in {
                    str(
                        chunk.metadata.get(
                            "context_group_id", chunk.metadata.get("file", chunk.source)
                        )
                    )
                    for chunk in pending_chunks
                }
            ):
                written += self._flush(
                    pending_sources, pending_chunks, pending_embedding_texts,
                    pending_shadow_chunks, pending_shadow_texts,
                )
                pending_sources, pending_chunks, pending_embedding_texts = [], [], []
                pending_shadow_chunks, pending_shadow_texts = [], []

        written += self._flush(
            pending_sources, pending_chunks, pending_embedding_texts,
            pending_shadow_chunks, pending_shadow_texts,
        )
        # Tolerating individual disappearances must not turn a TOTAL failure into a success.
        # If every candidate is gone, the corpus was not there — a wrong path, an unmounted
        # volume, a sync that removed everything — and reporting "indexed 0 files" with exit 0
        # is the same silence the prune guard exists to break.
        #
        # Counted against what was ASKED FOR, not against what survived confinement: on the
        # `files=` path the disappearances are absorbed above, so `len(files)` is already 0 and
        # comparing against it would make this check unfireable exactly where it is needed.
        candidates = len(files) + dropped
        if candidates and (
            vanished_before_read + undecodable + unrepresentable + dropped
        ) == candidates:
            raise FileNotFoundError(
                f"none of the {candidates} candidate file(s) under {root} could be read: "
                f"{vanished_before_read} vanished between the scan and the read, "
                f"{undecodable} are not valid UTF-8, "
                f"{unrepresentable} have a name that is not valid UTF-8"
            )
        # Hand the planner statistics for the rows this run just wrote, before anyone queries
        # them. Without this the table a first run builds is never-analyzed until autovacuum
        # gets to it (60s naptime by default), and for that window the planner estimates ONE
        # matching row for a source-filtered `query_dense` and picks an exact scan over the HNSW
        # index — correct answers, but the index unused and `query_dense`'s `hnsw.ef_search` /
        # `hnsw.iterative_scan` tuning inert. See `PgVectorStore.analyze`.
        #
        # After the vanished-everything check above, so a run that indexed nothing because the
        # corpus was missing raises rather than analyzing. Best-effort inside the store, so it
        # cannot turn a successful run into a failed one.
        #
        # `written` is a deliberate UNDER-estimate of the rows modified: `replace_sources`
        # deletes before it inserts, so a re-index touches roughly twice this, and `deleted`
        # counts SOURCES rather than rows. Erring low only makes this marginally less eager than
        # autovacuum, which is the safe direction for a foreground cost.
        if written or deleted:
            self._store.analyze_if_stale(written)
        return IndexStats(
            files=indexed,
            chunks=written,
            skipped=skipped,
            deleted=deleted,
            undecodable=undecodable,
            unrepresentable=unrepresentable,
            forgotten=len(forgotten) if root.is_dir() else 0,
        )

    def _resolve_candidates(
        self, path: str | Path, glob: str | None, files: list[Path] | None
    ) -> tuple[Path, list[Path], int]:
        """`_index_path`'s root and candidates, and how many supplied files confinement dropped."""
        if files is not None and glob is not None:
            raise ValueError(
                "pass either `glob` or `files`, not both: `files` is used verbatim, so the "
                f"glob {glob!r} would be silently ignored"
            )
        glob = DEFAULT_INDEX_GLOB if glob is None else glob
        # resolve() FIRST: `source` is the row key `replace_sources` deletes by, so a corpus
        # indexed once as `corpus/` and once as `/abs/corpus/` would write two row sets for the
        # same file instead of replacing them. (Root-relative `file` keys are unaffected —
        # they are computed against this same root either way.)
        root = Path(path).resolve()
        if files is None:
            files = candidate_files(root, glob)
            dropped = 0
        else:
            # `_confined_to` filters on `is_file()` as well as on the root, so it silently eats a
            # file that vanished between the caller's walk and this call. That count has to be
            # carried forward: without it `_index_path`'s total-failure check cannot fire on this
            # path — every candidate would be gone, and its per-file loop would simply never see
            # one — so a corpus that disappeared would return "indexed 0 files" instead of raising.
            requested = len(files)
            files = _confined_to(root, files)
            dropped = requested - len(files)
            if dropped:
                _log.warning(
                    "%d of %d supplied file(s) are outside %s, or no longer readable; skipping",
                    dropped, requested, root,
                )
        return root, files, dropped

    def _enforce_source_policy(
        self, root: Path, root_is_dir: bool, rel: dict[Path, str], key_root: str | Path | None
    ) -> None:
        """Refuse the run when the policy denies a file or a link reaches what another rule governs.

        Every key of `rel` must be a file confined to `root`, as `_resolve_candidates` returns them;
        a linked file whose target lies outside `base` makes `relative_to` below raise.
        """
        if self._security_policy is not None:
            assert self._security_context is not None
            base = Path(key_root).resolve() if key_root is not None else root
            for f, relative in rel.items():
                decision = self._security_policy.decide(relative, self._security_context)
                if not decision.allowed:
                    raise PermissionError(f"source {relative!r} denied: {decision.reason}")
                # The policy judges the link's path but the read follows the link, and the row is
                # stored, scoped and served under the link's path (CCA SEC-001). So the target's
                # own decision must allow it, and the SAME rule must govern both paths: comparing
                # the two decisions' classification and redactions was not enough, because two
                # rules can agree on both and still differ in who may read them.
                target = f.resolve()
                if target == f or not root_is_dir:
                    continue
                # `_resolve_candidates` keeps only targets under `root` (`_confined_to` for supplied
                # files, `candidate_files` for a walk), and `root` is under `base`.
                target_relative = target.relative_to(base).as_posix()
                target_decision = self._security_policy.decide(target_relative, self._security_context)
                if not target_decision.allowed:
                    raise PermissionError(
                        f"source {relative!r} links to {target_relative!r}, which is denied: "
                        f"{target_decision.reason}"
                    )
                if _governing_rule(self._security_policy, target_relative) != _governing_rule(
                    self._security_policy, relative
                ):
                    raise PermissionError(
                        f"source {relative!r} links to {target_relative!r}, which a different "
                        "source policy rule governs; index the target under its own path"
                    )

    def _known_hashes(self, root: Path, root_is_dir: bool) -> _StoredHashes:
        """What the stores already hold, and the declared project, read once per run.

        The skip predicate compares against it, and `known` is also `_prune_vanished`'s candidate
        set and so the denominator of its prune-fraction guard: widening `known` changes a delete
        path, not only the skip (see the comment at its call in `_index_path`).
        """
        if (
            not root_is_dir
            and type(self._store) is PgVectorStore
            and not self._store.sources_for_identifiers([str(root)])
        ):
            # A new legacy source has no hash to load. Existing sources retain the compact hash read.
            known = {}
        elif root_is_dir and isinstance(self._store, PgVectorStore):
            known = self._store.directory_source_content_hashes()
        else:
            known = self._store.source_content_hashes()
        # ⛔ **A second, machine-independent view of the same question.** `known` keys on the
        # absolute path, so a corpus re-indexed from a different root matches nothing: every file
        # is re-embedded and, because `replace_sources` keys the same way, the new rows land beside
        # the old instead of over them. Measured on a live corpus that is embedded on a workstation
        # and shipped to a server which had first indexed the same files under its own paths: 452
        # duplicate rows in one project, 615 in another, and searches returning a chunk twice.
        #
        # Only for a DECLARED project. Two roots with the same relative layout and no project may
        # be different corpora, and merging them is not a guess this layer may make.
        project = self.provenance.get("project")
        known_by_file = (
            self._store.project_file_hashes(project) if project is not None else {}
        )
        # The shadow's own record of what it holds. Read once per run, like the active one: it
        # decides whether a file can be skipped, and a file the ACTIVE generation already has is
        # not necessarily a file the shadow has.
        known_shadow = (
            {} if self._shadow is None else self._shadow.store.source_content_hashes()
        )
        known_sparse = (
            frozenset()
            if self._sparse_encoder is None
            else self._store.sparse_covered_sources(self._sparse_encoder.profile.profile_id)
        )
        return _StoredHashes(known, project, known_by_file, known_shadow, known_sparse)

    def _group_files(
        self, files: list[Path], rel: dict[Path, str]
    ) -> tuple[dict[str, str], bool, dict[str, int]]:
        """Each file's context group, whether groups re-encode whole, and each group's last file."""
        group_for_file = {
            str(f): (
                self._context_group_for_file(f)
                if self._context_group_for_file is not None
                else rel[f]
            )
            for f in files
        }
        if any(not value for value in group_for_file.values()):
            raise ValueError("context group identifiers must be non-empty")
        # Per-file fingerprints do not describe neighboring files' context. With explicit
        # groups, re-encode every supplied member on every pass, even when only the shadow
        # encoder groups passages. This conservatively spends another embedding call for an
        # unchanged group rather than mixing reused vectors with changed group membership.
        complete_context_groups = self._context_group_for_file is not None and (
            callable(getattr(self._embedder, "embed_document_groups", None))
            or (
                self._shadow is not None
                and callable(getattr(self._shadow.embedder, "embed_document_groups", None))
            )
        )
        # The index of each group's LAST file. "No pending group appears in a later file" is then
        # one lookup per pending group, where rebuilding the set of every later file's group on
        # each iteration made the scan quadratic in the number of files.
        last_file_of_group = {group_for_file[str(f)]: index for index, f in enumerate(files)}
        return group_for_file, complete_context_groups, last_file_of_group

    def _admitted_document(
        self, f: Path, raw: str | None, source_bytes: bytes, rel: dict[Path, str]
    ) -> tuple[str, dict[str, object], str, list[tuple[str, dict[str, Any]]] | None]:
        """A file's text after extraction and redaction, its admitted metadata, body and blocks.

        `raw` is the markdown text `_index_path` already read, or None for any other document.
        """
        is_markdown = raw is not None
        extracted = None
        if raw is None:
            extracted = extract_document(f, source_bytes)
            raw = _strip_nul(extracted.text, f)
            # A non-markdown document is chunked from its BLOCKS, not from `raw`, so they need
            # the same strip: without it one PDF with a NUL aborted the whole directory at the
            # store's guard. Before redaction, so the policy sees what will be stored.
            extracted = replace(
                extracted, text=raw, blocks=_strip_nul_from_blocks(extracted.blocks, f)
            )
            if self._security_policy is not None:
                assert self._security_context is not None
                _decision = self._security_policy.decide(rel[f], self._security_context)
                raw, _decision = self._security_policy.redact_with_decision(raw, _decision)
                extracted = replace(
                    extracted,
                    text=raw,
                    blocks=tuple(
                        replace(
                            block,
                            text=self._security_policy.redact_with_decision(
                                block.text, _decision
                            )[0],
                        )
                        for block in extracted.blocks
                    ),
                )
        elif self._security_policy is not None:
            assert self._security_context is not None
            _decision = self._security_policy.decide(rel[f], self._security_context)
            raw, _decision = self._security_policy.redact_with_decision(raw, _decision)
        if is_markdown:
            # `body` is the human authored body. Derived blocks are never evidence.
            document = parse_document(raw)
            meta, body = admit_record(document.meta, str(f)), document.human_body
            try:
                validity_bounds(meta)
            except ValueError as exc:
                raise ValueError(f"{f}: {exc}") from exc
            content_blocks = None
        else:
            meta = (
                {**extracted.metadata, "media_type": extracted.media_type}
                if extracted is not None
                else {}
            )
            body = raw
            content_blocks = (
                chunk_extracted_document(
                    extracted,
                    max_chars=DEFAULT_MAX_CHARS,
                    overlap=DEFAULT_OVERLAP_CHARS,
                )
                if extracted is not None
                else []
            )
        return raw, meta, body, content_blocks

    def _queue_chunks(
        self,
        *,
        f: Path,
        rel: dict[Path, str],
        raw: str,
        body: str,
        meta: dict[str, object],
        content_blocks: list[tuple[str, dict[str, Any]]] | None,
        content_hash: str,
        context_group_id: str,
        index_fingerprint: str,
        shadow_fingerprint: str | None,
        pending_chunks: list[Chunk],
        pending_embedding_texts: list[str],
        pending_shadow_chunks: list[Chunk],
        pending_shadow_texts: list[str],
    ) -> None:
        """Add one file's active and shadow chunks, and its texts to embed, to the pending batch."""
        if content_blocks is None:
            raw_chunks = self._chunker(body)
            structured, embedding_texts = contextual_passages(
                raw, body, raw_chunks, rel[f], self._context_policy
            )
            chunk_metadata: list[dict[str, object]] = [{} for _ in raw_chunks]
        else:
            raw_chunks = [piece for piece, _ in content_blocks]
            structured = []
            embedding_texts = raw_chunks
            chunk_metadata = [metadata for _, metadata in content_blocks]
        shadow_structured: list[StructuredChunk] = []
        shadow_embedding_texts: list[str] = []
        if self._shadow is not None:
            if content_blocks is None:
                shadow_structured, shadow_embedding_texts = contextual_passages(
                    raw, body, raw_chunks, rel[f], self._shadow.context_policy
                )
            else:
                shadow_embedding_texts = raw_chunks

        def piece_metadata(
            i: int, extra_metadata: Mapping[str, object], fingerprint: str,
            embedder: Embedder, policy: ContextPolicy, piece: StructuredChunk | None,
            embedding_text: str,
        ) -> dict[str, object]:
            # One key list for the active and the shadow rows; only the identity terms
            # differ. They were two hand-kept copies, so a key added to one would have
            # left the shadow generation, the one promoted at cutover, without it
            # (CCA CODE-002).
            return {
                "file": rel[f], "ord": i, "content_hash": content_hash,
                # Same derivation `_index_path`'s skip guard compared, so the value stored here
                # is the value the next run compares against.
                "index_fingerprint": fingerprint,
                "embedding_profile": embedding_profile_id(embedder),
                "context_mode": policy.mode,
                "context_version": policy.version,
                "context_group_id": context_group_id,
                "text_start": piece.start if piece is not None else None,
                "text_end": piece.end if piece is not None else None,
                "heading_hierarchy": list(piece.headings) if piece is not None else [],
                # What a forget erases this chunk's cache entry by, when the vector was not
                # embedded from the chunk text itself (`recall.cache.EMBEDDING_TEXT_DIGEST_KEY`).
                **({EMBEDDING_TEXT_DIGEST_KEY: text_digest(embedding_text)}
                   if embedding_text != raw_chunks[i] else {}),
                **extra_metadata,
                **self.apply_provenance(meta),
                **({"file": rel[f], "security_policy_digest": self._security_policy.digest}
                   if self._security_policy is not None else {}),
            }

        for i, ct in enumerate(raw_chunks):
            structured_chunk = structured[i] if content_blocks is None else None
            embedding_text = embedding_texts[i]
            cid = hashlib.md5(f"{f}:{i}".encode("utf-8"), usedforsecurity=False).hexdigest()
            extra_metadata = chunk_metadata[i]
            pending_chunks.append(
                Chunk(
                    id=cid,
                    source=str(f),
                    text=ct,
                    metadata=piece_metadata(
                        i, extra_metadata, index_fingerprint, self._embedder,
                        self._context_policy, structured_chunk, embedding_text,
                    ),
                )
            )
            pending_embedding_texts.append(embedding_text)
            if self._shadow is not None:
                assert shadow_fingerprint is not None
                shadow_piece = shadow_structured[i] if content_blocks is None else None
                pending_shadow_chunks.append(
                    Chunk(
                        id=cid,
                        source=str(f),
                        text=ct,
                        metadata=piece_metadata(
                            i, extra_metadata, shadow_fingerprint, self._shadow.embedder,
                            self._shadow.context_policy, shadow_piece,
                            shadow_embedding_texts[i],
                        ),
                    )
                )
                pending_shadow_texts.append(shadow_embedding_texts[i])

    def _flush(
        self,
        sources: list[str],
        chunks: list[Chunk],
        embedding_texts: list[str] | None = None,
        shadow_chunks: list[Chunk] | None = None,
        shadow_embedding_texts: list[str] | None = None,
    ) -> int:
        """Embed and write one batch. Returns chunks written."""
        if not sources:
            return 0
        self._stamp_indexed_via(sources, [*chunks, *(shadow_chunks or [])])
        # Embed BEFORE touching the store: if embedding fails, this batch's old rows stay
        # intact. With a cache, unchanged chunk text is served from cache and never re-embedded.
        active_texts = embedding_texts if embedding_texts is not None else [c.text for c in chunks]
        embeddings = self._embed_bounded(
            self._embedder,
            active_texts,
            [str(c.metadata.get("context_group_id", c.metadata.get("file", c.source)))
             for c in chunks],
        )
        if self._shadow is None:
            self._store.replace_sources(sources, chunks, embeddings)
            return self._write_sparse(chunks)
        if shadow_chunks is None or shadow_embedding_texts is None:
            raise ValueError("shadow chunks and embedding texts are required for shadow indexing")
        # The SAME cache as the active embedder's. Entries are keyed on the complete embedder
        # identity, so the shadow model's vectors cannot alias the active model's however similar
        # the two are, and sharing one file is what lets a re-flush of an unchanged source cost
        # nothing on either side. This used to pass None, which is the cost the comment in
        # `index_path` describes: on the one production path that attaches a shadow, a stale
        # shadow re-embedded the whole corpus through BOTH models. A grouped embedder is the
        # exception: `_embed_bounded` sends it through `embed_document_groups`, which has no cache,
        # so its side re-embeds on every flush.
        shadow_embeddings = self._embed_bounded(
            self._shadow.embedder,
            shadow_embedding_texts,
            [str(c.metadata.get("context_group_id", c.metadata.get("file", c.source)))
             for c in shadow_chunks],
        )
        operation_id = str(uuid4())
        payload: dict[str, object] = {
            "active_generation": self._store.generation_id,
            "shadow_generation": self._shadow.store.generation_id,
            "sources": sources,
            "active_chunks": [
                {"id": chunk.id, "source": chunk.source, "text": chunk.text,
                 "metadata": chunk.metadata, "embedding": vector}
                for chunk, vector in zip(chunks, embeddings)
            ],
            "chunks": [
                {"id": chunk.id, "source": chunk.source, "text": chunk.text,
                 "metadata": chunk.metadata, "embedding": vector}
                for chunk, vector in zip(shadow_chunks, shadow_embeddings)
            ],
        }
        self._shadow.control_plane.append_event(
            self._store.tenant, operation_id, "index", payload,
            active_count=len(chunks),
        )
        self._store.replace_sources(sources, chunks, embeddings)
        self._shadow.store.replace_sources(sources, shadow_chunks, shadow_embeddings)
        self._shadow.control_plane.complete_event(
            self._store.tenant, operation_id, len(shadow_chunks)
        )
        return self._write_sparse(chunks)

    def _stamp_indexed_via(self, sources: list[str], chunks: list[Chunk]) -> None:
        """Each chunk's `indexed_via`: the channel its source first entered through, else this run's.

        Read from the store just before `replace_sources` deletes the old rows. A store without the
        read (a test double, a read-only generation store) keeps only this run's channel.
        """
        lookup = getattr(self._store, "indexed_via_for", None)
        held: dict[str, str] = lookup(sources) if callable(lookup) else {}
        for chunk in chunks:
            via = held.get(chunk.source, self._indexed_via)
            if via is not None:
                chunk.metadata[INDEXED_VIA_KEY] = via

    def _embed_bounded(
        self, embedder: Embedder, texts: list[str], group_keys: list[str] | None = None
    ) -> list[list[float]]:
        """Embed slices no larger than the configured bound while keeping one source atomic."""
        embeddings: list[list[float]] = []
        try:
            if callable(getattr(embedder, "embed_document_groups", None)):
                if group_keys is None or len(group_keys) != len(texts):
                    raise ValueError("group keys must align with contextualized passage texts")
                groups: list[list[str]] = []
                group_indices: list[list[int]] = []
                positions: dict[str, int] = {}
                for index, (key, text) in enumerate(zip(group_keys, texts, strict=True)):
                    position = positions.get(key)
                    if position is None:
                        positions[key] = len(groups)
                        groups.append([])
                        group_indices.append([])
                        position = len(groups) - 1
                    groups[position].append(text)
                    group_indices[position].append(index)
                grouped_embeddings = embed_document_groups(embedder, groups)
                # Logical groups may interleave in source order. Restore that order before
                # pairing vectors with chunks, rather than flattening group order into rows.
                embeddings = [[] for _ in texts]
                for indices, vectors in zip(group_indices, grouped_embeddings, strict=True):
                    for index, vector in zip(indices, vectors, strict=True):
                        embeddings[index] = vector
                return embeddings
            for start in range(0, len(texts), self._batch_chunks):
                embeddings.extend(
                    embed_with_cache(
                        embedder,
                        texts[start : start + self._batch_chunks],
                        self._cache,
                        purpose="passage",
                    )
                )
        except Exception as exc:  # BROAD-CATCH: fail-closed
            if _looks_like_allocation_failure(exc):
                raise RuntimeError(
                    "embedding batch allocation failed; reduce "
                    f"{ENV_BATCH_CHUNKS} (currently {self._batch_chunks}) and retry"
                ) from exc
            raise
        return embeddings

    def _write_sparse(self, chunks: list[Chunk]) -> int:
        """Write this batch's learned sparse vectors, and return the batch size.

        Returning the count is what makes this hard to forget. Both of `_flush`'s branches end in
        `return self._write_sparse(chunks)`, so a future branch that returns a bare count is
        visibly different from the two beside it, and a branch that skips the sparse write cannot
        also return the number `_flush` is contracted to return.
        """
        if self._sparse_encoder is not None and chunks:
            store_sparse_vectors(
                self._store,
                self._sparse_encoder,
                [(chunk.id, chunk.text) for chunk in chunks],
            )
        return len(chunks)

    def _record_pruned_chunks(self, vanished: list[str]) -> None:
        """Record, before the rows go, the chunk ids each vanished source loses.

        A forget decides which facts it may retract for good; a memo merely pruned is a state, so
        a card of its chunk survives a later forget of another memo, and that is told from a memo
        forgotten earlier only by this positive record (owner decision 2026-11-06, CCA STAKES-001
        of run 20261105T225204Z). Ids only, never text, read in one query per store. A generation
        store keeps the name rule.
        """
        from recall.chunk_records import PRUNE_SOURCE_CHUNKS
        from recall.fact_retraction import chunk_targets

        targets = [
            target for target in chunk_targets(self._store, self._shadow.store if self._shadow is not None else None)
            if callable(getattr(target, "chunk_ids_for_sources", None))
        ]
        append = getattr(self._store, "append_audit_event", None)
        if not targets or not callable(append):
            return
        found: dict[str, set[str]] = {}
        for target in targets:
            for source, ids in target.chunk_ids_for_sources(sorted(vanished)).items():
                found.setdefault(source, set()).update(ids)
        for source in sorted(found):
            append(PRUNE_SOURCE_CHUNKS, {"chunk_ids": sorted(found[source])}, source_uri=source)

    def _prune_vanished(
        self, root: Path, files: list[Path], known: dict[str, str], *, key_root: Path | str | None = None
    ) -> int:
        """Delete rows for files that are gone from disk, scoped to `root`.

        A deleted file is never replaced and never removed: its chunks stay indexed forever. That
        is not a performance bug — the trust layer goes on serving a deleted memory with verdict
        `ok`.

        Scoped to the indexed root, because `source` is an absolute path and a corpus may be
        indexed in several roots; pruning everything absent from THIS glob would delete the
        others' rows on every run.

        A pruned memo counts as forgotten for supersession (owner decision, 2026-10-23): the
        delete leaves its `SupersessionRecord`, so what it superseded stays retired while its file
        is gone, and a restored file decides again with its own claims. For facts it is a state:
        its chunk ids are recorded (`_record_pruned_chunks`) under the fact ledger's erasure lock,
        shared, before the delete, so a later forget of another memo keeps its cards as evidence;
        a record that fails fails the prune, with the rows kept.

        "Gone from disk" is checked against the disk, not inferred from absence from `files`.
        Those are different questions: `files` is what THIS run's glob matched, and the glob
        varies between runs on one root (`--glob '**/*.py'` for code, the default for markdown,
        sharing a table because `--table` defaults to the same name). Inferring deletion from a
        set difference deletes the other glob's rows, and the fraction guard below does not catch
        it whenever those rows are a minority of the corpus. A file the scan merely could not
        reach — an unreadable directory, a symlink outside the root — is likewise not a deletion.
        """
        def under_root(source: str) -> bool:
            try:
                # Selects the stored sources a prune may remove; no file is read.
                # ast-grep-ignore: containment-via-confined
                return Path(source).is_relative_to(root)
            except (OSError, ValueError):  # pragma: no cover - unparsable stored path
                return False

        def gone_from_disk(source: str) -> bool:
            # `os.stat` directly, classified by errno — NOT `Path.exists()`. On Python >= 3.12
            # `Path.exists()` delegates to `os.path.exists`, which swallows every OSError and
            # ValueError and returns False, so "I could not stat this" and "this file is gone"
            # become the same answer and an `except OSError` around it can never fire. That
            # collapses the distinction this function exists to draw: an unreadable parent
            # directory (EACCES), a dropped network mount (EIO/ESTALE) or a symlink loop
            # (ELOOP) would be read as a deletion and the rows would go. Only ENOENT and
            # ENOTDIR mean the file is actually gone; every other error means unreachable,
            # which is not a deletion. A successful stat of a non-regular path also proves
            # that the previously indexed file is gone, even though its name still exists.
            try:
                found = os.stat(source)
            except (FileNotFoundError, NotADirectoryError):
                return True
            except (OSError, ValueError):
                return False
            if stat_module.S_ISREG(found.st_mode):
                return False
            try:
                # Selects the stored sources a prune may remove; no file is read.
                # ast-grep-ignore: containment-via-confined
                return Path(source).resolve().is_relative_to(root)
            except (OSError, ValueError, RuntimeError):
                return False

        present = {str(f) for f in files}
        # One pass, one definition of "under this root". The guard below divides by this set, so
        # computing it a second way is how the numerator and denominator drift apart.
        indexed_here = [s for s in known if under_root(s)]
        vanished = [s for s in indexed_here if s not in present and gone_from_disk(s)]
        if not vanished:
            return 0

        # Guard BEFORE the delete, against the set scoped to this root — not the whole table, or a
        # second corpus indexed elsewhere would dilute the fraction and mask a total wipe of this
        # one.
        if len(indexed_here) >= PRUNE_GUARD_MIN_SOURCES and not self._allow_prune:
            fraction = len(vanished) / len(indexed_here)
            if fraction >= self._max_prune_fraction:
                raise PruneGuardTripped(
                    f"refusing to prune {len(vanished)} of {len(indexed_here)} indexed source(s) "
                    f"({fraction:.0%}) under {str(root)!r} — nothing was deleted. Files that are "
                    f"gone from disk are normally removed from the index, but a disappearance "
                    f"this large usually means the corpus is missing rather than deleted "
                    f"(unmounted volume, interrupted sync, wrong path). Confirm the files are "
                    f"really gone, then re-run with allow_prune=True (CLI: --allow-prune). "
                    f"RECALL_MAX_PRUNE_FRACTION (currently {self._max_prune_fraction:g}) tunes "
                    f"how large a disappearance is tolerated, but cannot disable the guard."
                )

        _log.info("pruning %d file(s) no longer on disk under %s", len(vanished), root)
        # An assistant memo deleted by hand is forgotten here: its request journal hashes go
        # before its rows, so a journal that cannot be rewritten fails this index with the rows
        # still in place and the next one tries again.
        from recall.lite.assistant_memos import forget_memo_requests

        journal_root = Path(key_root).resolve() if key_root is not None else root
        forget_memo_requests(vanished, index_roots={source: [str(journal_root)] for source in vanished})
        from recall.fact_retraction import fact_ledger_for
        from recall.provenance_controller import erasure_lock_for

        # Held shared from the chunks it records to the delete, as a forget holds it exclusively
        # from its plan to its delete: a prune that read a memo's chunks while a forget erased
        # them would record a prune after that forget, and its card would then outlive every
        # later forget (CCA STAKES-001 of run 20261106T212835Z). Read again under the lock, a
        # memo a forget took first has no chunks left to record.
        # The Indexer's own environment, as the forget passes its runtime one: a controller DSN
        # resolved from a secret is not in os.environ, and a lock taken on another database would
        # exclude nothing (owner decision 2026-11-07).
        with erasure_lock_for(fact_ledger_for(self._store, self._env), shared=True):
            self._record_pruned_chunks(vanished)
            if self._shadow is not None:
                self._store.delete_sources_across(
                    [self._store.table, self._shadow.store.table], vanished
                )
            else:
                self._store.delete_sources(vanished)
        return len(vanished)
