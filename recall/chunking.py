"""The chunkers: prose packed by paragraph up to a size, and Python source cut on the symbols `ast`
reports, each chunk carrying its anchor and its text spans.

Split out of `recall.index` as a pure move; `recall.index` re-exports every name.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from pathlib import PurePosixPath
from typing import Any

from recall.anchors import code_sha, normalize, resolve_symbols
from recall.types import TEXT_SPANS_KEY

DEFAULT_MAX_CHARS = 800  # target chunk size in characters; paragraphs are packed up to this

DEFAULT_OVERLAP_CHARS = 80  # chars shared between adjacent pieces of a force-split oversized block

#: Overlap may repeat at most a quarter of a chunk. Beyond that, consecutive pieces are mostly
#: duplicated context: the index inflates and near-identical chunks crowd the top-k.
MAX_OVERLAP_DIVISOR = 4

#: A forced cut closer than max_chars/this to the piece start is ignored in favour of the cap —
#: it would emit a sliver whose embedding row carries almost no content. The same bound floors
#: how far the overlap step-back may rewind, so the walk always makes real progress.
MIN_PIECE_DIVISOR = 8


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
