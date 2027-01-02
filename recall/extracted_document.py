"""Records and structured chunks for extracted documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal


#: v2 (2026-10-31): `numeric_values` reads thousands grouping (`1,500` is `1500`, not `1.500`).
#: Bumped because that list is persisted in chunk metadata, so an unchanged file must be
#: re-extracted, and this value is in every file fingerprint and the generation chunker identity.
#: v3: preserve narrative headings and single-line tables; bound every table chunk.
STRUCTURED_DOCUMENT_VERSION = "table-row-groups-v3"


@dataclass(frozen=True)
class ExtractedBlock:
    """A typed searchable region derived from one source object.

    ``kind`` is ``text`` or ``table``. Table metadata contains ``content_kind=table``,
    ``table_headers``, and, when numeric cells are present, ``numeric_values``. The block shape
    is versioned by ``STRUCTURED_DOCUMENT_VERSION`` because it is persisted in chunk metadata.
    """

    text: str
    kind: Literal["text", "table"]
    metadata: dict[str, Any]
    #: Character range of the enclosing rendered table in the NUL-free PDF text.
    pdf_table_projection: tuple[int, int] | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    media_type: str
    metadata: dict[str, Any]
    blocks: tuple[ExtractedBlock, ...] = ()


def strip_nul_from_blocks(
    blocks: tuple[ExtractedBlock, ...],
) -> tuple[tuple[ExtractedBlock, ...], int]:
    """Remove NUL bytes from every block's text and string metadata, returning the count removed.

    PostgreSQL cannot store NUL in a text column or in jsonb, and a non-markdown document is
    chunked from its blocks, not from its already stripped text. The metadata matters as well as
    the text: a block's ``heading`` is a line of the extracted text, so a NUL there reaches chunk
    metadata. Callers log the count, because silently rewriting a document is its own problem.
    """
    removed = 0
    cleaned: list[ExtractedBlock] = []
    for block in blocks:
        count = block.text.count("\x00") + sum(
            value.count("\x00") for value in block.metadata.values() if isinstance(value, str)
        )
        if not count:
            cleaned.append(block)
            continue
        removed += count
        cleaned.append(
            replace(
                block,
                text=block.text.replace("\x00", ""),
                metadata={
                    key: value.replace("\x00", "") if isinstance(value, str) else value
                    for key, value in block.metadata.items()
                },
            )
        )
    return tuple(cleaned), removed


def chunk_extracted_document(
    document: ExtractedDocument,
    *,
    max_chars: int = 800,
    overlap: int = 80,
) -> list[tuple[str, dict[str, Any]]]:
    """Chunk extracted material while preserving table headers and provenance.

    Narrative blocks use paragraph packing. Table blocks use repeated headers and row groups,
    which keeps a row meaningful when it is retrieved without its neighbours.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    chunks: list[tuple[str, dict[str, Any]]] = []
    for block in document.blocks or (
        ExtractedBlock(document.text, "text", dict(document.metadata)),
    ):
        if block.kind == "table":
            chunks.extend(_chunk_table_block(block, max_chars=max_chars))
            continue
        pieces = _chunk_text_fallback(block.text, max_chars=max_chars, overlap=overlap)
        for piece in pieces:
            chunks.append((piece, {**block.metadata, "content_kind": "text"}))
    return chunks


def _chunk_table_block(
    block: ExtractedBlock, *, max_chars: int
) -> list[tuple[str, dict[str, Any]]]:
    lines = [line.strip() for line in block.text.splitlines() if line.strip()]
    pipe_lines = [line for line in lines if line.startswith("|")]
    if len(pipe_lines) < 2:
        return [
            (piece, {**block.metadata, "content_kind": "table"})
            for piece in _chunk_text_fallback(block.text, max_chars=max_chars, overlap=0)
        ]
    prefix = [line for line in lines if not line.startswith("|")]
    header = pipe_lines[:2]
    rows = pipe_lines[2:]
    prefix_text = "\n\n".join(prefix)
    header_text = "\n".join(header)
    base = f"{prefix_text}\n\n{header_text}" if prefix_text else header_text
    table_metadata = {"table_headers": _table_header_values(header[0])}
    result: list[tuple[str, dict[str, Any]]] = []
    current: list[str] = []
    current_length = 0
    start_row = 0

    def emit(end_row: int) -> None:
        if not current:
            return
        text = base + "\n" + "\n".join(current)
        metadata = {
            **block.metadata,
            **table_metadata,
            "numeric_values": _table_numeric_values(current),
            "content_kind": "table",
            "row_start": start_row,
            "row_end": end_row,
        }
        if len(text) <= max_chars:
            result.append((text, metadata))
            return
        if len(base) + 1 >= max_chars:
            for piece in _chunk_text_fallback(text, max_chars=max_chars, overlap=0):
                result.append((piece, metadata))
            return
        budget = max_chars - len(base) - 1
        for piece in _chunk_text_fallback("\n".join(current), max_chars=budget, overlap=0):
            result.append((base + "\n" + piece, metadata))

    for row_index, row in enumerate(rows):
        candidate_length = len(base) + 1 + current_length + (1 if current else 0) + len(row)
        if current and candidate_length > max_chars:
            emit(row_index - 1)
            current = [row]
            current_length = len(row)
            start_row = row_index
        else:
            current.append(row)
            current_length += len(row) + (1 if current_length else 0)
    emit(len(rows) - 1)
    return result or [
        (piece, {**block.metadata, **table_metadata, "content_kind": "table"})
        for piece in _chunk_text_fallback(base, max_chars=max_chars, overlap=0)
    ]


def _table_header_values(line: str) -> list[str]:
    return [value.strip() for value in line.strip("|").split("|") if value.strip()]


_NUMERIC_TOKEN = re.compile(
    r"(?<![\w.])[+-]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)%?(?![\w.])"
)
_GROUPED_NUMBER = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?%?")


def _table_numeric_values(rows: list[str]) -> list[str]:
    values: list[str] = []
    for row in rows:
        for cell in row.strip("|").split("|"):
            # The query side's rule (`recall.store._normalize_numeric`), copied because this
            # module must not import the store: thousands grouping dropped, a decimal comma a point.
            for match in _NUMERIC_TOKEN.findall(cell):
                normalized = match.replace(",", "" if _GROUPED_NUMBER.fullmatch(match) else ".")
                if normalized not in values:
                    values.append(normalized)
    return values


def _chunk_text_fallback(text: str, *, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(paragraph):
                end = min(start + max_chars, len(paragraph))
                if end < len(paragraph):
                    boundary = max(paragraph.rfind(" ", start, end), paragraph.rfind("\n", start, end))
                    if boundary > start:
                        end = boundary
                piece = paragraph[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(paragraph):
                    break
                start = max(end - min(overlap, max_chars // 4), start + 1)
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
