"""Compute changed Python symbol anchors for the auditor brief."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _read_source(path: Path, max_file_bytes: int) -> str | None:
    try:
        if path.stat().st_size > max_file_bytes:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _innermost_symbols(spans: list[Any], line_count: int) -> list[str | None]:
    """For each line 1..`line_count`, `enclosing_symbol`'s answer, from one pass over the spans.

    Spans are painted largest first, so a smaller span overwrites the one around it, and among
    spans of one size the later start is painted last: `enclosing_symbol`'s tie-break (the
    smallest span, then the latest start). One table instead of a scan of every span per line,
    which a large new module made cost hundreds of milliseconds.
    """
    owner: list[str | None] = [None] * (line_count + 1)
    for span in sorted(spans, key=lambda s: (-(s.end_line - s.start_line), s.start_line)):
        for line in range(max(span.start_line, 1), min(span.end_line, line_count) + 1):
            owner[line] = span.symbol
    return owner


def _python_anchors(file: str, source: str, lines: set[int]) -> list[dict[str, Any]]:
    """One anchor per symbol enclosing a changed line; a module-level line anchors the file.

    `enclosing_symbol`'s rule (the innermost span containing the line) and `symbol_sha`'s hash
    (`code_sha` of the span's normalised lines) applied over ONE parse of the file. Calling those
    two per line and per symbol re-parses the file each time: measured 2026-10-22 on a branch
    adding two modules, 97 anchors cost about 750 ms, most of the hook's budget.
    `tests/test_auditor_brief_hook.py` checks the hash against `symbol_sha` and the symbol against
    `enclosing_symbol` itself.
    """
    from recall.anchors import code_sha, normalize, resolve_symbols

    try:
        spans = resolve_symbols(source)
    except SyntaxError:
        # A file mid-edit: no symbols to resolve, so the file is anchored as a whole.
        return [{"file": file, "symbol": None, "code_sha": code_sha(source)}]
    lines_of = normalize(source).split("\n")
    owner = _innermost_symbols(spans, len(lines_of))
    symbols: dict[str | None, None] = {}
    for line in sorted(lines):
        symbols.setdefault(owner[line] if 0 < line < len(owner) else None, None)
    by_name = {span.symbol: span for span in spans}

    def sha(symbol: str | None) -> str:
        if symbol is None:
            return code_sha(source)
        span = by_name[symbol]
        return code_sha("\n".join(lines_of[span.start_line - 1 : span.end_line]))

    return [{"file": file, "symbol": symbol, "code_sha": sha(symbol)} for symbol in symbols]


def _blob_text(blob: bytes | None, max_file_bytes: int) -> str | None:
    """A blob as text, or None when it is absent, over `MAX_FILE_BYTES` or not UTF-8 (as `_read_source`)."""
    if blob is None or len(blob) > max_file_bytes:
        return None
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return None
