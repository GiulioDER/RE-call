"""Format aware document extraction for the desktop and MCP ingest paths.

The index stores UTF 8 text, but users should not have to convert a document before adding it.
This module keeps the original file as the manifest object and derives a searchable text view for
UTF 8 text, PDF, DOCX, XLSX, PPTX, EML, MSG, RTF, EPUB, HTML, CSV, TSV, and legacy Office files.
DOC, ODT, ODS, ODP, and PPT require LibreOffice. MSG requires the optional documents extra.
"""

from __future__ import annotations

import atexit
import contextlib
import copy
import csv
import io
import os
import posixpath
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
import zipfile
import zlib
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from typing import IO, Any, Iterable, Iterator
from xml.etree import ElementTree
from recall.errors import RecallError
from recall.extracted_document import (
    STRUCTURED_DOCUMENT_VERSION as STRUCTURED_DOCUMENT_VERSION,
    ExtractedBlock,
    ExtractedDocument,
    _table_numeric_values as _table_numeric_values,
    chunk_extracted_document as chunk_extracted_document,
    strip_nul_from_blocks as strip_nul_from_blocks,
)
from recall.frontmatter import MARKDOWN_SUFFIXES


class DocumentExtractionError(ValueError, RecallError):
    """Raised when a supported file cannot produce a searchable text view."""


TEXT_EXTENSIONS = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cs",
        ".css",
        ".csv",
        ".go",
        ".h",
        ".hpp",
        ".html",
        ".htm",
        ".java",
        ".js",
        ".jsx",
        ".json",
        ".md",
        ".markdown",
        ".mdx",
        ".py",
        ".pyi",
        ".rb",
        ".rs",
        ".rst",
        ".sh",
        ".sql",
        ".svelte",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".tsv",
        ".xml",
        ".yaml",
        ".yml",
    }
)
DOCUMENT_EXTENSIONS = frozenset(
    {
        *TEXT_EXTENSIONS,
        ".doc",
        ".docm",
        ".docx",
        ".dotm",
        ".dotx",
        ".eml",
        ".epub",
        ".msg",
        ".odt",
        ".odp",
        ".ods",
        ".pdf",
        ".ppt",
        ".pptm",
        ".pptx",
        ".potm",
        ".potx",
        ".rtf",
        ".xls",
        ".xlsm",
        ".xlsx",
        ".xltm",
        ".xltx",
    }
)

# The formats handed to the LibreOffice CLI because no Python reader covers them. MSG is
# deliberately absent: LibreOffice ships no MAPI import filter, so a .msg reaches it only to fail.
# Measured 2026-08-18 against LibreOffice 25.8, exit 1 and "source file could not be loaded" on a
# genuine .msg; re-measure with scripts/check_libreoffice_msg.py. MSG is read by python oxmsg from
# the documents extra, and a deployment without it is told to install that extra rather than being
# routed here and told to install LibreOffice.
LIBREOFFICE_EXTENSIONS = frozenset({".doc", ".odt", ".ods", ".odp", ".ppt"})

MAX_TABLE_ROWS = 10_000
MAX_TABLE_COLUMNS = 200
MAX_TABLE_CELLS = 500_000
MAX_EXTRACTED_CHARACTERS = 5_000_000
MAX_EPUB_MEMBERS = 10_000
MAX_EPUB_MEMBER_BYTES = MAX_EXTRACTED_CHARACTERS * 4
MAX_EPUB_TOTAL_BYTES = MAX_EXTRACTED_CHARACTERS * 4

_MEDIA_TYPE_SUFFIXES = {
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/json": ".json",
    "application/xml": ".xml",
    "text/xml": ".xml",
    "application/pdf": ".pdf",
}


def extraction_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in DOCUMENT_EXTENSIONS


def extraction_path_for(path: str | Path, media_type: str) -> Path:
    candidate = Path(path)
    if candidate.suffix.lower() in DOCUMENT_EXTENSIONS:
        return candidate
    suffix = _MEDIA_TYPE_SUFFIXES.get(media_type.lower().split(";", 1)[0].strip())
    return candidate.with_name(candidate.name + suffix) if suffix else candidate


def extract_document(path: Path, data: bytes) -> ExtractedDocument:
    """Return a UTF 8 searchable representation while retaining source provenance."""
    suffix = path.suffix.lower()
    if suffix not in DOCUMENT_EXTENSIONS:
        raise DocumentExtractionError(
            f"unsupported file type {suffix or '<no extension>'}; supported document formats "
            "include PDF, DOCX, XLSX, PPTX, CSV, HTML, and UTF 8 text"
        )

    if suffix == ".pdf":
        return _extract_pdf(path, data)
    if suffix in {".docx", ".docm", ".dotx", ".dotm"}:
        return _extract_docx(data)
    if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm", ".xls"}:
        return _extract_spreadsheet(suffix, data)
    if suffix in {".pptx", ".pptm", ".potx", ".potm"}:
        return _extract_pptx(data)
    if suffix == ".eml":
        return _extract_email(data)
    if suffix == ".msg":
        return _extract_msg(data)
    if suffix == ".rtf":
        return _extract_rtf(data)
    if suffix == ".epub":
        return _extract_epub(data)
    if suffix in {".html", ".htm"}:
        return _extract_html(data)
    if suffix in LIBREOFFICE_EXTENSIONS:
        return _extract_with_libreoffice(path, data)
    if suffix in {".csv", ".tsv"}:
        return _extract_delimited(suffix, data)
    text = _decode_text(data)
    return _document(
        text,
        "text/markdown" if suffix in MARKDOWN_SUFFIXES else "text/plain",
        {"source_format": suffix.removeprefix("."), "extraction": "text"},
    )


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding).replace("\x00", "")
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace").replace("\x00", "")


def _result(
    text: str,
    source_format: str,
    *,
    tables: int = 0,
    pdf_table_projections: dict[int, tuple[int, tuple[int, int]]] | None = None,
    **metadata: Any,
) -> ExtractedDocument:
    clean = text.strip()
    if not clean:
        raise DocumentExtractionError(
            f"{source_format.upper()} did not contain extractable text or tables"
        )
    if len(clean) > MAX_EXTRACTED_CHARACTERS:
        raise DocumentExtractionError(
            f"{source_format.upper()} extracted more than {MAX_EXTRACTED_CHARACTERS:,} characters; "
            "split the source into smaller files"
        )
    return _document(
        clean,
        "text/plain",
        {
            "source_format": source_format,
            "extraction": "structured" if tables else "text",
            "table_count": tables,
            **metadata,
        },
        pdf_table_projections=pdf_table_projections,
    )


def _document(
    text: str,
    media_type: str,
    metadata: dict[str, Any],
    *,
    pdf_table_projections: dict[int, tuple[int, tuple[int, int]]] | None = None,
) -> ExtractedDocument:
    clean = text.strip()
    source_format = str(metadata.get("source_format", "document"))
    if not clean:
        raise DocumentExtractionError(
            f"{source_format.upper()} did not contain extractable text or tables"
        )
    if len(clean) > MAX_EXTRACTED_CHARACTERS:
        raise DocumentExtractionError(
            f"{source_format.upper()} extracted more than {MAX_EXTRACTED_CHARACTERS:,} characters; "
            "split the source into smaller files"
        )
    return ExtractedDocument(
        clean, media_type, metadata, _blocks_from_text(clean, metadata, pdf_table_projections)
    )


def _blocks_from_text(
    text: str,
    metadata: dict[str, Any],
    pdf_table_projections: dict[int, tuple[int, tuple[int, int]]] | None = None,
) -> tuple[ExtractedBlock, ...]:
    """Recover typed blocks from the stable headings emitted by format extractors."""
    lines = text.splitlines()
    blocks: list[ExtractedBlock] = []
    narrative: list[str] = []
    narrative_projection: tuple[int, int] | None = None
    projection_end = 0
    projection_span: tuple[int, int] | None = None
    projections = pdf_table_projections or {}
    heading: str | None = None
    table_index = 0

    def flush_narrative() -> None:
        nonlocal narrative
        value = "\n".join(narrative).strip()
        if value:
            blocks.append(
                ExtractedBlock(
                    value,
                    "text",
                    {**metadata, "content_kind": "text", "heading": heading},
                    pdf_table_projection=narrative_projection,
                )
            )
        narrative = []

    index = 0
    while index < len(lines):
        if index in projections:
            projection_end, projection_span = projections[index]
        elif index >= projection_end:
            projection_span = None
        line = lines[index]
        if line.lstrip().startswith("|"):
            flush_narrative()
            table_lines: list[str] = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            table_index += 1
            table_text = "\n".join(table_lines).strip()
            if table_text:
                prefix = f"{heading}\n\n" if heading else ""
                blocks.append(
                    ExtractedBlock(
                        prefix + table_text,
                        "table",
                        {
                            **metadata,
                            "content_kind": "table",
                            "table_index": table_index,
                            "heading": heading,
                        },
                        pdf_table_projection=projection_span,
                    )
                )
            continue
        if line.lstrip().startswith("#") and line.lstrip().split(" ", 1)[0].strip("#") == "":
            flush_narrative()
            heading = line.strip()
        if not narrative:
            narrative_projection = projection_span
        narrative.append(line)
        index += 1
    flush_narrative()
    return tuple(blocks)


def _extract_pdf(path: Path, data: bytes) -> ExtractedDocument:
    try:
        import pdfplumber
    except ImportError as exc:
        raise DocumentExtractionError(
            "PDF extraction requires the documents extra: pip install \"recall-rag[documents]\""
        ) from exc

    sections: list[tuple[str, bool]] = []
    table_count = 0
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    sections.append((f"## Page {page_number}\n\n{page_text.strip()}", False))
                for table_number, rows in enumerate(page.extract_tables() or (), start=1):
                    markdown = _rows_to_markdown(rows)
                    if markdown:
                        table_count += 1
                        heading = f"### Table {table_count} (page {page_number}, table {table_number})"
                        sections.append((f"{heading}\n\n{markdown}", True))
                # pdfplumber keeps each parsed page's caches until the file closes, so without
                # this a long PDF holds every page at once: a 198 page 10-K peaked at 1.50 GB RSS.
                # Closing after both reads leaves the output unchanged.
                page.close()
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract PDF {path.name}: {type(exc).__name__}") from exc
    projections = {}
    line = offset = 0
    for section, table in sections:
        end_line = line + len(section.splitlines())
        # Both ingestion paths remove NULs before the source policy reads these offsets.
        end_offset = offset + len(section) - section.count("\x00")
        if table:
            projections[line] = (end_line, (offset, end_offset))
        line, offset = end_line + 1, end_offset + 2
    return _result(
        "\n\n".join(section for section, _ in sections),
        "pdf",
        tables=table_count,
        pdf_table_projections=projections,
    )


MAX_OFFICE_MEMBERS = 10_000
MAX_OFFICE_MEMBER_BYTES = 64 * 1024 * 1024
MAX_OFFICE_TOTAL_BYTES = 128 * 1024 * 1024


@contextlib.contextmanager
def _bounded_office_package(data: bytes) -> Iterator[IO[bytes]]:
    # Office SDKs eagerly read members. Normalize the archive through bounded reads before
    # letting them read its contents, and spill the expanded copy to disk above one MiB.
    with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as package:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(package, "w") as output:
                members = source.infolist()
                if (
                    len(members) > MAX_OFFICE_MEMBERS
                    or sum(member.file_size for member in members) > MAX_OFFICE_TOTAL_BYTES
                    or any(member.file_size > MAX_OFFICE_MEMBER_BYTES for member in members)
                ):
                    raise DocumentExtractionError("Office package exceeds the archive expansion limit")
                for member in members:
                    if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise DocumentExtractionError("Office package uses unsupported ZIP compression")
                    probe = copy.copy(member)
                    # ZipExtFile truncates at file_size before checking CRC. Allow one extra
                    # byte through so a forged size and matching prefix CRC cannot hide it.
                    probe.file_size += 1
                    remaining = member.file_size
                    with source.open(probe) as reader, output.open(member.filename, "w") as writer:
                        while block := reader.read(min(64 * 1024, remaining + 1)):
                            remaining -= len(block)
                            if remaining < 0:
                                raise DocumentExtractionError("Office member exceeds its declared size")
                            writer.write(block)
                    if remaining:
                        raise DocumentExtractionError("Office member is smaller than its declared size")
        except (OSError, RuntimeError, EOFError, UnicodeError, zipfile.BadZipFile, zlib.error) as exc:
            raise DocumentExtractionError("invalid Office package") from exc
        package.seek(0)
        yield package


def _extract_docx(data: bytes) -> ExtractedDocument:
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentExtractionError(
            "DOCX extraction requires the documents extra: pip install \"recall-rag[documents]\""
        ) from exc

    try:
        with _bounded_office_package(data) as package:
            document = Document(package)
            sections = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
            tables = 0
            for index, table in enumerate(document.tables, start=1):
                markdown = _rows_to_markdown(
                    [[cell.text for cell in row.cells] for row in table.rows]
                )
                if markdown:
                    tables += 1
                    sections.append(f"### Table {index}\n\n{markdown}")
    except DocumentExtractionError:
        raise
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract DOCX: {type(exc).__name__}") from exc
    return _result("\n\n".join(sections), "docx", tables=tables)


def _extract_spreadsheet(suffix: str, data: bytes) -> ExtractedDocument:
    if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise DocumentExtractionError(
                "XLSX extraction requires the documents extra: pip install \"recall-rag[documents]\""
            ) from exc
        try:
            with _bounded_office_package(data) as package:
                workbook = load_workbook(package, read_only=True, data_only=False)
                sections: list[str] = []
                tables = 0
                for sheet in workbook.worksheets:
                    rows = _bounded_rows(sheet.iter_rows(values_only=True), sheet.max_row, sheet.max_column)
                    markdown = _rows_to_markdown(rows)
                    if markdown:
                        tables += 1
                        sections.append(f"## Sheet: {sheet.title}\n\n{markdown}")
                workbook.close()
        except DocumentExtractionError:
            raise
        except Exception as exc:  # BROAD-CATCH: error-translation
            raise DocumentExtractionError(f"could not extract XLSX: {type(exc).__name__}") from exc
        return _result("\n\n".join(sections), suffix.removeprefix("."), tables=tables)

    try:
        import xlrd
    except ImportError as exc:
        raise DocumentExtractionError(
            "XLS extraction requires the documents extra: pip install \"recall-rag[documents]\""
        ) from exc
    workbook = None
    try:
        workbook = xlrd.open_workbook(file_contents=data, on_demand=True)
        sections = []
        tables = 0
        # One sheet at a time. `Book.sheets()` parses every sheet before returning, which defeats
        # `on_demand` and held them all until the end: 20 sheets of 65,536 x 2 cells peaked at
        # 312.5 MB under tracemalloc, and a 9.7 KB file of five sparse sheets at 827 MB.
        for index in range(workbook.nsheets):
            section = _xls_sheet_section(workbook, index)
            if section:
                tables += 1
                sections.append(section)
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract XLS: {type(exc).__name__}") from exc
    finally:
        if workbook is not None:
            workbook.release_resources()
    return _result("\n\n".join(sections), "xls", tables=tables)


def _xls_sheet_section(workbook: Any, index: int) -> str:
    """Render one XLS sheet, then release it before the caller parses the next one."""
    sheet = workbook.sheet_by_index(index)
    sheet_rows = (sheet.row_values(row) for row in range(min(sheet.nrows, MAX_TABLE_ROWS)))
    markdown = _rows_to_markdown(sheet_rows)
    section = f"## Sheet: {sheet.name}\n\n{markdown}" if markdown else ""
    workbook.unload_sheet(index)
    # xlrd 2.0 binds `self.put_cell` to a method of the sheet itself, so an unloaded sheet sits in
    # a reference cycle until the cyclic collector runs, and in measurement about two more sheets
    # stayed resident. Dropping that attribute lets reference counting free the sheet when this
    # function returns. If xlrd renames it, this is a no-op and only the memory bound weakens;
    # the extraction test that disables the collector says so.
    vars(sheet).pop("put_cell", None)
    return section


def _extract_pptx(data: bytes) -> ExtractedDocument:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise DocumentExtractionError(
            "PPTX extraction requires the documents extra: pip install \"recall-rag[documents]\""
        ) from exc
    try:
        with _bounded_office_package(data) as package:
            presentation = Presentation(package)
            sections: list[str] = []
            tables = 0
            for slide_number, slide in enumerate(presentation.slides, start=1):
                slide_parts: list[str] = []
                for shape in slide.shapes:
                    if getattr(shape, "has_table", False):
                        markdown = _rows_to_markdown(
                            [[cell.text for cell in row.cells] for row in shape.table.rows]
                        )
                        if markdown:
                            tables += 1
                            slide_parts.append(markdown)
                    elif getattr(shape, "has_text_frame", False):
                        text = shape.text.strip()
                        if text:
                            slide_parts.append(text)
                if slide_parts:
                    sections.append(f"## Slide {slide_number}\n\n" + "\n\n".join(slide_parts))
    except DocumentExtractionError:
        raise
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract PPTX: {type(exc).__name__}") from exc
    return _result("\n\n".join(sections), "pptx", tables=tables)


def _extract_delimited(suffix: str, data: bytes) -> ExtractedDocument:
    delimiter = "\t" if suffix == ".tsv" else ","
    try:
        rows = csv.reader(io.StringIO(_decode_text(data)), delimiter=delimiter)
        markdown = _rows_to_markdown(rows)
    except csv.Error as exc:
        raise DocumentExtractionError(f"could not parse {suffix[1:].upper()}: {exc}") from exc
    return _result(markdown, suffix.removeprefix("."), tables=1)


def _extract_html(data: bytes) -> ExtractedDocument:
    text = _decode_text(data)
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        parser = _VisibleTextParser()
        parser.feed(text)
        return _result(parser.text, "html")
    soup = BeautifulSoup(text, "html.parser")
    sections = [value.strip() for value in soup.stripped_strings]
    tables = 0
    for index, table in enumerate(soup.find_all("table"), start=1):
        markdown = _rows_to_markdown(
            [[cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])] for row in table.find_all("tr")]
        )
        if markdown:
            tables += 1
            sections.append(f"Table {index}\n{markdown}")
    return _result("\n".join(sections), "html", tables=tables)


def _extract_email(data: bytes) -> ExtractedDocument:
    try:
        message = BytesParser(policy=policy.default).parsebytes(data)
        sections = [f"Subject: {message.get('subject', '')}", f"From: {message.get('from', '')}"]
        if message.is_multipart():
            bodies = [part.get_content() for part in message.walk() if part.get_content_type() == "text/plain"]
            sections.extend(str(body) for body in bodies)
        else:
            sections.append(str(message.get_content()))
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract EML: {type(exc).__name__}") from exc
    return _result("\n\n".join(sections), "eml")


def _extract_msg(data: bytes) -> ExtractedDocument:
    try:
        from oxmsg import Message  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        raise DocumentExtractionError(
            "MSG extraction requires the documents extra: pip install \"recall-rag[documents]\""
        ) from exc

    try:
        message = Message.load(data)
        sections = [
            f"Subject: {message.subject}",
            f"From: {message.sender or ''}",
            message.body or "",
        ]
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise DocumentExtractionError(f"could not extract MSG: {type(exc).__name__}") from exc
    return _result("\n\n".join(sections), "msg")


def _extract_rtf(data: bytes) -> ExtractedDocument:
    text = _decode_text(data)
    text = re.sub(r"\\'[0-9a-fA-F]{2}", "", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return _result(text, "rtf")


def _extract_epub(data: bytes) -> ExtractedDocument:
    """Extract EPUB spine content without depending on LibreOffice's optional ebook filters."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if len(names) > MAX_EPUB_MEMBERS:
                raise DocumentExtractionError("could not extract EPUB: EPUB has too many archive members")
            total_bytes = 0

            def read_member(name: str) -> bytes:
                nonlocal total_bytes
                info = archive.getinfo(name)
                if info.file_size > MAX_EPUB_MEMBER_BYTES:
                    raise DocumentExtractionError("could not extract EPUB: EPUB archive member is too large")
                if total_bytes + info.file_size > MAX_EPUB_TOTAL_BYTES:
                    raise DocumentExtractionError("could not extract EPUB: EPUB archive is too large")
                payload = archive.read(name)
                total_bytes += len(payload)
                if total_bytes > MAX_EPUB_TOTAL_BYTES:
                    raise DocumentExtractionError("could not extract EPUB: EPUB archive is too large")
                return payload

            # S314 says to prefer `defusedxml` for untrusted XML, and this XML IS untrusted: it
            # comes out of a client-supplied EPUB. Kept as stdlib after MEASURING the two attacks
            # the rule is about, on 2026-08-26, expat 2.8.1:
            #
            #   - External entity (XXE, file read): already refused. `xml.etree` does not resolve
            #     them; a `SYSTEM` entity raises ParseError "undefined entity".
            #   - Entity expansion (billion laughs): already bounded. expat has carried its own
            #     amplification limit since 2.4.0, and it fires here. A bomb of depth 7, 9, 10, 12
            #     and 15 all peak at the SAME 8.4 MB and fail in ~0.2s with "limit on input
            #     amplification factor"; the payload is ~450 bytes on disk at every depth.
            #
            # So the dependency would buy nothing this build does not already do, and the size
            # caps above (MAX_EPUB_MEMBERS / _MEMBER_BYTES / _TOTAL_BYTES) bound the rest.
            # ⚠️ The expat floor is what this rests on. A build linked against a SYSTEM expat older
            # than 2.4.0 loses the amplification limit, and nothing here would report that.
            container = ElementTree.fromstring(read_member("META-INF/container.xml"))  # noqa: S314
            rootfile = container.find(
                ".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile"
            )
            opf_name = rootfile.get("full-path", "") if rootfile is not None else ""
            if not opf_name or opf_name not in names:
                raise DocumentExtractionError("could not extract EPUB: EPUB container has no readable package file")
            # Same reasoning as the container parse above; the member is size-capped too.
            package = ElementTree.fromstring(read_member(opf_name))  # noqa: S314
            opf_ns = "http://www.idpf.org/2007/opf"
            manifest: dict[str, str] = {}
            for item in package.findall(f"{{{opf_ns}}}manifest/{{{opf_ns}}}item"):
                item_id = item.get("id")
                href = item.get("href")
                if item_id and href:
                    manifest[item_id] = href
            spine = package.find(f"{{{opf_ns}}}spine")
            idrefs = (
                [item.get("idref") for item in spine.findall(f"{{{opf_ns}}}itemref")]
                if spine is not None
                else []
            )
            opf_dir = posixpath.dirname(opf_name)
            sections: list[str] = []
            for idref in idrefs:
                href = manifest.get(idref or "")
                if not href:
                    continue
                target = posixpath.normpath(
                    posixpath.join(opf_dir, urllib.parse.unquote(href.split("#", 1)[0]))
                )
                if target not in names or target.startswith("../"):
                    continue
                parser = _VisibleTextParser()
                parser.feed(_decode_text(read_member(target)))
                if parser.text.strip():
                    sections.append(parser.text)
    except DocumentExtractionError:
        raise
    except (KeyError, ValueError, ElementTree.ParseError, zipfile.BadZipFile) as exc:
        raise DocumentExtractionError(f"could not extract EPUB: {type(exc).__name__}") from None
    return _result("\n\n".join(sections), "epub")


# A small pool of reusable LibreOffice user profiles, one process-wide, checked out per conversion.
#
# Every call used to build its own `-env:UserInstallation` inside its own temporary directory, so
# every legacy-format extraction paid a cold profile bootstrap. Reusing profiles is worth real time:
# measured 2026-08-18, Windows 11, LibreOffice 26.2.5.2, five serial extractions fell from a median
# 29.76s to 17.94s, because only the first call still pays the bootstrap and the rest drop from
# about 6s to about 3s each. Full record and the falsified prediction that shaped this design:
# `docs/preregistrations/2026-08-18-libreoffice-profile-reuse.md`.
#
# **A pool rather than one shared profile, because one profile has to be locked and the lock costs
# more than the bootstrap it saves.** Two `soffice --convert-to` processes started at the same
# moment against ONE profile do not both succeed: exactly one converts, and the other exits 1
# having written no output file and nothing at all on stderr, cold profile and warm alike. So a
# single shared profile forces every extraction in the process to serialise, and measured at four
# way concurrency that lost outright, 12.61s and 13.16s serialised against 7.10s and 9.25s for the
# old always-cold code. Distinct profiles used concurrently are fine (zero errors in that same
# measurement), so the pool keeps the reuse and keeps the parallelism.
#
# Profiles are per PROCESS rather than at a fixed path under the temp directory, deliberately: a
# lock cannot span processes, but a distinct path does not need to, so two concurrent `recall index`
# processes cannot collide at all. The price is one bootstrap per process, not one per machine.
#
# Re-measure: `python scripts/bench_libreoffice_profile.py probe --fixtures DIR [--warm]` for the
# collision, and `serial` / `threads` for the two timings.
_DEFAULT_PROFILE_POOL = 4
_pool_lock = threading.Lock()
_profile_pool: queue.LifoQueue[str | None] | None = None
_live_profiles: set[str] = set()
_cleanup_registered = False


def _shared_profile_disabled() -> bool:
    """Escape hatch back to a per-call profile, for a deployment that meets a stuck pooled one."""
    setting = os.environ.get("RECALL_LIBREOFFICE_SHARED_PROFILE", "1").strip().lower()
    return setting in {"0", "false", "no", "off"}


def _profile_pool_size() -> int:
    """How many extractions may run at once. Beyond core count there is nothing left to overlap."""
    raw = os.environ.get("RECALL_LIBREOFFICE_PROFILES", "").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return max(1, min(_DEFAULT_PROFILE_POOL, os.cpu_count() or 1))


def _profiles() -> queue.LifoQueue[str | None]:
    global _profile_pool
    with _pool_lock:
        if _profile_pool is None:
            # LIFO, not FIFO, and that is the whole trick for the serial case: a returned profile
            # goes back on top, so the next call reuses it instead of working through the remaining
            # empty slots and paying a bootstrap for each. A FIFO pool of four would make a serial
            # workload build all four profiles before it reused any of them.
            pool: queue.LifoQueue[str | None] = queue.LifoQueue()
            for _ in range(_profile_pool_size()):
                pool.put(None)
            global _cleanup_registered
            if not _cleanup_registered:
                atexit.register(_discard_all_profiles)
                _cleanup_registered = True
            _profile_pool = pool
        return _profile_pool


def _discard_all_profiles() -> None:
    with _pool_lock:
        stale = list(_live_profiles)
        _live_profiles.clear()
    for directory in stale:
        shutil.rmtree(directory, ignore_errors=True)


@contextlib.contextmanager
def _libreoffice_profile(scratch: Path) -> Iterator[Path]:
    """Check a user profile out of the pool, blocking while every profile is in use."""
    if _shared_profile_disabled():
        profile = scratch / "profile"
        profile.mkdir()
        yield profile
        return
    pool = _profiles()
    slot = pool.get()
    try:
        if slot is None:
            slot = tempfile.mkdtemp(prefix="recall-office-profile-")
            with _pool_lock:
                _live_profiles.add(slot)
        yield Path(slot)
    except BaseException:
        # A `soffice` that died mid-run can leave a lock behind that poisons every later launch
        # against the same profile, which a per-call profile could never suffer from. Throwing the
        # profile away costs one bootstrap; keeping it costs every call that reuses the slot after.
        #
        # `BaseException`, not `Exception`, and the difference is not pedantry: the slot MUST go
        # back. A Ctrl-C through here would otherwise retire one slot permanently, and enough of
        # them would empty the pool and leave the next `pool.get()` blocking for ever.
        if slot is not None:
            with _pool_lock:
                _live_profiles.discard(slot)
            shutil.rmtree(slot, ignore_errors=True)
        pool.put(None)
        raise
    else:
        pool.put(slot)


def _run_libreoffice(
    executable: str,
    path: Path,
    scratch: Path,
    source: Path,
    convert_to: str,
    verb: str,
) -> None:
    """Run one headless conversion, translating both failure modes into a typed error."""
    try:
        with _libreoffice_profile(scratch) as profile:
            subprocess.run(
                [
                    executable,
                    f"-env:UserInstallation={profile.as_uri()}",
                    "--headless",
                    "--convert-to",
                    convert_to,
                    "--outdir",
                    str(scratch),
                    str(source),
                ],
                check=True,
                capture_output=True,
                text=True,
                # LibreOffice reports in the system locale, so this is the call site most likely to
                # emit a byte the platform codec cannot read. See `recall/desktop/runtime.py` for
                # what that costs: rc=0, `stdout=None`, and no exception.
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
    except FileNotFoundError as exc:
        raise DocumentExtractionError(
            f"{path.suffix.upper()} needs LibreOffice for extraction; install LibreOffice "
            "or use the modern Office format"
        ) from exc
    except subprocess.SubprocessError as exc:
        raise DocumentExtractionError(
            f"LibreOffice could not {verb} {path.name}: {type(exc).__name__}"
        ) from exc


def _extract_with_libreoffice(path: Path, data: bytes) -> ExtractedDocument:
    executable = _libreoffice_executable()
    if executable is None:
        raise DocumentExtractionError(
            f"{path.suffix.upper()} needs LibreOffice for extraction; install LibreOffice or use "
            "the modern Office format"
        )
    # The scratch directory stays per call even though the profile is now shared: two concurrent
    # extractions must not race on the source file or on the converted output name.
    with tempfile.TemporaryDirectory(prefix="recall-office-") as directory:
        scratch = Path(directory)
        source = scratch / path.name
        source.write_bytes(data)
        if path.suffix.lower() in {".ppt", ".odp"}:
            _run_libreoffice(executable, path, scratch, source, "pptx", "convert")
            converted_pptx = source.with_suffix(".pptx")
            if not converted_pptx.exists():
                raise DocumentExtractionError(f"LibreOffice produced no PPTX for {path.name}")
            return _extract_pptx(converted_pptx.read_bytes())
        output_suffix = ".csv" if path.suffix.lower() == ".ods" else ".txt"
        output_filter = "csv:Text - txt - csv (StarCalc)" if output_suffix == ".csv" else "txt:Text"
        _run_libreoffice(executable, path, scratch, source, output_filter, "extract")
        converted = source.with_suffix(output_suffix)
        if not converted.exists():
            raise DocumentExtractionError(f"LibreOffice produced no text for {path.name}")
        if output_suffix == ".csv":
            try:
                markdown = _rows_to_markdown(csv.reader(io.StringIO(_decode_text(converted.read_bytes()))))
            except csv.Error as exc:
                raise DocumentExtractionError(f"could not parse ODS {path.name}: {exc}") from exc
            return _result(markdown, "ods", tables=1)
        return _result(_decode_text(converted.read_bytes()), path.suffix.removeprefix("."))


def _libreoffice_executable() -> str | None:
    """Find the LibreOffice CLI without requiring users to edit PATH on desktop installs."""
    candidates = [
        os.environ.get("RECALL_LIBREOFFICE"),
        shutil.which("soffice"),
        shutil.which("libreoffice"),
    ]
    if os.name == "nt":
        for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
            root = os.environ.get(variable)
            if root:
                candidates.append(str(Path(root) / "LibreOffice" / "program" / "soffice.exe"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _bounded_rows(rows: Iterable[Iterable[Any]], max_row: int | None, max_column: int | None) -> list[list[Any]]:
    row_limit = min(max_row or MAX_TABLE_ROWS, MAX_TABLE_ROWS)
    column_limit = min(max_column or MAX_TABLE_COLUMNS, MAX_TABLE_COLUMNS)
    result: list[list[Any]] = []
    for row_index, row in enumerate(rows):
        if row_index >= row_limit or len(result) * column_limit >= MAX_TABLE_CELLS:
            break
        result.append(list(row)[:column_limit])
    return result


def _rows_to_markdown(rows: Iterable[Iterable[Any]]) -> str:
    normalized = [[_cell(value) for value in row] for row in rows]
    normalized = [row for row in normalized if any(value for value in row)]
    if not normalized:
        return ""
    width = min(max(len(row) for row in normalized), MAX_TABLE_COLUMNS)
    normalized = [(row + [""] * width)[:width] for row in normalized]
    header = normalized[0]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return text.replace("|", "\\|")


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if value:
            self.parts.append(value)

    @property
    def text(self) -> str:
        return "\n".join(self.parts)
