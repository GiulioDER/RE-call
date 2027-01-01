"""Characterization of generation source preparation and chunking.

Cover extracted PDF table preparation, table row chunking and bounds, and an empty markdown
validity window. The preparation case stubs database I/O. The chunking cases preserve the
observable behaviour from before the source preparation steps were split.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from recall.embeddings import HashingEmbedder
from recall.extracted_document import ExtractedBlock
from recall.extraction import _document
from recall.generation_source_build import (
    GenerationSourceBuildMixin,
    _BuildInputs,
    _context_policy_for_pipeline,
    _decoded_secure_text,
)
from recall.generation_types import GenerationError
from recall.generations import GenerationManager
from recall.index import Indexer
from recall.lineage import ChunkerIdentity, ManifestObjectV1, PipelineIdentity
from recall.manifest import ExtractingLocalObjectReader, VerifiedObject
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy, _REDACTIONS
from recall.store import PgVectorStore
from tests.test_extracted_block_nul import _Store, _index_one_pdf
from tests.test_generations import _pipeline

TABLE = "Prices\n| item | cost |\n|---|---|\n| bolt | 3 |\n| nut | 4 |\n"
URI = "s3://approved/corpora/parts.csv"
ENTRY = ManifestObjectV1(URI, "v1", "text/csv", len(TABLE), "a" * 64)
BLOCKS = (ExtractedBlock(TABLE, "table", {"sheet": "s1"}),)
VERIFIED = VerifiedObject(ENTRY, TABLE.encode(), {"media_type": "text/csv"}, BLOCKS)


def _table_pipeline(max_chars: float) -> PipelineIdentity:
    return replace(
        _pipeline("m", overlap=0),
        chunker=ChunkerIdentity("paragraph-pack", 1, {"max_chars": max_chars, "overlap": 0}),
    )


def _inputs(pipeline: PipelineIdentity, uri: str, file: str) -> _BuildInputs:
    return _BuildInputs(
        pipeline=pipeline,
        chunker=lambda text: [text],
        context_policy=_context_policy_for_pipeline(pipeline),
        provenance={"project": "demo"},
        relative_paths={uri: file},
        security_policy_digest="digest-1",
        security_policy_build_digest="build-1",
        security_policy=None,
        security_context=None,
        grouped_passages=False,
        group_keys={},
        group_fingerprints={},
    )


def _raised(call: Callable[[], object]) -> BaseException:
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 (the test records whichever exception escapes)
        return exc
    raise AssertionError("nothing was raised")


@pytest.mark.parametrize("route", ["direct", "generation"])
@pytest.mark.parametrize("closed", [True, False], ids=["delimited", "missing-footer"])
def test_extracted_pem_redaction_preserves_pages_and_prose(tmp_path, monkeypatch, route, closed):
    """red_proofs.toml#extracted-pem-uses-all-blocks"""
    begin = "-----" + "BEGIN PRIVATE KEY-----"
    end = "-----" + "END PRIVATE KEY-----" if closed else ""
    first = "A8nK5dN2" * 4
    last = "R7pQ9wY="
    before = "Ordinary notes precede the attachment."
    after = "Responsibilities are listed here."
    table = "| item | cost |\n| --- | --- |\n| bolt | 12 |"
    raw = f"## Page 1\n\n{before}\n\n{begin}\n{first}\n\n## Page 2\n\n{last}\n{end}\n\n{after}"
    raw += f"\n\n### Table 1 (page 2, table 1)\n\n{table}"
    document = _document(raw, "application/pdf", {"source_format": "pdf"})
    policy = SourceSecurityPolicy((SourceRule("finance", redactions=("secret",)),))
    context = AccessContext("alice", "tenant")
    if route == "direct":
        chunks = _index_one_pdf(
            tmp_path, monkeypatch, document, security_policy=policy, security_context=context,
        ).chunks
        texts = [chunk.text for chunk in chunks]
    else:
        relative = "finance/report.pdf"
        data = raw.encode()
        entry = ManifestObjectV1(f"s3://approved/corpora/{relative}", "v1", "application/pdf", len(data),
                                 sha256(data).hexdigest())
        verified = VerifiedObject(entry, data, document.metadata, document.blocks)
        secured, blocks = _decoded_secure_text(entry, relative, verified, policy, context)
        inputs = replace(
            _inputs(_table_pipeline(800), entry.uri, relative),
            security_policy=policy,
            security_context=context,
        )
        result = GenerationSourceBuildMixin()._chunks_for_source(inputs, entry, verified, secured, blocks, False)
        assert result is not None
        chunks, embedding_texts = result
        texts = [secured, *embedding_texts, *(chunk.text for chunk in chunks)]

    assert all(first not in text and last not in text for text in texts)
    assert any("[REDACTED:secret]" in text for text in texts)
    assert all(any(value in text for text in texts) for value in (before, after, "| bolt | 12 |"))
    assert any(chunk.metadata["heading"] == "## Page 1" and before in chunk.text for chunk in chunks)
    assert any(chunk.metadata["heading"] == "## Page 2" and after in chunk.text for chunk in chunks)
    assert any(chunk.metadata.get("table_index") == 1 and chunk.metadata.get("row_start") == 0 for chunk in chunks)


@pytest.mark.parametrize("route", ["direct", "generation"])
def test_pdf_policy_scans_page_narrative_across_table_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    """red_proofs.toml#pdf-narrative-keeps-table-projection-separate

    red_proofs.toml#pdf-raw-preserves-page-headings
    """
    first = "PRIVATE KEY policy notes begin here."
    second = "More policy notes follow on the next page."
    before = "Cover notes are public."
    after = "Review meeting dates are public."
    regex = re.compile(re.escape(first) + r"\s+" + re.escape(second))

    def recognize_review_notes(text: str) -> Iterator[tuple[int, int]]:
        for match in regex.finditer(text):
            yield match.span()

    monkeypatch.setattr("recall.security_policy.private_key_spans", recognize_review_notes)
    pages = (
        SimpleNamespace(
            extract_text=lambda: f"{before}\n\n{first}",
            extract_tables=lambda: [[["Item", "Quantity"], ["Bolt", "12"]]],
            close=lambda: None,
        ),
        SimpleNamespace(
            extract_text=lambda: f"{second}\n\n{after}",
            extract_tables=lambda: [],
            close=lambda: None,
        ),
    )
    monkeypatch.setitem(
        sys.modules, "pdfplumber",
        SimpleNamespace(open=lambda _stream: nullcontext(SimpleNamespace(pages=pages))),
    )
    relative = "finance/report.pdf"
    pdf = tmp_path / relative
    pdf.parent.mkdir()
    original = b"%PDF-1.7 placeholder for the deterministic parser double"
    pdf.write_bytes(original)
    policy = SourceSecurityPolicy((SourceRule("finance", redactions=("secret",)),))
    context = AccessContext("alice", "tenant")

    if route == "direct":
        store = _Store()
        Indexer(
            cast(PgVectorStore, store), HashingEmbedder(dim=64),
            security_policy=policy, security_context=context,
        ).index_path(tmp_path)
        chunks = store.chunks
        texts = [chunk.text for chunk in chunks]
    else:
        digest = sha256(original).hexdigest()
        entry = ManifestObjectV1(pdf.as_uri(), digest, "application/pdf", len(original), digest)
        verified = ExtractingLocalObjectReader(roots=(tmp_path,)).fetch(entry)
        secured, blocks = _decoded_secure_text(entry, relative, verified, policy, context)
        inputs = replace(
            _inputs(_table_pipeline(800), entry.uri, relative),
            security_policy=policy,
            security_context=context,
        )
        result = GenerationSourceBuildMixin()._chunks_for_source(inputs, entry, verified, secured, blocks, False)
        assert result is not None
        chunks, embedding_texts = result
        texts = [secured, *embedding_texts, *(chunk.text for chunk in chunks)]

    assert any(chunk.metadata.get("table_index") == 1 and chunk.metadata.get("row_start") == 0
               and "| Bolt | 12 |" in chunk.text for chunk in chunks)
    assert any("## Page 1" in text and before in text for text in texts)
    assert any("## Page 2" in text and after in text for text in texts)
    assert all(first not in text and second not in text for text in texts)
    assert any("[REDACTED:secret]" in text for text in texts)
    if route == "generation":
        page_one, page_two_heading, page_two = secured.partition("## Page 2\n")
        assert f"## Page 1\n\n{before}" in page_one
        assert page_two_heading and after in page_two
        assert "\n\n### Table 1 (page 1, table 1)\n\n" in secured


def test_pdf_final_policy_keeps_raw_narrative_and_table_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#pdf-final-policy-respects-table-projections"""
    local = "Internal scheduling note."
    public = "The cover note is public."
    heading = "### Table 1 (page 1, table 1)"
    adjacent = f"{public}\n\n{heading}"
    recognized = re.compile(re.escape(local) + "|" + re.escape(adjacent))
    monkeypatch.setitem(
        _REDACTIONS, "secret",
        lambda text: (match.span() for match in recognized.finditer(text)),
    )
    page = SimpleNamespace(
        extract_text=lambda: f"{local}\n\n{public}",
        extract_tables=lambda: [[["Item", "Quantity"], ["Bolt", "12"]]],
        close=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules, "pdfplumber",
        SimpleNamespace(open=lambda _stream: nullcontext(SimpleNamespace(pages=(page,)))),
    )
    pdf = tmp_path / "report.pdf"
    original = b"%PDF-1.7 placeholder for the deterministic parser double"
    pdf.write_bytes(original)
    digest = sha256(original).hexdigest()
    entry = ManifestObjectV1(pdf.as_uri(), digest, "application/pdf", len(original), digest)
    verified = ExtractingLocalObjectReader(roots=(tmp_path,)).fetch(entry)
    raw = verified.data.decode()
    assert adjacent in raw

    policy = SourceSecurityPolicy((SourceRule("finance", redactions=("secret",)),))
    secured, blocks = _decoded_secure_text(
        entry, "finance/report.pdf", verified, policy, AccessContext("alice", "tenant"),
    )

    assert local not in secured and "[REDACTED:secret]" in secured
    assert any(block.kind == "table" and "| Bolt | 12 |" in block.text for block in blocks)
    assert secured == raw.replace(local, "[REDACTED:secret]")


def test_generation_preparation_keeps_secured_pdf_table_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#generation-preparation-preserves-pdf-table-rows"""
    narrative = "The inventory report records this week's stock."
    page = SimpleNamespace(
        extract_text=lambda: narrative,
        extract_tables=lambda: [[["Item", "Quantity", "Contact"], ["Bolt", "12", "orders@example.com"]]],
        close=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules, "pdfplumber",
        SimpleNamespace(open=lambda _stream: nullcontext(SimpleNamespace(pages=(page,)))),
    )
    pdf = tmp_path / "report.pdf"
    original = b"%PDF-1.7 placeholder for the deterministic parser double"
    pdf.write_bytes(original)
    digest = sha256(original).hexdigest()
    entry = ManifestObjectV1(pdf.as_uri(), digest, "application/pdf", len(original), digest)
    reader = ExtractingLocalObjectReader(roots=(tmp_path,))
    manager = GenerationManager("", "tenant", environment="test")
    cursor = SimpleNamespace(fetchone=lambda: None)
    conn = SimpleNamespace(transaction=nullcontext, execute=lambda *_args: cursor)
    monkeypatch.setattr(manager, "_connect", lambda: nullcontext(conn))

    relative = "finance/report.pdf"
    inputs = replace(
        _inputs(_table_pipeline(800), entry.uri, relative),
        security_policy=SourceSecurityPolicy((SourceRule("finance", redactions=("email",)),)),
        security_context=AccessContext("alice", "tenant"),
    )
    prepared = manager._prepare_or_reuse_source(
        "generation", reader, entry, relative, reader._fetch_original, inputs, set(),
    )

    assert prepared.source_chunks is not None
    chunks, embedding_texts = prepared.source_chunks
    assert any(narrative in chunk.text for chunk in chunks)
    assert [
        (chunk.text.splitlines()[-1], chunk.metadata["file"], chunk.metadata["table_index"],
         chunk.metadata["row_start"], chunk.metadata["row_end"])
        for chunk in chunks if chunk.metadata["content_kind"] == "table"
    ] == [("| Bolt | 12 | [REDACTED:email] |", relative, 1, 0, 0)]
    assert embedding_texts == [chunk.text for chunk in chunks]


@pytest.mark.parametrize("route", ["direct", "generation"])
def test_non_pdf_ingestion_preserves_literal_page_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    """red_proofs.toml#non-pdf-literal-page-heading-preserved"""
    before = "The handout covers the weekly agenda."
    review_note = "PRIVATE KEY policy is on the agenda."
    heading = "## Page 2"
    after = "The next meeting is on Monday."
    raw = f"{before}\n\n{review_note}\n\n{heading}\n\n{after}"
    recognized = re.compile(re.escape(review_note) + rf"(?:\s+{re.escape(after)})?")

    def recognize_review_note(text: str) -> Iterator[tuple[int, int]]:
        for match in recognized.finditer(text):
            yield match.span()

    monkeypatch.setattr("recall.security_policy.private_key_spans", recognize_review_note)
    relative = "finance/report.txt"
    source = tmp_path / relative
    source.parent.mkdir()
    original = raw.encode()
    source.write_bytes(original)
    policy = SourceSecurityPolicy((SourceRule("finance", redactions=("secret",)),))
    context = AccessContext("alice", "tenant")

    if route == "direct":
        store = _Store()
        Indexer(
            cast(PgVectorStore, store), HashingEmbedder(dim=64),
            security_policy=policy, security_context=context,
        ).index_path(tmp_path)
        views = [[chunk.text for chunk in store.chunks]]
    else:
        digest = sha256(original).hexdigest()
        entry = ManifestObjectV1(source.as_uri(), digest, "text/plain", len(original), digest)
        verified = ExtractingLocalObjectReader(roots=(tmp_path,)).fetch(entry)
        secured, blocks = _decoded_secure_text(entry, relative, verified, policy, context)
        views = [[secured], [block.text for block in blocks]]

    for texts in views:
        assert any("[REDACTED:secret]" in text for text in texts)
        assert all(review_note not in text for text in texts)
        assert all(any(value in text for text in texts) for value in (before, heading))
        assert any(after in text for text in texts)


def test_a_table_source_is_chunked_by_rows_with_every_stamp() -> None:
    """red_proofs.toml#generation-source-step-table-chunks"""
    result = GenerationSourceBuildMixin()._chunks_for_source(
        _inputs(_table_pipeline(40), URI, "parts.csv"), ENTRY, VERIFIED, TABLE, BLOCKS, False
    )

    assert result is not None
    chunks, embedding_texts = result
    head = "Prices\n\n| item | cost |\n|---|---|\n"
    assert [chunk.text for chunk in chunks] == [
        head + "|", head + "bolt", head + "| 3 |", head + "| nut", head + "| 4 |",
    ]
    assert embedding_texts == [chunk.text for chunk in chunks]
    assert [chunk.id[:12] for chunk in chunks] == [
        "19940f5f01b9", "ed2aa9bd2da5", "fec294cd11c4", "e035ec3e3df6", "7197ad229e7d",
    ]
    assert [chunk.metadata["row_start"] for chunk in chunks] == [0, 0, 0, 1, 1]
    assert chunks[3].metadata == {
        "media_type": "text/csv",
        "project": "demo",
        "metadata_rule_version": "rule-scope-2026-12-17",
        "sheet": "s1",
        "table_headers": ["item", "cost"],
        "numeric_values": ["4"],
        "content_kind": "table",
        "row_start": 1,
        "row_end": 1,
        "file": "parts.csv",
        "ord": 3,
        "content_hash": "a" * 64,
        "security_policy_digest": "digest-1",
        "security_policy_build_digest": "build-1",
        "object_version_id": "v1",
        "context_mode": "none",
        "context_version": "raw-v1",
        "text_start": None,
        "text_end": None,
        "heading_hierarchy": [],
    }
    assert list(chunks[3].metadata) == list(chunks[0].metadata)


def test_a_table_chunker_with_a_non_integer_bound_is_refused() -> None:
    """red_proofs.toml#generation-source-step-table-bounds"""
    exc = _raised(
        lambda: GenerationSourceBuildMixin()._chunks_for_source(
            _inputs(_table_pipeline(40.5), URI, "parts.csv"), ENTRY, VERIFIED, TABLE, BLOCKS, False
        )
    )
    assert (type(exc), str(exc)) == (
        GenerationError, "chunker configuration has non integer table bounds",
    )


def test_a_memo_with_an_empty_validity_window_names_its_source() -> None:
    """red_proofs.toml#generation-source-step-validity-window"""
    memo = "---\nvalid_from: 2026-05-01\nvalid_until: 2026-01-01\n---\nbody\n"
    uri = "s3://approved/corpora/m.md"
    entry = ManifestObjectV1(uri, "v1", "text/markdown", len(memo), "b" * 64)
    exc = _raised(
        lambda: GenerationSourceBuildMixin()._chunks_for_source(
            _inputs(_table_pipeline(40), uri, "m.md"), entry,
            VerifiedObject(entry, memo.encode()), memo, (), False,
        )
    )
    assert (type(exc), str(exc)) == (
        GenerationError,
        "s3://approved/corpora/m.md: empty validity window: valid_until 2026-01-01 is before "
        "valid_from 2026-05-01",
    )
