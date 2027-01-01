"""Characterization of `GenerationSourceBuildMixin._chunks_for_source` on the branches the
generation build tests leave unpinned: a table source, a table chunker with non integer bounds,
and a markdown memo whose validity window is empty.

No database: the method reads nothing but its arguments. The expected values were taken from the
method before it was split into its steps, so the split is held to the same observable behaviour.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256

import pytest

from recall.extracted_document import ExtractedBlock
from recall.extraction import _document
from recall.generation_source_build import (
    GenerationSourceBuildMixin,
    _BuildInputs,
    _context_policy_for_pipeline,
    _decoded_secure_text,
)
from recall.generation_types import GenerationError
from recall.lineage import ChunkerIdentity, ManifestObjectV1, PipelineIdentity
from recall.manifest import VerifiedObject
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from tests.test_extracted_block_nul import _index_one_pdf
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
