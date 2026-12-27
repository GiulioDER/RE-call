"""Choosing the reader from the manifest, and refusing a manifest that needs two.

`recall/cli.py` built `S3ObjectReader.from_environment()` unconditionally, before it knew whether
the manifest named S3 objects at all. With `file://` objects now valid, the reader has to be chosen
from what the manifest actually contains.

The mixed case is the one worth being strict about. A manifest holding both `s3://` and `file://`
objects carries **two different immutability guarantees at once**: the S3 half is pinned to a
version, the local half only detectable after the fact. A generation built from it would be
described by a single lineage record that is true of one half and overstated for the other, and
nothing downstream could tell which hit came from which. Refusing is the only honest option, and it
is refused at the point the reader is chosen rather than discovered later as a read failure.
"""

from __future__ import annotations

import hashlib
import io
import pathlib
import traceback
import zipfile

import pytest

from recall.extraction import DocumentExtractionError
from recall.lineage import IndexManifestV1, ManifestObjectV1
from recall.manifest import (
    LocalObjectReader,
    ManifestVerificationError,
    ObjectReader,
    S3Allowlist,
    S3ObjectReader,
    reader_for_manifest,
)


def _s3_entry(key: str = "k") -> ManifestObjectV1:
    return ManifestObjectV1(f"s3://b/{key}", "v1", "text/markdown", 1, "a" * 64)


def _file_entry(tmp_path: pathlib.Path, name: str = "a.md") -> ManifestObjectV1:
    body = b"x"
    p = tmp_path / name
    p.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    return ManifestObjectV1(p.as_uri(), digest, "text/markdown", len(body), digest)


def _manifest(*objects: ManifestObjectV1) -> IndexManifestV1:
    return IndexManifestV1(
        schema_version=1, tenant_id="t", corpus_version="cv", objects=tuple(objects)
    )


def test_all_file_objects_choose_the_local_reader(tmp_path: pathlib.Path) -> None:
    reader = reader_for_manifest(_manifest(_file_entry(tmp_path)), local_roots=(tmp_path,))
    assert isinstance(reader, LocalObjectReader)


def test_all_s3_objects_choose_the_s3_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALL_S3_ALLOWLIST", "b")
    sentinel = object()
    reader = reader_for_manifest(_manifest(_s3_entry()), s3_factory=lambda: sentinel)
    assert reader is sentinel


def test_a_mixed_manifest_is_refused(tmp_path: pathlib.Path) -> None:
    """Two immutability guarantees in one lineage record is a record that lies about half itself."""
    with pytest.raises(ValueError, match="mixes"):
        reader_for_manifest(
            _manifest(_s3_entry(), _file_entry(tmp_path)),
            local_roots=(tmp_path,),
            s3_factory=lambda: object(),
        )


def test_an_empty_manifest_is_refused(tmp_path: pathlib.Path) -> None:
    """Defaulting an empty manifest to either backend would pick one for no reason."""
    with pytest.raises(ValueError, match="no objects"):
        reader_for_manifest(_manifest(), local_roots=(tmp_path,))


def test_local_roots_default_to_the_environment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALL_LOCAL_ALLOWLIST", str(tmp_path))
    reader = reader_for_manifest(_manifest(_file_entry(tmp_path)))
    assert isinstance(reader, LocalObjectReader)


def test_a_local_manifest_without_an_allowlist_says_what_to_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALL_LOCAL_ALLOWLIST", raising=False)
    with pytest.raises(ValueError, match="RECALL_LOCAL_ALLOWLIST"):
        reader_for_manifest(_manifest(_file_entry(tmp_path)))


def test_the_s3_reader_is_not_built_for_a_local_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building it needs boto3 and an allowlist, neither of which a local user has.

    This is the actual bug: the CLI built the S3 reader before knowing the manifest was local, so a
    local-only user hit an S3 configuration error while doing nothing involving S3.
    """
    monkeypatch.delenv("RECALL_S3_ALLOWLIST", raising=False)

    def _boom():
        raise AssertionError("the S3 reader must not be constructed for a file:// manifest")

    reader = reader_for_manifest(
        _manifest(_file_entry(tmp_path)), local_roots=(tmp_path,), s3_factory=_boom
    )
    assert isinstance(reader, LocalObjectReader)


class _S3Client:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def get_object(self, **_kwargs: object) -> dict[str, object]:
        return {"Body": io.BytesIO(self.body), "ContentLength": len(self.body), "VersionId": "v1"}


def _reader_and_entry(
    scheme: str, body: bytes, tmp_path: pathlib.Path
) -> tuple[ObjectReader, ManifestObjectV1]:
    """The reader the manifest chooses for one HTML object holding `body`, and that object."""
    digest = hashlib.sha256(body).hexdigest()
    if scheme == "s3":
        entry = ManifestObjectV1("s3://b/page.html", "v1", "text/html", len(body), digest)
    else:
        page = tmp_path / "page.html"
        page.write_bytes(body)
        entry = ManifestObjectV1(page.as_uri(), digest, "text/html", len(body), digest)
    reader = reader_for_manifest(
        _manifest(entry),
        local_roots=(tmp_path,),
        s3_factory=lambda: S3ObjectReader(_S3Client(body), S3Allowlist.parse("b/")),
    )
    return reader, entry


@pytest.mark.parametrize("scheme", ["s3", "file"])
def test_a_refused_document_is_named_with_the_reason(scheme: str, tmp_path: pathlib.Path) -> None:
    """Whichever store holds it, the error says which document was refused and why.

    red_proofs.toml#manifest-extraction-refusal-drops-reason
    red_proofs.toml#manifest-local-refusal-discloses-path
    """
    reader, entry = _reader_and_entry(scheme, b"<html><body></body></html>", tmp_path)

    with pytest.raises((DocumentExtractionError, ManifestVerificationError)) as refused:
        reader.fetch(entry)

    label = entry.uri if scheme == "s3" else "'page.html'"
    assert str(refused.value) == (
        f"could not extract {label}: HTML did not contain extractable text or tables"
    )
    assert isinstance(refused.value, DocumentExtractionError)


@pytest.mark.parametrize("scheme", ["s3", "file"])
def test_an_unexpected_extraction_error_is_named_by_type_only(
    scheme: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parser's own error text may quote the document, so only its type is reported.

    red_proofs.toml#manifest-extraction-error-quotes-parser
    """
    def broken(*_args: object, **_kwargs: object) -> None:
        raise KeyError("text from inside the document")

    reader, entry = _reader_and_entry(scheme, b"<html><body>x</body></html>", tmp_path)
    monkeypatch.setattr("recall.manifest_readers.extract_document", broken)

    with pytest.raises(ManifestVerificationError) as refused:
        reader.fetch(entry)

    assert str(refused.value) == f"could not extract {entry.uri}: KeyError"


def test_an_epub_parser_diagnostic_is_kept_out_of_the_s3_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An S3 refusal gives the parser error type without its diagnostic.

    red_proofs.toml#manifest-epub-refusal-quotes-parser
    """
    diagnostic = "synthetic parser diagnostic"

    def broken_archive(*_args: object, **_kwargs: object) -> None:
        raise zipfile.BadZipFile(diagnostic)

    body = b"fixture"
    entry = ManifestObjectV1(
        "s3://b/book.epub", "v1", "application/epub+zip", len(body), hashlib.sha256(body).hexdigest(),
    )
    reader = reader_for_manifest(
        _manifest(entry),
        s3_factory=lambda: S3ObjectReader(_S3Client(body), S3Allowlist.parse("b/")),
    )
    monkeypatch.setattr("recall.extraction.zipfile.ZipFile", broken_archive)

    with pytest.raises(DocumentExtractionError) as refused:
        reader.fetch(entry)

    assert str(refused.value) == "could not extract s3://b/book.epub: could not extract EPUB: BadZipFile"
    assert diagnostic not in "".join(traceback.format_exception(refused.value))
