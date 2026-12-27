"""Choose the verified object reader and attach source format extraction."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

from recall.extraction import DocumentExtractionError, extract_document, extraction_path_for
from recall.manifest_types import IndexManifestV1, ManifestObjectV1
from recall.object_access import ManifestVerificationError
from recall.object_readers import (
    LocalObjectReader, ObjectReader, S3ObjectReader, VerifiedObject, require_manifest_objects,
)


def _extracted_view(
    entry: ManifestObjectV1, verified: VerifiedObject, path: Path, *, refusal_label: str
) -> VerifiedObject:
    """The extracted text of `verified`, or an error naming the object and why it was refused.

    An extraction refusal is written for the user, so its reason is kept. Any other error comes from
    a parser and may quote the document, so only its type is.
    """
    try:
        extracted = extract_document(path, verified.data)
    except DocumentExtractionError as exc:
        raise DocumentExtractionError(f"could not extract {refusal_label}: {exc}") from exc
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise ManifestVerificationError(
            f"could not extract {entry.uri}: {type(exc).__name__}"
        ) from exc
    return VerifiedObject(
        entry,
        extracted.text.encode("utf-8"),
        {**verified.metadata, **extracted.metadata},
        extracted.blocks,
    )


class ExtractingLocalObjectReader(LocalObjectReader):
    """Verify original bytes, then expose a UTF 8 extracted view to generation building."""

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject:
        return self._extract(entry, self._fetch_original(entry))

    def _fetch_original(self, entry: ManifestObjectV1) -> VerifiedObject:
        """The verified original bytes, with no extraction: enough to decide reuse."""
        return super().fetch(entry)

    def _extract(self, entry: ManifestObjectV1, verified: VerifiedObject) -> VerifiedObject:
        source_path = self._resolve(entry)
        path = extraction_path_for(source_path, entry.media_type)
        return _extracted_view(entry, verified, path, refusal_label=repr(source_path.name))

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]:
        return tuple(LocalObjectReader.fetch(self, entry) for entry in manifest.objects)


class ExtractingS3ObjectReader:
    """Apply the same format extraction to verified S3 bytes."""

    def __init__(self, base: S3ObjectReader) -> None:
        self._base = base

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject:
        return self._extract(entry, self._fetch_original(entry))

    def _fetch_original(self, entry: ManifestObjectV1) -> VerifiedObject:
        """The verified original bytes, with no extraction: enough to decide reuse."""
        return self._base.fetch(entry)

    def _extract(self, entry: ManifestObjectV1, verified: VerifiedObject) -> VerifiedObject:
        name = extraction_path_for(Path(unquote(urlsplit(entry.uri).path)).name, entry.media_type)
        return _extracted_view(entry, verified, Path(name), refusal_label=entry.uri)

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]:
        return tuple(self._base.fetch(entry) for entry in manifest.objects)


def reader_for_manifest(
    manifest: IndexManifestV1,
    *,
    local_roots: "tuple[Path, ...] | list[Path] | None" = None,
    s3_factory: "Callable[[], ObjectReader] | None" = None,
    required_scheme: Literal["s3"] | None = None,
) -> ObjectReader:
    """Pick the reader the manifest's objects actually need.

    The CLI used to build `S3ObjectReader.from_environment()` unconditionally, before it knew what
    the manifest contained. That needs boto3 and `RECALL_S3_ALLOWLIST`, so a local-only user hit an
    S3 configuration error while doing nothing that involved S3.

    A manifest mixing `s3://` and `file://` objects is REFUSED. It would carry two different
    immutability guarantees at once: the S3 half pinned to a version, the local half only
    detectable after the fact. One lineage record would then describe both, true of one half and
    overstated for the other, with nothing downstream able to tell which hit came from which.

    `s3_factory` is injectable so the choice can be tested without boto3 or an allowlist.
    """
    require_manifest_objects(manifest)
    schemes = {urlsplit(entry.uri).scheme for entry in manifest.objects}
    if len(schemes) > 1:
        raise ValueError(
            f"manifest mixes object schemes {sorted(schemes)}. A generation built from it would "
            "carry one lineage record describing two different immutability guarantees: S3 objects "
            "are pinned to a version, local files are only checked after the fact. Split it."
        )

    scheme = schemes.pop()
    if required_scheme is not None and scheme != required_scheme:
        raise ValueError("an S3 manifest must contain only S3 objects")
    if scheme == "file":
        if local_roots is not None:
            return ExtractingLocalObjectReader(local_roots)
        return ExtractingLocalObjectReader.from_environment()
    if scheme == "s3":
        reader = (s3_factory or S3ObjectReader.from_environment)()
        if isinstance(reader, S3ObjectReader):
            return ExtractingS3ObjectReader(reader)
        return reader
    raise ValueError(f"manifest objects use unsupported scheme {scheme!r}")
