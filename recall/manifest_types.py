"""Immutable inventory records shared by object readers and generation lineage."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from recall.digests import is_sha256_hex
from recall.identity_json import LineageError, canonical_json, canonical_sha256


MANIFEST_SCHEMA_VERSION = 1


def _sha256(value: str, *, field_name: str) -> str:
    normalised = value.lower()
    if not is_sha256_hex(normalised):
        raise LineageError(f"{field_name} must be a 64-character SHA-256 digest")
    return normalised


@dataclass(frozen=True)
class ManifestObjectV1:
    uri: str
    version_id: str
    media_type: str
    size: int
    sha256: str
    #: Optional explicit grouping boundary for contextualized document embedders. Absent means
    #: this object is its own document, never a directory inferred by the reader.
    context_group_id: str | None = None

    def __post_init__(self) -> None:
        parsed = urlsplit(self.uri)
        if parsed.query or parsed.fragment:
            raise LineageError("manifest object URI cannot contain a query or fragment")

        # `file://` is accepted alongside `s3://` so a corpus that lives in a directory can become
        # a generation. Without it, calibration was unreachable for anyone who had not stood up
        # object storage, because calibration requires a generation and a generation required S3.
        #
        # ⚠️ The two are NOT equivalent guarantees, and the difference is enforced below rather
        # than left to a reader's goodwill. S3 `version_id` names one specific set of bytes
        # forever, so an entry and its object cannot drift apart. A local file has no version and
        # can be rewritten in place after the manifest is written. The only honest version a local
        # file has is what is inside it, so `version_id` is REQUIRED to equal the content digest.
        # An arbitrary string there would look like an S3 version id while promising something it
        # cannot deliver. What the local path buys is DETECTION of divergence, never prevention.
        if parsed.scheme == "file":
            if not parsed.path.lstrip("/"):
                raise LineageError("manifest object URI must be file:///absolute/path")
            # Compared case-insensitively because `sha256` is normalised to lowercase at the END of
            # this method, after this point. Comparing the raw values would reject a correct entry
            # written with an uppercase digest, which is a validator failing on presentation rather
            # than on substance.
            if self.version_id.lower() != self.sha256.lower():
                raise LineageError(
                    "a file:// manifest object's version_id must be its content digest. A local "
                    "file has no version other than its contents, and any other value would name "
                    "an immutability guarantee the filesystem does not provide."
                )
        elif parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
            raise LineageError("manifest object URI must be s3://bucket/key or file:///path")

        if not self.version_id or self.version_id.lower() == "null":
            raise LineageError("manifest object version_id must name an immutable object version")
        if not self.media_type:
            raise LineageError("manifest object media_type must be non-empty")
        if self.size < 0:
            raise LineageError("manifest object size cannot be negative")
        if self.context_group_id is not None and not self.context_group_id.strip():
            raise LineageError("manifest object context_group_id must be non-empty when supplied")
        object.__setattr__(self, "sha256", _sha256(self.sha256, field_name="sha256"))
        if parsed.scheme == "file":
            # The version IS the digest for a local file, so it is stored in the digest's own
            # canonical form. Kept as written, an uppercase entry gave the same bytes a different
            # manifest digest, and so a different corpus fingerprint than a tool-written one.
            # Every writer here already emits lowercase (`hashlib...hexdigest()`), so this changes
            # no digest a tool produced.
            object.__setattr__(self, "version_id", self.sha256)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "uri": self.uri,
            "version_id": self.version_id,
            "media_type": self.media_type,
            "size": self.size,
            "sha256": self.sha256,
        }
        if self.context_group_id is not None:
            payload["context_group_id"] = self.context_group_id
        return payload


@dataclass(frozen=True)
class IndexManifestV1:
    """Canonical inventory of one tenant corpus's objects.

    Each object is an immutable S3 object version, or a `file://` object pinned only by its
    content digest: a local file is not immutable, so for it the inventory detects a divergence
    rather than preventing one (see `ManifestObjectV1`).
    """

    tenant_id: str
    corpus_version: str
    objects: tuple[ManifestObjectV1, ...]
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise LineageError(f"unsupported manifest schema_version {self.schema_version}")
        if not self.tenant_id.strip() or not self.corpus_version.strip():
            raise LineageError("manifest tenant_id and corpus_version must be non-empty")
        ordered = tuple(sorted(self.objects, key=lambda item: (item.uri, item.version_id)))
        uris = [item.uri for item in ordered]
        if len(uris) != len(set(uris)):
            raise LineageError("manifest contains a duplicate object URI")
        object.__setattr__(self, "objects", ordered)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.to_dict())

    @property
    def corpus_fingerprint(self) -> str:
        return self.digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tenant_id": self.tenant_id,
            "corpus_version": self.corpus_version,
            "objects": [item.to_dict() for item in self.objects],
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict()).decode("utf-8") + "\n"

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "IndexManifestV1":
        raw_objects = value.get("objects")
        if not isinstance(raw_objects, list):
            raise LineageError("manifest objects must be an array")
        objects: list[ManifestObjectV1] = []
        for raw in raw_objects:
            if not isinstance(raw, Mapping):
                raise LineageError("every manifest object must be an object")
            objects.append(
                ManifestObjectV1(
                    uri=str(raw.get("uri", "")),
                    version_id=str(raw.get("version_id", "")),
                    media_type=str(raw.get("media_type", "")),
                    size=int(raw.get("size", -1)),
                    sha256=str(raw.get("sha256", "")),
                    context_group_id=(
                        str(raw["context_group_id"])
                        if raw.get("context_group_id") is not None
                        else None
                    ),
                )
            )
        return cls(
            schema_version=int(value.get("schema_version", 0)),
            tenant_id=str(value.get("tenant_id", "")),
            corpus_version=str(value.get("corpus_version", "")),
            objects=tuple(objects),
        )

    @classmethod
    def from_json(cls, data: str | bytes) -> "IndexManifestV1":
        try:
            value = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LineageError(f"invalid manifest JSON: {exc}") from exc
        if not isinstance(value, Mapping):
            raise LineageError("manifest root must be an object")
        return cls.from_dict(value)
