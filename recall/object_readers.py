"""Canonical manifests and immutable, allowlisted S3 object retrieval."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from urllib.parse import unquote, urlsplit

from recall.identity_json import LineageError
from recall.manifest_types import IndexManifestV1, ManifestObjectV1
from recall.object_access import (
    ManifestVerificationError as ManifestVerificationError,
    ObjectNotAllowed as ObjectNotAllowed,
    _unc_supported as _unc_supported,
    local_path_for as local_path_for,
)


if TYPE_CHECKING:
    from recall.extracted_document import ExtractedBlock


class S3Client(Protocol):
    def get_object(self, **kwargs: Any) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class S3Location:
    bucket: str
    key: str

    @classmethod
    def parse(cls, uri: str) -> "S3Location":
        parsed = urlsplit(uri)
        key = unquote(parsed.path.lstrip("/"))
        if parsed.scheme != "s3" or not parsed.netloc or not key:
            raise ManifestVerificationError(f"invalid S3 URI {uri!r}")
        if parsed.query or parsed.fragment:
            raise ManifestVerificationError("S3 object URI cannot contain query or fragment")
        return cls(parsed.netloc, key)


@dataclass(frozen=True)
class S3Prefix:
    bucket: str
    prefix: str

    def contains(self, location: S3Location) -> bool:
        return location.bucket == self.bucket and location.key.startswith(self.prefix)


@dataclass(frozen=True)
class S3Allowlist:
    prefixes: tuple[S3Prefix, ...]

    def __post_init__(self) -> None:
        if not self.prefixes:
            raise ValueError("at least one S3 bucket/prefix must be allowlisted")

    @classmethod
    def parse(cls, value: str) -> "S3Allowlist":
        prefixes: list[S3Prefix] = []
        for raw in value.split(","):
            item = raw.strip()
            if not item:
                continue
            parsed = urlsplit(item if "://" in item else f"s3://{item}")
            if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
                raise ValueError(f"invalid S3 allowlist entry {item!r}")
            prefixes.append(S3Prefix(parsed.netloc, unquote(parsed.path.lstrip("/"))))
        return cls(tuple(prefixes))

    @classmethod
    def from_environment(cls) -> "S3Allowlist":
        raw = os.environ.get("RECALL_S3_ALLOWLIST", "")
        if not raw:
            raise ValueError("RECALL_S3_ALLOWLIST is required for S3 manifest access")
        return cls.parse(raw)

    def require(self, uri: str) -> S3Location:
        location = S3Location.parse(uri)
        if not any(prefix.contains(location) for prefix in self.prefixes):
            raise ObjectNotAllowed(f"S3 object {uri!r} is outside RECALL_S3_ALLOWLIST")
        return location


@dataclass(frozen=True)
class VerifiedObject:
    """A manifest checked object, optionally carrying its extracted generation view.

    ``data`` is raw immutable source bytes for base readers and UTF 8 extracted bytes for
    extracting readers. ``metadata`` and ``blocks`` are populated only for generation building;
    ``verify()`` deliberately returns the raw form so checksum verification never invokes an
    optional parser or LibreOffice.
    """

    entry: ManifestObjectV1
    data: bytes
    metadata: dict[str, Any] = field(default_factory=dict)
    blocks: tuple[ExtractedBlock, ...] = ()


@runtime_checkable
class ObjectReader(Protocol):
    """What a manifest reader must do, independent of where the bytes live.

    Introduced so callers can be typed against the capability rather than against S3 specifically.
    `recall/cli.py` and `GenerationManager.build` both named `S3ObjectReader` concretely, which is
    what made the local backend untypeable even once it existed.
    """

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject: ...

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]: ...


class S3ObjectReader:
    """Read only exact object versions selected by deployment configuration."""

    def __init__(self, client: S3Client, allowlist: S3Allowlist) -> None:
        self._client = client
        self._allowlist = allowlist

    @classmethod
    def from_environment(cls) -> "S3ObjectReader":
        """Build from the process credential chain and deployment-owned endpoint only.

        No request object is accepted here, so a tenant cannot supply credentials or redirect the
        service to an attacker-controlled S3 endpoint.
        """
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover, exercised without the optional extra
            raise ImportError('S3 access requires: pip install "recall-rag[s3]"') from exc
        endpoint = os.environ.get("RECALL_S3_ENDPOINT_URL")
        client = boto3.client("s3", endpoint_url=endpoint) if endpoint else boto3.client("s3")
        return cls(client, S3Allowlist.from_environment())

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject:
        location = self._allowlist.require(entry.uri)
        try:
            response = self._client.get_object(
                Bucket=location.bucket,
                Key=location.key,
                VersionId=entry.version_id,
            )
            body = response.get("Body")
            if body is None or not hasattr(body, "read"):
                raise ManifestVerificationError(f"S3 returned no body for {entry.uri}")
            data = body.read()
        except ManifestVerificationError:
            raise
        except Exception as exc:  # BROAD-CATCH: error-translation
            raise ManifestVerificationError(
                f"immutable object {entry.uri}@{entry.version_id} is unavailable: "
                f"{type(exc).__name__}"
            ) from exc

        returned_version = response.get("VersionId")
        if returned_version != entry.version_id:
            raise ManifestVerificationError(
                f"object version mismatch for {entry.uri}: expected {entry.version_id!r}, "
                f"received {returned_version!r}"
            )
        content_length = response.get("ContentLength")
        if content_length != entry.size or len(data) != entry.size:
            raise ManifestVerificationError(
                f"object size mismatch for {entry.uri}: expected {entry.size}, "
                f"received header={content_length!r}, body={len(data)}"
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry.sha256:
            raise ManifestVerificationError(
                f"object checksum mismatch for {entry.uri}: expected {entry.sha256}, "
                f"received {digest}"
            )
        return VerifiedObject(entry, data)

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]:
        return tuple(self.fetch(entry) for entry in manifest.objects)


def load_manifest(path: str | Path) -> IndexManifestV1:
    try:
        return IndexManifestV1.from_json(Path(path).read_bytes())
    except OSError as exc:
        raise LineageError(f"cannot read manifest {path}: {exc}") from exc


def load_inventory(path: str | Path) -> tuple[ManifestObjectV1, ...]:
    """Load a JSON array used by ``recall manifest create``."""
    import json

    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LineageError(f"cannot read object inventory {path}: {exc}") from exc
    if not isinstance(value, list):
        raise LineageError("object inventory must be a JSON array")
    wrapper = {
        "schema_version": 1,
        "tenant_id": "inventory-validation",
        "corpus_version": "inventory-validation",
        "objects": value,
    }
    return IndexManifestV1.from_dict(wrapper).objects


class LocalObjectReader:
    """Read manifest objects from the filesystem, confined to allowed roots.

    Exists so a corpus that lives in a directory can become a generation. Calibration requires a
    generation and generation build required S3, so before this a single-machine user could not
    calibrate at all: a documented capability unreachable from the configuration they actually had.

    ⚠️ **This is a weaker guarantee than `S3ObjectReader`, deliberately and visibly.** S3 object
    versioning pins one specific set of bytes forever, so a manifest entry and its object cannot
    drift apart. A local file can be rewritten in place after the manifest is written. What this
    reader provides is **detection**: it hashes what it actually read and refuses when that differs
    from the entry. It cannot provide prevention, and nothing here should be read as though it does.
    """

    def __init__(self, roots: "tuple[Path, ...] | list[Path]") -> None:
        if not roots:
            raise ValueError("at least one local root must be allowlisted")
        # Resolved once, so a symlink cannot be swapped underneath the containment check between
        # construction and read.
        self._roots = tuple(Path(r).resolve() for r in roots)

    @classmethod
    def from_environment(cls) -> "LocalObjectReader":
        raw = os.environ.get("RECALL_LOCAL_ALLOWLIST", "")
        if not raw:
            raise ValueError(
                "RECALL_LOCAL_ALLOWLIST is required for file:// manifest access. Without it a "
                "manifest could name any file on the machine."
            )
        return cls(tuple(Path(p.strip()) for p in raw.split(os.pathsep) if p.strip()))

    def _resolve(self, entry: ManifestObjectV1) -> Path:
        """The path this entry names, refused unless it is inside the allowlist.

        The URI-to-path half lives in `local_path_for`, because it was never the reader's alone:
        the desktop ingest path needs the same answer, derived its own, and the two disagreed.
        """
        path = local_path_for(entry.uri)
        # `is_relative_to` on the RESOLVED path, so `..` and symlinks cannot escape a root. This is
        # the local analogue of the S3 allowlist: without it a manifest names any file on disk.
        # Several allowlisted roots, checked on the path local_path_for has already resolved.
        # ast-grep-ignore: containment-via-confined
        if not any(path.is_relative_to(root) for root in self._roots):
            raise ObjectNotAllowed(
                f"local object {entry.uri!r} is outside RECALL_LOCAL_ALLOWLIST"
            )
        return path

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject:
        path = self._resolve(entry)
        try:
            data = path.read_bytes()
        except OSError as exc:
            # Surfaced as a verification failure, not an OSError, so a caller handling manifest
            # problems does not have to know which storage backend produced them.
            raise ManifestVerificationError(
                f"immutable object {entry.uri} is unavailable: {type(exc).__name__}"
            ) from exc

        if len(data) != entry.size:
            raise ManifestVerificationError(
                f"object size mismatch for {entry.uri}: expected {entry.size}, "
                f"received {len(data)}"
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry.sha256:
            raise ManifestVerificationError(
                f"object checksum mismatch for {entry.uri}: expected {entry.sha256}, "
                f"received {digest}. A local file changed after its manifest was written; this "
                f"reader detects that and cannot prevent it."
            )
        return VerifiedObject(entry, data)

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]:
        return tuple(self.fetch(entry) for entry in manifest.objects)


def require_manifest_objects(manifest: IndexManifestV1) -> None:
    if not manifest.objects:
        raise ValueError("manifest has no objects, so no reader can be chosen for it")
