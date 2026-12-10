"""Validate media provenance and project bounded evidence from media references."""

from __future__ import annotations

import base64
import hashlib
import os
import posixpath
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from urllib.parse import SplitResult, unquote, urlsplit

from recall.digests import is_sha256_hex
from recall.errors import RecallError

#: The variable naming the root that holds every admitted original.
OBJECT_ROOT_VARIABLE = "RECALL_MULTIMODAL_OBJECT_ROOT"

MULTIMODAL_TENANT = "re-call-multimodal"


DEFAULT_MAX_MEDIA_BYTES = 30 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 30 * 1024 * 1024


DEFAULT_MAX_SIDECAR_CHARS = 64_000

SUPPORTED_MEDIA_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


#: Every policy requires the owning tenant. "private" also requires a non-empty principal;
#: "public" is recorded but enforced exactly as "tenant" is today.
AccessPolicy = Literal["private", "tenant", "public"]


class MultimodalError(ValueError, RecallError):
    """Base class for fail closed multimodal validation and access errors."""


class MediaValidationError(MultimodalError):
    """The media or its provenance is not safe to admit."""


class MediaAccessDenied(MultimodalError):
    """The caller cannot access the original media reference."""


class MediaBudgetExceeded(MultimodalError):
    """An upload, an image query, or a projected response would exceed its media byte budget."""


def media_digest(payload: bytes) -> str:
    """Return the content address used for media provenance and linkage."""
    return hashlib.sha256(payload).hexdigest()


def _validate_digest(value: str) -> str:
    normalized = value.strip().lower()
    if not is_sha256_hex(normalized):
        raise MediaValidationError("media content_digest must be a SHA256 hex digest")
    return normalized


def _validate_uri(value: str, field: str) -> str:
    normalized = value.strip()
    if not normalized or not normalized.startswith(("s3://", "file://")):
        raise MediaValidationError(f"{field} must use a controlled s3:// or file:// URI")
    return normalized


_MAX_URI_DECODE_PASSES = 3
_OUTSIDE_ROOT = "object_uri is outside the configured multimodal object root"


def _split_controlled_uri(value: str, field: str) -> SplitResult:
    """A controlled URI's parts, refused with this module's own error when it does not parse."""
    validated = _validate_uri(value, field)
    try:
        return urlsplit(validated)
    except ValueError as exc:
        raise MediaValidationError(f"{field} is not a valid URI") from exc


def _decoded_path(path: str, error: str) -> tuple[str, str]:
    """The path decoded to its fixpoint, literally and normalised, refusing what a consumer could escape by."""
    decoded = path
    for _ in range(_MAX_URI_DECODE_PASSES):
        if any(part == ".." for part in decoded.split("/")):
            raise MediaValidationError(error)
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    # DAT-002, owner decision 2026-11-06: a consumer decodes once, so a path whose single decode
    # differs from its fixpoint names one object to the checks below and another to the fetch
    # ('me%2564ia' passes as 'media' and is fetched as 'me%64ia'). It is refused, at the cost of
    # keys whose literal name holds '%' and two hex digits.
    if unquote(path) != decoded:
        raise MediaValidationError(
            f"{error}: the path is percent-encoded more than once, or its name holds a literal "
            "'%' followed by two hex digits"
        )
    # A path still changing after the last pass would hide its remaining encodings from the
    # checks below, and a backslash is a separator to a Windows consumer but not to posixpath.
    # A leading empty segment is refused because normpath folds it away and the '//' left in the
    # stored URI is a UNC host to a Windows consumer. One later in the path is a legitimate key
    # (S3 allows them); `_validate_object_root` admits it only after the root's own prefix.
    if (
        unquote(decoded) != decoded
        or "\\" in decoded
        or "\x00" in decoded
        or decoded.startswith("//")
    ):
        raise MediaValidationError(error)
    normalized = posixpath.normpath(decoded)
    if (
        any(part == ".." for part in decoded.split("/"))
        or normalized == ".."
        or normalized.startswith("../")
    ):
        raise MediaValidationError(error)
    return decoded, normalized


def _object_root_path(object_root: str, field: str) -> tuple[SplitResult, str, str]:
    """A root's parts, its normalised and its literal decoded paths, refused naming the root."""
    root = _split_controlled_uri(object_root, field)
    literal_root, root_path = _decoded_path(root.path, f"{field} is not a usable object root")
    if not root_path.startswith("/"):
        raise MediaValidationError(
            f"{field} must name an absolute path prefix, such as s3://bucket/prefix/"
        )
    return root, root_path, literal_root


def _validate_object_root(object_uri: str, object_root: str) -> str:
    uri = _split_controlled_uri(object_uri, "object_uri")
    root, root_path, literal_root = _object_root_path(object_root, "object_root")
    if (uri.scheme, uri.netloc) != (root.scheme, root.netloc):
        raise MediaValidationError(_OUTSIDE_ROOT)
    literal_path, uri_path = _decoded_path(uri.path, _OUTSIDE_ROOT)
    try:
        common_path = posixpath.commonpath([uri_path, root_path])
    except ValueError:
        common_path = ""
    if (
        uri_path == root_path
        or common_path != root_path
        or not uri_path.startswith(root_path.rstrip("/") + "/")
        # An S3 key is literal: an empty or '.' segment in either path names another key than
        # normpath suggests, so the literal paths must agree on the root's own prefix too.
        or not literal_path.startswith(
            literal_root if literal_root.endswith("/") else literal_root + "/"
        )
    ):
        raise MediaValidationError(_OUTSIDE_ROOT)
    return uri.geturl()


@dataclass(frozen=True)
class MediaObjectRef:
    """Bounded metadata for an original object held outside vector storage."""

    content_digest: str
    media_type: str
    byte_size: int
    object_uri: str
    tenant_id: str
    source_uri: str | None = None
    authoritative_timestamp: datetime | None = None
    access_policy: AccessPolicy = "tenant"
    ocr_text: str = ""
    caption: str = ""
    entities: tuple[str, ...] = ()
    location: str | None = None
    regions: tuple[str, ...] = ()
    page_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "content_digest", _validate_digest(self.content_digest))
        if self.media_type not in SUPPORTED_MEDIA_TYPES:
            raise MediaValidationError(f"unsupported media type: {self.media_type!r}")
        if self.byte_size < 1:
            raise MediaValidationError("media byte_size must be positive")
        if self.byte_size > DEFAULT_MAX_MEDIA_BYTES:
            raise MediaBudgetExceeded("media byte_size exceeds the default admission budget")
        # Stored as validated, as content_digest is: a padded tenant_id would make
        # project_media_evidence deny the media its own tenant.
        object.__setattr__(self, "object_uri", _validate_uri(self.object_uri, "object_uri"))
        if self.source_uri is not None:
            object.__setattr__(self, "source_uri", _validate_uri(self.source_uri, "source_uri"))
        object.__setattr__(self, "tenant_id", self.tenant_id.strip())
        if not self.tenant_id:
            raise MediaValidationError("media tenant_id must be non-empty")
        if self.access_policy not in {"private", "tenant", "public"}:
            raise MediaValidationError("access_policy must be private, tenant, or public")
        for field_name, value in (
            ("ocr_text", self.ocr_text),
            ("caption", self.caption),
            ("location", self.location or ""),
        ):
            if len(value) > DEFAULT_MAX_SIDECAR_CHARS:
                raise MediaValidationError(f"{field_name} exceeds the bounded sidecar limit")
        if any(not item.strip() for item in (*self.entities, *self.regions, *self.page_refs)):
            raise MediaValidationError(
                "media entities, regions, and page_refs must be non-empty strings"
            )

    @property
    def media_id(self) -> str:
        return f"{self.tenant_id}:{self.content_digest}"

    def metadata(self) -> dict[str, object]:
        """Return storage-safe metadata. It intentionally has no payload or data URL."""
        return {
            "media_id": self.media_id,
            "content_digest": self.content_digest,
            "media_type": self.media_type,
            "media_byte_size": self.byte_size,
            "object_uri": self.object_uri,
            "source_uri": self.source_uri,
            "tenant_id": self.tenant_id,
            "access_policy": self.access_policy,
            "authoritative_timestamp": (
                self.authoritative_timestamp.isoformat()
                if self.authoritative_timestamp is not None
                else None
            ),
            "ocr_text": self.ocr_text,
            "caption": self.caption,
            "entities": list(self.entities),
            "location": self.location,
            "regions": list(self.regions),
            "page_refs": list(self.page_refs),
        }


def build_media_ref(
    payload: bytes,
    *,
    media_type: str,
    object_uri: str,
    object_root: str | None = None,
    tenant_id: str = MULTIMODAL_TENANT,
    source_uri: str | None = None,
    authoritative_timestamp: datetime | None = None,
    access_policy: AccessPolicy = "tenant",
    ocr_text: str = "",
    caption: str = "",
    entities: Sequence[str] = (),
    location: str | None = None,
    regions: Sequence[str] = (),
    page_refs: Sequence[str] = (),
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> MediaObjectRef:
    """Validate an upload and return only its controlled, digest-linked reference."""
    if tenant_id != MULTIMODAL_TENANT:
        raise MediaValidationError(
            f"media tenant is fixed at {MULTIMODAL_TENANT!r}; refusing tenant aliasing"
        )
    if len(payload) < 1:
        raise MediaValidationError("media payload must not be empty")
    if len(payload) > max_bytes:
        raise MediaBudgetExceeded(
            f"media payload is {len(payload)} bytes, over the {max_bytes} byte admission budget"
        )
    if object_root is not None:
        root = object_root.strip()
    else:
        configured_root = os.environ.get(OBJECT_ROOT_VARIABLE)
        if configured_root is None or not configured_root.strip():
            raise MediaValidationError(
                f"{OBJECT_ROOT_VARIABLE} or an explicit object_root is required"
            )
        root = configured_root.strip()
    if not root:
        raise MediaValidationError("object_root must not be empty")
    normalized_uri = _validate_object_root(object_uri, root)
    return MediaObjectRef(
        content_digest=media_digest(payload),
        media_type=media_type,
        byte_size=len(payload),
        object_uri=normalized_uri,
        tenant_id=tenant_id,
        source_uri=source_uri,
        authoritative_timestamp=authoritative_timestamp,
        access_policy=access_policy,
        ocr_text=ocr_text,
        caption=caption,
        entities=tuple(entities),
        location=location,
        regions=tuple(regions),
        page_refs=tuple(page_refs),
    )


@dataclass(frozen=True)
class MultimodalSidecar:
    """A retrieval record linking text to one original media object."""

    media: MediaObjectRef
    text: str = ""

    def __post_init__(self) -> None:
        if len(self.text) > DEFAULT_MAX_SIDECAR_CHARS:
            raise MediaValidationError("multimodal sidecar text exceeds the bounded limit")

    def metadata(self) -> dict[str, object]:
        result = self.media.metadata()
        result["sidecar_text"] = self.text
        return result


@dataclass(frozen=True)
class MultimodalQuery:
    """Text or transient image input accepted by the multimodal provider."""

    text: str | None = None
    image_bytes: bytes | None = None
    media_type: str | None = None
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES

    def __post_init__(self) -> None:
        if self.text is None and self.image_bytes is None:
            raise MediaValidationError("a multimodal query needs text or image bytes")
        if self.text is not None and len(self.text) > DEFAULT_MAX_SIDECAR_CHARS:
            raise MediaValidationError("multimodal query text exceeds the bounded limit")
        if self.image_bytes is not None:
            if self.max_bytes < 1 or self.max_bytes > DEFAULT_MAX_MEDIA_BYTES:
                raise MediaValidationError(
                    f"max_bytes must be between 1 and {DEFAULT_MAX_MEDIA_BYTES}"
                )
            if self.media_type not in SUPPORTED_MEDIA_TYPES:
                raise MediaValidationError("image queries need a supported media type")
            if not self.image_bytes:
                raise MediaValidationError("image query bytes must not be empty")
            if len(self.image_bytes) > self.max_bytes:
                raise MediaBudgetExceeded("image query exceeds the media byte budget")

    def provider_input(self) -> dict[str, object]:
        content: list[dict[str, str]] = []
        if self.text is not None:
            content.append({"type": "text", "text": self.text})
        if self.image_bytes is not None:
            encoded = base64.b64encode(self.image_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_base64",
                    "image_base64": f"data:{self.media_type};base64,{encoded}",
                }
            )
        return {"content": content}


def authorize_media_original(media: MediaObjectRef, requester_tenant: str, principal: str) -> None:
    """Require the owning tenant and an authenticated principal for private media."""
    if requester_tenant != media.tenant_id:
        raise MediaAccessDenied("media may only be accessed from its owning tenant")
    if media.access_policy == "private" and not principal.strip():
        raise MediaAccessDenied("private media requires an authenticated principal")


def project_media_evidence(
    media: MediaObjectRef,
    *,
    requester_tenant: str,
    principal: str,
    include_original: bool = True,
    used_bytes: int = 0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    object_root: str | None = None,
) -> dict[str, object]:
    """Project a media reference's provenance for an authorized requester, or refuse.

    Raises `MediaAccessDenied` for a requester outside the owning tenant, or for private media
    without a principal, and `MediaBudgetExceeded` when ``used_bytes`` plus the media's
    ``byte_size`` passes ``max_response_bytes``; nothing is projected in either case. The budget
    is charged whatever ``include_original`` says. ``include_original`` controls only the
    ``original_media`` entry: the provenance itself always carries ``object_uri`` and
    ``content_digest``.

    A reference need not come from `build_media_ref`, so its ``object_uri`` is checked again
    under ``object_root``, or under ``RECALL_MULTIMODAL_OBJECT_ROOT`` when that is set, and
    refused with `MediaValidationError` if it lies outside. With neither, it is not checked.
    """
    authorize_media_original(media, requester_tenant, principal)
    root = object_root
    if root is None:
        root = os.environ.get(OBJECT_ROOT_VARIABLE, "").strip() or None
    if root is not None:
        _validate_object_root(media.object_uri, root)
    if used_bytes < 0 or used_bytes + media.byte_size > max_response_bytes:
        raise MediaBudgetExceeded("original media would exceed the response byte budget")
    result = media.metadata()
    result["principal"] = principal
    result["original_media"] = (
        {"object_uri": media.object_uri, "content_digest": media.content_digest}
        if include_original
        else None
    )
    return result
