"""Image memories: the original kept in the object root, one vector of image and text in the store.

An image memory lives in the isolated multimodal tenant (`recall.multimodal.MULTIMODAL_TENANT`).
Its original bytes are written once, under its SHA256 digest, below the configured object root;
the store row holds only the bounded reference `recall.multimodal.build_media_ref` validates,
and the text a caller supplied with the image (its text, caption and OCR), which is also what the
text legs search. The vector is the multimodal embedder's of the image and that text together.
"""

from __future__ import annotations

import base64
import io
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Protocol, cast
from urllib.parse import urlsplit

from recall.atomic_write import atomic_create_bytes
from recall.index_lock import single_writer
from recall.manifest import ObjectNotAllowed, local_path_for
from recall.multimodal import (
    DEFAULT_MAX_MEDIA_BYTES,
    MULTIMODAL_TENANT,
    OBJECT_ROOT_VARIABLE,
    AccessPolicy,
    MediaBudgetExceeded,
    MediaObjectRef,
    MediaValidationError,
    MultimodalQuery,
    MultimodalTenantConfig,
    VoyageMultimodalEmbedder,
    _IMAGE_FORMATS,
    _split_data_url,
    build_media_ref,
    fit_voyage_image,
    media_digest,
)
from recall.types import Chunk
from recall.types import IMAGE_RECORD_TYPE as IMAGE_RECORD_TYPE

#: The file extension each supported media type is written with, and read from.
_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
#: The media types an image memory may have; a manifest object of one is built as an image.
IMAGE_MEDIA_TYPES = frozenset(_EXTENSIONS)
_TYPES_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

MAX_IMAGE_BATCH_BYTES = 4 * DEFAULT_MAX_MEDIA_BYTES


class _ImageStore(Protocol):
    @property
    def tenant(self) -> str: ...

    def replace_sources(
        self, sources: list[str], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int: ...


class _MultimodalEmbedder(Protocol):
    def embed_multimodal(self, inputs: list[dict[str, object]]) -> list[list[float]]: ...


@dataclass(frozen=True)
class ImageMemory:
    """One image to remember, with the text that travels with it."""

    payload: bytes
    media_type: str
    source: str
    text: str = ""
    caption: str = ""
    ocr_text: str = ""
    timestamp: datetime | None = None


def media_type_for(path: Path) -> str:
    """The media type of an image file, named by its extension; anything else is refused."""
    media_type = _TYPES_BY_SUFFIX.get(path.suffix.lower())
    if media_type is None:
        raise MediaValidationError(
            f"{path.name}: only .png, .jpg, .jpeg and .webp images can be remembered"
        )
    return media_type


def _supplied_text(memory: ImageMemory) -> str:
    parts = [part.strip() for part in (memory.text, memory.caption, memory.ocr_text)]
    return "\n".join(part for part in parts if part)


def _data_url(memory: ImageMemory) -> str:
    encoded = base64.b64encode(memory.payload).decode("ascii")
    return f"data:{memory.media_type};base64,{encoded}"


def _object_uri(memory: ImageMemory, object_root: str) -> str:
    return object_root.strip().rstrip("/") + "/" + media_digest(memory.payload) + _EXTENSIONS[
        memory.media_type
    ]


def _admit(memory: ImageMemory, object_root: str) -> MediaObjectRef:
    """Validate one image without writing anything, and return its reference."""
    if memory.media_type not in _EXTENSIONS:
        raise MediaValidationError(f"unsupported media type: {memory.media_type!r}")
    ref = build_media_ref(
        memory.payload,
        media_type=memory.media_type,
        object_uri=_object_uri(memory, object_root),
        object_root=object_root,
        caption=memory.caption,
        ocr_text=memory.ocr_text,
        authoritative_timestamp=memory.timestamp,
    )
    from PIL import Image

    try:
        with Image.open(io.BytesIO(memory.payload), formats=[memory.media_type[6:].upper()]) as image:
            ceiling = Image.MAX_IMAGE_PIXELS
            if ceiling is not None and image.width * image.height > ceiling:
                raise MediaValidationError(f"{memory.source}: image exceeds the {ceiling} pixel decode budget")
            image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise MediaValidationError(
            f"{memory.source}: not a readable {memory.media_type} image ({exc})"
        ) from exc
    return ref


def _open_original(name: str, flags: int) -> int:
    return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def _write_original(memory: ImageMemory, ref: MediaObjectRef, root: Path) -> None:
    """Publish an original or confirm that its digest already names a matching regular file."""
    path = root / (ref.content_digest + _EXTENSIONS[ref.media_type])
    try:
        entry = path.lstat()
    except FileNotFoundError:
        try:
            atomic_create_bytes(path, memory.payload)
            return
        except FileExistsError:
            entry = path.lstat()
    if stat.S_ISREG(entry.st_mode):
        with io.open(path, "rb", opener=_open_original) as stored:
            opened = os.fstat(stored.fileno())
            if (
                stat.S_ISREG(opened.st_mode)
                and os.path.samestat(entry, opened)
                and stored.read(len(memory.payload) + 1) == memory.payload
            ):
                return
    raise MediaValidationError(f"existing original {path.name} is not a matching regular file")


def read_verified_image_original(path: Path, ref: MediaObjectRef) -> bytes:
    """Read the recorded bytes of a confined regular image original."""
    with io.open(path, "rb", opener=_open_original) as stored:
        if not stat.S_ISREG(os.fstat(stored.fileno()).st_mode):
            raise MediaValidationError("image original is not a regular file")
        data = stored.read(ref.byte_size + 1)
    if len(data) != ref.byte_size or media_digest(data) != ref.content_digest:
        raise MediaValidationError("image original does not match its stored reference")
    return data


def image_chunk(memory: ImageMemory, ref: MediaObjectRef) -> Chunk:
    """The store row of an image memory: its text and the reference, never its bytes."""
    return Chunk(
        id=f"image:{media_digest((memory.source + ref.content_digest).encode())}",
        source=memory.source,
        text=_supplied_text(memory) or f"[image {memory.media_type}]",
        metadata={**ref.metadata(), "record_type": IMAGE_RECORD_TYPE, "modality": "image"},
    )


def image_ref(metadata: Mapping[str, object]) -> MediaObjectRef | None:
    """The reference an image memory's row holds, or None for a row that is not an image.

    A row whose metadata no longer validates raises a media validation or budget error.
    """
    if metadata.get("record_type") != IMAGE_RECORD_TYPE:
        return None
    byte_size = metadata.get("media_byte_size")
    timestamp = metadata.get("authoritative_timestamp")
    source_uri = metadata.get("source_uri")
    access_policy = metadata.get("access_policy", "tenant")
    media_type = metadata.get("media_type")
    if type(byte_size) is not int:
        raise MediaValidationError("image metadata byte size must be an integer")
    if source_uri is not None and not isinstance(source_uri, str):
        raise MediaValidationError("image metadata source URI must be text")
    if timestamp is not None and not isinstance(timestamp, str):
        raise MediaValidationError("image metadata timestamp must be ISO 8601 text")
    if not isinstance(access_policy, str):
        raise MediaValidationError("image metadata access policy must be text")
    if not isinstance(media_type, str) or media_type not in _EXTENSIONS:
        raise MediaValidationError("image metadata needs a supported image media type")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp) if timestamp is not None else None
    except ValueError as exc:
        raise MediaValidationError("image metadata timestamp is invalid") from exc
    return MediaObjectRef(
        content_digest=str(metadata.get("content_digest", "")),
        media_type=media_type,
        byte_size=byte_size,
        object_uri=str(metadata.get("object_uri", "")),
        tenant_id=str(metadata.get("tenant_id", "")),
        source_uri=source_uri,
        authoritative_timestamp=parsed_timestamp,
        access_policy=cast(AccessPolicy, access_policy),
        caption=str(metadata.get("caption") or ""),
        ocr_text=str(metadata.get("ocr_text") or ""),
    )


def image_query(data_url: str) -> MultimodalQuery:
    """The image a search asks with, from a base64 data URL, admitted as an ingested image is.

    Raises `MediaValidationError` for anything but a readable JPEG, PNG or WebP data URL, and
    `MediaBudgetExceeded` past the media byte budget; nothing is sent to the provider either way.
    """
    max_header = max(len(f"data:{media_type};base64,") for media_type in _IMAGE_FORMATS)
    max_encoded_bytes = 4 * ((DEFAULT_MAX_MEDIA_BYTES + 2) // 3)
    if len(data_url) > max_header + max_encoded_bytes:
        raise MediaBudgetExceeded("image query exceeds the media byte budget")
    decoded = _split_data_url(data_url)
    if decoded is None:
        raise MediaValidationError("an image query is a base64 data URL: data:<media type>;base64,<bytes>")
    media_type, payload = decoded
    if media_type not in _EXTENSIONS:
        raise MediaValidationError(f"unsupported media type: {media_type!r}")
    query = MultimodalQuery(image_bytes=payload, media_type=media_type)
    try:
        from PIL import Image
    except ImportError as exc:
        raise MediaValidationError("image search requires Pillow from the Voyage extra") from exc

    try:
        fitted, changed = fit_voyage_image(data_url, strict=True)
        if not changed:
            with Image.open(BytesIO(payload), formats=[_IMAGE_FORMATS[media_type]]) as original:
                original.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise MediaValidationError(f"the image query is not a readable {media_type} image ({exc})") from exc
    if changed:
        fitted_payload = _split_data_url(fitted)
        assert fitted_payload is not None
        query = replace(query, image_bytes=fitted_payload[1])
    return query


class ImageQueryEmbedder:
    """A multimodal embedder that asks every query with one image beside the query's text.

    Built for one request and never cached: the image belongs to the search that sent it. Every
    other attribute, the embedding profile among them, is the wrapped embedder's.
    """

    #: Read by `recall.temporal_scope`: a search that sends an image is never set aside.
    asks_with_image = True

    def __init__(self, inner: VoyageMultimodalEmbedder, image: MultimodalQuery) -> None:
        self._inner = inner
        self._image = image

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def name(self) -> str:
        return self._inner.name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(replace(self._image, text=text or None))

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


def remember_images(
    store: _ImageStore,
    embedder: _MultimodalEmbedder,
    memories: list[ImageMemory],
    *,
    object_root: str,
) -> int:
    """Store each image's original, embed it with its text, and write its row; return rows written.

    Every image is checked before anything is written: a type outside JPEG, PNG and WebP, bytes
    that do not decode as the declared type, an image over the media budget, or a root other than
    a ``file://`` one refuses the whole call. Each source's rows are replaced, as `recall index`
    replaces a file's.
    """
    from recall.embedding_core import EmbeddingProfile
    from recall.lite.store import LiteStore

    _require_image_tenant(store.tenant)
    refs = _keep_originals(memories, object_root)
    if not refs:
        return 0
    vectors = embedder.embed_multimodal(_embedding_inputs(memories))
    chunks = [image_chunk(memory, ref) for memory, ref in zip(memories, refs, strict=True)]
    profile = getattr(embedder, "profile", None)
    if isinstance(store, LiteStore) and isinstance(profile, EmbeddingProfile):
        fingerprint = profile.fingerprint()
        for chunk in chunks:
            chunk.metadata["lite_embedding_fingerprint"] = fingerprint
    with single_writer(store):
        return store.replace_sources([memory.source for memory in memories], chunks, vectors)


def generation_image(
    payload: bytes, media_type: str, source: str, embedder: object, tenant: str, *,
    config: MultimodalTenantConfig,
) -> tuple[Chunk, list[float]]:
    """One image object of a generation's manifest: its original kept, its row and its vector.

    The generation build's counterpart of `remember_images`, with the same admission and the same
    row. A manifest carries no caption or OCR, so the image is embedded alone. Refused before
    anything is written or sent outside the image tenant, without multimodal enabled and an
    object root, or with an embedder that cannot embed images.
    """
    _require_image_tenant(tenant)
    embed = getattr(embedder, "embed_multimodal", None)
    if not callable(embed):
        raise MediaValidationError(
            f"{source}: an image object needs a multimodal embedder (--embedder voyage-multimodal)"
        )
    if not config.enabled or not config.object_root:
        raise MediaValidationError(
            f"{source}: an image object needs RECALL_MULTIMODAL_ENABLED=1 and "
            f"{OBJECT_ROOT_VARIABLE}"
        )
    memory = ImageMemory(payload=payload, media_type=media_type, source=source)
    [ref] = _keep_originals([memory], config.object_root)
    [vector] = embed(_embedding_inputs([memory]))
    return image_chunk(memory, ref), vector


def _require_image_tenant(tenant: str) -> None:
    if tenant != MULTIMODAL_TENANT:
        raise MediaValidationError(
            f"image memories belong to the {MULTIMODAL_TENANT!r} tenant, not {tenant!r}"
        )


def _embedding_inputs(memories: list[ImageMemory]) -> list[dict[str, object]]:
    return [
        {
            "content": [
                *([{"type": "text", "text": text}] if (text := _supplied_text(memory)) else []),
                {"type": "image_base64", "image_base64": _data_url(memory)},
            ]
        }
        for memory in memories
    ]


def _keep_originals(memories: list[ImageMemory], object_root: str) -> list[MediaObjectRef]:
    """Admit every image, then write each original once under the root; return the references.

    A root other than ``file://``, two images with one source, a batch over its byte budget or
    any image that fails admission refuses the whole batch before anything is written.
    """
    scheme = urlsplit(object_root.strip()).scheme
    if scheme != "file":
        raise MediaValidationError(
            f"RE-call writes originals only to a file:// object root; upload to {scheme}:// "
            "yourself and record each object with build_media_ref"
        )
    sources = [memory.source for memory in memories]
    if len(set(sources)) != len(sources):
        raise MediaValidationError("each image in a batch must have a distinct source")
    if sum(len(memory.payload) for memory in memories) > MAX_IMAGE_BATCH_BYTES:
        raise MediaBudgetExceeded(f"image batch exceeds the {MAX_IMAGE_BATCH_BYTES} byte budget")
    refs = [_admit(memory, object_root) for memory in memories]
    if not refs:
        return refs
    try:
        root = local_path_for(object_root.strip())
    except ObjectNotAllowed as exc:
        raise MediaValidationError(str(exc)) from exc
    root.mkdir(parents=True, exist_ok=True)
    for memory, ref in zip(memories, refs, strict=True):
        _write_original(memory, ref, root)
    return refs
