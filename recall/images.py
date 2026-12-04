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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from recall.atomic_write import atomic_create_bytes
from recall.index_lock import single_writer
from recall.manifest import ObjectNotAllowed, local_path_for
from recall.multimodal import (
    DEFAULT_MAX_MEDIA_BYTES,
    MULTIMODAL_TENANT,
    MediaBudgetExceeded,
    MediaObjectRef,
    MediaValidationError,
    build_media_ref,
    media_digest,
)
from recall.types import Chunk
from recall.types import IMAGE_RECORD_TYPE as IMAGE_RECORD_TYPE

#: The file extension each supported media type is written with, and read from.
_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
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


def image_chunk(memory: ImageMemory, ref: MediaObjectRef) -> Chunk:
    """The store row of an image memory: its text and the reference, never its bytes."""
    return Chunk(
        id=f"image:{media_digest((memory.source + ref.content_digest).encode())}",
        source=memory.source,
        text=_supplied_text(memory) or f"[image {memory.media_type}]",
        metadata={**ref.metadata(), "record_type": IMAGE_RECORD_TYPE, "modality": "image"},
    )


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
    if store.tenant != MULTIMODAL_TENANT:
        raise MediaValidationError(
            f"image memories belong to the {MULTIMODAL_TENANT!r} tenant, not {store.tenant!r}"
        )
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
        return 0
    try:
        root = local_path_for(object_root.strip())
    except ObjectNotAllowed as exc:
        raise MediaValidationError(str(exc)) from exc
    root.mkdir(parents=True, exist_ok=True)
    for memory, ref in zip(memories, refs, strict=True):
        _write_original(memory, ref, root)
    vectors = embedder.embed_multimodal(
        [
            {
                "content": [
                    *(
                        [{"type": "text", "text": text}]
                        if (text := _supplied_text(memory))
                        else []
                    ),
                    {"type": "image_base64", "image_base64": _data_url(memory)},
                ]
            }
            for memory in memories
        ]
    )
    chunks = [image_chunk(memory, ref) for memory, ref in zip(memories, refs, strict=True)]
    with single_writer(store):
        return store.replace_sources(sources, chunks, vectors)
