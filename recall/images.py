"""Image memories: the original kept in the object root, one vector of image and text in the store.

An image memory lives in the isolated multimodal tenant (`recall.multimodal.MULTIMODAL_TENANT`).
Its original bytes are written once, under its SHA256 digest, below the configured object root;
the store row holds only the bounded reference `recall.multimodal.build_media_ref` validates,
and the text a caller supplied with the image (its text, caption and OCR), which is also what the
text legs search. The vector is the multimodal embedder's of the image and that text together.
"""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from typing import Protocol

from recall.index_lock import single_writer
from recall.multimodal import (
    DEFAULT_MAX_MEDIA_BYTES,
    MediaBudgetExceeded,
    MediaValidationError,
    MultimodalQuery,
    VoyageMultimodalEmbedder,
    _IMAGE_FORMATS,
    _split_data_url,
    fit_voyage_image,
)
from recall.types import Chunk
from recall.types import IMAGE_RECORD_TYPE as IMAGE_RECORD_TYPE

from recall.image_evidence import (
    IMAGE_MEDIA_TYPES as IMAGE_MEDIA_TYPES,
    MAX_IMAGE_BATCH_BYTES as MAX_IMAGE_BATCH_BYTES,
    ImageMemory as ImageMemory,
    _embedding_inputs,
    _keep_originals,
    _require_image_tenant,
    generation_image as generation_image,
    image_chunk as image_chunk,
    image_ref as image_ref,
    media_type_for as media_type_for,
    read_verified_image_original as read_verified_image_original,
)


class _ImageStore(Protocol):
    @property
    def tenant(self) -> str: ...

    def replace_sources(
        self, sources: list[str], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int: ...


class _MultimodalEmbedder(Protocol):
    def embed_multimodal(self, inputs: list[dict[str, object]]) -> list[list[float]]: ...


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
    if media_type not in IMAGE_MEDIA_TYPES:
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

    _require_image_tenant(store.tenant)
    refs = _keep_originals(memories, object_root)
    if not refs:
        return 0
    vectors = embedder.embed_multimodal(_embedding_inputs(memories))
    chunks = [image_chunk(memory, ref) for memory, ref in zip(memories, refs, strict=True)]
    profile = getattr(embedder, "profile", None)
    fingerprint_key = getattr(store, "embedding_fingerprint_metadata_key", None)
    if isinstance(fingerprint_key, str) and isinstance(profile, EmbeddingProfile):
        fingerprint = profile.fingerprint()
        for chunk in chunks:
            chunk.metadata[fingerprint_key] = fingerprint
    with single_writer(store):
        return store.replace_sources([memory.source for memory in memories], chunks, vectors)
