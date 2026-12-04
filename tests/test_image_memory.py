"""Image memories: `recall.images.remember_images` and the `recall image add` command.

Offline: the store and the multimodal embedder are fakes, and the object root is a temporary
directory, so nothing here reaches Voyage, PostgreSQL or the network.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import cast

import pytest
from PIL import Image

from recall.images import ImageMemory, remember_images
from recall.multimodal import MULTIMODAL_TENANT, MediaValidationError
from recall.types import Chunk
from tests.conftest import requires_db
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture


def _png(colour: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    out = BytesIO()
    Image.new("RGB", (8, 8), colour).save(out, format="PNG")
    return out.getvalue()


class _Store:
    def __init__(self, tenant: str = MULTIMODAL_TENANT) -> None:
        self.tenant = tenant
        self.writes: list[tuple[list[str], list[Chunk], list[list[float]]]] = []

    def replace_sources(
        self, sources: list[str], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int:
        self.writes.append((sources, chunks, embeddings))
        return len(chunks)


class _Embedder:
    def __init__(self) -> None:
        self.inputs: list[dict[str, object]] = []

    def embed_multimodal(self, inputs: list[dict[str, object]]) -> list[list[float]]:
        self.inputs.extend(inputs)
        return [[0.0, 1.0] for _ in inputs]


def _root(tmp_path: Path) -> str:
    return (tmp_path / "objects").as_uri()


def test_an_original_is_kept_once_under_its_digest_and_the_row_holds_no_bytes(
    tmp_path: Path,
) -> None:
    """Two sources of the same bytes share one original; the rows carry only its reference.

    Red proof: red_proofs.toml#image-original-keyed-by-source.
    """
    payload = _png()
    store, embedder = _Store(), _Embedder()
    memories = [
        ImageMemory(payload=payload, media_type="image/png", source="a.png", caption="a red square"),
        ImageMemory(payload=payload, media_type="image/png", source="b.png"),
    ]

    written = remember_images(store, embedder, memories, object_root=_root(tmp_path))

    digest = hashlib.sha256(payload).hexdigest()
    assert sorted(p.name for p in (tmp_path / "objects").iterdir()) == [f"{digest}.png"]
    assert (tmp_path / "objects" / f"{digest}.png").read_bytes() == payload
    assert written == 2
    (sources, chunks, vectors), = store.writes
    assert sources == ["a.png", "b.png"] and len(vectors) == 2
    assert [c.text for c in chunks] == ["a red square", "[image image/png]"]
    for chunk in chunks:
        assert chunk.metadata["content_digest"] == digest
        assert chunk.metadata["record_type"] == "image"
        assert "base64" not in repr(chunk.metadata) and payload not in chunk.metadata.values()


def test_bytes_that_are_not_their_declared_image_are_refused_before_anything_is_written(
    tmp_path: Path,
) -> None:
    """One unreadable image refuses the whole call: no original, no embedding, no row.

    Red proof: red_proofs.toml#image-admission-not-strict.
    """
    store, embedder = _Store(), _Embedder()
    memories = [
        ImageMemory(payload=_png(), media_type="image/png", source="good.png"),
        ImageMemory(payload=b"\x89PNG\r\n\x1a\nnot really", media_type="image/png", source="bad.png"),
    ]

    with pytest.raises(MediaValidationError, match="bad.png"):
        remember_images(store, embedder, memories, object_root=_root(tmp_path))

    assert not (tmp_path / "objects").exists()
    assert embedder.inputs == [] and store.writes == []


def test_a_store_of_another_tenant_is_refused(tmp_path: Path) -> None:
    """Image rows belong to the isolated multimodal tenant only.

    Red proof: red_proofs.toml#image-tenant-unchecked.
    """
    store = _Store(tenant="memory")
    memory = ImageMemory(payload=_png(), media_type="image/png", source="a.png")

    with pytest.raises(MediaValidationError, match="tenant"):
        remember_images(store, _Embedder(), [memory], object_root=_root(tmp_path))

    assert store.writes == []


def test_an_object_root_that_is_not_a_local_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RE-call writes originals only below a file:// root; it never uploads.

    Red proof: red_proofs.toml#image-root-scheme-unchecked.
    """
    attempted: list[object] = []
    monkeypatch.setattr("recall.images._write_original", lambda *a: attempted.append(a))
    store = _Store()
    memory = ImageMemory(payload=_png(), media_type="image/png", source="a.png")

    with pytest.raises(MediaValidationError, match="file://"):
        remember_images(store, _Embedder(), [memory], object_root="s3://bucket/media")

    assert attempted == [] and store.writes == []


def test_the_text_part_is_sent_only_with_supplied_text(tmp_path: Path) -> None:
    """An image without text is embedded as the image alone, never with an empty text part.

    Red proof: red_proofs.toml#image-empty-text-part-sent.
    """
    embedder = _Embedder()
    memories = [
        ImageMemory(payload=_png(), media_type="image/png", source="a.png", ocr_text=" EXIT 4 "),
        ImageMemory(payload=_png((0, 0, 255)), media_type="image/png", source="b.png"),
    ]

    remember_images(_Store(), embedder, memories, object_root=_root(tmp_path))

    contents = [cast(list[dict[str, str]], item["content"]) for item in embedder.inputs]
    assert [[part["type"] for part in content] for content in contents] == [
        ["text", "image_base64"],
        ["image_base64"],
    ]
    assert contents[0][0]["text"] == "EXIT 4"


def test_the_command_refuses_without_the_multimodal_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`recall image add` names the switch that enables it, and writes nothing without it.

    Red proof: red_proofs.toml#image-command-ignores-switch.
    """
    monkeypatch.delenv("RECALL_MULTIMODAL_ENABLED", raising=False)
    image = tmp_path / "a.png"
    image.write_bytes(_png())

    output = run_cli(
        ["--dsn", "postgresql://127.0.0.1:1/none", "--tenant", MULTIMODAL_TENANT, "image", "add", str(image)]
    )

    assert "RECALL_MULTIMODAL_ENABLED=1" in output and "EXIT:" in output, output


@requires_db
def test_the_store_reports_whether_it_holds_a_record_type(make_store) -> None:
    """`holds_record_type` is true for a type a row carries, and false for one no row carries.

    Red proof: red_proofs.toml#store-holds-any-record-type.
    """
    store = make_store(4)
    store.upsert([Chunk(id="i1", source="a.png", text="", metadata={"record_type": "image"})], [[1.0, 0.0, 0.0, 0.0]])

    assert store.holds_record_type("image") is True
    assert store.holds_record_type("compiled") is False


@requires_db
def test_image_availability_follows_the_store_source_scope(make_store) -> None:
    """Red proof: red_proofs.toml#image-tenant-store-source-scope."""
    from recall.scope import Scope

    store = make_store(4)
    store.upsert([
        Chunk(id="i1", source="photos/a.png", text="", metadata={
            "record_type": "image", "security_policy_digest": "policy",
        }),
    ], [[1.0, 0.0, 0.0, 0.0]])
    assert store.holds_record_type("image", scope=Scope(
        source_prefixes=("photos",), security_policy_digest="policy",
    ))
    assert not store.holds_record_type("image", scope=Scope(
        source_prefixes=("other",), security_policy_digest="policy",
    ))
