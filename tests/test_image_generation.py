"""Image objects in a generation's manifest: `GenerationManager.build` and `recall.images.generation_image`.

Database backed, against the checkout's own container. The multimodal embedder is a fake, the
objects come from an in memory S3 double and the object root is a temporary directory, so
nothing here reaches Voyage or the network.
"""

from __future__ import annotations

import hashlib
import uuid
from io import BytesIO
from pathlib import Path

import psycopg
import pytest
from PIL import Image

from recall.generation_store import GenerationStore
from recall.generations import GenerationError, GenerationManager
from recall.lineage import (
    ChunkerIdentity,
    EmbedderIdentity,
    IndexManifestV1,
    ManifestObjectV1,
    PipelineIdentity,
)
from recall.manifest import ExtractingS3ObjectReader, S3Allowlist, S3ObjectReader
from recall.multimodal import MULTIMODAL_TENANT
from recall.types import IMAGE_RECORD_TYPE
from tests.conftest import TEST_DSN, _db_available, db_unreachable_reason, requires_db

_DIM = 64


def _png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (24, 16), "steelblue").save(buffer, format="PNG")
    return buffer.getvalue()


class _S3:
    def __init__(self, objects: dict[tuple[str, str, str], bytes]) -> None:
        self.objects = objects

    def get_object(self, **kwargs):
        data = self.objects[(kwargs["Bucket"], kwargs["Key"], kwargs["VersionId"])]
        return {"Body": BytesIO(data), "ContentLength": len(data), "VersionId": kwargs["VersionId"]}


class _TextEmbedder:
    def __init__(self) -> None:
        self.multimodal_inputs: list[dict[str, object]] = []

    @property
    def dim(self) -> int:
        return _DIM

    @property
    def name(self) -> str:
        return "model-a"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (_DIM - 1) for _ in texts]


class _MultimodalEmbedder(_TextEmbedder):
    def embed_multimodal(self, inputs: list[dict[str, object]]) -> list[list[float]]:
        self.multimodal_inputs.extend(inputs)
        return [[0.0, 1.0] + [0.0] * (_DIM - 2) for _ in inputs]


def _pipeline() -> PipelineIdentity:
    return PipelineIdentity(
        EmbedderIdentity("fixture", "model-a", _DIM, revision="model-a-commit"),
        ChunkerIdentity("paragraph-pack", 1, {"max_chars": 800, "overlap": 80}),
        fts_configuration={"language": "english", "schema_version": 1},
    )


def _corpus(tenant: str, image: bytes, *, version: str = "v1"):
    """A manifest of one PNG and one markdown note, and the extracting reader `generation build` uses."""
    note = b"The sales chart shows four regions."
    objects = {"chart.png": ("image/png", image), "note.md": ("text/markdown", note)}
    manifest = IndexManifestV1(
        tenant,
        f"corpus-{version}",
        tuple(
            ManifestObjectV1(
                f"s3://approved/corpora/{tenant}/{name}",
                version,
                media_type,
                len(data),
                hashlib.sha256(data).hexdigest(),
            )
            for name, (media_type, data) in objects.items()
        ),
    )
    base = S3ObjectReader(
        _S3({("approved", f"corpora/{tenant}/{name}", version): data for name, (_, data) in objects.items()}),
        S3Allowlist.parse("approved/corpora/"),
    )
    return manifest, ExtractingS3ObjectReader(base)


def _cleanup(tenant: str) -> None:
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        for table in (
            "recall_source_tombstones",
            "recall_audit_events",
            "recall_ingest_jobs",
            "recall_tenant_state",
            "recall_generations",
            "chunks",
        ):
            conn.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (tenant,))  # noqa: S608 (table names are the literals above)


def _manager(tenant: str):
    if not _db_available():
        pytest.skip(db_unreachable_reason())
    _cleanup(tenant)
    yield GenerationManager(TEST_DSN, tenant, actor="pytest", environment="test")
    _cleanup(tenant)


@pytest.fixture
def image_manager():
    yield from _manager(MULTIMODAL_TENANT)


@pytest.fixture
def text_manager():
    yield from _manager("gen-image-test-" + uuid.uuid4().hex[:10])


@pytest.fixture
def object_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "objects"
    monkeypatch.setenv("RECALL_MULTIMODAL_ENABLED", "1")
    monkeypatch.setenv("RECALL_MULTIMODAL_OBJECT_ROOT", root.as_uri())
    return root


def _build(manager: GenerationManager, manifest, reader, embedder):
    generation = manager.create(manifest, _pipeline())
    stats = manager.build(generation.generation_id, reader, embedder, lambda text: [text])
    return generation.generation_id, stats


def _image_rows(tenant: str, generation_id: str) -> list[tuple]:
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        return conn.execute(
            "SELECT source_uri, chunk_ordinal, text, metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s "
            "AND metadata->>'record_type' = %s",
            (tenant, generation_id, IMAGE_RECORD_TYPE),
        ).fetchall()


@requires_db
def test_generation_build_writes_an_image_object_as_an_image_row(image_manager, object_root) -> None:
    """A PNG in the manifest becomes one image row of the generation, its original kept by digest.

    red_proofs.toml#image-generation-build-writes-no-row
    """
    image = _png()
    manifest, reader = _corpus(MULTIMODAL_TENANT, image)
    embedder = _MultimodalEmbedder()

    generation_id, stats = _build(image_manager, manifest, reader, embedder)

    rows = _image_rows(MULTIMODAL_TENANT, generation_id)
    assert [(uri, ordinal, text) for uri, ordinal, text, _ in rows] == [
        (manifest.objects[0].uri, 0, "[image image/png]")
    ]
    metadata = rows[0][3]
    digest = hashlib.sha256(image).hexdigest()
    assert metadata["content_digest"] == digest
    assert metadata["tenant_id"] == MULTIMODAL_TENANT
    assert (object_root / f"{digest}.png").read_bytes() == image
    assert len(embedder.multimodal_inputs) == 1
    assert stats.objects == 2 and stats.chunks == 2
    image_manager.validate(generation_id)
    image_manager.promote(generation_id, unsafe_development=True)
    with GenerationStore(TEST_DSN, _DIM, tenant=MULTIMODAL_TENANT) as store:
        assert store.holds_record_type(IMAGE_RECORD_TYPE)


@requires_db
def test_a_forgotten_image_is_neither_sent_nor_kept_again(image_manager, object_root) -> None:
    """A tombstoned image is skipped before its bytes reach the embedder or the object root.

    red_proofs.toml#image-generation-ignores-tombstone
    """
    image = _png()
    manifest, reader = _corpus(MULTIMODAL_TENANT, image)
    first, _ = _build(image_manager, manifest, reader, _MultimodalEmbedder())
    image_manager.validate(first)
    image_manager.promote(first, unsafe_development=True)
    image_manager.forget(manifest.objects[0].uri)
    original = object_root / f"{hashlib.sha256(image).hexdigest()}.png"
    original.unlink()

    embedder = _MultimodalEmbedder()
    second, stats = _build(image_manager, *_corpus(MULTIMODAL_TENANT, image, version="v2"), embedder)

    assert embedder.multimodal_inputs == []
    assert not original.exists()
    assert _image_rows(MULTIMODAL_TENANT, second) == []
    assert stats.tombstoned_objects == 1


@requires_db
@pytest.mark.parametrize("case", ["wrong-tenant", "disabled", "text-embedder"])
def test_an_image_object_is_refused_before_anything_is_kept(
    case, image_manager, text_manager, object_root, monkeypatch
) -> None:
    """Outside the image tenant, with multimodal off, or with a text embedder, the build refuses
    and neither keeps the original nor sends the image.

    red_proofs.toml#image-generation-any-tenant, red_proofs.toml#image-generation-ignores-switch
    """
    manager = text_manager if case == "wrong-tenant" else image_manager
    embedder = _TextEmbedder() if case == "text-embedder" else _MultimodalEmbedder()
    if case == "disabled":
        monkeypatch.setenv("RECALL_MULTIMODAL_ENABLED", "0")
    manifest, reader = _corpus(manager.tenant_id, _png())

    with pytest.raises(GenerationError, match="image"):
        _build(manager, manifest, reader, embedder)

    assert embedder.multimodal_inputs == []
    assert not object_root.exists()
