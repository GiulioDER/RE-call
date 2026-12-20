"""Image memories: `recall.images.remember_images` and the `recall image add` command.

Offline: the store and the multimodal embedder are fakes, and the object root is a temporary
directory, so nothing here reaches Voyage, PostgreSQL or the network.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from PIL import Image

from recall import image_evidence, images
from recall.cli_commands import image_cmd
from recall.embeddings import HashingEmbedder
from recall.images import ImageMemory, remember_images
from recall.index import Indexer
from recall.multimodal import (
    DEFAULT_MAX_MEDIA_BYTES,
    MULTIMODAL_EMBEDDING_PROFILE,
    MULTIMODAL_TENANT,
    MediaBudgetExceeded,
    MediaValidationError,
    VoyageMultimodalEmbedder,
)
from recall.store import PgVectorStore
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db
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

    Red proof: red_proofs.toml#image-original-keyed-by-source, red_proofs.toml#image-ingest-adds-generation-ordinal.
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
        assert chunk.metadata["object_uri"] == (tmp_path / "objects" / f"{digest}.png").as_uri()
        assert chunk.metadata["record_type"] == "image"
        assert "ord" not in chunk.metadata
        assert "base64" not in repr(chunk.metadata) and payload not in chunk.metadata.values()


def test_lite_image_rows_record_the_embedding_fingerprint(tmp_path: Path) -> None:
    """red_proofs.toml#image-lite-embedding-fingerprint"""
    from recall.embeddings import EmbeddingProfile
    from recall.lite import LiteStore

    class ImageEmbedder(_Embedder):
        profile = EmbeddingProfile(
            profile_id="test-image", model_name="test-image", artifact_digest="test-digest",
            dimension=2, query_mode="test", passage_mode="test", normalization="test",
        )

    embedder = ImageEmbedder()
    memory = ImageMemory(payload=_png(), media_type="image/png", source="photo.png")
    with LiteStore(tmp_path / "images.db", dim=2, tenant=MULTIMODAL_TENANT) as store:
        assert remember_images(store, embedder, [memory], object_root=_root(tmp_path)) == 1
        assert store.embedding_fingerprints() == {embedder.profile.fingerprint()}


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RE-call writes originals only below a file:// root; it never uploads.

    Red proof: red_proofs.toml#image-root-scheme-unchecked.
    """
    admit = Mock(wraps=image_evidence._admit)
    monkeypatch.setattr(image_evidence, "_admit", admit)
    attempted: list[object] = []
    monkeypatch.setattr("recall.image_evidence._write_original", lambda *a: attempted.append(a))
    store = _Store()
    memory = ImageMemory(payload=_png(), media_type="image/png", source="a.png")

    with pytest.raises(MediaValidationError, match="writes originals only to a file:// object root; upload to s3://"):
        remember_images(store, _Embedder(), [memory], object_root="s3://bucket/media")

    admit.assert_not_called()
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


def _image_command(path: Path, embedder: str = "voyage-multimodal") -> list[str]:
    return [
        "--dsn", "postgresql://127.0.0.1:1/none", "--tenant", MULTIMODAL_TENANT,
        "--embedder", embedder, "image", "add", str(path),
    ]


@pytest.fixture
def enabled_image_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALL_MULTIMODAL_ENABLED", "1")
    monkeypatch.setenv("RECALL_MULTIMODAL_OBJECT_ROOT", _root(tmp_path))
    monkeypatch.setenv("RECALL_INDEX_MODE", "legacy")
    for name in ("RECALL_SOURCE_POLICY_FILE", "RECALL_EMBED_PROFILE", "RECALL_MULTIMODAL_EMBED_PROFILE"):
        monkeypatch.delenv(name, raising=False)


def test_image_command_uses_the_fixed_profile_and_reads_a_bounded_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled_image_cli: None,
) -> None:
    """Red proofs: red_proofs.toml#image-command-uses-generic-profile,
    red_proofs.toml#image-command-reads-unbounded.
    """
    payload = _png()
    photo = tmp_path / "photo.png"
    photo.write_bytes(payload)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "voyage-multimodal-3.5-v1")
    profile, reads = [], []
    embedder = object.__new__(VoyageMultimodalEmbedder)
    embedder._dim = 2
    monkeypatch.setattr(embedder, "embed_multimodal", _Embedder().embed_multimodal)

    def make_embedder(name: str, *, env: dict[str, str] | None = None) -> VoyageMultimodalEmbedder:
        profile.append((os.environ if env is None else env).get("RECALL_EMBED_PROFILE"))
        return embedder

    class ObservedFile(BytesIO):
        def read(self, size: int = -1) -> bytes:
            reads.append(size)
            return super().read(size)

    actual_open = Path.open
    monkeypatch.setattr(
        Path, "open", lambda path, *args, **kwargs: (
            ObservedFile(payload) if path == photo else actual_open(path, *args, **kwargs)
        ),
    )
    store = _Store()
    monkeypatch.setattr(store, "check_schema", lambda: None, raising=False)
    monkeypatch.setattr(image_cmd, "_make_embedder", make_embedder)
    monkeypatch.setattr(image_cmd, "open_legacy_store", lambda *a, **k: nullcontext(store))

    output = run_cli(_image_command(photo))

    assert "remembered 1 image(s)" in output
    assert (profile, reads) == ([MULTIMODAL_EMBEDDING_PROFILE], [DEFAULT_MAX_MEDIA_BYTES + 1])
    (_, chunks, _), = store.writes
    assert chunks[0].source == str(photo.resolve())
    assert (tmp_path / "objects" / f"{hashlib.sha256(payload).hexdigest()}.png").read_bytes() == payload


def test_image_command_rejects_text_backend_before_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled_image_cli: None,
) -> None:
    """Red proof: red_proofs.toml#image-command-constructs-text-backend."""
    constructed = []

    def make_embedder(name: str) -> object:
        constructed.append(name)
        return object()

    monkeypatch.setattr(image_cmd, "_make_embedder", make_embedder)
    output = run_cli(_image_command(tmp_path / "photo.png", "hashing"))

    assert "--embedder voyage-multimodal" in output and not constructed


def test_image_command_refuses_rejected_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#image-command-misses-db-guard."""
    monkeypatch.setattr("recall.cli._DOTENV_ERROR", ValueError("unreadable test configuration"))
    monkeypatch.delenv("RECALL_IGNORE_BROKEN_DOTENV", raising=False)
    monkeypatch.setenv("RECALL_MULTIMODAL_ENABLED", "0")

    output = run_cli(_image_command(tmp_path / "photo.png"))

    assert ".env exists but could not be applied" in output


def test_image_command_refuses_source_policy_before_creating_a_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled_image_cli: None,
) -> None:
    """Red proof: red_proofs.toml#image-command-misses-source-policy."""
    policy = tmp_path / "policy.json"
    policy.write_text('{"rules": []}', encoding="utf-8")
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(policy))
    photo = tmp_path / "photo.png"
    photo.write_bytes(_png())
    constructed = []

    def make_embedder(*args: object, **kwargs: object) -> object:
        constructed.append(True)
        return object()

    monkeypatch.setattr(image_cmd, "_make_embedder", make_embedder)
    output = run_cli(_image_command(photo))

    assert "source policy is configured" in output
    assert not constructed and not (tmp_path / "objects").exists()


def test_image_admission_decodes_pixels_before_side_effects(tmp_path: Path) -> None:
    """Red proof: red_proofs.toml#image-admission-only-reads-header."""
    payload = _png()
    corrupt = payload[:payload.index(b"IDAT") + 5]
    with Image.open(BytesIO(corrupt)) as header:
        assert header.size == (8, 8)
        with pytest.raises(OSError):
            header.load()
    store, embedder = _Store(), _Embedder()

    with pytest.raises(MediaValidationError, match="readable"):
        remember_images(store, embedder, [ImageMemory(corrupt, "image/png", "photo.png")],
                        object_root=_root(tmp_path))

    assert embedder.inputs == [] and store.writes == [] and not (tmp_path / "objects").exists()


def test_image_command_reports_an_unresolvable_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled_image_cli: None,
) -> None:
    """Red proof: red_proofs.toml#image-command-leaks-path-resolution-error."""
    photo = tmp_path / "photo.png"
    actual_resolve = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        if path == photo:
            raise RuntimeError("unresolvable test path")
        return actual_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    output = run_cli(_image_command(photo))

    assert "EXIT: recall image add: photo.png cannot be resolved" in output


def test_image_admission_checks_file_and_batch_budgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proofs: red_proofs.toml#image-admission-ignores-batch-budget,
    red_proofs.toml#image-admission-budget-after-decode.
    """
    store, embedder = _Store(), _Embedder()
    oversized = ImageMemory(b"x" * (DEFAULT_MAX_MEDIA_BYTES + 1), "image/png", "large.png")
    with pytest.raises((MediaBudgetExceeded, MediaValidationError)) as error:
        remember_images(store, embedder, [oversized], object_root=_root(tmp_path))
    assert isinstance(error.value, MediaBudgetExceeded)

    payload = _png()
    monkeypatch.setattr(image_evidence, "MAX_IMAGE_BATCH_BYTES", len(payload) * 2 - 1)
    with pytest.raises(MediaBudgetExceeded, match="batch"):
        remember_images(store, embedder, [
            ImageMemory(payload, "image/png", "a.png"), ImageMemory(payload, "image/png", "b.png"),
        ], object_root=_root(tmp_path))

    assert embedder.inputs == [] and store.writes == [] and not (tmp_path / "objects").exists()


def test_file_uri_authority_is_preserved_in_object_root_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#image-original-discards-root-authority."""
    root = _root(tmp_path).replace("file://", "file://photos.example", 1)
    converted_root = tmp_path / "mounted-objects"
    conversions = []

    def convert(uri: str) -> Path:
        conversions.append(uri)
        return converted_root

    monkeypatch.setattr(image_evidence, "local_path_for", convert)
    store, payload = _Store(), _png()
    remember_images(store, _Embedder(), [ImageMemory(payload, "image/png", "photo.png")], object_root=root)

    digest = hashlib.sha256(payload).hexdigest()
    (_, chunks, _), = store.writes
    assert conversions == [root]
    assert chunks[0].metadata["object_uri"] == f"{root}/{digest}.png"
    assert (converted_root / f"{digest}.png").read_bytes() == payload


@pytest.mark.parametrize("alias", [False, True])
def test_original_reuse_requires_a_regular_file_with_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: bool,
) -> None:
    """Red proof: red_proofs.toml#image-original-reuses-unchecked-entry."""
    payload = _png()
    root = tmp_path / "objects"
    root.mkdir()
    original = root / f"{hashlib.sha256(payload).hexdigest()}.png"
    original.write_bytes(payload if alias else _png((0, 0, 255)))
    actual_lstat = Path.lstat

    def lstat(path: Path) -> os.stat_result:
        status = actual_lstat(path)
        if alias and path == original:
            return os.stat_result((stat.S_IFLNK, *status[1:]))
        return status

    monkeypatch.setattr(Path, "lstat", lstat)
    store = _Store()

    with pytest.raises(MediaValidationError, match="existing original"):
        remember_images(store, _Embedder(), [ImageMemory(payload, "image/png", "photo.png")],
                        object_root=root.as_uri())

    assert not store.writes


def test_image_ingest_rejects_duplicate_sources_before_side_effects(tmp_path: Path) -> None:
    """Red proof: red_proofs.toml#image-ingest-accepts-duplicate-sources."""
    memory = ImageMemory(_png(), "image/png", "same.png")
    store, embedder = _Store(), _Embedder()

    with pytest.raises(MediaValidationError, match="distinct source"):
        remember_images(store, embedder, [memory, memory], object_root=_root(tmp_path))

    assert not store.writes and not embedder.inputs and not (tmp_path / "objects").exists()


def test_original_publish_keeps_an_entry_created_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#image-original-publish-overwrites-entry."""
    payload, existing = _png(), _png((0, 0, 255))
    root = tmp_path / "objects"
    root.mkdir()
    original = root / f"{hashlib.sha256(payload).hexdigest()}.png"
    original.write_bytes(existing)
    actual_lstat = Path.lstat
    initially_absent = True

    def lstat(path: Path) -> os.stat_result:
        nonlocal initially_absent
        if path == original and initially_absent:
            initially_absent = False
            raise FileNotFoundError(path)
        return actual_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    store = _Store()

    with pytest.raises(MediaValidationError, match="existing original"):
        remember_images(store, _Embedder(), [ImageMemory(payload, "image/png", "photo.png")],
                        object_root=root.as_uri())

    assert original.read_bytes() == existing and not store.writes


def test_original_reuse_checks_opened_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#image-original-read-ignores-file-identity."""
    payload = _png()
    root = tmp_path / "objects"
    root.mkdir()
    original = root / f"{hashlib.sha256(payload).hexdigest()}.png"
    other = root / "other.png"
    original.write_bytes(payload)
    other.write_bytes(payload)
    actual_open = io.open

    def open_redirected(path, *args, **kwargs):
        return actual_open(other if path == original else path, *args, **kwargs)

    monkeypatch.setattr(io, "open", open_redirected)
    store = _Store()

    with pytest.raises(MediaValidationError, match="existing original"):
        remember_images(store, _Embedder(), [ImageMemory(payload, "image/png", "photo.png")],
                        object_root=root.as_uri())

    assert not store.writes


def test_image_replacement_uses_the_corpus_writer_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#image-replacement-misses-writer-guard."""
    guarded = False
    store = _Store()

    @contextmanager
    def single_writer(selected: _Store) -> Iterator[None]:
        nonlocal guarded
        assert selected is store
        guarded = True
        try:
            yield
        finally:
            guarded = False

    def replace(sources: list[str], chunks: list[Chunk], vectors: list[list[float]]) -> int:
        assert guarded
        return len(chunks)

    monkeypatch.setattr(images, "single_writer", single_writer, raising=False)
    monkeypatch.setattr(store, "replace_sources", replace)
    assert remember_images(store, _Embedder(), [ImageMemory(_png(), "image/png", "photo.png")],
                           object_root=_root(tmp_path)) == 1


class _WritablePgSubclass(PgVectorStore):
    pass


@requires_db
@pytest.mark.parametrize("store_type", [PgVectorStore, _WritablePgSubclass], ids=["base", "subclass"])
def test_remembered_image_is_outside_the_directory_indexers_prune_inventory(
    tmp_path: Path, make_store: Callable[[int], PgVectorStore], store_type: type[PgVectorStore],
) -> None:
    """Red proofs: red_proofs.toml#image-source-enters-directory-prune-inventory,
    red_proofs.toml#image-source-vanishes-from-general-inventory,
    red_proofs.toml#image-directory-prune-ignores-subclasses.
    """
    fixture_store = make_store(2)
    source = str(tmp_path / "removed-photo.png")
    with store_type(TEST_DSN, dim=2, table=fixture_store.table, tenant=MULTIMODAL_TENANT) as store:
        remember_images(store, _Embedder(), [ImageMemory(_png(), "image/png", source)],
                        object_root=_root(tmp_path))
        assert source in store.sources_for_identifiers([source])
        assert source in store.source_content_hashes()
        indexer = Indexer(store, HashingEmbedder(dim=2), env={})
        assert source not in indexer._known_hashes(tmp_path, True).known
