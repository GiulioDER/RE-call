"""The content-addressed micro view store, the incremental builder, and memory-mapped loading.

Red proofs (2026-09-23, each mutation applied and reverted):

* ``test_a_second_assembly_embeds_nothing_and_matches_the_first`` failed when ``assemble``
  treated every chunk as missing (``store.get(...) is None`` replaced by ``True``).
* ``test_changing_one_chunk_re_embeds_only_that_chunk`` failed when the digest ignored the chunk
  text (``chunk_view_digest`` hashed only the header).
* ``test_view_parameters_are_part_of_the_key`` failed when the header dropped the stride.
* ``test_a_damaged_row_is_a_miss_not_a_wrong_vector`` failed when ``get`` skipped the byte-length
  check: the store raised ``ValueError`` from ``np.frombuffer`` on the damaged row instead of
  reporting a miss (a behavioural failure of the store, not of the test's setup).
* ``test_micro_views_are_word_ranges_of_the_chunk`` failed when ``chunk_micro_views`` stopped
  deduplicating.
* ``test_artifacts_load_memory_mapped`` failed when the loader used ``np.load`` without
  ``mmap_mode``.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import IO

import numpy as np
import pytest

from recall import file_lock
from recall.atomic_rescue import (
    clear_atomic_rescue_artifact_cache,
    load_atomic_rescue_artifact,
    write_atomic_rescue_artifact,
)
from recall.atomic_view_store import AtomicViewStore, chunk_view_digest
from recall.atomizer import chunk_micro_views
from scripts.build_atomic_micro_artifact import assemble

DIM = 4
PROFILE = "profile-a"


def _parents(texts: list[str]) -> list[tuple[str, str, int, str]]:
    return [(f"chunk-{i}", f"memo-{i // 2}.md", i % 2, text) for i, text in enumerate(texts)]


def _text(seed: int) -> str:
    return " ".join(f"w{seed}x{i}" for i in range(60))


class _Embedder:
    def __init__(self) -> None:
        self.groups = 0
        self.views = 0

    def __call__(self, groups: list[list[str]]) -> list[list[list[float]]]:
        self.groups += len(groups)
        out = []
        for group in groups:
            self.views += len(group)
            out.append([[float(len(view)), float(hash(view) % 97) + 1.0, 1.0, 2.0] for view in group])
        return out


def test_a_second_assembly_embeds_nothing_and_matches_the_first(tmp_path: Path) -> None:
    parents = _parents([_text(i) for i in range(6)])
    with AtomicViewStore(tmp_path / "views.sqlite") as store:
        first_embedder = _Embedder()
        first, meta_a, counts_a = assemble(parents, store, PROFILE, DIM, first_embedder)
        second_embedder = _Embedder()
        second, meta_b, counts_b = assemble(parents, store, PROFILE, DIM, second_embedder)
    assert first_embedder.groups == 6
    assert second_embedder.groups == 0
    assert counts_b["embedded_chunks"] == 0 and counts_b["reused_chunks"] == 6
    assert np.array_equal(first, second)
    assert meta_a == meta_b


def test_changing_one_chunk_re_embeds_only_that_chunk(tmp_path: Path) -> None:
    texts = [_text(i) for i in range(6)]
    with AtomicViewStore(tmp_path / "views.sqlite") as store:
        assemble(_parents(texts), store, PROFILE, DIM, _Embedder())
        texts[3] = _text(99)
        embedder = _Embedder()
        _, _, counts = assemble(_parents(texts), store, PROFILE, DIM, embedder)
    assert embedder.groups == 1
    assert counts["embedded_chunks"] == 1 and counts["reused_chunks"] == 5


@pytest.mark.parametrize("duplicate_count", [2, 65])
def test_equal_unseen_texts_embed_once_and_preserve_every_parent(
    tmp_path: Path, duplicate_count: int
) -> None:
    """Equal cold-store texts share embeddings without dropping any parent.

    Baseline proof target: ``assemble`` at 32616a7fe, with this unchanged test.
    Its group-count assertion detects duplicates within and across 64-parent batches.
    """
    text = _text(17)
    parents = _parents([text] * duplicate_count)
    view_count = len(chunk_micro_views(text))
    with AtomicViewStore(tmp_path / "views.sqlite") as store:
        embedder = _Embedder()
        matrix, metadata, counts = assemble(parents, store, PROFILE, DIM, embedder)
        assert embedder.groups == 1
        assert counts["embedded_chunks"] == 1
        assert counts["embedded_views"] == view_count
        assert matrix.shape == (duplicate_count * view_count, DIM)
        expected_parents = [
            (chunk_id, source, ordinal)
            for chunk_id, source, ordinal, _ in parents
            for _ in range(view_count)
        ]
        assert [
            (row["chunk_id"], row["source"], row["parent_ordinal"]) for row in metadata
        ] == expected_parents
        assert np.array_equal(matrix[:view_count], matrix[-view_count:])

        warm_embedder = _Embedder()
        warm_matrix, warm_metadata, warm_counts = assemble(
            parents, store, PROFILE, DIM, warm_embedder
        )
    assert warm_embedder.groups == 0
    assert warm_counts["reused_chunks"] == duplicate_count
    assert np.array_equal(matrix, warm_matrix)
    assert metadata == warm_metadata


def test_a_new_embedder_profile_never_reuses_another_profiles_vectors(tmp_path: Path) -> None:
    parents = _parents([_text(i) for i in range(3)])
    with AtomicViewStore(tmp_path / "views.sqlite") as store:
        assemble(parents, store, PROFILE, DIM, _Embedder())
        embedder = _Embedder()
        assemble(parents, store, "profile-b", DIM, embedder)
    assert embedder.groups == 3


def test_view_parameters_are_part_of_the_key() -> None:
    text = _text(1)
    assert chunk_view_digest(text) != chunk_view_digest(text, stride=24)
    assert chunk_view_digest(text) != chunk_view_digest(text, size=20)
    assert chunk_view_digest(text) != chunk_view_digest(_text(2))


def test_a_damaged_row_is_a_miss_not_a_wrong_vector(tmp_path: Path) -> None:
    path = tmp_path / "views.sqlite"
    with AtomicViewStore(path) as store:
        store.put(PROFILE, "d1", np.ones((3, DIM), dtype=np.float32))
        store.commit()
        assert store.get(PROFILE, "d1", view_count=3, dimension=DIM) is not None
        assert store.get(PROFILE, "d1", view_count=2, dimension=DIM) is None
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE micro_views SET vectors = ? WHERE digest = 'd1'", (b"\x00" * 7,))
    with AtomicViewStore(path) as store:
        assert store.get(PROFILE, "d1", view_count=3, dimension=DIM) is None


def test_micro_views_are_word_ranges_of_the_chunk() -> None:
    repeated = " ".join(["alpha beta gamma delta epsilon zeta"] * 12)
    views = chunk_micro_views(repeated)
    assert len(views) == len(set(views))
    words = repeated.split()
    for view in views:
        assert len(view.split()) <= 24
        assert view in " ".join(words)
    assert chunk_micro_views("a b c") == []


def test_artifacts_load_memory_mapped(tmp_path: Path) -> None:
    clear_atomic_rescue_artifact_cache()
    matrix = np.eye(3, DIM, dtype=np.float32)
    manifest = write_atomic_rescue_artifact(
        tmp_path / "artifact",
        matrix=matrix,
        views=[
            {"chunk_id": f"c{i}", "source": "s.md", "parent_ordinal": i, "view_ordinal": 0}
            for i in range(3)
        ],
        generation_id="g",
        calibration_id="c",
        pipeline_fingerprint="p",
        corpus_fingerprint="0" * 64,
        embedding_profile="t",
        embedding_fingerprint="f",
        ordinary_chunk_count=3,
        source_commit="test",
    )
    artifact = load_atomic_rescue_artifact(manifest)
    base = artifact.matrix
    while getattr(base, "base", None) is not None and not isinstance(base, np.memmap):
        base = base.base
    assert isinstance(base, np.memmap)
    assert not artifact.matrix.flags.writeable
    clear_atomic_rescue_artifact_cache()


def test_two_erasures_of_one_view_store_take_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second erasure waits for the first to finish its checkpoint.

    See red_proofs.toml#view-store-erasures-collide-at-the-checkpoint.
    """
    path = tmp_path / "micro-views.sqlite"
    with AtomicViewStore(path) as seed:
        seed.put(PROFILE, "first", np.ones((1, DIM)))
        seed.put(PROFILE, "second", np.ones((1, DIM)))
        seed.commit()

    first_checkpoint = Event()
    release_first = Event()
    second_progress = Event()
    second_checkpoint = Event()
    try_lock = file_lock.try_lock

    def observe_lock(handle: IO[bytes]) -> bool:
        acquired = try_lock(handle)
        if not acquired:
            second_progress.set()
        return acquired

    monkeypatch.setattr(file_lock, "try_lock", observe_lock)

    def erase(digest: str) -> int:
        def before_sql(sql: str) -> None:
            if sql != "PRAGMA wal_checkpoint(TRUNCATE)":
                return
            if digest == "first":
                first_checkpoint.set()
                release_first.wait()
            else:
                second_checkpoint.set()
                second_progress.set()

        with AtomicViewStore(path) as views:
            views._conn.set_trace_callback(before_sql)
            return views.erase_digests({digest})

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(erase, "first")
        try:
            assert first_checkpoint.wait(10), "the first erasure never reached its checkpoint"
            second = workers.submit(erase, "second")
            assert second_progress.wait(10), "the second erasure never reached the mutex or checkpoint"
            assert not second_checkpoint.is_set(), "the second checkpoint entered while the first was held"
        finally:
            release_first.set()
        assert first.result() == second.result() == 1

    with AtomicViewStore(path) as views:
        assert views.count() == 0


def test_erase_mutex_stays_beside_the_open_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing directory cannot move the mutex away from the open database.

    See red_proofs.toml#view-store-erase-lock-follows-open-database.
    """
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    with AtomicViewStore("micro-views.sqlite") as views:
        views.put(PROFILE, "first", np.ones((1, DIM)))
        views.commit()
        monkeypatch.chdir(elsewhere)
        assert views.erase_digests({"first"}) == 1

    assert (tmp_path / "micro-views.sqlite.erase.mutex").is_file()


def test_erase_leaves_views_intact_when_the_mutex_cannot_open(tmp_path: Path) -> None:
    """Erasure requires an open mutex file before deleting a view.

    See red_proofs.toml#view-store-erasures-collide-at-the-checkpoint.
    """
    path = tmp_path / "micro-views.sqlite"
    mutex_path = path.with_name("micro-views.sqlite.erase.mutex")
    mutex_path.mkdir()
    with AtomicViewStore(path) as views:
        views.put(PROFILE, "first", np.ones((1, DIM)))
        views.commit()

        error = None
        try:
            views.erase_digests({"first"})
        except OSError as exc:
            error = exc

        assert error is not None, "erasure must fail if the required mutex cannot open"
        assert error.filename == str(mutex_path.resolve())
        assert views.count() == 1


def test_in_memory_view_store_does_not_open_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite's in-memory filename can be opened and erased without a disk file.

    See red_proofs.toml#view-store-keeps-sqlite-memory-filename.
    """
    monkeypatch.chdir(tmp_path)
    resolve = Path.resolve

    def resolve_disk_path(path: Path, *, strict: bool = False) -> Path:
        assert path != Path(":memory:"), "the SQLite memory filename reached filesystem resolution"
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve_disk_path)
    with AtomicViewStore(":memory:") as views:
        views.put(PROFILE, "first", np.ones((1, DIM)))
        views.commit()
        assert views.erase_digests({"first"}) == 1
        assert views.count() == 0

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("uri", "expected_files"),
    [
        ("file::memory:?cache=shared", set()),
        ("file:views/micro-views.sqlite?mode=rwc", {"views/micro-views.sqlite", "views/micro-views.sqlite.erase.mutex"}),
    ],
    ids=["memory", "disk"],
)
def test_view_store_uses_sqlite_uri_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uri: str, expected_files: set[str],
) -> None:
    """With SQLite URI handling enabled, only a file-backed URI has an erase sidecar.

    See red_proofs.toml#view-store-keeps-sqlite-uri-filename.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "views").mkdir()
    connect = sqlite3.connect

    def connect_with_uris(filename: str | Path) -> sqlite3.Connection:
        assert str(filename) == uri, "the URI must reach SQLite intact"
        return connect(filename, uri=True)

    monkeypatch.setattr(sqlite3, "connect", connect_with_uris)
    with AtomicViewStore(uri) as views:
        views.put(PROFILE, "first", np.ones((1, DIM)))
        views.commit()
        assert views.erase_digests({"first"}) == 1
        assert views.count() == 0

    assert {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()} == expected_files
