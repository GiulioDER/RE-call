"""Incremental indexing: only touch what changed, bound memory, and notice deletions.

Three defects, one code path:

1. **Every re-index rewrote the whole corpus.** `replace_sources` was handed every file, so
   changing one note deleted and re-inserted every row — WAL and lock cost proportional to
   corpus size rather than to the change.
2. **The whole corpus was materialised in memory** before a single row was written: read every
   file, chunk everything, embed everything, then write. A large corpus exhausts RAM and writes
   nothing until it finishes (observed: 2.3 GB resident and 30+ minutes with zero rows visible).
3. **A file deleted from disk kept its rows forever** — the glob only lists files that still
   exist, so vanished ones were never replaced and never removed. That one is not a performance
   bug: the trust layer went on serving a deleted memory with verdict `ok`.
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock

import pytest

from recall.embeddings import HashingEmbedder
from recall.control_plane import ControlPlane
from recall.index import Indexer, ShadowIndexTarget
from recall.store import PgVectorStore

from tests.conftest import TEST_DSN, requires_db

DIM = 64


class _CountingEmbedder:
    """Wraps a real embedder and records how many texts it was asked to embed."""

    def __init__(self, dim: int = DIM) -> None:
        self._inner = HashingEmbedder(dim=dim)
        self.embedded: list[str] = []

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def name(self) -> str:
        return self._inner.name

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return self._inner.embed(texts)


class _GroupedEmbedder(_CountingEmbedder):
    """Record logical documents and make each vector depend on its complete group."""

    def __init__(self) -> None:
        super().__init__()
        self.groups: list[list[str]] = []

    def embed_document_groups(self, groups: list[list[str]]) -> list[list[list[float]]]:
        self.groups.extend(list(group) for group in groups)
        result: list[list[list[float]]] = []
        for group in groups:
            checksum = float(sum(ord(character) for text in group for character in text))
            result.append([
                [float(len(group)), float(position + 1), checksum] + [0.0] * (DIM - 3)
                for position, _text in enumerate(group)
            ])
        return result


@pytest.fixture
def store():
    table = "ix_" + uuid.uuid4().hex[:8]
    s = PgVectorStore(TEST_DSN, dim=DIM, table=table)
    s.ensure_schema()
    yield s
    try:
        s.drop_table()
    finally:
        s.close()


@pytest.fixture
def shadow_store():
    table = "ix_shadow_" + uuid.uuid4().hex[:8]
    value = PgVectorStore(TEST_DSN, dim=DIM, table=table)
    value.ensure_schema()
    yield value
    try:
        value.drop_table()
    finally:
        value.close()


def _explicit_group_corpus(tmp_path):
    root = tmp_path / "grouped"
    root.mkdir()
    for name in ("01-a", "02-b", "03-a", "04-b"):
        (root / f"{name}.md").write_text(f"memory {name}", encoding="utf-8")
    return root


def _explicit_group_indexer(store, shadow_store, grouped_role):
    active = _GroupedEmbedder() if grouped_role != "shadow" else _CountingEmbedder()
    shadow = _GroupedEmbedder() if grouped_role != "active" else _CountingEmbedder()
    # The ledger is outside the grouping contract; both encoders and stores remain real ports.
    indexer = Indexer(
        store,
        active,
        batch_chunks=1,
        context_group_for_file=lambda path: path.stem.split("-")[1],
        shadow=ShadowIndexTarget(shadow_store, shadow, MagicMock(spec=ControlPlane)),
    )
    return indexer, active, shadow


def _stored_group_markers(store):
    rows = store._with_retry(
        lambda connection: connection.execute(
            f"SELECT metadata->>'file', embedding::text FROM {store.table} "
            "WHERE tenant_id = %s",
            (store.tenant,),
        ).fetchall()
    )
    return {name: json.loads(vector)[:3] for name, vector in rows}


def _corpus(tmp_path, n: int):
    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(n):
        (root / f"note{i}.md").write_text(f"memory number {i}", encoding="utf-8")
    return root


@requires_db
@pytest.mark.parametrize("grouped_role", ["active", "shadow", "both"])
def test_explicit_groups_reach_encoders_and_preserve_vector_alignment(
    tmp_path, store, shadow_store, grouped_role
):
    """FIX-001: interleaved sources share context without exchanging their vectors.

    Red-proof baseline: 63e89b1d0, Indexer._flush's file-based group keys. The intended
    assertion failure is that the encoder receives four singleton documents instead of two
    complete logical groups. Removing the repaired scatter step must also fail the persisted
    marker assertions, because source order is A1, B1, A2, B2 rather than A1, A2, B1, B2.
    """
    root = _explicit_group_corpus(tmp_path)
    indexer, active, shadow = _explicit_group_indexer(store, shadow_store, grouped_role)

    stats = indexer.index_path(root)

    expected_groups = [["memory 01-a", "memory 03-a"], ["memory 02-b", "memory 04-b"]]
    assert stats.files == 4
    for embedder, target in ((active, store), (shadow, shadow_store)):
        if not isinstance(embedder, _GroupedEmbedder):
            continue
        assert embedder.groups == expected_groups, "grouped encoder lost logical document context"
        expected_markers = {
            f"{text.removeprefix('memory ')}.md": [
                2.0,
                float(position + 1),
                float(sum(ord(character) for value in group for character in value)),
            ]
            for group in expected_groups
            for position, text in enumerate(group)
        }
        assert _stored_group_markers(target) == expected_markers, (
            "grouped vectors were assigned to a different source"
        )


@requires_db
@pytest.mark.parametrize(
    ("grouped_role", "change"),
    [(role, change) for role in ("active", "shadow", "both")
     for change in ("unchanged", "edit", "delete")],
    ids=[f"{role}-{change}" for role in ("active", "shadow", "both")
         for change in ("unchanged", "edit", "delete")],
)
def test_explicit_groups_reencode_complete_surviving_documents(
    tmp_path, store, shadow_store, grouped_role, change
):
    """FIX-001: per-file reuse must not retain vectors with obsolete sibling context.

    Red-proof baseline: 63e89b1d0, Indexer._index_path's per-file skip. Unchanged and deleted
    members produce no encoder call, while an edit encodes only its changed file; each fails
    the complete-group input assertion. Both active-only and shadow-only grouped configurations
    must trigger the same conservative policy. Ordinary ungrouped skip controls live below.
    """
    root = _explicit_group_corpus(tmp_path)
    indexer, active, shadow = _explicit_group_indexer(store, shadow_store, grouped_role)
    indexer.index_path(root)
    for embedder in (active, shadow):
        if isinstance(embedder, _GroupedEmbedder):
            embedder.groups.clear()
    if change == "edit":
        (root / "03-a.md").write_text("memory 03-a revised", encoding="utf-8")
    elif change == "delete":
        (root / "03-a.md").unlink()

    stats = indexer.index_path(root)

    group_a = ["memory 01-a"]
    if change != "delete":
        group_a.append("memory 03-a revised" if change == "edit" else "memory 03-a")
    expected_groups = [group_a, ["memory 02-b", "memory 04-b"]]
    for embedder, target in ((active, store), (shadow, shadow_store)):
        if not isinstance(embedder, _GroupedEmbedder):
            continue
        assert embedder.groups == expected_groups, "grouped reindex reused partial document context"
        expected_markers = {
            ("03-a.md" if text == "memory 03-a revised" else
             f"{text.removeprefix('memory ')}.md"): [
                float(len(group)),
                float(position + 1),
                float(sum(ord(character) for value in group for character in value)),
            ]
            for group in expected_groups
            for position, text in enumerate(group)
        }
        assert _stored_group_markers(target) == expected_markers, (
            "surviving sources retained vectors from an obsolete context group"
        )
    assert stats.skipped == 0
    assert stats.files == (3 if change == "delete" else 4)
    assert store.count() == shadow_store.count() == stats.files


@requires_db
def test_unchanged_files_are_not_re_embedded(tmp_path, store):
    """The headline: re-indexing an untouched corpus must cost (almost) nothing."""
    root = _corpus(tmp_path, 5)
    emb = _CountingEmbedder()
    ix = Indexer(store, emb)

    ix.index_path(root)
    assert len(emb.embedded) == 5

    emb.embedded.clear()
    stats = ix.index_path(root)
    assert emb.embedded == [], "re-embedded files whose content had not changed"
    assert stats.skipped == 5
    assert stats.chunks == 0


@requires_db
def test_only_the_changed_file_is_re_embedded(tmp_path, store):
    root = _corpus(tmp_path, 5)
    emb = _CountingEmbedder()
    ix = Indexer(store, emb)
    ix.index_path(root)

    (root / "note2.md").write_text("memory number 2, revised", encoding="utf-8")
    emb.embedded.clear()
    stats = ix.index_path(root)

    assert emb.embedded == ["memory number 2, revised"]
    assert stats.skipped == 4
    assert stats.files == 1
    assert store.count() == 5  # the other four rows are still there, untouched
    assert stats.changed_sources == (str((root / "note2.md").resolve()),)
    assert stats.deleted_sources == ()


@requires_db
def test_a_changed_file_replaces_its_own_rows_only(tmp_path, store):
    """Re-indexing must still be a REPLACE for the file that changed: a shrinking file leaves
    no stale chunks behind to poison retrieval or the supersession map."""
    root = tmp_path / "corpus"
    root.mkdir()
    long_text = "\n\n".join(f"paragraph {i} " + "x" * 700 for i in range(4))
    (root / "big.md").write_text(long_text, encoding="utf-8")
    (root / "other.md").write_text("an unrelated memory", encoding="utf-8")
    ix = Indexer(store, HashingEmbedder(dim=DIM))
    ix.index_path(root)
    assert store.count() > 2

    (root / "big.md").write_text("now it is short", encoding="utf-8")
    ix.index_path(root)
    assert store.count() == 2


@requires_db
def test_rows_of_a_file_deleted_from_disk_are_pruned(tmp_path, store):
    """Not a performance bug: the trust layer served a deleted memory with verdict `ok`."""
    root = _corpus(tmp_path, 3)
    ix = Indexer(store, HashingEmbedder(dim=DIM))
    ix.index_path(root)
    assert store.count() == 3

    (root / "note1.md").unlink()
    stats = ix.index_path(root)

    assert stats.deleted == 1
    assert stats.changed_sources == ()
    assert stats.deleted_sources == (str((root / "note1.md").resolve()),)
    assert store.count() == 2
    texts = store._with_retry(
        lambda c: c.execute(f"SELECT text FROM {store.table}").fetchall()
    )
    assert "memory number 1" not in [t[0] for t in texts]


@requires_db
def test_pruning_is_scoped_to_the_indexed_root(tmp_path, store):
    """Indexing a subdirectory must not delete everything indexed from elsewhere."""
    a = tmp_path / "a"
    a.mkdir()
    (a / "one.md").write_text("memory in a", encoding="utf-8")
    b = tmp_path / "b"
    b.mkdir()
    (b / "two.md").write_text("memory in b", encoding="utf-8")

    ix = Indexer(store, HashingEmbedder(dim=DIM))
    ix.index_path(a)
    ix.index_path(b)
    assert store.count() == 2

    ix.index_path(a)  # re-index only a
    assert store.count() == 2, "re-indexing one root pruned another root's rows"


@requires_db
def test_indexing_a_single_file_never_prunes(tmp_path, store):
    root = _corpus(tmp_path, 3)
    ix = Indexer(store, HashingEmbedder(dim=DIM))
    ix.index_path(root)
    ix.index_path(root / "note0.md")
    assert store.count() == 3


@requires_db
def test_writes_are_batched_rather_than_one_giant_transaction(tmp_path, store):
    """Memory is bounded by the batch, not by the corpus.

    Asserted through the number of write calls: the previous implementation made exactly one,
    holding every chunk and every embedding in memory until it did.
    """
    root = _corpus(tmp_path, 40)
    ix = Indexer(store, HashingEmbedder(dim=DIM), batch_chunks=8)

    calls: list[int] = []
    real_replace = store.replace_sources

    def counting_replace(sources, chunks, embeddings, **identity):
        # `**identity` forwards whatever keyword arguments the real method takes. A spy that pins
        # the signature turns an added parameter into a failure of the TEST rather than of the
        # code, which is noise: what this test is about is how many batches get written.
        calls.append(len(chunks))
        return real_replace(sources, chunks, embeddings, **identity)

    store.replace_sources = counting_replace  # type: ignore[method-assign]
    try:
        ix.index_path(root)
    finally:
        store.replace_sources = real_replace  # type: ignore[method-assign]

    assert len(calls) > 1, "still writing the whole corpus in one transaction"
    assert max(calls) <= 8 + 4, f"a batch exceeded its bound: {max(calls)}"
    assert store.count() == 40


@requires_db
def test_a_context_group_is_never_split_across_write_batches(tmp_path, store):
    """A batch flushes only once no pending group has a file still to come.

    Groups ``a`` and ``b`` interleave over six files and ``c`` closes the corpus, so with a batch
    of one chunk the writes must be exactly ``{a, b}`` (once b's last file is read) and then
    ``{c}``. This pins the flush predicate that `Indexer.index_path` now answers from each group's
    last file index instead of rebuilding every later file's group on every iteration.

    Red proof (2026-09-23, VPS3), node
    ``tests/test_index_incremental.py::test_a_context_group_is_never_split_across_write_batches``:
    building ``last_file_of_group`` from each group's FIRST file instead fails the
    ``writes == [...]`` assertion, a group's files landing in more than one write.
    """
    root = tmp_path / "corpus"
    root.mkdir()
    names = ["01-a", "02-b", "03-a", "04-b", "05-a", "06-b", "07-c", "08-c"]
    for name in names:
        (root / f"{name}.md").write_text(f"note {name}", encoding="utf-8")
    ix = Indexer(
        store,
        HashingEmbedder(dim=DIM),
        batch_chunks=1,
        context_group_for_file=lambda path: path.stem.split("-")[1],
    )

    writes: list[list[str]] = []
    real_replace = store.replace_sources

    def recording_replace(sources, chunks, embeddings, **identity):
        writes.append(sorted(str(chunk.metadata["context_group_id"]) for chunk in chunks))
        return real_replace(sources, chunks, embeddings, **identity)

    store.replace_sources = recording_replace  # type: ignore[method-assign]
    try:
        ix.index_path(root)
    finally:
        store.replace_sources = real_replace  # type: ignore[method-assign]

    assert [sorted(set(groups)) for groups in writes if groups] == [["a", "b"], ["c"]]
    assert store.count() == len(names)


@requires_db
def test_a_single_file_is_embedded_in_bounded_slices(tmp_path, store):
    root = tmp_path / "corpus"
    root.mkdir()
    text = "\n\n".join(f"paragraph {i} " + "x" * 700 for i in range(5))
    (root / "large.md").write_text(text, encoding="utf-8")
    emb = _CountingEmbedder()
    calls: list[int] = []
    real_embed = emb.embed

    def counting_embed(texts):
        calls.append(len(texts))
        return real_embed(texts)

    emb.embed = counting_embed  # type: ignore[method-assign]
    Indexer(store, emb, batch_chunks=2).index_path(root)

    assert calls == [2, 2, 1]
    assert store.count() == 5


@requires_db
def test_an_embedding_failure_leaves_earlier_batches_and_is_resumable(tmp_path, store):
    """Batching trades all-or-nothing for progress. The trade is only acceptable because a retry
    is cheap and idempotent: already-written files are skipped by their content hash."""
    root = _corpus(tmp_path, 20)

    class _FailsAfterAWhile(_CountingEmbedder):
        def embed(self, texts):
            if len(self.embedded) >= 8:
                raise RuntimeError("embedding backend is down")
            return super().embed(texts)

    emb = _FailsAfterAWhile()
    ix = Indexer(store, emb, batch_chunks=4)
    with pytest.raises(RuntimeError):
        ix.index_path(root)

    written = store.count()
    assert 0 < written < 20, f"expected partial progress, got {written}"

    good = _CountingEmbedder()
    Indexer(store, good, batch_chunks=4).index_path(root)
    assert store.count() == 20
    assert len(good.embedded) == 20 - written, "re-embedded files that were already written"


@requires_db
def test_content_hash_is_recorded_for_every_chunk(tmp_path, store):
    """The skip decision is only as trustworthy as the fingerprint it reads."""
    root = _corpus(tmp_path, 2)
    Indexer(store, HashingEmbedder(dim=DIM)).index_path(root)
    rows = store._with_retry(
        lambda c: c.execute(
            f"SELECT metadata->>'content_hash' FROM {store.table}"
        ).fetchall()
    )
    assert all(r[0] and len(r[0]) == 64 for r in rows)  # sha256 hex


@requires_db
def test_a_file_whose_content_reverts_is_recognised(tmp_path, store):
    """Hash equality, not mtime: touching a file or reverting an edit must not force work."""
    root = _corpus(tmp_path, 1)
    emb = _CountingEmbedder()
    ix = Indexer(store, emb)
    ix.index_path(root)

    (root / "note0.md").write_text("temporarily different", encoding="utf-8")
    ix.index_path(root)
    (root / "note0.md").write_text("memory number 0", encoding="utf-8")  # reverted
    emb.embedded.clear()
    stats = ix.index_path(root)

    assert emb.embedded == ["memory number 0"]
    assert stats.skipped == 0  # content differs from what is stored, so it is re-indexed


@requires_db
def test_a_nul_byte_in_one_file_does_not_abort_the_whole_corpus(tmp_path, store, caplog):
    """Found by indexing a real 792-file memory corpus: ONE file carried two stray NUL bytes and
    psycopg aborted the entire run with an error naming neither the file nor the chunk.

    0.13% of the corpus took down 100% of the indexing — and with batching it discards every
    batch after the bad one too. Stripping is correct (a NUL in markdown is corruption, not
    content) but must be logged, since quietly rewriting a user's document is its own problem.
    """
    root = _corpus(tmp_path, 3)
    (root / "note1.md").write_text("a memory with a \x00 stray byte", encoding="utf-8")

    with caplog.at_level("WARNING", logger="recall.index"):
        stats = Indexer(store, HashingEmbedder(dim=DIM)).index_path(root)

    assert stats.files == 3, "the whole corpus must still index"
    assert store.count() == 3
    assert any("NUL" in r.getMessage() for r in caplog.records), "stripping must not be silent"
    assert any("note1.md" in r.getMessage() for r in caplog.records), "must name the file"


@requires_db
def test_a_nul_in_an_extracted_block_does_not_abort_the_whole_corpus(
    tmp_path, store, monkeypatch
):
    """The same failure one layer down, found 2026-09-29 indexing `mi_phone.pdf` from the
    PageIndex-OSS-Benchmark: a non-markdown document is chunked from `extracted.blocks`, and those
    were not stripped, so the store's guard below raised and the whole directory failed.

    Red proof: against `recall/index.py` at `8c4f15dd` this fails on the `pytest.fail` below, with
    the store's `chunk ... contains a NUL (0x00) byte` message.
    """
    import recall.index as index_module
    from recall.extraction import ExtractedBlock, ExtractedDocument

    root = _corpus(tmp_path, 2)
    (root / "report.pdf").write_bytes(b"%PDF-1.7 synthetic, extraction is replaced below")
    text = "phone specs\x00 and battery life"
    document = ExtractedDocument(
        text, "text/plain", {"source_format": "pdf"}, (ExtractedBlock(text, "text", {}),)
    )
    monkeypatch.setattr(index_module, "extract_document", lambda path, data: document)

    try:
        stats = Indexer(store, HashingEmbedder(dim=DIM)).index_path(root)
    except ValueError as exc:
        pytest.fail(f"one extracted block with a NUL aborted the whole corpus: {exc}")

    assert stats.files == 3, "the whole corpus must still index"
    assert store.count() == 3


@requires_db
def test_upserting_a_nul_byte_directly_fails_with_an_actionable_message(store):
    """The direct-API path cannot strip silently, but it can say which chunk is at fault."""
    from recall.types import Chunk

    with pytest.raises(ValueError, match="NUL"):
        store.upsert([Chunk("bad", "s.md", "text with \x00 inside")], [[0.0] * DIM])


@requires_db
def test_a_declared_project_is_recognised_from_a_different_root(tmp_path, store):
    """⛔ **The same memo, indexed from two paths, was indexed TWICE.**

    Observed on a live corpus, not imagined. A memory store is embedded on a workstation and the
    rows are shipped to a server; the corpus had first been indexed ON the server, so its rows
    carried `/home/.../memory/<project>/<file>` while the workstation writes
    `C:\\Users\\...\\memstores\\<project>\\<file>`. `source` is the key both the skip test and
    `replace_sources` use, so nothing matched: every file was re-embedded and every row was
    duplicated rather than replaced. Measured: 452 duplicate rows in one project and 615 in
    another, and a search returning the same chunk twice.

    The root-relative path is ALREADY carried in chunk metadata as `file`, with a comment saying
    it is what identifies a file. It simply was not what the two decisions keyed on.

    Scoped to a DECLARED project on purpose: with `--project` absent, two roots indexed into one
    tenant may legitimately be different corpora with overlapping relative paths, and merging them
    is not a guess this code is allowed to make.
    """
    first = tmp_path / "one"
    second = tmp_path / "two"
    for root in (first, second):
        root.mkdir()
        (root / "note.md").write_text("the same memory, in two places", encoding="utf-8")

    emb = _CountingEmbedder()
    Indexer(store, emb, project="acme").index_path(first)
    assert len(emb.embedded) == 1

    emb.embedded.clear()
    stats = Indexer(store, emb, project="acme").index_path(second)

    assert emb.embedded == [], (
        "the same file under a different root was re-embedded: the skip test keyed on the "
        "absolute path, which differs per machine"
    )
    assert stats.skipped == 1

    rows = store.count()
    assert rows == 1, f"the file was duplicated rather than recognised, {rows} rows for one memo"


@requires_db
def test_a_changed_file_replaces_its_rows_across_roots(tmp_path, store):
    """And when the content HAS changed, the old rows must go rather than accumulate.

    Recognising the file is only half of it. `replace_sources` deletes by absolute `source`, so
    even a correctly detected change wrote the new rows beside the old ones instead of over them.
    """
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "note.md").write_text("the original text", encoding="utf-8")
    (second / "note.md").write_text("rewritten, and longer than it was before", encoding="utf-8")

    emb = _CountingEmbedder()
    Indexer(store, emb, project="acme").index_path(first)
    Indexer(store, emb, project="acme").index_path(second)

    rows = store.count()
    assert rows >= 1
    assert len(store.source_content_hashes()) == 1, (
        "the same memo now exists under two identities; a search returns it twice and the stale "
        "copy never leaves"
    )


@requires_db
def test_a_changed_file_keeps_its_first_write_across_roots(tmp_path, store):
    """The identity delete removes rows whose ids hash the other root's path; their first write stays.

    `red_proofs.toml#replace-sources-keeps-first-write-across-roots`
    """
    from datetime import UTC, datetime

    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "note.md").write_text("the original text", encoding="utf-8")
    (second / "note.md").write_text("rewritten, so the skip does not apply", encoding="utf-8")
    aged = datetime(2001, 1, 1, tzinfo=UTC)

    emb = _CountingEmbedder()
    Indexer(store, emb, project="acme").index_path(first)
    store._with_retry(
        lambda connection: connection.execute(
            f"UPDATE {store.table} SET first_indexed_at = %s WHERE tenant_id = %s",
            (aged, store.tenant),
        )
    )
    Indexer(store, emb, project="acme").index_path(second)

    rows = store._with_retry(
        lambda connection: connection.execute(
            f"SELECT source, first_indexed_at FROM {store.table} WHERE tenant_id = %s",
            (store.tenant,),
        ).fetchall()
    )
    assert [source for source, _ in rows] == [str(second / "note.md")]
    assert [when for _, when in rows] == [aged], (
        "re-indexing from another root moved the first write forward"
    )


@requires_db
def test_an_ordinal_the_other_root_lacked_keeps_its_own_first_write(store):
    """Only the file and ordinal an old row held carry its first write; a new ordinal is new text.

    `red_proofs.toml#replace-sources-new-ordinal-keeps-now`
    """
    from datetime import UTC, datetime

    from recall.types import Chunk

    aged = datetime(2001, 1, 1, tzinfo=UTC)
    meta = {"project": "acme", "file": "note.md"}
    old = Chunk("x0", "/home/a/memory/note.md", "old", metadata={**meta, "ord": 0})
    store.replace_sources([old.source], [old], [[1.0] + [0.0] * (DIM - 1)])
    store._with_retry(
        lambda connection: connection.execute(
            f"UPDATE {store.table} SET first_indexed_at = %s WHERE tenant_id = %s",
            (aged, store.tenant),
        )
    )
    new = [
        Chunk(f"y{i}", "C:/memstores/acme/note.md", f"new {i}", metadata={**meta, "ord": i})
        for i in (0, 1)
    ]
    store.replace_sources([new[0].source], new, [[1.0] + [0.0] * (DIM - 1)] * 2)

    firsts = dict(
        store._with_retry(
            lambda connection: connection.execute(
                f"SELECT id, first_indexed_at FROM {store.table} WHERE tenant_id = %s",
                (store.tenant,),
            ).fetchall()
        )
    )
    assert firsts["y0"] == aged, "re-indexing from another root moved the first write forward"
    assert firsts["y1"] > aged, "an ordinal the old rows lacked took the file's first write"


@requires_db
def test_a_single_file_under_a_project_cannot_replace_a_namesake(tmp_path, store):
    """A single file's key is its bare basename, so a declared project refuses it.

    `red_proofs.toml#single-file-project-key-refused`
    """
    corpus = tmp_path / "corpus"
    elsewhere = tmp_path / "elsewhere"
    corpus.mkdir()
    elsewhere.mkdir()
    (corpus / "notes.md").write_text("the project's own notes", encoding="utf-8")
    (elsewhere / "notes.md").write_text("an unrelated file with the same name", encoding="utf-8")

    emb = _CountingEmbedder()
    Indexer(store, emb, project="acme").index_path(corpus)

    with pytest.raises(ValueError, match="omit --project"):
        Indexer(store, emb, project="acme").index_path(elsewhere / "notes.md")

    assert set(store.source_content_hashes()) == {str(corpus / "notes.md")}, (
        "a single file under the project replaced the project's own file of the same name"
    )


@requires_db
def test_without_a_project_the_old_behaviour_is_unchanged(tmp_path, store):
    """⚠️ The control. No `--project` means no identity merge, exactly as before.

    Two roots with the same relative layout may be two different corpora. Absent a declared
    project there is nothing to distinguish those cases, and inventing one would silently merge
    unrelated memories.
    """
    first = tmp_path / "one"
    second = tmp_path / "two"
    for root in (first, second):
        root.mkdir()
        (root / "note.md").write_text("same relative path, different corpus", encoding="utf-8")

    emb = _CountingEmbedder()
    Indexer(store, emb).index_path(first)
    emb.embedded.clear()
    stats = Indexer(store, emb).index_path(second)

    assert emb.embedded, "without a project the second root must still be indexed"
    assert stats.skipped == 0
