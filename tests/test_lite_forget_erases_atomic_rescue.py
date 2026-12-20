"""A forget on a lite store erases what the opt-in atomic rescue keeps of the forgotten memo.

Invariant: after `forget_memory` or `withdraw_memory` (the funnel `recall forget`, `recall withdraw`
and the MCP `recall_forget` and `recall_withdraw` tools share) on a lite store whose
RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is set, `<root>/micro-views.sqlite` holds no view row of a
forgotten chunk's text under any profile, no byte of those vectors survives in that file or its
write-ahead log, and no artifact directory built from a corpus that held the memo is left (each
one keeps the memo's view vectors in `matrix.npy` and its source in `views.json`). The views of
memos that were not forgotten stay, and the root is erased whether or not the rescue is still
active, since a rescue turned off keeps what it built.

Failure mode it catches: the view store is keyed by chunk text and had no delete path, and
nothing in the forget path touched the root, so a forgotten memo's views and the artifact built
from them stayed on disk after every store-side erasure had run.

Negative controls: each test first asserts that the rows, bytes and artifact it expects gone are
present. The byte scan turns `secure_delete` off at every connect, because Debian and Ubuntu build
SQLite with it on by default (the test host and CI), where a plain DELETE would zero the cells and
the scan could not fail. It probes distinctive values written into the memo's own view rows
(`_mark`): a first version scanned for the stored blob and passed with `secure_delete` removed,
because that blob is mostly zero bytes split across overflow pages and was absent before too.

Red proof, on the test host (Ubuntu, Python 3.12), against this commit's parent `04c949e25` (the
head of `claude/forget-erases-embedding-cache`, PR 1307, which has no `erase_forgotten`), so with
the forget path as it was: `::test_forget_erases_the_memos_rescue_views_and_artifacts[forget]`,
`[withdraw]` and `::test_a_rescue_turned_off_still_has_its_views_erased` fail at "the forgotten
memo's views are still in the view store"; `::test_a_rescue_that_cannot_be_erased_is_reported`
fails at its message assertion, the message having no warning. Mutations of the fix, each red:
the `secure_delete = ON` of `recall.atomic_view_store.AtomicViewStore.erase_digests` removed
(alone, or with its checkpoint) fails both parametrized cases at "a forgotten view vector's bytes
survive"; the `rmtree` loop of `recall.lite.atomic.erase_forgotten` removed fails the turned-off
case at "an artifact built with the memo is left" and the parametrized cases at their no-WARNING
assertion, since the left-behind check then raises; `rescue_views_erased = -1` in the `except` of
`recall.memory_lifecycle._forget_memory_unlocked` replaced by `pass` fails the reporting test.
`::test_a_build_overtaken_by_a_forget_does_not_keep_the_forgotten_views` was added after the rest
(from an automated review): with the `erase_digests(stale)` block of
`recall.lite.atomic.ensure_rescue_artifact` removed it fails at "the forgotten memo's views are
still in the view store", its negative control having passed.

After #1313 moved each store's artifacts into `store-<digest>/`, `erase_forgotten` scans that
folder, and a flat `lite-*` folder at the top of the root only when its `views.json` names a
forgotten source. Mutations, each red: the store folder not scanned fails the parametrized and
turned-off cases at "an artifact built with the memo is left" and
`::test_a_flat_artifact_naming_the_memo_reports_unknown_ownership` at "the store's own
artifact"; the `_names_any` filter dropped fails that test at "a flat artifact of another memory
was removed"; the top of the root not scanned fails it at "a flat artifact naming the forgotten
memo is left". `::test_a_forget_in_one_store_leaves_another_store_sharing_the_root` fails at "a
forget in store A removed store B's artifact" when the store folder scan is widened to every
`store-*/lite-*` under the root, and at "store A's folder still names the forgotten memo" when no
store folder is scanned.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from recall import atomic_view_store
from recall.atomic_rescue import AtomicRescueArtifactError
from recall import rescue_build
from recall.lite import atomic as lite_atomic
from recall.atomic_rescue import clear_atomic_rescue_artifact_cache
from recall.atomic_view_store import AtomicViewStore, chunk_view_digest
from recall.lite import LiteStore
from recall.lite.atomic import VIEW_STORE_NAME, ensure_rescue_artifact
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.test_lite_atomic_rescue import _certified, _env

ROOT_ENV = "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT"


@pytest.fixture(autouse=True)
def _fresh_artifact_cache() -> None:
    clear_atomic_rescue_artifact_cache()


@pytest.fixture
def no_default_secure_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    connect = sqlite3.connect

    def connect_without_secure_delete(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA secure_delete = OFF")
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect_without_secure_delete)


def _built(tmp_path: Path, *, default_root: bool = False) -> tuple[LiteStore, Path, str, list[str]]:
    """A certified store with its artifact built; the needle memo's source and chunk texts."""
    store, embedder = _certified(tmp_path)
    root = lite_atomic.store_default_root(store.path) if default_root else tmp_path / "atomic"
    report = ensure_rescue_artifact(store, embedder, env=_env(root))
    assert report is not None and report.manifest is not None, report
    chunks = [chunk for chunk in store.iter_chunks() if Path(chunk.source).name == "ops-log.md"]
    assert chunks, "the fixture has no needle memo"
    return store, root, chunks[0].source, [chunk.text for chunk in chunks]


def _views(root: Path) -> dict[str, bytes]:
    with closing(sqlite3.connect(root / VIEW_STORE_NAME)) as conn:
        return {str(digest): bytes(blob) for digest, blob in conn.execute("SELECT digest, vectors FROM micro_views")}


def _file_bytes(path: Path) -> bytes:
    return b"".join(p.read_bytes() for p in (path, Path(f"{path}-wal")) if p.exists())


def _mark(root: Path, digests: set[str]) -> list[bytes]:
    """Rewrite these view rows with distinctive values of the same shape; 16-byte probes of them.

    The test embedder's views are sparse 2048-wide vectors, mostly zero bytes and spread over
    overflow pages, so a scan for the stored blob itself finds nothing before the forget either.
    The rows keep their profile and digest key, which is all the erasure reads.
    """
    import numpy as np

    rng = np.random.default_rng(7)
    probes: list[bytes] = []
    with closing(sqlite3.connect(root / VIEW_STORE_NAME)) as conn:
        rows = conn.execute(
            "SELECT profile, digest, view_count, dimension FROM micro_views WHERE digest IN "
            f"({', '.join('?' * len(digests))})",
            sorted(digests),
        ).fetchall()
    assert rows, "negative control: no view row to mark"
    with AtomicViewStore(root / VIEW_STORE_NAME) as views:
        for profile, digest, count, dimension in rows:
            blob = rng.uniform(1.0, 2.0, (count, dimension)).astype(np.float32)
            views.put(profile, digest, blob)
            data = blob.tobytes()
            probes.extend(data[i : i + 16] for i in range(0, len(data) - 16, 512))
        views.commit()
    return probes


def _artifacts(root: Path) -> list[Path]:
    """Artifact folders in either layout: a store's own `store-*` folder, or the flat one before it."""
    return [entry for entry in [*root.glob("store-*/lite-*"), *root.glob("lite-*")] if entry.is_dir()]


@pytest.mark.parametrize("erase", [forget_memory, withdraw_memory], ids=["forget", "withdraw"])
def test_forget_erases_the_memos_rescue_views_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_default_secure_delete: None, erase
) -> None:
    """See red_proofs.toml#forget-skips-the-store-rescue-erasure."""
    store, root, source, texts = _built(tmp_path)
    for name, value in _env(root).items():
        monkeypatch.setenv(name, value)
    gone = {chunk_view_digest(text) for text in texts}
    before = _views(root)
    assert gone <= set(before), "negative control: the memo's views were never stored"
    kept = set(before) - gone
    assert kept, "negative control: no other memo has views"
    fragments = _mark(root, gone)
    present = sum(fragment in _file_bytes(root / VIEW_STORE_NAME) for fragment in fragments)
    assert present >= 0.9 * len(fragments), f"negative control: only {present} of {len(fragments)} fragments found"
    built = _artifacts(root)
    assert built and any("ops-log.md" in (entry / "views.json").read_text(encoding="utf-8") for entry in built), (
        "negative control: the artifact does not name the memo"
    )

    result = erase(store, [source])

    assert result.chunks_removed > 0, result.message
    assert "WARNING" not in result.message, result.message
    after = _views(root)
    assert gone & set(after) == set(), "the forgotten memo's views are still in the view store"
    assert kept <= set(after), "a memo that was not forgotten lost its views"
    raw = _file_bytes(root / VIEW_STORE_NAME)
    assert [f for f in fragments if f in raw] == [], "a forgotten view vector's bytes survive"
    assert [entry for entry in built if entry.exists()] == [], "an artifact built with the memo is left"
    store.close()


def test_a_rescue_turned_off_still_has_its_views_erased(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """See red_proofs.toml#forget-skips-the-store-rescue-erasure."""
    store, root, source, texts = _built(tmp_path)
    monkeypatch.delenv("RECALL_ATOMIC_RESCUE_MODE", raising=False)
    monkeypatch.setenv(ROOT_ENV, str(root))
    gone = {chunk_view_digest(text) for text in texts}
    assert gone <= set(_views(root)), "negative control: the memo's views were never stored"

    result = forget_memory(store, [source])

    assert result.chunks_removed > 0, result.message
    assert gone & set(_views(root)) == set(), "the forgotten memo's views are still in the view store"
    assert _artifacts(root) == [], "an artifact built with the memo is left"
    store.close()


def test_a_rescue_that_cannot_be_erased_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, root, source, _texts = _built(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))

    def refuse(self, digests):  # noqa: ANN001, ANN202
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(AtomicViewStore, "erase_digests", refuse, raising=False)

    result = forget_memory(store, [source])

    assert result.chunks_removed > 0, result.message
    assert "erasing them from the atomic rescue failed" in result.message, result.message
    store.close()


def test_a_rescue_erasure_error_reaches_the_client_as_its_type_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forget message reaches MCP clients, so a failed rescue erasure names its exception's
    type, never its text (which can name paths or keys on the host), as a failed refresh does
    since #1379; the log keeps the text.

    Red proof (2026-11-18, test host): against the pre-fix `rescue_failure = str(exc)` in
    `recall.memory_lifecycle._forget_memory_unlocked` it failed with "the client was told the rescue
    error's text".
    """
    store, root, source, _texts = _built(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    canary = "canary-key-sk-0123456789 at /private/host/path"

    def fail(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AtomicRescueArtifactError(canary)

    monkeypatch.setattr(lite_atomic, "erase_forgotten", fail)
    try:
        result = forget_memory(store, [source])
        assert result.chunks_removed > 0, result.message
        assert "erasing them from the atomic rescue failed" in result.message, result.message
        assert canary not in result.message, "the client was told the rescue error's text"
        assert "AtomicRescueArtifactError" in result.message, "the client was not told the error's type"
    finally:
        store.close()


def test_a_build_overtaken_by_a_forget_does_not_keep_the_forgotten_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build (a background refit's runs under its own lane) reads the chunks, a forget lands, and
    only then does the build store the views: the forget found none to erase, so the build must."""
    root = tmp_path / "atomic"
    store, embedder = _certified(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    needle = [chunk for chunk in store.iter_chunks() if Path(chunk.source).name == "ops-log.md"]
    assert needle, "the fixture has no needle memo"
    gone = {chunk_view_digest(chunk.text) for chunk in needle}
    real_assemble = atomic_view_store.assemble
    stored: list[set[str]] = []

    def forget_then_assemble(parents, views, *args):  # noqa: ANN001, ANN002, ANN202
        result = forget_memory(store, [needle[0].source])
        assert result.chunks_removed > 0, result.message
        out = real_assemble(parents, views, *args)
        stored.append(set(_views(root)))
        return out

    monkeypatch.setattr(atomic_view_store, "assemble", forget_then_assemble)

    report = ensure_rescue_artifact(store, embedder, env=_env(root))

    assert report is not None and report.manifest is None, report
    assert stored and gone <= stored[0], "negative control: the overtaken build stored no views of the memo"
    assert gone & set(_views(root)) == set(), "the forgotten memo's views are still in the view store"
    store.close()


def test_a_flat_artifact_naming_the_memo_reports_unknown_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A matching source alone cannot establish ownership of a flat artifact.

    Red on a7024d569: forget_memory silently removed the matching flat artifact.

    Changed 2026-11-18: the "owner is unknown" text names host paths, so the client is told only the
    error's type and the log keeps the text (CCA follow-up to #1379). Red with the pre-change
    `rescue_failure = str(exc)` at "the client was told the artifact paths".
    """
    store, root, source, _texts = _built(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    [own] = list(root.glob("store-*/lite-*"))
    naming = root / own.name
    shutil.copytree(own, naming)
    other = root / "lite-0123456789abcdef.cal_ab"
    shutil.copytree(own, other)
    views = other / "views.json"
    views.write_text(views.read_text(encoding="utf-8").replace("ops-log.md", "someone-else.md"), encoding="utf-8")
    assert "ops-log.md" in (naming / "views.json").read_text(encoding="utf-8"), "negative control"
    assert "ops-log.md" not in views.read_text(encoding="utf-8"), "negative control"

    with caplog.at_level("ERROR", logger="recall.mcp.service"):
        result = forget_memory(store, [source])

    assert str(root) not in result.message, "the client was told the artifact paths"
    assert "WARNING" in result.message and "AtomicRescueArtifactError" in result.message, result.message
    assert "owner is unknown" in caplog.text, "the log lost the ownership advice"
    assert not own.exists(), "the store's own artifact built with the memo is left"
    assert naming.exists(), "the matching flat artifact had no verified owner"
    assert other.exists(), "a flat artifact of another memory was removed"
    store.close()



def _sources(artifact: Path) -> set[str]:
    return {view["source"] for view in json.loads((artifact / "views.json").read_text(encoding="utf-8"))["views"]}


def test_a_forget_in_one_store_leaves_another_store_sharing_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stores share one root, each with its own `store-*` folder (#1313): a forget in A
    removes A's artifacts that name the memo and leaves B's, whose memo has the same file name."""
    root = tmp_path / "atomic"
    built = {}
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        store, embedder = _certified(tmp_path / name)
        before = set(root.glob("store-*")) if root.exists() else set()
        assert ensure_rescue_artifact(store, embedder, env=_env(root)) is not None
        [folder] = set(root.glob("store-*")) - before
        built[name] = (store, folder)
    (store_a, folder_a), (store_b, folder_b) = built["a"], built["b"]
    [source] = {c.source for c in store_a.iter_chunks() if Path(c.source).name == "ops-log.md"}
    a_artifacts, b_artifacts = list(folder_a.glob("lite-*")), list(folder_b.glob("lite-*"))
    assert a_artifacts and any(source in _sources(p) for p in a_artifacts), "negative control: A names its memo"
    assert b_artifacts, "negative control: store B has no artifact"
    monkeypatch.setenv(ROOT_ENV, str(root))

    result = forget_memory(store_a, [source])

    assert "WARNING" not in result.message, result.message
    assert [p for p in folder_a.glob("lite-*") if source in _sources(p)] == [], (
        "store A's folder still names the forgotten memo"
    )
    assert all(p.exists() for p in b_artifacts), "a forget in store A removed store B's artifact"
    store_a.close()
    store_b.close()


def test_a_forget_during_publication_leaves_no_stale_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forget between the last build check and publication must leave no old artifact.
    See red_proofs.toml#rescue-build-keeps-an-artifact-a-forget-overtook."""
    root = tmp_path / "atomic"
    store, embedder = _certified(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    [source] = {chunk.source for chunk in store.iter_chunks() if Path(chunk.source).name == "ops-log.md"}
    publish = rescue_build.write_atomic_rescue_artifact
    from threading import Event, Thread

    rows_deleted = Event()
    results = []
    errors = []
    writer = LiteStore(store.path, dim=embedder.dim)
    delete = writer.delete_sources

    def deleted(*args, **kwargs):
        result = delete(*args, **kwargs)
        rows_deleted.set()
        return result

    monkeypatch.setattr(writer, "delete_sources", deleted)

    def forgotten():
        try:
            results.append(forget_memory(writer, [source]))
        except Exception as exc:
            errors.append(exc)

    thread = Thread(target=forgotten)

    def forget_then_publish(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        thread.start()
        assert rows_deleted.wait(10), "the concurrent forget did not commit its row deletion"
        assert not _artifacts(root), "negative control: the artifact was already published"
        path = publish(*args, **kwargs)
        assert source in _sources(path.parent), "negative control: the old artifact lacks the forgotten source"
        return path

    monkeypatch.setattr(rescue_build, "write_atomic_rescue_artifact", forget_then_publish)
    try:
        report = ensure_rescue_artifact(store, embedder, env=_env(root))
        thread.join(10)
        assert not thread.is_alive() and not errors, errors
        assert results and results[0].chunks_removed > 0 and "WARNING" not in results[0].message, results
        assert not _artifacts(root), "an artifact naming the forgotten source survived erasure"
        assert report is not None and report.manifest is None, "the overtaken build reported a stale artifact"
    finally:
        if thread.ident is not None:
            thread.join(10)
        writer.close()
        store.close()


def test_a_failed_assembly_clears_views_written_after_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later assembly error must still clean committed view batches after a forget."""
    root = tmp_path / "atomic"
    store, embedder = _certified(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    needle = [chunk for chunk in store.iter_chunks() if Path(chunk.source).name == "ops-log.md"]
    assert needle, "negative control: missing test memo"
    gone = {chunk_view_digest(chunk.text) for chunk in needle}
    assemble = atomic_view_store.assemble

    def forget_then_fail(parents, views, *args):  # noqa: ANN001, ANN002, ANN202
        result = forget_memory(store, [needle[0].source])
        assert result.chunks_removed > 0 and "WARNING" not in result.message, result.message
        assemble(parents, views, *args)
        assert gone <= set(_views(root)), "negative control: no forgotten views were committed"
        raise AtomicRescueArtifactError("synthetic later assembly failure")

    monkeypatch.setattr(atomic_view_store, "assemble", forget_then_fail)
    try:
        with pytest.raises(AtomicRescueArtifactError, match="synthetic later assembly failure"):
            ensure_rescue_artifact(store, embedder, env=_env(root))
        assert not gone.intersection(_views(root)), "forgotten views survived the failed build"
    finally:
        store.close()


@pytest.mark.parametrize("reconnect", [False, True], ids=["disconnect", "reconnect"])
def test_forget_uses_current_rescue_root_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconnect: bool) -> None:
    """See red_proofs.toml#forget-masks-a-disconnected-root and red_proofs.toml#forget-skips-views-at-a-reconnected-root."""
    store, root, source, texts = _built(tmp_path, default_root=True)
    monkeypatch.delenv(ROOT_ENV, raising=False)
    gone = {chunk_view_digest(text) for text in texts}
    assert gone <= set(_views(root))

    reachable = not reconnect
    is_dir = Path.is_dir
    delete_sources = store.delete_sources

    def probe(path: Path) -> bool:
        return reachable if path == root else is_dir(path)

    def delete(sources, **kwargs):
        nonlocal reachable
        removed = delete_sources(sources, **kwargs)
        reachable = reconnect
        return removed

    monkeypatch.setattr(Path, "is_dir", probe)
    monkeypatch.setattr(store, "delete_sources", delete)
    try:
        result = forget_memory(store, [source])
        assert result.chunks_removed > 0
        if reconnect:
            assert not (gone & set(_views(root))), "the recovered root kept forgotten views"
            assert "cannot reach" not in result.message, result.message
        else:
            assert "cannot reach" in result.message, "the current unreachable root was not reported"
    finally:
        store.close()


@pytest.mark.parametrize("problem", ["ledger", "setting"])
def test_unreadable_rescue_root_does_not_stop_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str,
) -> None:
    """See red_proofs.toml#forget-aborts-on-unreadable-rescue-ledger,
    red_proofs.toml#forget-aborts-on-unresolvable-rescue-root and
    red_proofs.toml#forget-overstates-unreachable-root-status.
    """
    store, root, source, texts = _built(tmp_path)
    gone = {chunk_view_digest(text) for text in texts}
    assert gone <= set(_views(root))
    try:
        if problem == "ledger":
            monkeypatch.setenv(ROOT_ENV, str(root))
            with store._write():
                store._conn.execute("UPDATE meta SET value = ']' WHERE key = 'atomic_rescue_roots'")
        else:
            monkeypatch.setenv(ROOT_ENV, "~missing_test_home/atomic")
            expanduser = Path.expanduser

            def expand(path: Path) -> Path:
                if path == Path("~missing_test_home/atomic"):
                    raise RuntimeError("unavailable test home")
                return expanduser(path)

            monkeypatch.setattr(Path, "expanduser", expand)
        try:
            result = forget_memory(store, [source])
        except (ValueError, RuntimeError) as exc:
            raise AssertionError("auxiliary root discovery stopped the primary erasure") from exc
        assert result.chunks_removed > 0
        assert not (gone & set(_views(root))), "the usable rescue root kept forgotten views"
        expected = "could not be read" if problem == "ledger" else "cannot reach"
        assert expected in result.message, result.message
        if problem == "setting":
            assert "could not check for deleted vectors" in result.message, result.message
    finally:
        store.close()


def test_a_failed_root_does_not_stop_erasure_of_later_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """See red_proofs.toml#forget-stops-after-one-root-fails."""
    store, root, source, texts = _built(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    first = tmp_path / "a-blocked"
    first.mkdir()
    store.record_rescue_root(first)
    gone = {chunk_view_digest(text) for text in texts}
    assert first < root and gone <= set(_views(root))
    iterdir = Path.iterdir

    def entries(path: Path):
        if path == first:
            raise PermissionError("test root cannot be listed")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", entries)
    try:
        result = forget_memory(store, [source])
        assert result.chunks_removed > 0
        assert not (gone & set(_views(root))), "the earlier root failure interrupted erasure"
        assert "AtomicRescueArtifactError" in result.message, result.message
    finally:
        store.close()


def test_failed_view_cleanup_still_removes_the_overtaken_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """See red_proofs.toml#rescue-keeps-artifact-when-view-cleanup-fails."""
    root = tmp_path / "atomic"
    store, embedder = _certified(tmp_path)
    source = next(chunk.source for chunk in store.iter_chunks() if Path(chunk.source).name == "ops-log.md")
    publish = rescue_build.write_atomic_rescue_artifact

    def publish_then_delete(*args, **kwargs):
        manifest = publish(*args, **kwargs)
        assert store.delete_sources([source]) > 0
        return manifest

    def fail_view_cleanup(*_args):
        raise AtomicRescueArtifactError("test view checkpoint failed")

    monkeypatch.setattr(rescue_build, "write_atomic_rescue_artifact", publish_then_delete)
    monkeypatch.setattr(lite_atomic, "_erase_stale_views", fail_view_cleanup)
    try:
        with pytest.raises(AtomicRescueArtifactError, match="test view checkpoint failed"):
            ensure_rescue_artifact(store, embedder, env=_env(root))
        assert not _artifacts(root), "the overtaken artifact survived a view cleanup failure"
    finally:
        clear_atomic_rescue_artifact_cache()
        store.close()


def test_replacement_reports_unreached_rescue_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """See red_proofs.toml#replacement-hides-a-rescue-root-failure."""
    store, root, source, texts = _built(tmp_path)
    monkeypatch.setenv(ROOT_ENV, str(root))
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    store.record_rescue_root(blocked)
    gone = {chunk_view_digest(text) for text in texts}
    assert gone <= set(_views(root))
    is_dir = Path.is_dir

    def probe(path: Path) -> bool:
        if path == blocked:
            raise PermissionError("test rescue root probe was denied")
        return is_dir(path)

    monkeypatch.setattr(Path, "is_dir", probe)
    try:
        with caplog.at_level("WARNING", logger="recall.lite.atomic"):
            store.replace_sources([source], [], [])
        assert not (gone & set(_views(root))), "the usable rescue root kept replaced views"
        assert "could not reach" in caplog.text and str(blocked) in caplog.text, (
            "replacement did not report the unreachable rescue root"
        )
    finally:
        store.close()
