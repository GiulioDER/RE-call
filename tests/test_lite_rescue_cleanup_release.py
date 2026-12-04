"""Rescue cleanup retains concurrent and unattributed artifacts."""

import json
from pathlib import Path

from recall.atomic_rescue import AtomicRescueArtifactError
from recall.lite import LiteStore
from recall.lite.atomic import ROOT_ENV
from tests.test_lite_atomic_rescue import _certified, _env


def test_publication_and_cleanup_hold_the_same_file_mutex(tmp_path: Path, monkeypatch) -> None:
    """See red_proofs.toml#rescue-build-lite-publishes-under-another-mutex."""
    from recall.lite import atomic
    from recall.lite.writer_lock import _open, _try_lock, _unlock

    store, embedder = _certified(tmp_path)
    observed = []

    def held(folder):
        folder.mkdir(parents=True, exist_ok=True)
        with _open(folder / "publish.mutex") as handle:
            acquired = _try_lock(handle)
            if acquired:
                _unlock(handle)
            return not acquired

    from recall import rescue_build

    publish, cleanup = rescue_build.write_atomic_rescue_artifact, atomic._remove_others

    def published(directory, **kwargs):
        observed.append(held(directory.parent))
        return publish(directory, **kwargs)

    def cleaned(folder, **kwargs):
        observed.append(held(folder))
        return cleanup(folder, **kwargs)

    monkeypatch.setattr(rescue_build, "write_atomic_rescue_artifact", published)
    monkeypatch.setattr(atomic, "_remove_others", cleaned)
    try:
        atomic.ensure_rescue_artifact(store, embedder, env=_env(tmp_path / "atomic"))
    finally:
        store.close()
    assert observed == [True, True], "publication and cleanup did not share one exclusive file mutex"


def test_forget_preserves_a_legacy_artifact_without_proven_store_ownership(tmp_path: Path) -> None:
    root = tmp_path / "atomic"
    legacy = root / ("lite-" + "a" * 16 + ".cal_" + "b" * 64)
    legacy.mkdir(parents=True)
    (legacy / "views.json").write_text(json.dumps({"views": [{"source": "shared.md"}]}), encoding="utf-8")
    warning = ""
    with LiteStore(tmp_path / "memory.db", dim=4) as store:
        try:
            roots = store.atomic_rescue_roots({ROOT_ENV: str(root)}).usable
            store.erase_atomic_rescue(roots, [], ["shared.md"])
        except AtomicRescueArtifactError as exc:
            warning = str(exc)
    assert legacy.is_dir(), "an unattributed shared artifact was removed"
    assert "owner" in warning, "incomplete erasure did not report unknown ownership"


def test_forget_pruning_holds_the_publication_mutex(tmp_path: Path, monkeypatch) -> None:
    from recall.lite import atomic
    from recall.lite.writer_lock import _open, _try_lock, _unlock

    root = tmp_path / "atomic"
    observed = []
    remove = atomic.shutil.rmtree

    def removed(entry, **kwargs):
        with _open(entry.parent / "publish.mutex") as handle:
            acquired = _try_lock(handle)
            if acquired:
                _unlock(handle)
            observed.append(not acquired)
        return remove(entry, **kwargs)

    monkeypatch.setattr(atomic.shutil, "rmtree", removed)
    with LiteStore(tmp_path / "memory.db", dim=4) as store:
        old = atomic.manifest_path(root, store, "lite-" + "a" * 16, "cal_" + "b" * 64).parent
        old.mkdir(parents=True)
        store.erase_atomic_rescue(store.atomic_rescue_roots({ROOT_ENV: str(root)}).usable, [], [])
    assert not old.exists(), "the stale artifact was not pruned"
    assert observed == [True], "forget pruning raced an unlocked artifact publication"


def test_damaged_artifact_replacement_holds_the_publication_mutex(tmp_path: Path, monkeypatch) -> None:
    from recall.lite import atomic
    from recall.lite.writer_lock import _open, _try_lock, _unlock
    from tests.test_lite_atomic_rescue import _in_force

    store, embedder = _certified(tmp_path)
    root = tmp_path / "atomic"
    manifest = _in_force(store, root)
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    observed = []
    remove = atomic.shutil.rmtree

    def removed(entry, **kwargs):
        if entry == manifest.parent:
            with _open(entry.parent / "publish.mutex") as handle:
                acquired = _try_lock(handle)
                if acquired:
                    _unlock(handle)
                observed.append(not acquired)
        return remove(entry, **kwargs)

    monkeypatch.setattr(atomic.shutil, "rmtree", removed)
    try:
        result = atomic.ensure_rescue_artifact(store, embedder, env=_env(root))
        assert result is not None and result.manifest == manifest
    finally:
        store.close()
    assert observed == [True], "damaged-artifact cleanup could remove a concurrent published winner"


def test_builder_takes_store_lock_before_file_mutex(tmp_path: Path, monkeypatch) -> None:
    """See red_proofs.toml#lite-rescue-takes-the-file-mutex-first."""
    from threading import Thread

    from recall.lite import atomic, writer_lock

    store, embedder = _certified(tmp_path)
    mutex = writer_lock._mutex
    store_lock_was_free: list[bool] = []

    def probe_store_lock() -> None:
        acquired = store._lock.acquire(blocking=False)
        store_lock_was_free.append(acquired)
        if acquired:
            store._lock.release()

    def observed_mutex(folder, lane):
        if lane == "publish":
            contender = Thread(target=probe_store_lock)
            contender.start()
            contender.join()
        return mutex(folder, lane)

    monkeypatch.setattr(writer_lock, "_mutex", observed_mutex)
    try:
        report = atomic.ensure_rescue_artifact(store, embedder, env=_env(tmp_path / "atomic"))
        assert report is not None and report.manifest is not None
        assert store_lock_was_free == [False, False], "the file mutex was requested before the store lock"
    finally:
        store.close()


def test_legacy_report_scans_after_releasing_the_publication_mutex(tmp_path: Path, monkeypatch) -> None:
    """See red_proofs.toml#lite-legacy-report-under-publication-lock."""
    from recall.lite import atomic
    from recall.lite.writer_lock import _open, _try_lock, _unlock
    from tests.test_lite_atomic_rescue import _in_force

    store, embedder = _certified(tmp_path)
    root = tmp_path / "atomic"
    manifest = _in_force(store, root)
    (root / ("lite-" + "0" * 16 + ".cal_1")).mkdir(parents=True)
    observed = []
    iterdir = Path.iterdir

    def track_scan(path):
        if path == root:
            with _open(manifest.parent.parent / "publish.mutex") as handle:
                acquired = _try_lock(handle)
                if acquired:
                    _unlock(handle)
                observed.append(acquired)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", track_scan)
    try:
        report = atomic.ensure_rescue_artifact(store, embedder, env=_env(root))
        assert report is not None and report.manifest == manifest
        assert "1 artifact folder(s) from before per-store folders" in report.reason
        assert observed == [True], "the legacy report scanned while holding the publication mutex"
    finally:
        store.close()
