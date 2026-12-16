"""`recall.lite.refresh` and `recall lite refresh`: the lite store follows its memo folder.

- R1 an unchanged folder short-circuits: no lane is taken, nothing is indexed.
- R2 an added memo, and an edit that keeps the file's size, are each refreshed.
- R3 a deleted memo is pruned and counted.
- R4 a refresh already queued for the store makes this one `coalesced`, at once.
- R5 a held lane with `wait_s=0` gives `busy`, naming the holder.
- R6 a cold start (below the calibration floor) is `refreshed`, with the calibration's own reason.
- R7 `check` writes nothing and tells current from changed.
- R8 a failed refresh keeps the last success.
- R11 the CLI's exit codes: 0 refreshed or unchanged, 3 busy; `--check` 0 current, 1 changed.
- R12 a memo folder that contains the store does not refresh forever on the store's own files.
- R13 a missing memo folder is `failed`, takes no lane and prunes nothing; R13b the same when it
  disappears while the refresh queues.
- R14 a corrupt state file reads as empty: one refresh, then unchanged.

Red proof, 2026-10-12, on Linux: each mutation alone, the named test failing in its own assertion,
then restored and green (12 passed):
- M1 (R1) `refresh`: the unchanged short-circuit disabled (`False and not force`): "an unchanged refresh took the write lane"
- M2 (R2) `snapshot`: size only, no `st_mtime_ns`: the same-size edit came back `unchanged`
- M3 (R3) `_refresh_locked`: `report.deleted += 0`: deleted 0, not 1
- M4 (R4) `refresh`: `coalesce=False`: `Outcome.BUSY ... refresh waited 2.0s`, not coalesced
- M5 (R5) `refresh`: the busy holder dropped: `AssertionError: None`
- M6 (R6) `_refresh_locked`: a `missing` calibration reported as `failed`: `Outcome.FAILED`
- M7 (R7) `check`: writes the state file back: "check wrote something"
- M8 (R8) `_refresh_locked`: a failure recorded as the last success: "a failed refresh replaced the last success"
- M11 (R11) `lite_cmd`: `raise SystemExit(EXIT_BUSY)` made `pass`: exit 0, not 3
- M12 (R12) `recall.index._DEFAULT_INDEX_EXCLUDED_SUFFIXES` without `.json`: "the store's own files moved the snapshot"
- M13 (R13) `refresh`: the missing-folder check disabled: "a refresh of a missing folder took the write lane"
  (it survived the first R13, which only asserted the outcome; the in-lane check of R13b caught it).
  Superseded by the deferred pass (BUG-004): the check is now only under the lane, so R13 no longer
  asserts that no lane is taken, and M13b covers both tests.
- M13b (R13b) `_refresh_locked`: the in-lane missing-folder check disabled: outcome `refreshed` over 0 files
- M14 (R14) `read_state`: `ValueError` not caught: "raised JSONDecodeError"

Budget tests B1 to B5 (CCA SEC-002, 2026-10-13), each mutation alone on Linux, red in its own
assertion, then restored and green:
- MB1 (B1, B1b) the budget check under the lane off: outcome `refreshed` (B1b: over 4 files). An
  earlier version also refused before the lane; review BUG-001 removed it (a state write outside
  the lane can undo a concurrent success).
- MB2 (B2) `budget_refusal` made `>=`: a folder exactly at the budget was refused
- MB3 (B3) the snapshot counts 0 bytes: "3 file(s) checked", not refused
- MB4 (B4) the server refresher passes `budget=None`: "the server indexed a folder over its budget"
- MB5 (B5) the CLI warning dropped: no "warning:" on stderr
- MB6 (B6) the minimum of 1 not enforced: "a zero file budget was accepted"
- MB7 (B7) a malformed budget stops the refresh again (SystemExit): exit -1, no warning
- MB8 (B8) the budget line rendered only when over: "within it" missing from --check

Deferred pass (CCA run 20261013T090136Z, 2026-10-13), each mutation alone on Linux, red in its own
assertion, then restored:
- MD1 (D1, STAKES-003) `refresh_purpose` returns the one shared purpose: "coalesced into another
  folder's refresh"
- MD2 (D2, BUG-004) a busy refresh written again: "a busy refresh rewrote the state file outside the lane"
- MR4 (R4, BUG-004) a coalesced refresh written again: "a coalesced refresh, holding no lane, wrote the
  state file"
- MD3 (D3, PERF-005) the unchanged check hashes the corpus again: "the unchanged check loaded the
  whole corpus"
- MD3b (D3b, PERF-005) the counter not compared: a deleted source reads `unchanged`
- MD4 (D4, BUG-007) the racy mark off: the success recorded clean
- MD4b (D4b, BUG-007 as corrected at L5.5) the window without `abs`: a future-dated memo marks the
  success racy
- MD5 (D5, STAKES-005) setup without the context policy: "the first refresh after setup re-embedded 3 memo(s)"

PERF-003, finished after the deferred pass (2026-10-13), each mutation alone on Linux:
- MP1 (P1) the snapshot stats each file again: "the snapshot stats each memo 3 time(s), the walk 2"
- MP2 (P2) the walk pairs a file with the wrong stat: the size and mtime check fails
- MP2b (P2) the safe-default filter dropped from the shared walk: `notes.json` listed
- MR22 (R2-2, review BUG-002) every stat error read as "not a file": the unreadable memo dropped
- MR23 (R2-3, review BUG-003) the CLI passes no key root: names relative to the subfolder (`memo-007.md`)

Lite PERF-002 (2026-11-18), red on the test host against the pre-fix `refresh` (master 74bedfab4):
- MP3 (P3) a forced refresh snapshots before the lane too: "a forced refresh walked the folders 2 time(s)"
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import closing
from pathlib import Path

import pytest

import recall.index as index_module
import recall.lite.refresh as refresh_mod
from recall import index_fingerprint
from recall.cli import main as cli_main
from recall.lite import LiteStore
from recall.lite.refresh import Outcome, check, read_state, refresh, state_path
from recall.lite.writer_lock import lite_lane_status
from recall.rule_scope import RULE_SCOPE_KEY
from tests.test_lite_calibration import DIM, ContentWordEmbedder, _write_memos
from tests.test_lite_writer_lock import _at, _spawn, _wait_for


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    _write_memos(tmp_path / "memory", 3)
    return tmp_path


@pytest.fixture
def store(project: Path) -> Iterator[LiteStore]:
    with LiteStore(project / ".recall" / "memory.db", dim=DIM) as opened:
        yield opened


def _run(store: LiteStore, project: Path, **kwargs: object) -> refresh_mod.RefreshReport:
    return refresh(store, [project / "memory"], ContentWordEmbedder(), **kwargs)  # type: ignore[arg-type]


def _holder(db: Path, tmp_path: Path, tag: str = "holder", purpose: str = "index") -> tuple[subprocess.Popen[bytes], Path]:
    """Another process holding the write lane until the returned release file exists."""
    log, release = tmp_path / f"{tag}.log", tmp_path / f"{tag}.release"
    proc = _spawn(db, log, tag, purpose=purpose, hold_s=60, release=release)
    _wait_for(lambda: _at(log, tag, "acquired") is not None)
    return proc, release


def _files(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_an_unchanged_folder_takes_no_lane(store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1."""
    first = _run(store, project)
    assert first.outcome is Outcome.REFRESHED, first.reason
    chunks = store.count()

    def no_lane(*args: object, **kwargs: object) -> None:
        raise AssertionError("an unchanged refresh took the write lane")

    monkeypatch.setattr(refresh_mod, "lite_lane", no_lane)
    second = _run(store, project)
    assert second.outcome is Outcome.UNCHANGED, f"{second.outcome}: {second.reason}"
    assert store.count() == chunks


def test_an_unchanged_folder_resolves_rescue_root_once(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-refresh-resolves-rescue-root-once"""
    from recall.lite import atomic

    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    monkeypatch.delenv("RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", raising=False)
    assert _run(store, project).outcome is Outcome.REFRESHED
    resolve_root = atomic.configured_root
    calls = 0

    def track_root(tenant: str, env: Mapping[str, str] | None = None) -> Path | None:
        nonlocal calls
        calls += 1
        return resolve_root(tenant, env)

    monkeypatch.setattr(atomic, "configured_root", track_root)

    assert _run(store, project).outcome is Outcome.UNCHANGED
    assert calls == 1, f"unchanged refresh resolved the rescue root {calls} times"


def test_lite_refresh_reindexes_when_the_embedding_fingerprint_changes(store: LiteStore, project: Path) -> None:
    """red_proofs.toml#lite-refresh-embedding-fingerprint"""
    root = project / "memory"
    indexed = ContentWordEmbedder(observed_artifact="local-build-1")
    updated = ContentWordEmbedder(observed_artifact="local-build-2")
    assert refresh(store, [root], indexed, rescue_env={}).outcome is Outcome.REFRESHED
    assert refresh(store, [root], indexed, rescue_env={}).outcome is Outcome.UNCHANGED
    switched = refresh(store, [root], updated, rescue_env={})
    assert (switched.outcome, switched.indexed_files) == (Outcome.REFRESHED, 3), switched.to_dict()
    assert refresh(store, [root], updated, rescue_env={}).outcome is Outcome.UNCHANGED

def test_an_added_memo_and_a_same_size_edit_are_refreshed(store: LiteStore, project: Path) -> None:
    """R2."""
    _run(store, project)
    _write_memos(project / "memory", 1, start=3)
    added = _run(store, project)
    assert (added.outcome, added.indexed_files) == (Outcome.REFRESHED, 1), added.to_dict()
    assert any("memo-003.md" in c.source for c in store.iter_chunks())

    memo = project / "memory" / "memo-000.md"
    text = memo.read_text(encoding="utf-8")
    edited = text.replace("spring", "autumn")  # same length: only the mtime can tell
    assert len(edited) == len(text) and edited != text
    before = memo.stat().st_mtime_ns
    memo.write_text(edited, encoding="utf-8")
    os.utime(memo, ns=(before + 1_000_000, before + 1_000_000))
    after = _run(store, project)
    assert (after.outcome, after.indexed_files) == (Outcome.REFRESHED, 1), after.to_dict()


def test_a_deleted_memo_is_pruned(store: LiteStore, project: Path) -> None:
    """R3."""
    _run(store, project)
    (project / "memory" / "memo-001.md").unlink()
    report = _run(store, project)
    assert (report.outcome, report.deleted) == (Outcome.REFRESHED, 1), report.to_dict()
    assert not any("memo-001.md" in c.source for c in store.iter_chunks())


def test_a_queued_refresh_coalesces_this_one(store: LiteStore, project: Path, tmp_path: Path) -> None:
    """R4: a real holder, a real queued refresh of the SAME folder in another process, then this one.

    Changed by the deferred pass: the lane purpose names the folders (STAKES-003), and a coalesced
    refresh writes nothing, because it holds no lane (BUG-004).
    """
    db = Path(store.path)
    purpose = refresh_mod._refresh_queue_purpose([project / "memory"], ContentWordEmbedder(), True, None, None)
    holder, release = _holder(db, tmp_path)
    queued = _spawn(db, tmp_path / "q.log", "queued", purpose=purpose, wait_s=60)
    try:
        _wait_for(lambda: any(w.get("purpose") == purpose for w in lite_lane_status(db).waiters))
        started = time.monotonic()
        report = _run(store, project, wait_s=2.0)
        assert report.outcome is Outcome.COALESCED, f"{report.outcome}: {report.reason}"
        assert time.monotonic() - started < 1.5, "a coalesced refresh waited for the lane"
        assert read_state(db) == {}, "a coalesced refresh, holding no lane, wrote the state file"
    finally:
        release.touch()
        holder.wait(30)
        queued.wait(30)


def test_a_held_lane_gives_busy_and_names_the_holder(store: LiteStore, project: Path, tmp_path: Path) -> None:
    """R5."""
    holder, release = _holder(Path(store.path), tmp_path)
    try:
        report = _run(store, project, wait_s=0)
    finally:
        release.touch()
        holder.wait(30)
    assert report.outcome is Outcome.BUSY, f"{report.outcome}: {report.reason}"
    assert report.holder is not None and report.holder.get("purpose") == "index", report.holder


def test_a_cold_start_is_refreshed_with_the_calibration_reason(store: LiteStore, project: Path) -> None:
    """R6: three memos are below the calibration floor."""
    report = _run(store, project)
    assert report.outcome is Outcome.REFRESHED, f"{report.outcome}: {report.reason}"
    assert report.calibration == "missing"
    assert report.calibration_reason.startswith("Trusted answers turn on once memory holds enough text"), report.calibration_reason
    assert report.calibration_reason in report.render()
    assert read_state(store.path)["last"]["calibration_reason"] == report.calibration_reason


def test_check_writes_nothing_and_tells_current_from_changed(store: LiteStore, project: Path) -> None:
    """R7."""
    db, roots = Path(store.path), [project / "memory"]
    _run(store, project)
    before = _files(project)
    current = check(db, roots)
    assert _files(project) == before, "check wrote something"
    assert current.current, current.render()
    _write_memos(project / "memory", 1, start=3)
    before = _files(project)
    changed = check(db, roots)
    assert _files(project) == before, "check wrote something"
    assert not changed.current, changed.render()
    assert "changed since the last refresh" in changed.render()
    assert "Trusted answers turn on" in changed.render(), "the cold start reason was not reported"


def test_a_failure_keeps_the_last_success(store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R8."""
    _run(store, project)
    success = read_state(store.path)["last_success"]
    _write_memos(project / "memory", 1, start=3)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the embedder is down")

    monkeypatch.setattr("recall.index.Indexer.index_path", broken)
    report = _run(store, project)
    assert report.outcome is Outcome.FAILED and "the embedder is down" in report.reason
    state = read_state(store.path)
    assert state["last"]["outcome"] == "failed"
    assert state["last_success"] == success, "a failed refresh replaced the last success"


def test_the_cli_exit_codes(project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """R11, with the hashing embedder the CLI can resolve by name."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    base = ["lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing"]

    def code(*extra: str) -> int:
        try:
            cli_main([*base, *extra])
        except SystemExit as exc:
            return int(exc.code or 0) if not isinstance(exc.code, str) else -1
        return 0

    assert code() == 0, capsys.readouterr()
    assert code() == 0 and "unchanged" in capsys.readouterr().out
    assert code("--check") == 0
    _write_memos(project / "memory", 1, start=3)
    assert code("--check") == 1
    holder, release = _holder(db, tmp_path)
    try:
        assert code("--wait", "0") == 3, capsys.readouterr()
    finally:
        release.touch()
        holder.wait(30)


def test_a_folder_holding_the_store_does_not_refresh_forever(project: Path) -> None:
    """R12: the store, its WAL, its lanes and the state file all live inside the memo folder."""
    root = project / "memory"
    with LiteStore(root / "memory.db", dim=DIM) as inside:
        first = refresh(inside, [root], ContentWordEmbedder())  # type: ignore[arg-type]
        assert first.outcome is Outcome.REFRESHED, first.reason
        assert state_path(inside.path).exists()
        second = refresh(inside, [root], ContentWordEmbedder())  # type: ignore[arg-type]
        assert second.outcome is Outcome.UNCHANGED, f"the store's own files moved the snapshot: {second.to_dict()}"


def test_a_missing_folder_fails_and_prunes_nothing(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R13. Changed by the deferred pass (BUG-004): refused under the lane, where it is recorded."""
    _run(store, project)
    chunks = store.count()
    (project / "memory").rename(project / "memory-moved")
    report = _run(store, project)
    assert report.outcome is Outcome.FAILED and "memory folder not found" in report.reason, report.to_dict()
    assert store.count() == chunks
    assert read_state(store.path)["last"]["outcome"] == "failed"


def test_a_corrupt_state_file_costs_one_refresh(store: LiteStore, project: Path) -> None:
    """R14."""
    _run(store, project)
    state_path(store.path).write_text("{not json", encoding="utf-8")
    try:
        outcome: object = _run(store, project).outcome
    except ValueError as exc:  # asserted below, so a crash on the file reads as this test's failure
        outcome = f"raised {type(exc).__name__}: {exc}"
    assert outcome is Outcome.REFRESHED, outcome
    assert _run(store, project).outcome is Outcome.UNCHANGED
    assert json.loads(state_path(store.path).read_text(encoding="utf-8"))["schema"] == 1


def test_a_folder_gone_while_queued_fails_and_prunes_nothing(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R13b: the folder is there for the first snapshot and gone by the one taken inside the lane."""
    _run(store, project)
    chunks = store.count()
    _write_memos(project / "memory", 1, start=3)  # so the first snapshot sees a change
    real = refresh_mod.snapshot
    calls: list[int] = []

    def moving(roots: object) -> refresh_mod.Snapshot:
        calls.append(1)
        if len(calls) == 2:
            (project / "memory").rename(project / "memory-moved")
        return real(roots)  # type: ignore[arg-type]

    monkeypatch.setattr(refresh_mod, "snapshot", moving)
    report = _run(store, project)
    assert report.outcome is Outcome.FAILED and "memory folder not found" in report.reason, report.to_dict()
    assert store.count() == chunks


def test_a_symlinked_memo_keeps_the_key_every_indexer_uses(store: LiteStore, project: Path) -> None:
    """F4 (CCA BUG-001): a memo that is a symlink is refreshed under the link's own path."""
    root = project / "memory"
    # Inside the root (confinement keeps it) but in a hidden folder the walk skips, so the link is
    # the only spelling the walk produces.
    (root / ".attic").mkdir()
    target = root / ".attic" / "elsewhere.md"
    target.write_text("# Boiler\n\nThe boiler is drained every winter by the north crew.\n", encoding="utf-8")
    link = root / "boiler.md"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this filesystem cannot create a symlink")
    _run(store, project)
    target.write_text("# Boiler\n\nThe boiler is now drained every autumn by the south crew.\n", encoding="utf-8")
    _run(store, project)
    texts = {c.source: c.text for c in store.iter_chunks() if Path(c.source).name in {"boiler.md", "elsewhere.md"}}
    assert set(map(lambda s: Path(s).name, texts)) == {"boiler.md"}, f"rows keyed by the link's target: {sorted(texts)}"
    assert all("autumn" in t for t in texts.values()), f"the link's rows were not refreshed: {texts}"


def test_a_failure_while_counting_is_still_recorded(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5 (CCA BUG-002): the store failing again inside the failure handler does not lose FAILED."""

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database disk image is malformed")

    monkeypatch.setattr("recall.index.Indexer.index_path", broken)
    monkeypatch.setattr(LiteStore, "count", broken)
    try:
        outcome: object = _run(store, project).outcome
    except RuntimeError as exc:  # asserted below, so a raise reads as this test's failure
        outcome = f"raised {exc}"
    assert outcome is Outcome.FAILED, outcome
    assert read_state(store.path)["last"]["outcome"] == "failed"


def test_a_locked_state_file_does_not_lose_a_refresh(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 (CCA BUG-003): a replace refused twice (a reader holding the file on Windows) is retried."""
    real = refresh_mod.atomic_write_bytes
    refusals: list[int] = []

    def flaky(path: Path, data: bytes) -> None:
        if len(refusals) < 2:
            refusals.append(1)
            raise PermissionError(13, "The process cannot access the file")
        real(path, data)

    monkeypatch.setattr(refresh_mod, "atomic_write_bytes", flaky)
    try:
        outcome: object = _run(store, project).outcome
    except PermissionError as exc:  # asserted below
        outcome = f"raised {exc}"
    assert outcome is Outcome.REFRESHED, outcome
    assert read_state(store.path).get("last_success"), "the success was not recorded after the retries"


def _cli(*argv: str) -> int:
    try:
        cli_main(list(argv))
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else -1
    return 0


def test_allow_prune_clears_a_tripped_guard(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """F7 (CCA STAKES-002): a deletion the guard refuses names the flag, and the flag accepts it."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    _write_memos(project / "memory", 4, start=3)  # 7 memos: the guard needs at least 5 sources
    base = ["lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing"]
    assert _cli(*base) == 0, capsys.readouterr()
    for i in range(5):
        (project / "memory" / f"memo-{i:03d}.md").unlink()
    assert _cli(*base) == 1
    assert "recall lite refresh --allow-prune" in capsys.readouterr().out
    assert _cli(*base, "--allow-prune") == 0, capsys.readouterr()
    assert read_state(db)["last"]["deleted"] == 5


def test_the_cli_follows_the_folder_the_store_was_refreshed_from(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """F8 (CCA ENV-002): with no --memory and no RECALL_INDEX_ROOT, the recorded folder is used."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    assert _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing") == 0
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.delenv("RECALL_INDEX_ROOT", raising=False)
    capsys.readouterr()
    assert _cli("lite", "refresh", "--store", str(db), "--embedder", "hashing") == 0, capsys.readouterr()
    assert "unchanged" in capsys.readouterr().out


def _policy_file(tmp_path: Path, prefix: str) -> Path:
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps({"rules": [{"prefix": prefix, "principals": [], "purposes": ["retrieval"], "redactions": []}]}),
        encoding="utf-8",
    )
    return path


def test_the_cli_refresh_decides_the_policy_as_the_server_does(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """F9 (CCA FIX-001, architect REVISE): under a policy whose rule allows the usual `retrieval`
    purpose, a CLI refresh indexes the allowed memo. Red against the first FIX-001, whose CLI used
    `recall index`'s context (purpose `indexing`) and so denied every memo."""
    _write_memos(project / "memory" / "notes", 1)
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_policy_file(tmp_path, "notes")))
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    assert _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing") == 0, capsys.readouterr()
    last = read_state(db)["last"]
    assert last.get("denied", 0) == 3, f"the three memos outside `notes` must be denied: {last}"
    with LiteStore(db, dim=64) as opened:
        sources = {c.source for c in opened.iter_chunks()}
    assert sources and all("notes" in Path(s).parts for s in sources), f"not the allowed memo alone: {sorted(sources)}"


def test_a_refresh_the_policy_denies_entirely_is_a_failure(
    store: LiteStore, project: Path, tmp_path: Path
) -> None:
    """F10 (CCA FIX-001, architect REVISE): nothing indexed is never a success that consumes changes."""
    from recall.lite.refresh import refresh_access_context
    from recall.security_policy import load_source_policy

    policy = load_source_policy({"RECALL_SOURCE_POLICY_FILE": str(_policy_file(tmp_path, "nowhere"))})
    report = _run(store, project, security_policy=policy, security_context=refresh_access_context(store.tenant))
    assert report.outcome is Outcome.FAILED, f"{report.outcome}: {report.reason}"
    assert "denies all 3" in report.reason, report.reason
    assert read_state(store.path).get("last_success") is None


def test_an_over_budget_folder_is_refused_and_nothing_is_indexed(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 (CCA SEC-002): three memos against a two-file budget: FAILED, no row written.

    Refused under the lane, not before it, so the refusal is written safely (review BUG-001).
    """
    from recall.index_budget import IndexBudget

    report = _run(store, project, budget=IndexBudget(max_files=2))
    assert report.outcome is Outcome.FAILED, f"{report.outcome}: {report.reason}"
    assert "RECALL_INDEX_MAX_FILES" in report.reason and "3 candidate file(s) > limit 2" in report.reason, report.reason
    assert store.count() == 0, "an over-budget folder was indexed"
    assert read_state(store.path).get("last_success") is None


def test_a_folder_exactly_at_the_budget_is_refreshed(store: LiteStore, project: Path) -> None:
    """B2 (CCA SEC-002): the limit is inclusive, as `recall_index`'s is."""
    from recall.index_budget import IndexBudget

    report = _run(store, project, budget=IndexBudget(max_files=3))
    assert report.outcome is Outcome.REFRESHED, f"{report.outcome}: {report.reason}"


def test_the_byte_budget_counts_the_folder(store: LiteStore, project: Path) -> None:
    """B3 (CCA SEC-002): the bytes the snapshot stats are what the byte budget sees."""
    from recall.index_budget import IndexBudget

    report = _run(store, project, budget=IndexBudget(max_bytes=10))
    assert report.outcome is Outcome.FAILED and "RECALL_INDEX_MAX_BYTES" in report.reason, report.reason
    assert store.count() == 0


def test_the_server_refresh_takes_the_budget_from_its_environment(store: LiteStore, project: Path) -> None:
    """B4 (CCA SEC-002): `from_env` reads RECALL_INDEX_MAX_FILES, so an unattended refresh is bounded."""
    from recall_mcp.lite_refresh import LiteAutoRefresher

    refresher = LiteAutoRefresher.from_env(
        store, ContentWordEmbedder(), {"RECALL_INDEX_ROOT": str(project / "memory"), "RECALL_INDEX_MAX_FILES": "2"}  # type: ignore[arg-type]
    )
    assert refresher is not None
    refresher.start()
    refresher._kick()[0].join(30)
    assert store.count() == 0, "the server indexed a folder over its budget"
    assert "RECALL_INDEX_MAX_FILES" in read_state(store.path)["last"]["reason"]


def test_a_person_may_refresh_past_the_budget_with_a_warning(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B5 (CCA SEC-002): the CLI indexes an over-budget folder, warns on stderr, and --check says so."""
    monkeypatch.setenv("RECALL_INDEX_MAX_FILES", "2")
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    base = ["lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing"]
    assert _cli(*base) == 0
    captured = capsys.readouterr()
    assert "warning:" in captured.err and "RECALL_INDEX_MAX_FILES" in captured.err, captured.err
    assert read_state(db)["last"]["outcome"] == "refreshed"
    _cli(*base, "--check")
    assert "budget       the memory folder" in capsys.readouterr().out


def test_a_folder_grown_past_the_budget_while_queued_is_refused(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1b (CCA SEC-002): within budget at the first snapshot, over it inside the lane: refused."""
    from recall.index_budget import IndexBudget

    real = refresh_mod.snapshot
    calls: list[int] = []

    def growing(roots: object) -> refresh_mod.Snapshot:
        calls.append(1)
        if len(calls) == 2:
            _write_memos(project / "memory", 1, start=3)
        return real(roots)  # type: ignore[arg-type]

    monkeypatch.setattr(refresh_mod, "snapshot", growing)
    report = _run(store, project, budget=IndexBudget(max_files=3))
    assert report.outcome is Outcome.FAILED and "4 candidate file(s) > limit 3" in report.reason, report.to_dict()
    assert store.count() == 0


def test_a_budget_below_one_is_refused() -> None:
    """B6 (review BUG-004): as the server's settings refuse it, so does the budget."""
    from recall.index_budget import budget_from_env

    try:
        budget_from_env({"RECALL_INDEX_MAX_FILES": "0"})
        raised = ""
    except ValueError as exc:
        raised = str(exc)
    assert "at least 1" in raised, f"a zero file budget was accepted: {raised!r}"


def test_a_malformed_budget_never_stops_a_persons_refresh(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B7 (review BUG-005): the manual refresh warns about the setting and refreshes anyway."""
    monkeypatch.setenv("RECALL_INDEX_MAX_FILES", "lots")
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    code = _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing")
    captured = capsys.readouterr()
    assert code == 0 and "RECALL_INDEX_MAX_FILES" in captured.err, (code, captured.err)


def test_check_shows_the_budget_when_within_it(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """B8 (review BUG-005): --check always states the limits, not only when over them."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--check")
    assert "budget       within it: 3 of 2000 file(s)" in capsys.readouterr().out



def test_a_refresh_of_other_folders_does_not_coalesce_this_one(
    store: LiteStore, project: Path, tmp_path: Path
) -> None:
    """D1 (deferred STAKES-003): a queued refresh of another folder is not one that sees these changes."""
    from recall.lite.refresh import refresh_purpose

    db = Path(store.path)
    other = tmp_path / "other"
    other.mkdir()
    purpose = refresh_purpose([other])
    holder, release = _holder(db, tmp_path)
    queued = _spawn(db, tmp_path / "q.log", "queued", purpose=purpose, wait_s=60)
    try:
        _wait_for(lambda: any(w.get("purpose") == purpose for w in lite_lane_status(db).waiters))
        report = _run(store, project, wait_s=0.5)
        assert report.outcome is Outcome.BUSY, f"coalesced into another folder's refresh: {report.outcome}"
    finally:
        release.touch()
        holder.wait(30)
        queued.wait(30)


def test_a_busy_refresh_writes_nothing(store: LiteStore, project: Path, tmp_path: Path) -> None:
    """D2 (deferred BUG-004): outside the lane, a busy refresh leaves the state file alone."""
    _run(store, project)
    before = read_state(store.path)
    _write_memos(project / "memory", 1, start=3)
    holder, release = _holder(Path(store.path), tmp_path)
    try:
        report = _run(store, project, wait_s=0)
    finally:
        release.touch()
        holder.wait(30)
    assert report.outcome is Outcome.BUSY
    assert read_state(store.path) == before, "a busy refresh rewrote the state file outside the lane"


def test_the_unchanged_check_does_not_load_the_corpus(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3 (deferred PERF-005): an unchanged folder is told from the store's counter, not its contents."""
    _run(store, project)

    def heavy(self: object) -> str:
        raise AssertionError("the unchanged check loaded the whole corpus")

    monkeypatch.setattr(LiteStore, "lite_generation_id", heavy)
    assert _run(store, project).outcome is Outcome.UNCHANGED


def test_a_write_through_another_path_is_not_missed(store: LiteStore, project: Path) -> None:
    """D3b (deferred PERF-005): the counter still catches a write the folder does not show."""
    _run(store, project)
    store.delete_sources([next(iter(store.iter_chunks())).source])
    assert _run(store, project).outcome is Outcome.REFRESHED


def test_a_fresh_whole_second_mtime_is_never_recorded_clean(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4 (deferred BUG-007): a coarse mtime written just now leaves the success re-checkable.

    The window is widened to a minute here, so a slow runner cannot age the mtime out of it
    between `os.utime` and the snapshot (architect advisory 2).
    """
    monkeypatch.setattr(refresh_mod, "_RACY_WINDOW_NS", 60_000_000_000)
    memo = project / "memory" / "memo-000.md"
    whole = (time.time_ns() // 1_000_000_000) * 1_000_000_000
    os.utime(memo, ns=(whole, whole))
    first = _run(store, project)
    assert first.outcome is Outcome.REFRESHED
    assert read_state(store.path)["last_success"]["fingerprint"].endswith(":racy")
    assert _run(store, project).outcome is not Outcome.UNCHANGED, "a racily clean snapshot was trusted"


def test_setup_and_refresh_index_alike(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D5 (deferred STAKES-005): after `recall setup --lite`, the first refresh re-embeds nothing."""
    import recall.context as context
    from recall.context import ContextPolicy
    from recall.lite.setup import run_lite_setup

    monkeypatch.setattr(context, "context_policy_for_profile", lambda profile: ContextPolicy(mode="document"))
    report = run_lite_setup(
        project_root=project, memory=project / "memory", embedder=ContentWordEmbedder(),  # type: ignore[arg-type]
        embedder_name="test", register=False,
    )
    with LiteStore(report.store, dim=DIM) as opened:
        again = refresh(opened, [project / "memory"], ContentWordEmbedder())  # type: ignore[arg-type]
    assert again.indexed_files == 0, f"the first refresh after setup re-embedded {again.indexed_files} memo(s)"


def test_setup_persists_the_proposal_switch_in_client_registration(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-setup-omits-proposal-switch"""
    from recall.embedding_core import HashingEmbedder
    from recall.lite.setup import SERVER_NAME, run_lite_setup
    from recall.wizard import wiring

    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    hook_env: dict[str, str] = {}

    def install_client_extras(
        _blocks: tuple[wiring.ServerBlock, ...], *, hook_block: wiring.ServerBlock, **_kwargs: object,
    ) -> tuple[tuple[str, str], ...]:
        hook_env.update(hook_block.env)
        return ()

    monkeypatch.setattr(wiring, "install_client_extras", install_client_extras)
    config = project / "claude.json"
    config.write_text('{"projects": {}}', encoding="utf-8")
    run_lite_setup(
        project_root=project, memory=project / "memory", embedder=HashingEmbedder(),
        embedder_name="hashing", config_path=config,
    )

    projects = json.loads(config.read_text(encoding="utf-8"))["projects"]
    registered, = projects.values()
    server_env = registered["mcpServers"][SERVER_NAME]["env"]
    assert server_env.get("RECALL_SUPERSESSION_PROPOSALS") == "off"
    assert hook_env.get("RECALL_SUPERSESSION_PROPOSALS") == "off"


def test_setup_reads_refresh_state_only_when_recording_the_result(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-setup-skips-preflight-state-read"""
    from recall.embedding_core import HashingEmbedder
    from recall.lite.setup import run_lite_setup

    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    reads = 0

    def track_read(db: str | Path) -> dict[str, object]:
        nonlocal reads
        reads += 1
        return read_state(db)

    monkeypatch.setattr(refresh_mod, "read_state", track_read)
    report = run_lite_setup(
        project_root=project, memory=project / "memory", embedder=HashingEmbedder(),
        embedder_name="hashing", register=False,
    )

    assert "last_success" in read_state(report.store)
    assert reads == 1, f"setup read the refresh state {reads} times"


def _setup_with_model_name(project: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    """A store built by setup from the spec `content-words`, whose embedder's own `name` (what the
    store records as `embedder_model`) is a model name no resolver accepts, as fastembed's
    `BAAI/bge-small-en-v1.5` is. The returned list collects every name refresh asks to resolve."""
    import sqlite3

    import recall.embeddings as embeddings
    from recall.lite.setup import run_lite_setup

    monkeypatch.delenv("RECALL_EMBEDDER", raising=False)
    embedder = ContentWordEmbedder(name="org/model-name")
    report = run_lite_setup(
        project_root=project, memory=project / "memory", embedder=embedder,  # type: ignore[arg-type]
        embedder_name="content-words", register=False,
    )
    # The store writes `embedder_model` only when it saves a calibration, and three memos do not
    # calibrate. Record it as a calibrated setup does (the CI run certified and recorded it), or
    # refresh never reaches the resolver and neither test observes anything.
    conn = sqlite3.connect(report.store)
    with conn:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('embedder_model', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (embedder.name,),
        )
    conn.close()
    asked: list[str] = []

    def resolve(name: str) -> ContentWordEmbedder:
        asked.append(name)
        if name not in ("content-words", "typed-words"):
            raise ValueError(f"unknown embedder: {name!r}")
        return embedder

    # Refresh builds through the shared CLI helper (CODE-029), which binds the name at import.
    # Import it BEFORE patching `embeddings`: a first import inside the patch binds the fake, so
    # monkeypatch records the fake as the original and teardown leaves it in `_shared` for every
    # later test in the worker (`unknown embedder: 'hashing'` in an unrelated lite CLI test).
    from recall.cli_commands import _shared

    monkeypatch.setattr(embeddings, "resolve_embedder", resolve)
    monkeypatch.setattr(_shared, "resolve_embedder", resolve)
    return report.store, asked


def test_refresh_after_setup_needs_no_embedder_flag(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The documented `recall lite refresh --store --memory`, after a default setup, resolves the
    embedder setup used. It crashed on every OS in CI (PR 1169) with `unknown embedder:
    'BAAI/bge-small-en-v1.5'`, because refresh fell back to the recorded model name.

    Red proof, 2026-11-04 on the remote test host: with `store.record_embedder_spec(embedder_name)` removed from
    `recall.lite.setup.run_lite_setup`, this failed at the `asked` assertion with
    `['org/model-name'] == ['content-words']`; restored, it passed. (A first version of the fixture
    did not record `embedder_model`, and the same mutation then failed with `[]`: refresh never
    reached the resolver. The fixture records it now.) End to end, the first-run-lite job of
    PR 1169 failed on all three OSes at this refresh before the fix."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    try:
        code = _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"))
    except ValueError as exc:
        code = -2
        print(exc)
    assert asked == ["content-words"], f"refresh resolved {asked}, not the spec setup used"
    assert code == 0, capsys.readouterr()


@pytest.mark.parametrize("before", [True, False], ids=["recall --embedder X lite refresh", "lite refresh --embedder X"])
def test_a_typed_embedder_flag_wins_in_either_position(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], before: bool
) -> None:
    """`recall --embedder X lite refresh`, the form LITE.md uses for setup, used to lose X: the
    subcommand's own `--embedder` default of None overwrote the global value, so refresh fell back
    to the recorded spec. A typed flag must win in either position. (That an UNtyped flag does
    not override the recorded spec is test_refresh_after_setup_needs_no_embedder_flag.)

    Red proof, 2026-11-04 on the remote test host: with refresh's option back to `default=None` in
    `recall.cli_commands.lite_cmd.register`, the flag-first case failed at the `asked` assertion
    with `['content-words'] == ['typed-words']`. With `_cmd_refresh` reading `args.embedder` whether
    or not it was typed, test_refresh_after_setup_needs_no_embedder_flag failed with
    `['fastembed'] == ['content-words']`. Restored, all passed."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    rest = ["--store", str(db), "--memory", str(project / "memory")]
    argv = (["--embedder", "typed-words", "lite", "refresh", *rest] if before
            else ["lite", "refresh", "--embedder", "typed-words", *rest])
    code = _cli(*argv)
    assert asked == ["typed-words"], f"refresh resolved {asked}, not the typed --embedder"
    assert code == 0, capsys.readouterr()


def test_refresh_of_a_store_without_a_recorded_spec_asks_instead_of_crashing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A store set up before the spec was recorded holds only the model name. Refresh must say
    which flag to pass, not raise the resolver's ValueError as a traceback.

    Red proof, 2026-11-04 on the remote test host: with the `try`/`except ValueError` around `resolve_embedder`
    removed from `recall.cli_commands.lite_cmd._cmd_refresh`, this failed at `pytest.fail` with
    "unknown embedder: 'org/model-name'"; restored, it passed.

    Red proof, 2026-11-06 on the remote test host, after refresh moved to the shared helper (CCA
    CODE-029, DOC-001): the old checks passed even with the re-wording branch deleted, because the
    helper's own message also exits with a string. With the re-wording condition in `_cmd_refresh`
    mutated to `if False:`, the message assertion below failed with the helper's "unknown embedder"
    text; restored, the file passed (47 tests)."""
    import sqlite3

    db, asked = _setup_with_model_name(project, monkeypatch)
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("DELETE FROM meta WHERE key = 'embedder_spec'")
    conn.close()
    try:
        with pytest.raises(SystemExit) as stopped:
            cli_main(["lite", "refresh", "--store", str(db), "--memory", str(project / "memory")])
    except ValueError as exc:
        pytest.fail(f"refresh raised the resolver's error instead of asking: {exc}")
    assert asked == ["org/model-name"], f"refresh never tried the recorded model name: {asked}"
    message = stopped.value.code
    assert isinstance(message, str), f"refresh did not stop with a message: {message!r}"
    assert "names no embedder" in message and "--embedder" in message, message


def test_refresh_builds_its_embedder_through_the_shared_cli_helper(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CODE-029 (second CCA hunt of the first-run code, PR 1211). Invariant: `recall lite refresh`
    builds its embedder with `recall.cli_commands._shared._make_embedder`, so a change to how every
    other command translates an unusable embedder reaches refresh too. Failure caught: refresh
    kept a copy of that translation, which had already drifted once. Target:
    `recall.cli_commands.lite_cmd._cmd_refresh`.

    Red proof on the remote test host: against the pre-fix `lite_cmd`, which resolved the embedder
    itself, the shared helper's stand-in is never called and the assertion fails."""
    from recall.cli_commands import _shared

    db, _asked = _setup_with_model_name(project, monkeypatch)
    used: list[str] = []
    real = _shared._make_embedder

    def shared(name: str) -> object:
        used.append(name)
        return real(name)

    monkeypatch.setattr(_shared, "_make_embedder", shared)
    code = _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"))
    assert used == ["content-words"], f"refresh did not use the shared helper: {used}"
    assert code == 0


def test_check_is_current_straight_after_setup(project: Path) -> None:
    """`recall lite refresh --check` straight after `recall setup --lite` said "never refreshed"
    and exited 1: setup indexed through its own copy of the pipeline and wrote no refresh state.
    Setup now indexes through the refresh itself, so the folder it just indexed is current.

    Red proof, 2026-11-04 on the remote test host: against `recall/lite/setup.py` as it was before
    this change, this failed at the `current` assertion with "memos  never refreshed"; with the
    change, it passed."""
    from recall.lite.setup import run_lite_setup

    report = run_lite_setup(
        project_root=project, memory=project / "memory", embedder=ContentWordEmbedder(),  # type: ignore[arg-type]
        embedder_name="content-words", register=False,
    )
    status = check(report.store, [project / "memory"])
    assert status.current, f"not current straight after setup:\n{status.render()}"


def test_setup_applies_the_source_policy(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup's copy of the pipeline passed no source policy, so it stored memos the operator's
    policy denies, which every later refresh refuses (CCA SEC-001 for the refresh). Only the memo
    under `notes` is allowed here.

    Red proof, 2026-11-04 on the remote test host: against `recall/lite/setup.py` before this
    change, and against this change with `security_policy=None` passed to `_refresh_locked`, this
    failed at the `sources` assertion, listing all four memos; with the change, it passed."""
    from recall.lite.setup import run_lite_setup

    _write_memos(project / "memory" / "notes", 1)
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_policy_file(tmp_path, "notes")))
    report = run_lite_setup(
        project_root=project, memory=project / "memory", embedder=ContentWordEmbedder(),  # type: ignore[arg-type]
        embedder_name="content-words", register=False,
    )
    with LiteStore(report.store, dim=DIM) as opened:
        sources = {c.source for c in opened.iter_chunks()}
    assert sources and all("notes" in Path(s).parts for s in sources), f"setup stored denied memos: {sorted(sources)}"


def test_a_future_dated_memo_does_not_keep_every_snapshot_racy(store: LiteStore, project: Path) -> None:
    """D4b (deferred BUG-007, found at L5.5): a whole-second mtime far ahead is not "just written"."""
    memo = project / "memory" / "memo-000.md"
    ahead = (time.time_ns() // 1_000_000_000 + 86_400) * 1_000_000_000
    os.utime(memo, ns=(ahead, ahead))
    assert _run(store, project).outcome is Outcome.REFRESHED
    assert not read_state(store.path)["last_success"]["fingerprint"].endswith(":racy")
    assert _run(store, project).outcome is Outcome.UNCHANGED, "a future-dated memo forced a refresh every time"



def _stat_calls(monkeypatch: pytest.MonkeyPatch, call: object) -> int:
    calls: list[int] = []
    real = Path.stat

    def counting(self: Path, *args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patched:
        patched.setattr(Path, "stat", counting)
        call()  # type: ignore[operator]
    return len(calls)


def test_the_snapshot_stats_nothing_the_walk_did_not(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 (PERF-003): per memo, the snapshot costs exactly the stats of the indexer's own walk.

    Measured as a difference over three added memos, against `candidate_files` itself, because how
    many stats the walk takes depends on the interpreter (`Path.resolve` stats on 3.12).
    """
    from recall.index import candidate_files

    root = project / "memory"
    snap3 = _stat_calls(monkeypatch, lambda: refresh_mod.snapshot([root]))
    walk3 = _stat_calls(monkeypatch, lambda: candidate_files(root))
    _write_memos(root, 3, start=3)
    snap6 = _stat_calls(monkeypatch, lambda: refresh_mod.snapshot([root]))
    walk6 = _stat_calls(monkeypatch, lambda: candidate_files(root))
    assert snap6 - snap3 == walk6 - walk3, (
        f"the snapshot stats each memo {(snap6 - snap3) / 3:.0f} time(s), the walk {(walk6 - walk3) / 3:.0f}"
    )


def test_the_walk_with_stats_names_the_same_files(project: Path) -> None:
    """P2 (PERF-003): `candidate_files_with_stats` is `candidate_files` with stats, in the same order."""
    from recall.index import candidate_files, candidate_files_with_stats

    root = project / "memory"
    (root / ".hidden").mkdir()
    (root / ".hidden" / "x.md").write_text("hidden", encoding="utf-8")
    (root / "notes.json").write_text("{}", encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "b.md").write_text("# B\n", encoding="utf-8")
    pairs = candidate_files_with_stats(root)
    names = [p.relative_to(root.resolve()).as_posix() for p, _ in pairs]
    assert names == ["memo-000.md", "memo-001.md", "memo-002.md", "sub/b.md"], names
    assert [p for p, _ in pairs] == candidate_files(root)
    assert all((found.st_size, found.st_mtime_ns) == (p.stat().st_size, p.stat().st_mtime_ns) for p, found in pairs)



def test_a_memo_the_walk_cannot_stat_still_raises(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R2-2 (review BUG-002): a permission error on a memo raises, as `is_file` did; it is not dropped."""
    import errno

    from recall.index import candidate_files

    blocked = (project / "memory" / "memo-001.md").resolve()
    real = Path.stat

    def refusing(self: Path, *args: object, **kwargs: object) -> object:
        if self == blocked:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", refusing)
    try:
        listed: object = candidate_files(project / "memory")
    except PermissionError as exc:
        listed = f"raised {exc}"
    assert isinstance(listed, str) and listed.startswith("raised"), f"an unreadable memo was dropped: {listed}"


def test_a_person_refreshing_a_subfolder_files_names_as_the_server_does(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-3 (review BUG-003): with RECALL_INDEX_ROOT above the folder, names are relative to it."""
    sub = project / "memory" / "sub"
    _write_memos(sub, 1, start=7)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(project / "memory"))
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    assert _cli("lite", "refresh", "--store", str(db), "--memory", str(sub), "--embedder", "hashing") == 0
    with LiteStore(db, dim=64) as opened:
        files = {c.metadata.get("file") for c in opened.iter_chunks()}
    assert files == {"sub/memo-007.md"}, f"names not relative to RECALL_INDEX_ROOT: {files}"


def _recorded_spec(db: Path) -> str | None:
    return _meta(db, "embedder_spec")


def test_refresh_refuses_a_shell_embedder_that_differs_from_the_recorded_one(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DAT-006. Invariant: a RECALL_EMBEDDER left in the shell that names another embedder than
    the one the store recorded stops refresh before any embedder is built, and says how to switch.
    Failure caught: the shell value silently re-embeds the folder and rebinds the store.

    Red proof, 2026-11-06 on the remote test host: with `if not typed and not force:` in
    `recall.cli_commands._shared._lite_embedder_spec` mutated to `if False:`, this failed at the
    `pytest.raises(SystemExit)` (refresh ran with 'typed-words'); restored, it passed."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    with pytest.raises(SystemExit) as stopped:
        cli_main(["lite", "refresh", "--store", str(db), "--memory", str(project / "memory")])
    message = stopped.value.code
    assert isinstance(message, str) and "differs from 'content-words'" in message, message
    assert "--force" in message, message
    assert asked == [], f"refresh built an embedder before refusing: {asked}"
    assert _recorded_spec(db) == "content-words"


def test_refresh_with_force_switches_to_the_shell_embedder_and_records_it(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """DAT-006, the owner's 2026-11-06 decision: RECALL_EMBEDDER still outranks the recorded spec
    once the switch is confirmed with --force; refresh warns, and records the new spec so the next
    refresh with no flag resolves the embedder the store now holds.

    Red proof, 2026-11-06 on the remote test host: with the `store.record_embedder_spec(spec)`
    line removed from `recall.cli_commands.lite_cmd._cmd_refresh`, this failed at the recorded
    spec assertion ('content-words'); restored, it passed. The record then moved under the write
    lane, into `recall.lite.refresh._refresh_locked` (CCA BUG-002); with
    `store.record_embedder_spec(record_spec)` removed there it failed the same way, 2026-11-06."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    code = _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--force")
    err = capsys.readouterr().err
    assert code == 0, err
    assert asked == ["typed-words"], asked
    assert "warning:" in err and "'content-words'" in err, err
    assert _recorded_spec(db) == "typed-words"


def test_index_of_a_lite_store_uses_the_embedder_it_recorded(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """DAT-007. Invariant: `recall index` against a sqlite:/// store, with no --embedder and no
    RECALL_EMBEDDER, builds the embedder the store recorded, not the global fastembed default;
    a differing RECALL_EMBEDDER is refused as refresh refuses it.

    Red proof, 2026-11-06 on the remote test host: with the `if is_lite_dsn(args.dsn):` block in
    `recall.cli_commands.index_search._cmd_index` mutated to `if False:`, this failed at
    `asked == ['content-words']` with ['fastembed']; restored, it passed."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    dsn = f"sqlite:///{db.as_posix()}"
    code = _cli("--dsn", dsn, "index", str(project / "memory"))
    assert asked == ["content-words"], f"index ignored the recorded embedder: {asked}"
    assert code == 0, capsys.readouterr()
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--dsn", dsn, "index", str(project / "memory")])
    assert "differs from 'content-words'" in str(stopped.value.code), stopped.value.code
    assert asked == ["content-words"], f"index built an embedder before refusing: {asked}"


def test_a_typed_switch_reaches_the_indexer_when_no_memo_changed(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA BUG-001. Invariant: a typed --embedder that differs from the recorded one re-embeds and
    is recorded even when no memo changed since the last refresh. Failure caught: the no-change
    check, which looks at the memos only, returned `unchanged` after the warning had announced
    the switch, so nothing was re-embedded or recorded.

    Red proof, 2026-11-06 on the remote test host: with `force=args.force or switched` in
    `recall.cli_commands.lite_cmd._cmd_refresh` mutated to `force=args.force`, this failed at the
    recorded spec assertion ('content-words'); restored, it passed."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    rest = ["--store", str(db), "--memory", str(project / "memory")]
    assert _cli("lite", "refresh", *rest) == 0, capsys.readouterr()
    code = _cli("lite", "refresh", "--embedder", "typed-words", *rest)
    out = capsys.readouterr()
    assert code == 0, out
    assert asked[-1] == "typed-words", asked
    assert _recorded_spec(db) == "typed-words", out.out


def test_a_typed_switch_on_index_records_the_new_embedder(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA BUG-003. Invariant: `recall --embedder X index` against a sqlite:/// store that
    recorded another embedder warns, indexes with X, and records X, so the next plain run
    resolves the embedder the store was just rebound to.

    Red proof, 2026-11-06 on the remote test host: with `store.record_embedder_spec(name)` removed
    from `recall.cli_commands.index_search._cmd_index`, this failed at the recorded spec assertion
    ('content-words'); restored, it passed."""
    db, asked = _setup_with_model_name(project, monkeypatch)
    code = _cli("--embedder", "typed-words", "--dsn", f"sqlite:///{db.as_posix()}", "index",
                str(project / "memory"))
    err = capsys.readouterr().err
    assert code == 0, err
    assert asked == ["typed-words"], asked
    assert "warning:" in err and "'content-words'" in err, err
    assert _recorded_spec(db) == "typed-words"


def test_a_store_bound_to_another_model_is_refused_unless_the_switch_is_typed(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA ENV-001. Invariant: when the store's calibration is bound to another model than the
    recorded spec resolves to (the MCP server refreshed it with the embedder setup configured),
    a plain refresh and a plain index refuse rather than re-embed it back; a typed --embedder
    still switches. Failure caught: the two embedders re-embedding the store in turn, unseen.

    Red proof, 2026-11-06 on the remote test host: with the `embedder.name == bound` condition in
    `recall.cli_commands._shared._refuse_unbound_embedder` replaced by `True`, this failed at the
    first `pytest.raises(SystemExit)`; restored, it passed. And with `or rebind` removed from
    `force=args.force or switched or rebind` in `recall.cli_commands.lite_cmd._cmd_refresh`, the
    typed refresh at the end failed its `refreshed:` assertion; restored, it passed (2026-11-06)."""
    import sqlite3

    db, asked = _setup_with_model_name(project, monkeypatch)
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("UPDATE meta SET value = 'server-model' WHERE key = 'embedder_model'")
    conn.close()
    rest = ["--store", str(db), "--memory", str(project / "memory")]
    with pytest.raises(SystemExit) as stopped:
        cli_main(["lite", "refresh", *rest])
    assert "bound to the model 'server-model'" in str(stopped.value.code), stopped.value.code
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--dsn", f"sqlite:///{db.as_posix()}", "index", str(project / "memory")])
    assert "bound to the model 'server-model'" in str(stopped.value.code), stopped.value.code
    capsys.readouterr()
    assert _cli("lite", "refresh", "--embedder", "content-words", *rest) == 0
    out = capsys.readouterr().out
    assert "refreshed:" in out, f"the typed embedder did not re-embed the store: {out}"


@pytest.mark.parametrize("placement", ["index", "global-refresh", "local-refresh"])
def test_an_empty_embedder_does_not_authorize_a_model_switch(
    project: Path, monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    """Red proof: red_proofs.toml#lite-blank-embedder-is-not-a-model-choice."""
    import sqlite3
    from contextlib import closing

    db, _ = _setup_with_model_name(project, monkeypatch)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE meta SET value = 'server-model' WHERE key = 'embedder_model'")
    memory = str(project / "memory")
    refresh = ["--store", str(db), "--memory", memory]
    if placement == "index":
        argv = ["--embedder", "", "--dsn", f"sqlite:///{db.as_posix()}", "index", memory]
    elif placement == "global-refresh":
        argv = ["--embedder", "", "lite", "refresh", *refresh]
    else:
        argv = ["lite", "refresh", "--embedder", "", *refresh]

    refusal = None
    try:
        cli_main(argv)
    except SystemExit as stopped:
        refusal = str(stopped.code)
    assert refusal is not None, "an empty embedder authorized a model switch"
    assert "bound to the model 'server-model'" in refusal
    assert _meta(db, "embedder_model") == "server-model"


def _meta(db: Path, key: str) -> str | None:
    import sqlite3

    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    finally:
        conn.close()
    return None if row is None else str(row[0])


def test_a_switch_whose_refit_saved_no_calibration_leaves_the_next_plain_refresh_working(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Follow-up to DAT-006 (CCA run 20261106T134241Z). Invariant: after a switch to another
    model, the store's binding names the model its vectors now hold, even when the corpus is below
    the calibration floor and the refit saved nothing, so the next refresh with no flag proceeds.
    Failure caught: the binding kept the old model, and the next plain refresh was refused with a
    message blaming the MCP server.

    Red proof, 2026-11-06 on the remote test host: with the `if model is not None:` block of
    `recall.lite.store.LiteStore.record_embedder_spec` mutated to `if False:`, this failed at the
    second refresh ("bound to the model 'org/model-name'"); restored, it passed."""
    from recall.cli_commands import _shared

    db, asked = _setup_with_model_name(project, monkeypatch)
    old, new = ContentWordEmbedder(name="org/model-name"), ContentWordEmbedder(name="org/other-model")

    def resolve(name: str) -> ContentWordEmbedder:
        asked.append(name)
        return new if name == "typed-words" else old

    monkeypatch.setattr(_shared, "resolve_embedder", resolve)
    rest = ["--store", str(db), "--memory", str(project / "memory")]
    assert _cli("lite", "refresh", "--embedder", "typed-words", *rest) == 0, capsys.readouterr()
    assert "Add a few more memos" in capsys.readouterr().out, "the refit was expected to save nothing"
    refused: object = None
    try:
        cli_main(["lite", "refresh", *rest])
    except SystemExit as exc:
        refused = exc.code
    assert refused in (0, None), f"the plain refresh after the switch was refused: {refused}"
    assert asked[-1] == "typed-words", asked
    assert _meta(db, "embedder_model") == "org/other-model"


def test_search_and_forget_of_a_lite_store_build_the_embedder_it_recorded(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Search and confirmed forget use the recorded embedder when no explicit flag is supplied.

    The search still refuses a differing RECALL_EMBEDDER before it builds a model.
    red_proofs.toml#lite-cli-erasure-upkeep-uses-recorded-spec
    """
    db, asked = _setup_with_model_name(project, monkeypatch)
    dsn = f"sqlite:///{db.as_posix()}"
    for argv in (["search", "flange valve"], ["forget", "memo-000.md", "--yes"]):
        asked.clear()
        _cli("--dsn", dsn, *argv)
        assert asked == ["content-words"], f"{argv[0]} ignored the recorded embedder: {asked}"
    capsys.readouterr()
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    asked.clear()
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--dsn", dsn, "search", "flange valve"])
    assert "differs from 'content-words'" in str(stopped.value.code), stopped.value.code
    assert asked == [], f"search built an embedder before refusing: {asked}"


def test_a_lite_store_first_built_by_index_records_its_embedder(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA ENV-003. Invariant: `recall index` that builds a sqlite:/// store records the embedder
    spec it used, so a later run with a different RECALL_EMBEDDER is refused. Failure caught: no
    spec was recorded, and the guard never engaged on a store index had built.

    Red proof, 2026-11-06 on the remote test host: with `if switched or recorded is None:` in
    `recall.cli_commands.index_search._cmd_index` mutated to `if switched:`, this failed at the
    recorded spec assertion (None); restored, it passed."""
    _, asked = _setup_with_model_name(project, monkeypatch)
    db = project / ".recall" / "built-by-index.db"
    dsn = f"sqlite:///{db.as_posix()}"
    code = _cli("--embedder", "content-words", "--dsn", dsn, "index", str(project / "memory"))
    assert code == 0, capsys.readouterr()
    assert _recorded_spec(db) == "content-words"
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--dsn", dsn, "index", str(project / "memory")])
    assert "differs from 'content-words'" in str(stopped.value.code), stopped.value.code


def test_forget_ignores_a_shell_embedder_and_uses_the_recorded_one(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Confirmed forget uses the recorded embedder for upkeep despite a differing RECALL_EMBEDDER.

    red_proofs.toml#lite-cli-erasure-upkeep-uses-recorded-spec
    """
    db, asked = _setup_with_model_name(project, monkeypatch)
    monkeypatch.setenv("RECALL_EMBEDDER", "typed-words")
    _cli("--dsn", f"sqlite:///{db.as_posix()}", "forget", "memo-000.md", "--yes")
    err = capsys.readouterr().err
    assert asked == ["content-words"], f"forget did not build the recorded embedder: {asked} {err}"


def test_a_refresh_of_an_unchanged_folder_records_a_missing_spec(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA BUG-003 (run 20261106T152931Z). Invariant: a refresh of a store that recorded no
    embedder spec records the one it used even when no memo changed, so the guard engages from
    that run on. Failure caught: the unchanged short-circuit returned before the only place the
    spec is recorded.

    Red proof, 2026-11-06 on the remote test host: with `or adopt` removed from the `force=`
    argument in `recall.cli_commands.lite_cmd._cmd_refresh`, this failed at the recorded spec
    assertion (None); restored, it passed."""
    import sqlite3

    db, _ = _setup_with_model_name(project, monkeypatch)
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("DELETE FROM meta WHERE key = 'embedder_spec'")
    conn.close()
    monkeypatch.setenv("RECALL_EMBEDDER", "content-words")
    assert _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory")) == 0, capsys.readouterr()
    assert _recorded_spec(db) == "content-words"


def test_a_shell_embed_profile_that_differs_from_the_recorded_one_is_refused(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Owner decision 2026-11-06 (item 4, CCA SEC-001): setup records RECALL_EMBED_PROFILE next to
    the spec, and refresh and search refuse a shell profile that differs from it before building
    an embedder, since the profile outranks the spec. Failure caught: a profile change with an
    equal spec reached the embedder unseen.

    Red proof, 2026-11-06 on the remote test host: with `profile=...` dropped from the
    `record_embedder_spec` call in `recall.lite.setup.run_lite_setup`, this failed at the recorded
    profile assertion (None); with the `recorded_profile is not None and profile !=
    recorded_profile` check of `recall.cli_commands._shared._lite_read_embedder` made `False`,
    it failed at the search refusal; with `if profile_switched and not force:` in
    `recall.cli_commands._shared._lite_embedder_spec` made `if False:`, it failed at the refresh
    refusal (DID NOT RAISE); restored, it passed."""
    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    db, asked = _setup_with_model_name(project, monkeypatch)
    assert _meta(db, "embedder_profile") == ""
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "some-profile-v1")
    with pytest.raises(SystemExit) as stopped:
        cli_main(["lite", "refresh", "--store", str(db), "--memory", str(project / "memory")])
    assert "RECALL_EMBED_PROFILE='some-profile-v1' differs from ''" in str(stopped.value.code), stopped.value.code
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--dsn", f"sqlite:///{db.as_posix()}", "search", "flange valve"])
    assert "RECALL_EMBED_PROFILE='some-profile-v1' differs from ''" in str(stopped.value.code), stopped.value.code
    assert asked == [], f"an embedder was built before the refusal: {asked}"


def test_a_store_that_recorded_no_profile_adopts_one(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CCA STAKES-001 (run 20261106T215302Z). Invariant: a store whose spec was recorded before
    profiles were has its RECALL_EMBED_PROFILE recorded by the next plain refresh or index, even
    with no memo changed, so the profile guard engages from then on. Failure caught: only a
    switch recorded the profile, so the guard skipped such a store for good.

    Red proof, 2026-11-06 on the remote test host: with `or info.embedder_profile is None` removed
    from `adopt` in `recall.cli_commands.lite_cmd._cmd_refresh`, this failed at the first profile
    assertion (None); with `or meta.get("embedder_profile") is None` removed from
    `recall.cli_commands.index_search._cmd_index`, it failed at the second; restored, it passed."""
    import sqlite3

    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    db, _ = _setup_with_model_name(project, monkeypatch)

    def forget_profile() -> None:
        conn = sqlite3.connect(db)
        with conn:
            conn.execute("DELETE FROM meta WHERE key = 'embedder_profile'")
        conn.close()

    forget_profile()
    assert _cli("lite", "refresh", "--store", str(db), "--memory", str(project / "memory")) == 0, capsys.readouterr()
    assert _meta(db, "embedder_profile") == ""
    forget_profile()
    assert _cli("--dsn", f"sqlite:///{db.as_posix()}", "index", str(project / "memory")) == 0, capsys.readouterr()
    assert _meta(db, "embedder_profile") == ""


def test_a_forced_refresh_walks_the_folders_once(store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P3 (Lite PERF-002): a forced refresh, what every assistant memo write runs, never takes the
    unchanged short-circuit, so it snapshots its folders once, under the lane, and still indexes the
    new memo. An unforced one keeps both snapshots: the one before the lane is its short-circuit."""
    real = refresh_mod.snapshot
    walks: list[int] = []

    def counting(roots: object) -> object:
        walks.append(1)
        return real(roots)  # type: ignore[arg-type]

    monkeypatch.setattr(refresh_mod, "snapshot", counting)
    assert _run(store, project).outcome is Outcome.REFRESHED
    assert len(walks) == 2, f"an unforced refresh walked the folders {len(walks)} time(s)"
    walks.clear()
    _write_memos(project / "memory", 1, start=3)
    report = _run(store, project, force=True)
    assert len(walks) == 1, f"a forced refresh walked the folders {len(walks)} time(s)"
    assert report.outcome is Outcome.REFRESHED and report.indexed_files == 1, report.to_dict()
    assert report.files_seen == 4 and report.fingerprint, report.to_dict()


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--table", "scratch"), ("--tenant", "other")],
)
@pytest.mark.parametrize("check_only", [False, True], ids=["refresh", "check"])
def test_a_table_or_tenant_the_refresh_cannot_honour_is_refused(
    project: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str, check_only: bool
) -> None:
    """T1 (#1428): `recall lite refresh` never read `--table` or `--tenant`, so `--table scratch`
    refreshed (and could prune) the real store, and `--tenant X` changed nothing. Both are refused
    before the store is opened, and the store is left exactly as it was.

    Red proof, 2026-11-19, on the test host against master 2e546bec1 (no refusal in
    `recall.cli_commands.lite_cmd._cmd_refresh`): the two `refresh` cases failed in
    "refreshed the store" (3 chunks indexed), and the two `check` cases in "was not refused
    (exit 1)", since --check printed its report. Mutation `if False and args.tenant !=
    DEFAULT_TENANT:` failed both `--tenant-other` cases the same way. With the fix: 5 passed,
    `test_the_default_table_and_tenant_typed_out_still_refresh` as the control.
    """
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    argv = [flag, value, "lite", "refresh", "--store", str(db), "--memory", str(project / "memory"),
            "--embedder", "hashing", *(["--check"] if check_only else [])]
    message: object = None
    try:
        cli_main(argv)
    except SystemExit as exc:
        message = exc.code
    # The store first: what an unrefused flag costs is a refresh of the real store.
    assert not read_state(db), f"{flag} {value} refreshed the store: {capsys.readouterr()}"
    with LiteStore(db, dim=64) as opened:
        assert opened.count() == 0, f"{flag} {value} indexed into the store"
    assert isinstance(message, str), f"{flag} {value} was not refused (exit {message!r})"
    assert flag in message and repr(value) in message, message


def test_the_default_table_and_tenant_typed_out_still_refresh(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """T1's control: the refusal is for a value the store cannot honour, not for the flag itself."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64).close()
    code = _cli("--table", "chunks", "--tenant", "default", "lite", "refresh", "--store", str(db),
                "--memory", str(project / "memory"), "--embedder", "hashing")
    assert code == 0, capsys.readouterr()
    assert read_state(db).get("last_success")


def _team_store(project: Path) -> Path:
    """A lite store that records tenant `team`, as `recall --tenant team --dsn sqlite:///... index`
    leaves one (#1448)."""
    db = project / ".recall" / "memory.db"
    LiteStore(db, dim=64, tenant="team").close()
    return db


def _refresh_argv(db: Path, project: Path, *extra: str) -> list[str]:
    return ["lite", "refresh", "--store", str(db), "--memory", str(project / "memory"), "--embedder", "hashing", *extra]


def test_a_store_of_another_tenant_is_refreshed_under_its_recorded_tenant(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """T2 (#1448): refresh opened every store as `default`, so a store recording tenant `team`
    stopped with a tenant mismatch and no flag could refresh it. It now opens the store under the
    tenant the file records, and says which, in text and in --json.

    Red proof, 2026-11-19, on the test host against master 64ee49795 (`LiteStore(db,
    dim=embedder.dim)` in `recall.cli_commands.lite_cmd._cmd_refresh`): failed in "a team store
    was not refreshed" (exit -1, the mismatch). Mutation M1, `tenant=tenant` dropped from that
    `LiteStore(...)`, failed it and T4 the same way.
    """
    db = _team_store(project)
    code = _cli(*_refresh_argv(db, project))
    out = capsys.readouterr()
    assert code == 0, f"a team store was not refreshed (exit {code}): {out}"
    assert "tenant       team (recorded in the store)" in out.out, out.out
    assert read_state(db).get("last_success"), "the refresh was not recorded"
    with LiteStore(db, dim=64, tenant="team") as opened:
        assert opened.count() == 3
    _write_memos(project / "memory", 1, start=3)
    assert _cli(*_refresh_argv(db, project, "--json")) == 0
    assert json.loads(capsys.readouterr().out)["tenant"] == "team"


def test_check_names_the_recorded_tenant(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """T3 (#1448): --check reports the tenant it checked against, in text and in --json.

    Red proof, 2026-11-19, against master 64ee49795: --check already read the recorded tenant for
    its policy but printed none, so this failed in "names no tenant".
    """
    db = _team_store(project)
    _cli(*_refresh_argv(db, project, "--check"))
    out = capsys.readouterr().out
    assert "tenant       team (recorded in the store)" in out, f"--check names no tenant: {out}"
    _cli(*_refresh_argv(db, project, "--check", "--json"))
    assert json.loads(capsys.readouterr().out)["tenant"] == "team"


def test_cli_refresh_check_inspects_the_corpus_once(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#lite-refresh-check-inspects-corpus-once"""
    from recall.lite import inspect
    from recall.types import Chunk

    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    db = _team_store(project)
    source = str(project / "memory" / "memo-000.md")
    with LiteStore(db, dim=64, tenant="team") as store:
        store.replace_sources(
            [source], [Chunk(id="fixture-chunk", source=source, text="Synthetic note.")],
            [[1.0] + [0.0] * 63],
        )

    real_inspect = inspect.inspect_lite_file
    inspected: list[Path] = []

    def count_inspection(path: str | Path, *, include_timestamps: bool = False) -> inspect.LiteFileReport:
        inspected.append(Path(path))
        return real_inspect(path, include_timestamps=include_timestamps)

    monkeypatch.setattr(inspect, "inspect_lite_file", count_inspection)
    assert _cli(*_refresh_argv(db, project, "--check", "--json")) == 1
    report = json.loads(capsys.readouterr().out)
    assert (report["tenant"], report["current"], report["chunks"]) == ("team", False, 1)
    assert inspected == [db.resolve()], f"expected one full store inspection, got {len(inspected)}"


def test_a_tenant_flag_matching_the_store_is_accepted(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """T4 (#1448): `--tenant team` on a store recording `team` refreshes it.

    Red proof, 2026-11-19, against master 64ee49795: refused by #1445's blanket refusal of any
    tenant other than `default`, so this failed in "was refused".
    """
    db = _team_store(project)
    code = _cli("--tenant", "team", *_refresh_argv(db, project))
    assert code == 0, f"--tenant team was refused on a team store: {capsys.readouterr()}"
    assert read_state(db).get("last_success")


@pytest.mark.parametrize("typed", ["other", "default"])
def test_a_tenant_flag_the_store_does_not_hold_is_refused_naming_both(
    project: Path, capsys: pytest.CaptureFixture[str], typed: str
) -> None:
    """T5 (#1448): a typed --tenant that differs from the recorded one is refused before the store
    is opened, naming both values, and the store is left as it was. A typed `--tenant default`
    counts as typed: it is refused on a `team` store, not read as "no flag".

    Red proof, 2026-11-19, against master 64ee49795: `other` was refused without naming `team`,
    and `default` passed #1445's check and stopped in the store's own mismatch, which names no
    flag; both failed in "does not name both". Mutation M2, `getattr(args, "tenant_given", False)`
    replaced by `args.tenant != "default"`, failed the `default` case in "refreshed the store".
    """
    db = _team_store(project)
    message: object = None
    try:
        cli_main(["--tenant", typed, *_refresh_argv(db, project)])
    except SystemExit as exc:
        message = exc.code
    assert not read_state(db), f"--tenant {typed} refreshed the store"
    assert isinstance(message, str), f"--tenant {typed} was not refused (exit {message!r})"
    assert f"--tenant {typed!r}" in message and "'team'" in message, f"does not name both: {message}"


@pytest.fixture
def tenant_refresh_fixture_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALL_EMBEDDER", raising=False)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "")
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    monkeypatch.setattr(
        "recall.embedding_core.HashingEmbedder.embed",
        lambda self, texts: [[1.0] + [0.0] * (self.dim - 1) for _ in texts],
    )


@pytest.mark.usefixtures("tenant_refresh_fixture_vectors")
@pytest.mark.parametrize("check_only", [False, True], ids=["write", "check"])
@pytest.mark.parametrize("recorded", [True, False], ids=["malformed-calibration", "unrecorded-tenant"])
def test_refresh_requires_evidence_for_an_explicit_tenant(
    project: Path, check_only: bool, recorded: bool,
) -> None:
    """A bad calibration cannot hide a mismatch, and no tenant metadata cannot confirm a match.

    Red on 78b37b76c: _cmd_refresh wrote refresh state in both write cases. Both --check
    cases returned status 1 without ever refusing the tenant flag.
    """
    db = project / "memory.db"
    LiteStore(db, dim=64).close()
    with closing(sqlite3.connect(db)) as conn, conn:
        if recorded:
            conn.execute("INSERT INTO calibrations(created_at, payload) VALUES (?, ?)",
                         ("2026-11-23T00:00:00Z", "{}"))
        else:
            conn.execute("DELETE FROM meta WHERE key = 'tenant'")
    original = db.read_bytes()
    typed = "team" if recorded else "default"
    flags = ("--check",) if check_only else ()
    message: object = None
    try:
        cli_main(["--tenant", typed, *_refresh_argv(db, project, *flags)])
    except SystemExit as exc:
        message = exc.code

    assert not read_state(db), "refresh wrote state without confirming the requested tenant"
    assert isinstance(message, str) and f"--tenant {typed!r}" in message, message
    assert ("holds tenant 'default'" if recorded else "could not verify the recorded tenant") in message
    assert db.read_bytes() == original


@pytest.mark.usefixtures("tenant_refresh_fixture_vectors")
def test_refresh_keeps_the_recorded_tenant_and_embedder_after_bad_calibration(project: Path) -> None:
    """A damaged calibration leaves independent tenant and embedder metadata usable.

    Red on 78b37b76c: inspect_lite_file discarded that metadata and the CLI refused the
    otherwise valid refresh because it could not identify the embedder.
    """
    db = _team_store(project)
    with LiteStore(db, dim=64, tenant="team") as store:
        store.record_embedder_spec("hashing", profile="")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO calibrations(created_at, payload) VALUES (?, ?)",
                     ("2026-11-23T00:00:00Z", "{}"))

    argv = ["--tenant", "team", "lite", "refresh", "--store", str(db),
            "--memory", str(project / "memory")]
    assert _cli(*argv) == 0, "the damaged calibration hid the recorded tenant or embedder"
    with LiteStore(db, dim=64, tenant="team") as store:
        assert store.count() == 3


class _RecordingEmbedder(ContentWordEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return super().embed(texts)


def test_a_folder_indexed_before_the_scope_rule_is_read_once_more(
    store: LiteStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lite refresh must read a folder again once when `METADATA_RULE_VERSION` moves.

    Failure caught: a folder indexed before scopes were read stays `unchanged`, so the per-file
    rule never runs and a memo's `scope:` line is never served. red_proofs.toml#lite-refresh-marker-not-compared
    and red_proofs.toml#lite-refresh-marker-not-written.
    """
    scoped = project / "memory" / "scoped.md"
    scoped.write_text("---\nscope: When servicing the quillon manifold\n---\n# Quillon manifold\n\nThe quillon manifold is flushed by the zorbex crew.\n", encoding="utf-8")
    with monkeypatch.context() as old:
        old.setattr(index_fingerprint, "_declares_scope", lambda raw: False)
        old.setattr(
            index_module,
            "admit_rule_scope",
            lambda meta, source: {k: v for k, v in meta.items() if k != RULE_SCOPE_KEY},
        )
        assert _run(store, project).outcome is Outcome.REFRESHED
    assert not any(RULE_SCOPE_KEY in chunk.metadata for chunk in store.iter_chunks())

    document = json.loads(state_path(store.path).read_text(encoding="utf-8"))
    recorded = document["last_success"].pop("metadata_rule", None)
    assert recorded == index_fingerprint.METADATA_RULE_VERSION, "the success did not record the metadata rule"
    state_path(store.path).write_text(json.dumps(document), encoding="utf-8")

    embedder = _RecordingEmbedder()
    report = refresh(store, [project / "memory"], embedder)
    assert report.outcome is Outcome.REFRESHED, report.reason
    scopes = {
        Path(chunk.source).name: chunk.metadata[RULE_SCOPE_KEY]
        for chunk in store.iter_chunks()
        if RULE_SCOPE_KEY in chunk.metadata
    }
    assert scopes == {"scoped.md": "When servicing the quillon manifold"}
    assert embedder.texts and all("quillon" in text.lower() for text in embedder.texts), embedder.texts
    assert _run(store, project).outcome is Outcome.UNCHANGED


def test_check_reports_a_folder_without_the_metadata_rule_as_not_current(store: LiteStore, project: Path) -> None:
    """A state file written before the metadata rule was recorded is not current, until one refresh."""
    db, roots = Path(store.path), [project / "memory"]
    _run(store, project)
    assert check(db, roots).current
    document = json.loads(state_path(db).read_text(encoding="utf-8"))
    del document["last_success"]["metadata_rule"]
    state_path(db).write_text(json.dumps(document), encoding="utf-8")
    assert not check(db, roots).current
    assert _run(store, project).outcome is Outcome.REFRESHED
    assert check(db, roots).current
