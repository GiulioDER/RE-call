"""The verify-recall skill (``.claude/skills/verify-recall/``): its feature map stays tied to the
feature ids CI already checks, and its control CLI can only touch runs it owns, keeps every piece
of evidence through cleanup, and reports a strict refusal by its code.

Invariants: every ``references/features/*.md`` but the index is named after a feature id in
``docs/feature_map.toml``, has the four sections the map's readers rely on, and is linked from the
index; ``control_recall`` refuses a run outside its root or launched by another checkout, a
cleanup leaves every evidence file, and a strict search's code is read from stderr. Failure modes
caught: a verification map that drifts from the feature map, and a driver that deletes proof or
another session's data.

Red proof, 2026-11-25, one mutation per test, run alone and restored; each failed at its own
assertion:

- a feature file renamed to an id that does not exist (``lite.md`` -> ``lite-store.md``):
  ``test_every_feature_file_is_a_feature_map_id``.
- the ``## Gotchas`` heading removed from ``forget.md``: ``test_every_feature_file_has_the_four_sections``.
- the ``forget`` line removed from the index: ``test_the_index_links_every_feature_file``.
- ``_run_dir`` without its ``path.parent != ROOT`` test: ``test_a_run_outside_the_root_is_refused``.
- ``_run_dir`` without its checkout test: ``test_a_run_another_checkout_launched_is_refused``.
- ``cleanup`` removing the whole run instead of ``scratch/``:
  ``test_a_strict_search_refuses_by_code_and_cleanup_keeps_the_evidence``.
- ``search`` reading only stdout for the code: the same test, on its ``code`` assertion.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SKILL = ROOT / ".claude" / "skills" / "verify-recall"
FEATURES = SKILL / "references" / "features"
SECTIONS = ["Reach it", "Drive it", "Evidence", "Gotchas"]

SPEC = importlib.util.spec_from_file_location("control_recall", SKILL / "control_recall.py")
assert SPEC and SPEC.loader
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)

WALK_SPEC = importlib.util.spec_from_file_location("walk", SKILL / "walk.py")
assert WALK_SPEC and WALK_SPEC.loader
walk = importlib.util.module_from_spec(WALK_SPEC)
WALK_SPEC.loader.exec_module(walk)


def _feature_files() -> list[Path]:
    return sorted(p for p in FEATURES.glob("*.md") if p.name != "README.md")


def _call(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[dict[str, object], int]:
    status = control.main(list(argv))
    return json.loads(capsys.readouterr().out), status


def test_every_feature_file_is_a_feature_map_id() -> None:
    ids = {f["id"] for f in tomllib.loads((ROOT / "docs" / "feature_map.toml").read_text(encoding="utf-8"))["feature"]}
    assert [p.stem for p in _feature_files() if p.stem not in ids] == []


def test_every_feature_file_has_the_four_sections() -> None:
    for path in _feature_files():
        headings = re.findall(r"^## (.+)$", path.read_text(encoding="utf-8"), re.M)
        assert headings == SECTIONS, path.name


def test_the_index_links_every_feature_file() -> None:
    linked = set(re.findall(r"\]\(([\w-]+\.md)\)", (FEATURES / "README.md").read_text(encoding="utf-8")))
    assert linked == {p.name for p in _feature_files()}


def test_a_run_outside_the_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(control, "ROOT", tmp_path / "root")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "run.json").write_text(json.dumps({"checkout": str(control.CHECKOUT)}), encoding="utf-8")
    out, status = _call(capsys, "cleanup", "--run", "../elsewhere")
    assert status == 2 and "fix" in out
    assert (tmp_path / "elsewhere" / "run.json").is_file()


def test_a_run_another_checkout_launched_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(control, "ROOT", tmp_path)
    run = tmp_path / "theirs"
    (run / "scratch").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"checkout": str(tmp_path / "another-checkout")}), encoding="utf-8")
    out, status = _call(capsys, "cleanup", "--run", "theirs")
    assert status == 2 and "another" in str(out["error"])
    assert (run / "scratch").is_dir()


def test_a_strict_search_refuses_by_code_and_cleanup_keeps_the_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(control, "ROOT", tmp_path)
    launched, status = _call(capsys, "launch")
    assert status == 0 and launched["calibration"] == "uncertified"
    run = str(launched["run"])
    searched, _ = _call(capsys, "search", "--run", run, "how long do pricing snapshot cache entries live")
    assert (searched["exit"], searched["code"], searched["rows"]) == (1, "CALIBRATION_UNCERTIFIED", [])
    cleaned, _ = _call(capsys, "cleanup", "--run", run)
    assert not (tmp_path / run / "scratch").exists()
    assert all(Path(str(e)).is_file() for e in (launched["evidence"], searched["evidence"]))
    assert cleaned["evidence_kept"] == ["001-launch-index.json", "002-search.json"]


def test_the_walk_runs_every_verify_block_and_shows_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-runs-every-block"""
    (tmp_path / "good.md").write_text("# Good\n\n```verify\necho fine\n```\n", encoding="utf-8")
    (tmp_path / "bad.md").write_text("# Bad\n\n```verify\necho first\necho the reason it broke\nexit 3\n```\n"
                                     "\n```bash\nexit 9\n```\n", encoding="utf-8")
    monkeypatch.setattr(walk, "FEATURES", tmp_path)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    w = walk.Walk()
    walk.run_blocks(w)
    assert [(f, ok) for f, _, ok, _ in w.results] == [("bad", False), ("good", True)]
    assert len(w.failed_blocks) == 1
    fid, script, tail = w.failed_blocks[0]
    assert (fid, script.splitlines()[-1]) == ("bad", "exit 3") and "the reason it broke" in tail


def test_every_feature_file_has_a_verify_block() -> None:
    """red_proofs.toml#verify-walk-finds-every-feature"""
    assert sorted({fid for fid, _ in walk.blocks()}) == sorted(p.stem for p in _feature_files())


@pytest.mark.skipif(os.name == "nt", reason="liveness is read with os.kill(pid, 0), which on Windows sends a console Ctrl+C event (CTRL_C_EVENT is 0), and SIGKILL does not exist there")
def test_a_timed_out_block_leaves_no_process_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-timeout-kills-the-tree"""
    pidfile = tmp_path / "pid"
    child = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(120)"
    (tmp_path / "slow.md").write_text(f"# Slow\n\n```verify\n{sys.executable} -c \"{child}\"\ntrue\n```\n",
                                      encoding="utf-8")
    monkeypatch.setattr(walk, "FEATURES", tmp_path)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    monkeypatch.setattr(walk, "BLOCK_TIMEOUT_S", 3)
    w = walk.Walk()
    walk.run_blocks(w)
    pid = int(pidfile.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.2)
        except ProcessLookupError:
            alive = False
    if alive:
        os.kill(pid, signal.SIGKILL)
    assert [(f, ok, d) for f, _, ok, d in w.results] == [("slow", False, '"exit -1"')]
    assert not alive, "the block's python outlived the timeout"


def test_the_report_lists_every_block_it_ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-report-lists-every-block"""
    (tmp_path / "good.md").write_text("# Good\n\n```verify\necho fine\n```\n", encoding="utf-8")
    monkeypatch.setattr(walk, "FEATURES", tmp_path)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    monkeypatch.setattr(walk.Walk, "ctl", lambda self, *args: ({}, 1))
    report = tmp_path / "report.md"
    assert walk.main(["--report", str(report)]) == 1
    assert "| good | `echo fine` | 0 |" in report.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="liveness is read with os.kill(pid, 0), which on Windows sends a console Ctrl+C event (CTRL_C_EVENT is 0), and SIGKILL does not exist there")
def test_an_interrupted_block_leaves_no_process_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-interrupt-kills-the-tree"""
    pidfile = tmp_path / "pid"
    child = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(120)"
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)

    def interrupted(self: subprocess.Popen[str], timeout: float | None = None) -> tuple[str, str]:
        deadline = time.monotonic() + 10
        while not (pidfile.exists() and pidfile.read_text(encoding="utf-8")) and time.monotonic() < deadline:
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        walk.run_block(shutil.which("bash") or "bash", f"{sys.executable} -c \"{child}\"\ntrue\n", 60)
    monkeypatch.undo()
    pid = int(pidfile.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.2)
        except ProcessLookupError:
            alive = False
    if alive:
        os.kill(pid, signal.SIGKILL)
    assert not alive, "the block's python outlived the interrupt"


def test_an_empty_block_is_a_failed_check_not_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-empty-block-fails"""
    (tmp_path / "empty.md").write_text("# Empty\n\n```verify\n```\n", encoding="utf-8")
    (tmp_path / "good.md").write_text("# Good\n\n```verify\necho fine\n```\n", encoding="utf-8")
    monkeypatch.setattr(walk, "FEATURES", tmp_path)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    w = walk.Walk()
    try:
        walk.run_blocks(w)
        crashed = ""
    except Exception as error:
        crashed = repr(error)
    assert crashed == ""
    assert [(f, ok) for f, _, ok, _ in w.results] == [("empty", False), ("good", True)]


def test_a_crash_in_the_blocks_still_writes_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-block-crash-reported"""
    features = tmp_path / "features"
    features.mkdir()
    (features / "bad.md").write_bytes(b"# Bad\n\n```verify\necho caf\xe9\n```\n")
    monkeypatch.setattr(walk, "FEATURES", features)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    monkeypatch.setattr(walk.Walk, "ctl", lambda self, *args: ({}, 1))
    report = tmp_path / "report.md"
    try:
        status = walk.main(["--report", str(report)])
        crashed = ""
    except Exception as error:
        status, crashed = None, repr(error)
    assert (status, crashed) == (1, "")
    assert "| walk | the verify blocks ran | `" in report.read_text(encoding="utf-8")


def test_blocks_stop_starting_once_the_walk_budget_is_spent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#verify-walk-budget-bounds-the-blocks"""
    (tmp_path / "a.md").write_text("# A\n\n```verify\nsleep 30\n```\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\n```verify\necho never\n```\n", encoding="utf-8")
    monkeypatch.setattr(walk, "FEATURES", tmp_path)
    monkeypatch.setattr(walk, "CHECKOUT", tmp_path)
    monkeypatch.setattr(walk, "WALK_BUDGET_S", 2)
    w = walk.Walk()
    started = time.monotonic()
    walk.run_blocks(w)
    assert time.monotonic() - started < 25
    assert [(f, ok, d) for f, _, ok, d in w.results] == [("a", False, '"exit -1"'), ("b", False, '"2s spent"')]
