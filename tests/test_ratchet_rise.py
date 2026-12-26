"""The ratchet rise check (``scripts/check_ratchet_rise.py``): a size baseline may not record a new
entry or a higher count than at the pull request's base unless the owner's label approves it.

Invariant: an entry added or raised is a rise; one lowered, unchanged or removed is not; a rise
fails the command unless ``--approved`` is given. Failure mode caught: a change stuck at the module
size or function length gate rerunning ``--write-baseline`` to raise its own allowance, with
nothing in CI that notices.

Mutations that turn these tests red are ledger rows ``red_proofs.toml#ratchet-rise-*``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_ratchet_rise", Path(__file__).parents[1] / "scripts" / "check_ratchet_rise.py"
)
assert SPEC and SPEC.loader
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_an_added_or_raised_entry_rises_and_a_lowered_or_removed_one_does_not() -> None:
    before = {"kept.py": 1600, "raised.py": 1600, "lowered.py": 1600, "removed.py": 1600}
    after = {"kept.py": 1600, "raised.py": 1601, "lowered.py": 1599, "added.py": 1501}
    assert check.rises(before, after) == [("added.py", None, 1501), ("raised.py", 1600, 1601)]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _write(repo: Path, module_size: dict[str, int], function_length: dict[str, int]) -> None:
    (repo / "scripts" / "module_size_baseline.json").write_text(json.dumps(module_size), encoding="utf-8")
    (repo / "scripts" / "function_length_baseline.json").write_text(json.dumps(function_length), encoding="utf-8")


def test_the_command_fails_on_a_rise_passes_when_approved_and_passes_a_fall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "scripts").mkdir()
    _write(tmp_path, {"big.py": 1600}, {"m.py::f": 110})
    _git(tmp_path, "add", "scripts")
    _git(tmp_path, "commit", "-q", "-m", "base")
    monkeypatch.setattr(check, "ROOT", tmp_path)

    _write(tmp_path, {"big.py": 1600}, {"m.py::f": 111, "m.py::g": 101})
    monkeypatch.setattr("sys.argv", ["check_ratchet_rise.py", "--base", "HEAD"])
    assert check.main() == 1
    assert capsys.readouterr().out == (
        "scripts/function_length_baseline.json: m.py::f: 110 -> 111\n"
        "scripts/function_length_baseline.json: m.py::g: unrecorded -> 101\n"
    )

    monkeypatch.setattr("sys.argv", ["check_ratchet_rise.py", "--base", "HEAD", "--approved"])
    assert check.main() == 0
    assert capsys.readouterr().out.endswith("2 ratchet rise(s) approved by the label ratchet-rise-approved.\n")

    _write(tmp_path, {"big.py": 1599}, {})
    monkeypatch.setattr("sys.argv", ["check_ratchet_rise.py", "--base", "HEAD"])
    assert check.main() == 0
    assert capsys.readouterr().out == ""


def test_a_baseline_lowered_on_master_is_no_rise_on_a_branch_that_is_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Against master itself, a branch behind it seems to raise every count master has lowered.
    red_proofs.toml#ratchet-rise-uses-the-merge-base"""
    _git(tmp_path, "init", "-q", "-b", "master")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "scripts").mkdir()
    _write(tmp_path, {}, {"m.py::f": 120})
    _git(tmp_path, "add", "scripts")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "branch", "behind")
    _write(tmp_path, {}, {"m.py::f": 110})
    _git(tmp_path, "commit", "-q", "-a", "-m", "lower")
    _git(tmp_path, "checkout", "-q", "behind")
    monkeypatch.setattr(check, "ROOT", tmp_path)

    monkeypatch.setattr("sys.argv", ["check_ratchet_rise.py", "--merge-base", "master"])
    assert check.main() == 0
    assert capsys.readouterr().out == ""

    _write(tmp_path, {}, {"m.py::f": 121})
    assert check.main() == 1

    monkeypatch.setattr("sys.argv", ["check_ratchet_rise.py", "--merge-base", "no-such-branch"])
    with pytest.raises(SystemExit, match="no-such-branch"):
        check.main()
