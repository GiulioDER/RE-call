"""The module size ratchet (``scripts/check_module_size.py``): no tracked Python file outside
``tests/`` may grow past 1,500 lines, or past its recorded count when it was already larger.

Invariant: a file is held to ``max(LIMIT, recorded count)``; a file one line over that fails, a file
at it passes, a recorded file that shrank or vanished is reported so the baseline can fall, and
``tests/`` is never counted. Failure mode caught: a module that was split growing back with nothing
in CI that notices.

Mutations that turn these tests red are ledger rows ``red_proofs.toml#module-size-*``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_module_size", Path(__file__).parents[1] / "scripts" / "check_module_size.py"
)
assert SPEC and SPEC.loader
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_an_unrecorded_file_over_the_limit_fails() -> None:
    assert check.over_baseline({"a.py": 1501}, {}) == ([("a.py", 1501, 1500)], [])


def test_a_file_at_the_limit_passes() -> None:
    assert check.over_baseline({"a.py": 1500}, {}) == ([], [])


def test_a_recorded_file_may_not_grow_past_its_count() -> None:
    assert check.over_baseline({"a.py": 2001}, {"a.py": 2000}) == ([("a.py", 2001, 2000)], [])


def test_a_recorded_file_at_or_below_its_count_passes_and_shrinkage_is_reported() -> None:
    sizes = {"a.py": 1990, "b.py": 2000}
    baseline = {"a.py": 2000, "b.py": 2000, "gone.py": 1600}
    assert check.over_baseline(sizes, baseline) == ([], ["a.py", "gone.py"])


def test_lines_are_counted_with_or_without_a_final_newline_and_unreadable_files_are_named(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("x = 1\ny = 2", encoding="utf-8")
    (tmp_path / "c.py").write_bytes(b"\xff\xfe\x00")
    assert check.measure(["a.py", "b.py", "c.py", "missing.py"], tmp_path) == (
        {"a.py": 2, "b.py": 2},
        ["c.py", "missing.py"],
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_command_fails_on_growth_passes_once_recorded_and_ignores_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "tests").mkdir()
    (tmp_path / "mod.py").write_text("x = 1\n" * 1501, encoding="utf-8")
    (tmp_path / "tests" / "test_big.py").write_text("x = 1\n" * 3000, encoding="utf-8")
    _git(tmp_path, "add", "mod.py", "tests/test_big.py")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    monkeypatch.setattr("sys.argv", ["check_module_size.py"])

    assert check.main() == 1
    assert capsys.readouterr().out == "mod.py: 1501 lines, allowed 1500\n"

    monkeypatch.setattr("sys.argv", ["check_module_size.py", "--write-baseline"])
    assert check.main() == 0
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"mod.py": 1501}

    monkeypatch.setattr("sys.argv", ["check_module_size.py"])
    assert check.main() == 0
