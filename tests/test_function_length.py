"""The function length ratchet (``scripts/check_function_length.py``): no function in the shipped
packages may grow past 100 lines of its own, or past its recorded count when it was already longer.

Invariant: a function is held to ``max(LIMIT, recorded count)`` of its own lines, which exclude the
lines of the functions nested inside it; one line over that fails, at it passes, a recorded function
that shrank or vanished is reported so the baseline can fall, and test code is never counted.
Failure modes caught: a long function growing back with nothing in CI that notices, and a parent
charged with its nested functions' lines.

Mutations that turn these tests red are ledger rows ``red_proofs.toml#function-length-*``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_function_length", Path(__file__).parents[1] / "scripts" / "check_function_length.py"
)
assert SPEC and SPEC.loader
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def _function(name: str, own_lines: int, indent: str = "", inner: str = "") -> str:
    """A function whose own span is ``own_lines``, with ``inner`` source nested after its def line."""
    body = f"{indent}    x = 1\n" * (own_lines - 1)
    return f"{indent}def {name}():\n{inner}{body}"


def test_a_nested_function_counts_toward_itself_only() -> None:
    inner = _function("inner", 60, "    ")
    source = _function("outer", 60, inner=inner)
    assert check.function_lengths(source, "m.py") == {"m.py::outer": 60, "m.py::outer.inner": 60}


def test_methods_and_classes_inside_functions_are_named_and_counted_apart() -> None:
    source = (
        "class A:\n"
        "    async def run(self):\n"
        "        class B:\n"
        "            def go(self):\n"
        "                return 1\n"
        "        return B\n"
    )
    assert check.function_lengths(source, "m.py") == {"m.py::A.run": 3, "m.py::A.run.B.go": 2}


def test_a_repeated_qualified_name_is_keyed_by_occurrence() -> None:
    source = "def f():\n    pass\ndef f():\n    pass\n    pass\n"
    assert check.function_lengths(source, "m.py") == {"m.py::f": 2, "m.py::f[2]": 3}


def test_an_unrecorded_function_over_the_limit_fails() -> None:
    assert check.over_baseline({"m.py::f": 101}, {}) == ([("m.py::f", 101, 100)], [])


def test_a_function_at_the_limit_passes() -> None:
    assert check.over_baseline({"m.py::f": 100}, {}) == ([], [])


def test_a_recorded_function_may_not_grow_past_its_count() -> None:
    assert check.over_baseline({"m.py::f": 201}, {"m.py::f": 200}) == ([("m.py::f", 201, 200)], [])


def test_a_recorded_function_at_or_below_its_count_passes_and_shrinkage_is_reported() -> None:
    lengths = {"m.py::f": 190, "m.py::g": 200}
    baseline = {"m.py::f": 200, "m.py::g": 200, "m.py::gone": 160}
    assert check.over_baseline(lengths, baseline) == ([], ["m.py::f", "m.py::gone"])


def test_unreadable_and_unparsable_files_are_named(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def f():\n    pass\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def f(:\n", encoding="utf-8")
    (tmp_path / "c.py").write_bytes(b"\xff\xfe\x00")
    assert check.measure(["a.py", "b.py", "c.py", "missing.py"], tmp_path) == (
        {"a.py::f": 2},
        ["b.py", "c.py", "missing.py"],
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_command_fails_on_a_probe_one_line_over_and_passes_once_it_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "recall" / "tests").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    module = tmp_path / "recall" / "mod.py"
    held = _function("held", 120)
    parent = _function("parent", 60, inner=_function("child", 60, "    "))
    module.write_text(held + parent + _function("probe", 101), encoding="utf-8")
    (tmp_path / "recall" / "tests" / "helper.py").write_text(_function("long", 300), encoding="utf-8")
    (tmp_path / "recall" / "test_mod.py").write_text(_function("long", 300), encoding="utf-8")
    (tmp_path / "other" / "mod.py").write_text(_function("long", 300), encoding="utf-8")
    _git(tmp_path, "add", "recall", "other")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"recall/mod.py::held": 120}), encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    monkeypatch.setattr("sys.argv", ["check_function_length.py"])

    assert check.main() == 1
    assert capsys.readouterr().out == "recall/mod.py::probe: 101 lines, allowed 100\n"

    module.write_text(held + parent, encoding="utf-8")
    assert check.main() == 0
    assert "1 function(s) over 100 lines held" in capsys.readouterr().out

    module.write_text(_function("held", 121) + parent, encoding="utf-8")
    assert check.main() == 1
    assert capsys.readouterr().out == "recall/mod.py::held: 121 lines, allowed 120\n"

    monkeypatch.setattr("sys.argv", ["check_function_length.py", "--write-baseline"])
    assert check.main() == 0
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"recall/mod.py::held": 121}
