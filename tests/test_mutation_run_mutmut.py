"""What `scripts/mutation_run_mutmut.py` changes in mutmut, without mutmut installed.

Invariants: an interrupt inside the write of a results file leaves the previous results readable
(`red_proofs.toml#mutation-run-writes-results-in-place`), and a test that fails with no mutant in
place is recorded by name (`red_proofs.toml#mutation-run-drops-the-stats-run-failures`) while one
that fails under a mutant is not (`red_proofs.toml#mutation-run-records-killed-mutants`).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module() -> ModuleType:
    path = ROOT / "scripts" / "mutation_run_mutmut.py"
    spec = importlib.util.spec_from_file_location("mutation_run_mutmut", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Data:
    """Writes its results the way mutmut 3.8.1's SourceFileMutationData does: in place."""

    def __init__(self, meta_path: Path) -> None:
        self.meta_path = meta_path
        self.results: dict[str, int] = {}
        self.interrupt = False

    def save(self) -> None:
        text = json.dumps(self.results)
        with open(self.meta_path, "w", encoding="utf-8") as handle:
            handle.write(text[: len(text) // 2])
            if self.interrupt:
                raise KeyboardInterrupt
            handle.write(text[len(text) // 2 :])


def test_an_interrupted_write_keeps_the_previous_results(tmp_path: Path) -> None:
    save = _module().replace_whole(_Data.save)
    data = _Data(tmp_path / "thing.py.meta")
    data.results = {"mutant_1": 1}
    save(data)
    data.results["mutant_2"] = 0
    data.interrupt = True

    with pytest.raises(KeyboardInterrupt):
        save(data)

    assert data.meta_path.read_text(encoding="utf-8") == '{"mutant_1": 1}'


def test_a_finished_write_replaces_the_results(tmp_path: Path) -> None:
    save = _module().replace_whole(_Data.save)
    data = _Data(tmp_path / "thing.py.meta")
    data.results = {"mutant_1": 1}
    save(data)
    data.results["mutant_2"] = 0
    save(data)

    assert json.loads(data.meta_path.read_text(encoding="utf-8")) == data.results
    assert [path.name for path in tmp_path.iterdir()] == ["thing.py.meta"]


def _recorded_by_a_run(tmp_path: Path, active_mutant: str, source: str) -> str:
    """Run `source` as a test file through the recorder and return the summary of what it kept."""
    module = _module()
    # Named after the test: these runs share one process, and so one sys.modules.
    test_file = tmp_path / f"{tmp_path.name}.py"
    test_file.write_text(source, encoding="utf-8")
    report = tmp_path / "report.jsonl"
    report.touch()

    def execute(_runner: object, params: list[str], plugins: tuple[object, ...] = ()) -> int:
        return int(pytest.main(params, plugins=list(plugins)))

    run = module.record_red_tests(execute, lambda: active_mutant, report)
    options = ["-q", "-x", "--tb=native", f"--rootdir={tmp_path}"]
    (tmp_path / "none.ini").write_text("[pytest]\n", encoding="utf-8")
    options += ["-c", str(tmp_path / "none.ini"), "-p", "no:cacheprovider"]
    assert run(None, [*options, str(test_file)]) != 0
    return str(module.summarise(report.read_text(encoding="utf-8").splitlines()))


RED = "def test_good():\n    pass\n\n\ndef test_bad():\n    assert 1 == 2, 'why it is red'\n"


@pytest.mark.parametrize("phase", ["stats", ""])
def test_a_test_red_without_a_mutant_is_named(phase: str, tmp_path: Path) -> None:
    summary = _recorded_by_a_run(tmp_path, phase, RED)

    assert f"{tmp_path.name}.py::test_bad" in summary
    assert "why it is red" in summary
    assert "test_good" not in summary


def test_a_file_that_cannot_be_collected_is_named(tmp_path: Path) -> None:
    """red_proofs.toml#mutation-run-drops-collection-errors"""
    summary = _recorded_by_a_run(tmp_path, "stats", "raise RuntimeError('broken at import')\n")

    assert f"{tmp_path.name}.py" in summary
    assert "broken at import" in summary


def test_a_test_killed_by_a_mutant_is_not_recorded(tmp_path: Path) -> None:
    assert _recorded_by_a_run(tmp_path, "recall.thing.x_value__mutmut_1", RED) == ""
