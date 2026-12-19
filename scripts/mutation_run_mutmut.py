"""Run mutmut so that a stopped run keeps its results and a red selected test is named.

    python -P scripts/mutation_run_mutmut.py run --max-children 4 [PATTERN ...]
    python scripts/mutation_run_mutmut.py --summary REPORT

`scripts/mutation_changed.sh` uses the first form in place of `mutmut run`, with the same
arguments. Two behaviours of mutmut 3.8.1 lose a run's outcome, and both are changed in this
process only, before mutmut starts:

* **The results file is replaced whole.** mutmut rewrites `mutants/<path>.meta` in place after every
  mutant. The time budget stops it with SIGINT, and an interrupt inside that write leaves a cut
  file, on which `mutmut results` fails. Each write now goes to a file beside it that then takes
  its place, so an interrupt leaves the results of the mutants that had finished.
* **A test that fails without any mutant is recorded.** mutmut needs the selected tests to pass
  before it mutates anything. It runs them in a forked child and drops their output with the child,
  so all it says is "failed to collect stats. runner returned 1". The failures of those runs are
  appended to `$MUTMUT_RED_TESTS_REPORT`, one JSON line each. Tests that fail under a mutant are
  not recorded: that is the mutant being killed.

`-P` keeps `scripts/` off `sys.path`, where its modules could shadow one a test imports. `--summary`
prints the recorded failures as Markdown, and nothing when there are none.
"""

from __future__ import annotations

import copy
import functools
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPORT_VARIABLE = "MUTMUT_RED_TESTS_REPORT"
#: What mutmut names the active mutant while it collects stats and while it runs the clean tests.
UNMUTATED_RUNS = ("stats", "")
SHOWN_TESTS = 10
SHOWN_LINES = 15


def replace_whole(save: Callable[[Any], None]) -> Callable[[Any], None]:
    """`save`, writing beside `meta_path` and then taking its place in one step."""

    @functools.wraps(save)
    def saved_whole(data: Any) -> None:
        partial = data.meta_path.with_name(data.meta_path.name + ".partial")
        writer = copy.copy(data)
        writer.meta_path = partial
        save(writer)
        os.replace(partial, data.meta_path)

    return saved_whole


class RedTestRecorder:
    """A pytest plugin that appends each failed test, or file that could not be collected."""

    def __init__(self, report: Path) -> None:
        self.report = report

    def _record(self, report: Any) -> None:
        if report.failed:
            entry = {"test": report.nodeid, "error": report.longreprtext}
            with self.report.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

    def pytest_collectreport(self, report: Any) -> None:
        self._record(report)

    def pytest_runtest_logreport(self, report: Any) -> None:
        self._record(report)


def record_red_tests(
    execute: Callable[..., int], active_mutant: Callable[[], str], report: Path
) -> Callable[..., int]:
    """mutmut's `execute_pytest`, with the recorder added to the runs that have no mutant."""

    @functools.wraps(execute)
    def recorded(runner: Any, params: list[str], **kwargs: Any) -> int:
        if active_mutant() in UNMUTATED_RUNS:
            kwargs["plugins"] = [*kwargs.get("plugins", ()), RedTestRecorder(report)]
        return execute(runner, params, **kwargs)

    return recorded


def summarise(report_lines: list[str]) -> str:
    """The recorded failures as Markdown: each test once, with the end of its error."""
    errors: dict[str, str] = {}
    for line in report_lines:
        entry = json.loads(line)
        errors.setdefault(entry["test"], entry["error"])
    shown = []
    for test, error in list(errors.items())[:SHOWN_TESTS]:
        tail = "\n".join(error.strip().splitlines()[-SHOWN_LINES:])
        shown.append(f"- `{test}`\n\n````text\n{tail}\n````")
    if len(errors) > SHOWN_TESTS:
        shown.append(f"- and {len(errors) - SHOWN_TESTS} more")
    return "\n".join(shown)


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--summary":
        print(summarise(Path(argv[1]).read_text(encoding="utf-8").splitlines()))
        return 0
    from mutmut.__main__ import cli
    from mutmut.mutation.data import SourceFileMutationData
    from mutmut.mutation.trampoline import get_mutant_under_test
    from mutmut.runners.harness import PytestRunner

    SourceFileMutationData.save = replace_whole(SourceFileMutationData.save)
    PytestRunner.execute_pytest = record_red_tests(
        PytestRunner.execute_pytest, get_mutant_under_test, Path(os.environ[REPORT_VARIABLE])
    )
    cli(args=argv, prog_name="mutmut")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
