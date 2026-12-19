"""The mutation job's own time budget: a run that outlasts it is stopped and reported, not lost.

Invariants, for `scripts/mutation_changed.sh` with a mutmut run longer than
MUTATION_BUDGET_SECONDS:
- the run is stopped at the budget, the script exits 0 (the job is report-only), and the summary
  says the counts are partial;
- a mutmut run that fails for any other reason still exits 1, and the summary says nothing was
  measured: it names the selected test that failed with no mutant in place, or else says the job
  itself failed;
- a run stopped before any mutant finished exits 1 as not measured;
- results that cannot be read exit 1 as not measured, with no counts;
- a run that finishes inside the budget carries no budget note;
- a run the budget stops before mutation testing began says no mutant was tested, not that its
  counts are partial (CI run 40530796478 was stopped in the type-check filter and reported
  "No survivors." with no mutant run).

Failure mode caught: CI killing the job at its 20-minute timeout, which shows "cancelled" and
reports nothing (7 of 17 runs on 2026-10-02 ended that way), or a budget that swallows a real
mutmut failure.

The scripts run in a throwaway git repository against a fake `mutmut` on PATH, so no mutant is
generated: what is tested is the script's handling of the run, not mutmut. POSIX only, like the
job (bash, timeout(1), nproc).

Red proof, 2026-10-02, on a Linux test host, each failing at its assertion, then restored and green:
- ``test_a_run_over_budget_is_stopped_and_reported`` against the script as it was before the
  budget (origin/master ``7ed70b5d``): the run took the fake's full 8 s, ``assert 8.3 < 6``. And
  against the budgeted script with mutmut's output piped through ``tee`` again: ``assert 8.4 < 6``,
  because the fake's leftover background process kept the pipe open, so the step waited for it.
- ``test_a_failing_run_still_fails_the_script``, mutation: every non-zero status treated as the
  budget (``elif`` branch folded into ``budget_reached=1``): ``assert 0 == 1``.
- ``test_a_run_inside_the_budget_has_no_budget_note``, mutation: ``budget_reached=1`` set
  unconditionally: the note appeared in the summary.
- ``test_a_run_stopped_before_testing_reports_that_no_mutant_ran``, 2026-10-27, against the
  script at origin/master ``970dbeb7b``: the summary said the counts were partial and "No
  survivors.", failing ``assert "no mutant was tested" in summary``.
- 2026-12-19, for the not measured outcomes, with real failures against one mutation each of the
  script (a ledger row can only mutate Python): the status of ``mutmut results`` ignored,
  ``assert 0 == 1`` in ``test_results_that_cannot_be_read_are_not_measured``; the count of finished
  mutants never zero, the same in ``test_a_run_stopped_before_any_mutant_finished_is_not_measured``;
  the status of ``git diff`` ignored, the same in
  ``test_a_base_git_does_not_know_is_not_read_as_nothing_to_mutate``; the branch that names the red
  test switched off, its absence from the summary in
  ``test_a_selected_test_that_is_red_without_a_mutant_is_named``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.mutation_job_helpers import MUTATION_SCRIPTS, add_fake_mutmut_package

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not all(shutil.which(tool) for tool in ("bash", "timeout", "nproc", "git")),
    reason="POSIX only, like the mutation job: needs bash, timeout(1), nproc and git",
)

FAKE_MUTMUT = """#!/usr/bin/env bash
case "$1" in
  run)
    # mutmut stops its workers on SIGINT and exits cleanly, but only once it has printed "Running
    # mutation testing"; FAKE_PREPARING keeps it in the earlier phases, where SIGINT saves nothing.
    # `sleep & wait` lets the trap fire now.
    if [ -z "${FAKE_PREPARING:-}" ]; then echo "Running mutation testing"; fi
    if [ -n "${FAKE_RUN_MESSAGE:-}" ]; then echo "$FAKE_RUN_MESSAGE"; fi
    if [ -n "${FAKE_RED_TEST:-}" ]; then echo "$FAKE_RED_TEST" >>"$MUTMUT_RED_TESTS_REPORT"; fi
    trap 'echo "Stopping..."; exit 0' INT
    sleep "${FAKE_RUN_SECONDS:-0}" &
    wait $!
    exit "${FAKE_RUN_EXIT:-0}"
    ;;
  results)
    if [ -n "${FAKE_RESULTS_EXIT:-}" ]; then
      echo "json.decoder.JSONDecodeError: Unterminated string" >&2
      exit "$FAKE_RESULTS_EXIT"
    fi
    echo "    recall.thing.x_value__mutmut_1: ${FAKE_RESULT:-killed}"
    if [ "$2" = "--all" ]; then echo "    recall.thing.x_value__mutmut_2: not checked"; fi
    ;;
  show)
    echo "--- a/recall/thing.py"
    if [ -n "${FAKE_LARGE_DIFF:-}" ]; then
      "$PYTHON" -c 'print("+mutated line\\n" * 20000)'
    fi
    ;;
esac
"""


def _repository(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in MUTATION_SCRIPTS:
        shutil.copy(ROOT / "scripts" / name, repo / "scripts" / name)
    (repo / "recall").mkdir()
    (repo / "recall" / "thing.py").write_text("def x_value():\n    return 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_thing.py").write_text(
        "from recall.thing import x_value\n\n\ndef test_x():\n    assert x_value() == 1\n",
        encoding="utf-8",
    )
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "fixture"], cwd=repo, check=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "mutmut"
    fake.write_text(FAKE_MUTMUT, encoding="utf-8")
    fake.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["PYTHON"] = sys.executable
    add_fake_mutmut_package(tmp_path / "fake", env)
    env["MUTATE_FILES"] = "recall/thing.py"
    env["GITHUB_STEP_SUMMARY"] = str(tmp_path / "summary.md")
    return repo, env


def _run(repo: Path, env: dict[str, str]) -> tuple[int, float, str]:
    started = time.monotonic()
    completed = subprocess.run(
        ["bash", "scripts/mutation_changed.sh"], cwd=repo, env=env, capture_output=True, text=True,
        timeout=60,
    )
    elapsed = time.monotonic() - started
    summary = Path(env["GITHUB_STEP_SUMMARY"]).read_text(encoding="utf-8")
    return completed.returncode, elapsed, summary


def test_a_run_over_budget_is_stopped_and_reported(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "1"
    env["FAKE_RUN_SECONDS"] = "8"

    returncode, elapsed, summary = _run(repo, env)

    assert round(elapsed, 1) < 6
    assert returncode == 0
    assert "Time budget reached" in summary
    assert "not checked 1" in summary
    assert "No survivors among the 1 mutant(s) that finished." in summary


def test_a_failing_run_still_fails_the_script(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"
    env["FAKE_RUN_EXIT"] = "3"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "Time budget reached" not in summary
    assert "**Not measured.** mutmut exited 3" in summary
    assert "This is a failure of the job" in summary


def test_a_run_inside_the_budget_has_no_budget_note(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 0
    assert "Time budget reached" not in summary
    assert "killed 1" in summary


def test_a_run_stopped_before_testing_reports_that_no_mutant_ran(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "1"
    env["FAKE_RUN_SECONDS"] = "8"
    env["FAKE_PREPARING"] = "1"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "**Not measured.** Time budget reached before mutation testing began" in summary
    assert "no mutant was tested" in summary
    assert "counts are partial" not in summary
    assert "No survivors." not in summary


def test_a_large_survivor_diff_is_truncated_without_failing_the_report(tmp_path: Path) -> None:
    """Red against the original `mutmut show | head -40`: the producer gets a broken pipe,
    and pipefail aborts the report. The same test passes when the reader drains the diff.
    """
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"
    env["FAKE_RESULT"] = "survived"
    env["FAKE_LARGE_DIFF"] = "1"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 0
    assert summary.count("+mutated line") == 39
    assert "</details>" in summary


def test_mutants_that_no_selected_test_reaches_are_reported_not_failed(tmp_path: Path) -> None:
    """mutmut exits 1 when every mutant lacks a test, as for code only database tests cover.

    Red against the script at origin/master `256c53dc8`: `assert 1 == 0` on the exit status.
    """
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"
    env["FAKE_PREPARING"] = "1"
    env["FAKE_RUN_EXIT"] = "1"
    env["FAKE_RUN_MESSAGE"] = (
        "Stopping early, because we could not find any test case for any mutant."
    )

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 0
    assert "No selected test reached any mutant" in summary
    assert "No survivors." not in summary


def test_a_run_stopped_before_any_mutant_finished_is_not_measured(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "1"
    env["FAKE_RUN_SECONDS"] = "8"
    env["FAKE_RESULT"] = "not checked"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "**Not measured.** Time budget reached before any mutant finished" in summary
    assert "No survivors" not in summary


def test_results_that_cannot_be_read_are_not_measured(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"
    env["FAKE_RESULTS_EXIT"] = "1"

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "**Not measured.** mutmut ran but its results could not be read" in summary
    assert "Outcome" not in summary


@pytest.mark.parametrize(
    "message", ["failed to collect stats. runner returned 1", "Failed to run clean test"]
)
def test_a_selected_test_that_is_red_without_a_mutant_is_named(message: str, tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    env["MUTATION_BUDGET_SECONDS"] = "30"
    env["FAKE_PREPARING"] = "1"
    env["FAKE_RUN_EXIT"] = "1"
    env["FAKE_RUN_MESSAGE"] = message
    env["FAKE_RED_TEST"] = json.dumps(
        {"test": "tests/test_thing.py::test_x", "error": "AssertionError: it is red"}
    )

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "**Not measured.** A selected test fails with no mutant in place" in summary
    assert "`tests/test_thing.py::test_x`" in summary
    assert "AssertionError: it is red" in summary
    assert "This is a failure of the job" not in summary


def test_a_base_git_does_not_know_is_not_read_as_nothing_to_mutate(tmp_path: Path) -> None:
    repo, env = _repository(tmp_path)
    del env["MUTATE_FILES"]

    returncode, _elapsed, summary = _run(repo, env)

    assert returncode == 1
    assert "**Not measured.** git could not list the files changed against origin/master" in summary
    assert "Nothing to mutate" not in summary
