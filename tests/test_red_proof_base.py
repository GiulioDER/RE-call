"""Re-running a failed row on the merge base: broken on master, or broken by this change.

Every test builds a git repository in `tmp_path` from `tests/fixtures/red_proof_ledger/` (the base
commit), then a second commit on top. The failed results handed to `recheck_on_base` are built by
hand, since only the base run is under test; that run is real. Child pytest runs get
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` because the fixture uses no plugins.

Red proof, recorded 2026-11-29. Each mutation was applied to `scripts/red_proof/base.py`, the exact
test run, and the file restored:

- `test_a_row_failing_on_both_sides_is_broken_on_base`: the `BROKEN_ON_BASE` status in
  `_broken_on_base` replaced by `result.status`; fails at
  `assert result.status is Status.BROKEN_ON_BASE` (got SURVIVED).
- `test_a_row_failing_only_on_the_branch_keeps_its_failure`: the `is not Status.KILLED` condition
  replaced by `True` (any base result counts as broken); fails at
  `assert (result.status, result.reason) == (SURVIVED, ...)` (got BROKEN_ON_BASE).
- `test_a_row_new_in_the_branch_is_never_broken_on_base` and
  `test_a_row_that_differs_at_base_keeps_its_result`: the identity test in `recheck_on_base`,
  `base_rows.get(result.row_id) == by_id[result.row_id]`, extended with `or True`; both fail at
  `assert result.status is Status.SURVIVED` (got BROKEN_ON_BASE), because the unchanged fixture
  sources make the row survive on the base as well.
- `test_a_stale_row_that_the_base_kills_keeps_its_stale_result` (fix round 1): the
  `is not Status.KILLED` condition replaced by `True`; fails at
  `assert (result.status, result.reason) == (STALE, "anchor found 0 times")` (got BROKEN_ON_BASE).
- `test_the_base_worktree_is_removed`: the `finally` block's `worktree remove` and `prune` calls
  deleted; fails at `assert listed == [repo.resolve()]` (the temporary worktree is still listed).
- `test_the_base_worktree_is_removed_when_the_run_raises`: the same mutation; fails at the same
  assertion after `pytest.raises(RuntimeError)` passes.
- `test_only_a_failed_row_is_rerun_and_order_is_kept`: `RECHECKED` extended with `Status.KILLED`;
  fails at `assert seen == [["survives"]]` (the killed row was rerun as well).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from scripts.red_proof import base as base_module
from scripts.red_proof.base import recheck_on_base
from scripts.red_proof.classify import Status
from scripts.red_proof.rows import Row, load_ledger
from scripts.red_proof.run import RowResult

FIXTURE = Path(__file__).parent / "fixtures" / "red_proof_ledger"
NO_PLUGINS = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
LEDGER = "red_proofs.toml"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        [*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    _git(repo, "init", "-q")
    return repo, _commit(repo, "base")


def _branch_commit(repo: Path) -> None:
    (repo / "branch.txt").write_text("branch\n", encoding="utf-8")
    _commit(repo, "branch")


def _rows(repo: Path) -> list[Row]:
    return load_ledger(repo / LEDGER)


def _failed(row_id: str, status: Status) -> RowResult:
    return RowResult(row_id, status, "failed on the branch", 1.0, "tail")


def _worktrees(repo: Path) -> list[Path]:
    listed = _git(repo, "worktree", "list", "--porcelain").splitlines()
    return [
        Path(line.removeprefix("worktree ")).resolve()
        for line in listed
        if line.startswith("worktree ")
    ]


def _recheck(
    repo: Path, base: str, failed: list[RowResult], env: Mapping[str, str] | None = None
) -> list[RowResult]:
    return recheck_on_base(failed, _rows(repo), base, repo, repo / LEDGER, env=env)


def test_a_row_failing_on_both_sides_is_broken_on_base(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    _branch_commit(repo)
    [result] = _recheck(repo, base, [_failed("survives", Status.SURVIVED)], env=NO_PLUGINS)
    assert result.status is Status.BROKEN_ON_BASE, result.reason
    assert result.reason.startswith(f"broken on base {base[:9]}: survived: "), result.reason
    assert result.row_id == "survives"


def test_a_row_failing_only_on_the_branch_keeps_its_failure(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    check = repo / "checks" / "check_calc.py"
    check.write_bytes(check.read_bytes().replace(b"add(2, 3) == 5", b"add(2, 3) is not None"))
    _commit(repo, "branch weakens the check")
    [result] = _recheck(repo, base, [_failed("kills", Status.SURVIVED)], env=NO_PLUGINS)
    assert (result.status, result.reason) == (Status.SURVIVED, "failed on the branch")


def test_a_stale_row_that_the_base_kills_keeps_its_stale_result(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    calc = repo / "pkg" / "calc.py"
    calc.write_bytes(calc.read_bytes().replace(b"return a + b", b"return a + b  "))
    _commit(repo, "branch trims nothing but moves the anchor")
    stale = RowResult("kills", Status.STALE, "anchor found 0 times", 0.0, "")
    [result] = _recheck(repo, base, [stale], env=NO_PLUGINS)
    assert (result.status, result.reason) == (Status.STALE, "anchor found 0 times")


def test_a_row_new_in_the_branch_is_never_broken_on_base(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    ledger = repo / LEDGER
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text(text[: text.index('[[proof]]\nid = "survives"')], encoding="utf-8")
    base = _commit(repo, "ledger without survives")
    ledger.write_text(text, encoding="utf-8")
    _commit(repo, "branch adds survives")
    [result] = _recheck(repo, base, [_failed("survives", Status.SURVIVED)], env=NO_PLUGINS)
    assert result.status is Status.SURVIVED, result.reason


def test_a_row_that_differs_at_base_keeps_its_result(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    ledger = repo / LEDGER
    original = ledger.read_text(encoding="utf-8")
    older = original.replace("describe changes its prefix", "an older label")
    ledger.write_text(older, encoding="utf-8")
    base = _commit(repo, "older label")
    ledger.write_text(original, encoding="utf-8")
    _commit(repo, "branch edits the row")
    [result] = _recheck(repo, base, [_failed("survives", Status.SURVIVED)], env=NO_PLUGINS)
    assert result.status is Status.SURVIVED, result.reason


def test_the_base_worktree_is_removed(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    _branch_commit(repo)
    _recheck(repo, base, [_failed("survives", Status.SURVIVED)], env=NO_PLUGINS)
    listed = _worktrees(repo)
    assert listed == [repo.resolve()], listed


def test_the_base_worktree_is_removed_when_the_run_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path)
    _branch_commit(repo)
    created: list[Path] = []

    def boom(rows: list[Row], root: Path, *, env: object = None) -> list[RowResult]:
        created.append(root)
        assert root.is_dir()
        raise RuntimeError("run failed")

    monkeypatch.setattr(base_module, "run_rows", boom)
    with pytest.raises(RuntimeError, match="run failed"):
        _recheck(repo, base, [_failed("survives", Status.SURVIVED)])
    assert len(created) == 1
    listed = _worktrees(repo)
    assert listed == [repo.resolve()], listed
    assert not created[0].exists()


def test_only_a_failed_row_is_rerun_and_order_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path)
    _branch_commit(repo)
    seen: list[list[str]] = []
    real = base_module.run_rows

    def spy(rows: list[Row], root: Path, *, env: object = None) -> list[RowResult]:
        seen.append([row.id for row in rows])
        return real(rows, root, env=env)  # type: ignore[arg-type]  # env is the mapping or None

    monkeypatch.setattr(base_module, "run_rows", spy)
    killed = _failed("kills", Status.KILLED)
    results = _recheck(
        repo, base, [killed, _failed("survives", Status.SURVIVED)], env=NO_PLUGINS
    )
    assert seen == [["survives"]]
    assert [(r.row_id, r.status) for r in results] == [
        ("kills", Status.KILLED),
        ("survives", Status.BROKEN_ON_BASE),
    ]
    assert results[0] is killed
