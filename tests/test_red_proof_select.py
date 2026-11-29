"""Row selection against a base: which ledger rows does a change touch.

Red proof, recorded 2026-11-29 (before the ledger exists, so recorded here). Each mutation was
applied to `scripts/red_proof/select.py`, the exact test run, and the file restored:

- `test_an_edit_inside_the_symbol_selects_the_row`: in `_symbol_edited`, `bool(lines & set(span))`
  replaced by `False`; fails at `assert [r.id for r in selected] == ["alpha"]` (got `[]`).
- `test_an_edit_outside_the_symbol_selects_nothing`: in `select_rows`, the `_symbol_edited` call
  replaced by `row.target in changed_files` (any edit to the file selects); fails at
  `assert selected == []` (got both rows).
- `test_a_pure_deletion_inside_the_symbol_selects_the_row`: in `changed_lines`, `if count == 0:`
  replaced by `if False:` (the `+N,0` branch never runs); fails at
  `assert ids == ["alpha"]` (got `[]`).
- `test_an_edited_row_and_a_new_row_are_selected`: in `select_rows`, `base_rows.get(row.id) != row`
  replaced by `row.id not in base_rows` (an edited row no longer counts); fails at
  `assert ids == ["alpha", "gamma"]` (got `["gamma"]`).
- `test_a_changed_test_file_selects_rows_that_name_its_nodes`: the node file check replaced by
  `False`; fails at `assert ids == ["beta"]` (got `[]`).
- `test_a_changed_conftest_selects_every_row`: the `conftest.py` clause of `_runs_everything`
  removed; fails at `assert ids == ["alpha", "beta"]` (got `[]`).
- `test_a_change_under_the_runner_directory_selects_every_row`: the `RUNNER_DIRECTORY` clause of
  `_runs_everything` removed; fails at `assert ids == ["alpha", "beta"]` (got `[]`).
- `test_an_unreadable_ledger_at_base_selects_every_row`: in `select_rows`, the reason
  `ALL_UNREADABLE` replaced by `"changed"`; fails at
  `assert reason == "all: ledger at base unreadable"`.
- `test_a_missing_ledger_at_base_selects_every_row`: in `_ledger_at_base`, a missing ledger
  returning `{}` replaced by returning the current rows; fails at `assert ids == ["alpha", "beta"]`
  (got `[]`).
- `test_an_empty_target_file_new_since_base_selects_its_row`: in `select_rows`, the clause
  `not _exists_at(root, merge_base, row.target)` replaced by `False`; fails at
  `assert ids == ["other"]` (got `[]`). An empty file has no hunk, so only this rule sees it.
- `test_a_target_absent_at_the_merge_base_selects_its_row_though_base_has_it`: in `select_rows`,
  `_exists_at(root, merge_base, row.target)` replaced by `_exists_at(root, base, row.target)`;
  fails at `assert ids == ["other"]` (got `[]`).
- `test_a_target_deleted_at_head_selects_its_row`: in `_symbol_edited`, the deleted-at-HEAD early
  `return True` replaced by `return False`; fails at `assert ids == ["alpha", "beta"]` (got `[]`).
  Without the early return the pre-fix code raised `RuntimeError` from `git show HEAD:...`.
- `test_a_test_file_with_a_space_in_its_path_selects_its_row`: in `select_rows`, the NUL split of
  `git diff --name-only -z` replaced by `.split()`; fails at `assert ids == ["spaced"]`.
- `test_a_non_utf8_target_does_not_stop_the_selection`: in `_git`, `errors="replace"` replaced by
  `errors="strict"`; the test fails with `TypeError: expected string or bytes-like object, got
  'NoneType'` after the reader thread's `UnicodeDecodeError` (0xe9) leaves `_git` stdout empty. That
  is an exception from the production call, not an assertion: the defect is the crash itself.
- `test_changed_lines_reads_added_modified_and_deleted_hunks` shares the `count == 0` mutation with
  the deletion test and fails at its `==` assertion on the returned set.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.red_proof.rows import load_ledger
from scripts.red_proof.select import changed_lines, select_rows

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]

MODULE = """\
def alpha(x):
    first = 1
    second = 2
    return x + first + second


def beta(x):
    marker = 3
    return x + marker
"""

ROW = """\
[[proof]]
id = "{id}"
label = "{id} label"
target = "{target}"
symbol = "{symbol}"
find = "{find}"
replace = "{replace}"
tests = ["{test}"]
recorded = "2026-11-29"
"""

ALPHA = ROW.format(
    id="alpha",
    target="pkg/mod.py",
    symbol="alpha",
    find="    first = 1",
    replace="    first = 9",
    test="tests/test_alpha.py::test_alpha",
)
BETA = ROW.format(
    id="beta",
    target="pkg/mod.py",
    symbol="beta",
    find="    marker = 3",
    replace="    marker = 9",
    test="tests/test_beta.py::test_beta",
)
GAMMA = ROW.format(
    id="gamma",
    target="pkg/mod.py",
    symbol="beta",
    find="    return x + marker",
    replace="    return marker",
    test="tests/test_gamma.py::test_gamma",
)
LEDGER = "ledger.toml"


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        [*GIT, "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def commit(root: Path, message: str) -> str:
    git(root, "add", "--all")
    git(root, "commit", "-m", message)
    return git(root, "rev-parse", "HEAD")


def make_repo(root: Path, ledger_text: str | None = ALPHA + BETA) -> str:
    git(root, "init", "-q")
    write(root, "pkg/mod.py", MODULE)
    for name in ("alpha", "beta", "gamma"):
        write(root, f"tests/test_{name}.py", f"def test_{name}():\n    pass\n")
    write(root, "tests/conftest.py", "VALUE = 1\n")
    write(root, "scripts/red_proof/runner.py", "VALUE = 1\n")
    if ledger_text is not None:
        write(root, LEDGER, ledger_text)
    return commit(root, "base")


def selected_ids(root: Path, base: str) -> tuple[list[str], str]:
    rows = load_ledger(root / LEDGER)
    selected, reason = select_rows(rows, base, root, root / LEDGER)
    return [row.id for row in selected], reason


def test_changed_lines_reads_added_modified_and_deleted_hunks() -> None:
    diff = "@@ -3 +3 @@\n-a\n+b\n@@ -7,0 +8,2 @@\n+c\n+d\n@@ -12,2 +13,0 @@\n-e\n-f\n"
    assert changed_lines(diff) == {3, 8, 9, 13, 14}


def test_an_edit_inside_the_symbol_selects_the_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "pkg/mod.py", MODULE.replace("first = 1", "first = 5"))
    commit(tmp_path, "edit alpha")
    selected, reason = select_rows(
        load_ledger(tmp_path / LEDGER), base, tmp_path, tmp_path / LEDGER
    )
    assert [r.id for r in selected] == ["alpha"]
    assert reason == "changed"


def test_an_edit_outside_the_symbol_selects_nothing(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "pkg/mod.py", "VALUE = 1\n\n\n" + MODULE)
    commit(tmp_path, "add a constant above both symbols")
    selected, reason = select_rows(
        load_ledger(tmp_path / LEDGER), base, tmp_path, tmp_path / LEDGER
    )
    assert selected == []
    assert reason == "none"


def test_a_pure_deletion_inside_the_symbol_selects_the_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "pkg/mod.py", MODULE.replace("    second = 2\n", ""))
    commit(tmp_path, "delete a line of alpha")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha"]
    assert reason == "changed"


def test_an_edited_row_and_a_new_row_are_selected(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    edited_alpha = ALPHA.replace('replace = "    first = 9"', 'replace = "    first = 8"')
    write(tmp_path, LEDGER, edited_alpha + BETA + GAMMA)
    commit(tmp_path, "edit alpha, add gamma")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "gamma"]
    assert reason == "changed"


def test_a_changed_test_file_selects_rows_that_name_its_nodes(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "tests/test_beta.py", "def test_beta():\n    assert True\n")
    commit(tmp_path, "edit beta's test")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["beta"]
    assert reason == "changed"


def test_a_changed_conftest_selects_every_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "tests/conftest.py", "VALUE = 2\n")
    commit(tmp_path, "edit conftest")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "beta"]
    assert reason == "all: runner or conftest changed"


def test_a_change_under_the_runner_directory_selects_every_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    write(tmp_path, "scripts/red_proof/runner.py", "VALUE = 2\n")
    commit(tmp_path, "edit the runner")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "beta"]
    assert reason == "all: runner or conftest changed"


def test_an_unreadable_ledger_at_base_selects_every_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path, ledger_text="[[proof]\nnot toml")
    write(tmp_path, LEDGER, ALPHA + BETA)
    commit(tmp_path, "repair the ledger")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "beta"]
    assert reason == "all: ledger at base unreadable"


def test_an_empty_target_file_new_since_base_selects_its_row(tmp_path: Path) -> None:
    other = ALPHA.replace('id = "alpha"', 'id = "other"').replace("pkg/mod.py", "pkg/other.py")
    base = make_repo(tmp_path, ledger_text=ALPHA + other)
    write(tmp_path, "pkg/other.py", "")
    commit(tmp_path, "add the empty target the ledger already named")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["other"]
    assert reason == "changed"


def test_a_target_absent_at_the_merge_base_selects_its_row_though_base_has_it(
    tmp_path: Path,
) -> None:
    other = ALPHA.replace('id = "alpha"', 'id = "other"').replace("pkg/mod.py", "pkg/other.py")
    ledger_text = ALPHA + BETA + other
    make_repo(tmp_path)
    git(tmp_path, "branch", "side")
    write(tmp_path, "pkg/other.py", MODULE)
    write(tmp_path, LEDGER, ledger_text)
    base = commit(tmp_path, "base side adds the target and the row")
    git(tmp_path, "checkout", "-q", "side")
    write(tmp_path, "pkg/other.py", "")
    write(tmp_path, LEDGER, ledger_text)
    commit(tmp_path, "branch adds the target empty, with the same row")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["other"]
    assert reason == "changed"


def test_a_target_deleted_at_head_selects_its_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    (tmp_path / "pkg" / "mod.py").unlink()
    commit(tmp_path, "delete the target")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "beta"]
    assert reason == "changed"


def test_a_test_file_with_a_space_in_its_path_selects_its_row(tmp_path: Path) -> None:
    spaced = BETA.replace('id = "beta"', 'id = "spaced"').replace(
        "tests/test_beta.py::test_beta", "tests/with space/test_s.py::test_s"
    )
    base = make_repo(tmp_path, ledger_text=ALPHA + spaced)
    write(tmp_path, "tests/with space/test_s.py", "def test_s():\n    pass\n")
    commit(tmp_path, "add the test file")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["spaced"]
    assert reason == "changed"


def test_a_non_utf8_target_does_not_stop_the_selection(tmp_path: Path) -> None:
    base = make_repo(tmp_path)
    edited = MODULE.replace("first = 1", "first = 5  # caf\xe9")
    (tmp_path / "pkg" / "mod.py").write_bytes(edited.encode("latin-1"))
    commit(tmp_path, "edit alpha with a latin-1 byte")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha"]
    assert reason == "changed"


def test_a_missing_ledger_at_base_selects_every_row(tmp_path: Path) -> None:
    base = make_repo(tmp_path, ledger_text=None)
    write(tmp_path, LEDGER, ALPHA + BETA)
    commit(tmp_path, "add the ledger")
    ids, reason = selected_ids(tmp_path, base)
    assert ids == ["alpha", "beta"]
    assert reason == "changed"
