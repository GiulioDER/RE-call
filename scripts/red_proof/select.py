"""Select the ledger rows a change touches, against a base commit.

A row is selected when a changed line falls inside its symbol, when the row itself differs from the
ledger at the base, or when a file holding one of its test nodes changed. A change to the runner or
to a `conftest.py` under `tests/` selects every row, as does a ledger at the base that cannot be
read. Standard library only.

Red proof for `tests/test_red_proof_select.py`: see that module's docstring for the mutation and
the failure of each test.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

from scripts.red_proof.rows import LedgerError, Row, parse_ledger, symbol_span

RUNNER_FILE = "scripts/red_proof_ledger.py"
RUNNER_DIRECTORY = "scripts/red_proof/"
ALL_CHANGED = "all: runner or conftest changed"
ALL_UNREADABLE = "all: ledger at base unreadable"

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def changed_lines(diff_text: str) -> set[int]:
    """New-file lines added or modified; a pure deletion `+N,0` counts lines N and N + 1."""
    lines: set[int] = set()
    for match in _HUNK.finditer(diff_text):
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count == 0:
            lines.update((start, start + 1))
        else:
            lines.update(range(start, start + count))
    return lines


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def git_ok(root: Path, *args: str) -> str:
    result = git(root, *args)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _runs_everything(changed_files: set[str]) -> bool:
    return any(
        name == RUNNER_FILE
        or name.startswith(RUNNER_DIRECTORY)
        or (name.startswith("tests/") and name.rsplit("/", 1)[-1] == "conftest.py")
        for name in changed_files
    )


def _exists_at(root: Path, revision: str, path: str) -> bool:
    return git(root, "cat-file", "-e", f"{revision}:{path}").returncode == 0


def ledger_at_base(root: Path, base: str, ledger: Path) -> dict[str, Row] | None:
    """Rows of the ledger at the base by id; empty when it did not exist, None when unreadable."""
    relative = ledger.resolve().relative_to(root.resolve()).as_posix()
    shown = git(root, "show", f"{base}:{relative}")
    if shown.returncode != 0:
        return {}
    try:
        return {row.id: row for row in parse_ledger(shown.stdout)}
    except (tomllib.TOMLDecodeError, LedgerError):
        return None


def merge_base(root: Path, base: str) -> str:
    return git_ok(root, "merge-base", base, "HEAD").strip()


def _symbol_edited(row: Row, base: str, root: Path) -> bool:
    if not _exists_at(root, "HEAD", row.target):
        return True
    diff = git_ok(root, "diff", "-U0", f"{base}...HEAD", "--", row.target)
    lines = changed_lines(diff)
    if not lines:
        return False
    source = git_ok(root, "show", f"HEAD:{row.target}")
    try:
        span = symbol_span(source, row.symbol)
    except (SyntaxError, ValueError):
        return True
    return span is None or bool(lines & set(span))


def select_rows(rows: list[Row], base: str, root: Path, ledger: Path) -> tuple[list[Row], str]:
    names = git_ok(root, "diff", "--name-only", "-z", f"{base}...HEAD")
    changed_files = {name for name in names.split("\0") if name}
    if _runs_everything(changed_files):
        return list(rows), ALL_CHANGED
    base_rows = ledger_at_base(root, base, ledger)
    if base_rows is None:
        return list(rows), ALL_UNREADABLE
    base_commit = merge_base(root, base)
    at_base: dict[str, bool] = {}

    def exists_at_base(target: str) -> bool:
        if target not in at_base:
            at_base[target] = _exists_at(root, base_commit, target)
        return at_base[target]

    selected = [
        row
        for row in rows
        if base_rows.get(row.id) != row
        or not exists_at_base(row.target)
        or any(test.split("::", 1)[0] in changed_files for test in row.tests)
        or (row.target in changed_files and _symbol_edited(row, base, root))
    ]
    return selected, "changed" if selected else "none"
