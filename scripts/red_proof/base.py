"""Tell a row broken on the merge base from one this change broke.

A row that did not kill its mutation on the branch is run again on the merge base, but only when
the ledger at the merge base holds an identical row (every field equal). If it survives or is stale
there too, the row was already broken before this change and its result becomes `BROKEN_ON_BASE`.
A row that is absent or different at the merge base keeps the branch result, and so does a row the
base kills or cannot decide (inconclusive): a base run that decided nothing is no evidence the row
was broken there. One temporary worktree at the merge base serves every rechecked row and is
always removed.
The base sources run with this branch's runner. Standard library only.

Red proof for `tests/test_red_proof_base.py`: see that module's docstring.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from scripts.red_proof.classify import Status
from scripts.red_proof.rows import Row
from scripts.red_proof.run import RowResult, run_rows
from scripts.red_proof.select import git, git_ok, ledger_at_base, merge_base

RECHECKED = (Status.STALE, Status.SURVIVED, Status.INCONCLUSIVE)
BROKEN_THERE = (Status.STALE, Status.SURVIVED)


def _broken_on_base(result: RowResult, commit: str, on_base: RowResult) -> RowResult:
    reason = f"broken on base {commit[:9]}: {on_base.status.value}: {on_base.reason}"
    return replace(result, status=Status.BROKEN_ON_BASE, reason=reason)


def recheck_on_base(
    failed: list[RowResult],
    rows: list[Row],
    base: str,
    root: Path,
    ledger: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> list[RowResult]:
    commit = merge_base(root, base)
    base_rows = ledger_at_base(root, commit, ledger) or {}
    by_id = {row.id: row for row in rows}
    candidates = [
        by_id[result.row_id]
        for result in failed
        if result.status in RECHECKED
        and result.row_id in by_id
        and base_rows.get(result.row_id) == by_id[result.row_id]
    ]
    if not candidates:
        return list(failed)
    try:
        with tempfile.TemporaryDirectory(prefix="red-proof-base-") as parent:
            checkout = Path(parent) / "base"
            git_ok(root, "worktree", "add", "--detach", str(checkout), commit)
            try:
                on_base = {r.row_id: r for r in run_rows(candidates, checkout, env=env)}
            finally:
                git(root, "worktree", "remove", "--force", str(checkout))
    finally:
        git(root, "worktree", "prune")
    return [
        _broken_on_base(result, commit, on_base[result.row_id])
        if result.row_id in on_base and on_base[result.row_id].status in BROKEN_THERE
        else result
        for result in failed
    ]
