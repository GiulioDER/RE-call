"""Exercise the documented final dump command with fake PostgreSQL clients."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GUIDE = Path(__file__).parents[1] / "docs" / "TENANT_DATABASES.md"


def _final_dump_command() -> str:
    section = GUIDE.read_text(encoding="utf-8").split("\n## Back up and restore\n", 1)[1]
    command = section.split("\n```bash\n", 1)[1].split("\n```", 1)[0]
    return command


def test_final_dump_runs_only_after_tenant_sessions_are_gone() -> None:
    """A planned dump requires drained tenant sessions.

    red_proofs.toml#tenant-final-dump-skips-drain-check.
    """
    command = _final_dump_command()
    stubs = """
    ADMIN=postgresql://test@example.invalid
    psql() { printf '%s\\n' "$SESSION_COUNT"; }
    pg_dump() { printf 'dump invoked\\n'; }
    """
    bash = "bash"
    if sys.platform == "win32":
        from benchmarks.agent_ab.checkers._run import git_bash

        bash = str(git_bash())

    active = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", f"SESSION_COUNT=1\n{stubs}\n{command}"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    assert "dump invoked" not in active.stdout, "the final dump started with a tenant session open"
    assert active.returncode == 1, active.stderr

    drained = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", f"SESSION_COUNT=0\n{stubs}\n{command}"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    assert drained.returncode == 0, drained.stderr
    assert "dump invoked" in drained.stdout
