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


def _run_final_dump(sessions: int) -> subprocess.CompletedProcess[str]:
    """Run the guide's block with a `psql` that reports `sessions` and a `pg_dump` that reports its setting."""
    stubs = f"""
    ADMIN=postgresql://test@example.invalid
    LIMIT=none
    psql() {{
      case "$*" in
        *"CONNECTION LIMIT 0"*) LIMIT=0 ;;
        *) printf '%s\\n' {sessions} ;;
      esac
    }}
    pg_dump() {{ printf 'dump invoked, limit %s, umask %s\\n' "$LIMIT" "$(umask)"; }}
    """
    bash = "bash"
    if sys.platform == "win32":
        from benchmarks.agent_ab.checkers._run import git_bash

        bash = str(git_bash())
    return subprocess.run(
        [bash, "--noprofile", "--norc", "-c", f"umask 022\n{stubs}\n{_final_dump_command()}"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )


def test_final_dump_runs_only_after_tenant_sessions_are_gone() -> None:
    """A planned dump requires drained tenant sessions.

    red_proofs.toml#tenant-final-dump-skips-drain-check.
    """
    active = _run_final_dump(sessions=1)
    assert "dump invoked" not in active.stdout, "the final dump started with a tenant session open"
    assert active.returncode == 1, active.stderr

    drained = _run_final_dump(sessions=0)
    assert drained.returncode == 0, drained.stderr
    assert "dump invoked" in drained.stdout


def test_final_dump_runs_with_the_tenant_database_closed_to_clients() -> None:
    """A client that reconnects after the dump would write rows the replacement never gets.

    red_proofs.toml#tenant-final-dump-leaves-clients-able-to-connect.
    """
    assert "limit 0," in _run_final_dump(sessions=0).stdout


def test_final_dump_file_is_readable_by_its_owner_only() -> None:
    """The dump holds every row of the tenant. red_proofs.toml#tenant-final-dump-leaves-the-file-readable."""
    assert "umask 0077" in _run_final_dump(sessions=0).stdout
