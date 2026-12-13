"""Read-only Lite provenance commands use the schema already present in the store."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tests.fact_fixtures import NOW
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # pytest registers the autouse fixture by import
from tests.test_fact_current import PARIS, TENANT, apply, lite


def _schema(path: Path) -> list[tuple[str, str, str | None]]:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(
            "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()


def test_lite_provenance_rebuild_check_keeps_existing_schema(tmp_path: Path) -> None:
    """red_proofs.toml#lite-provenance-rebuild-check-keeps-existing-schema"""
    path = tmp_path / "facts.db"
    with lite(path) as (store, ledger):
        apply(ledger, PARIS, "r1")
        with store._write():
            store._conn.execute("DROP INDEX recall_fact_current_events_key_idx")
    before = _schema(path)

    output = run_cli([
        "--dsn", "sqlite:///" + path.as_posix(), "--tenant", TENANT,
        "provenance", "rebuild", "--check", "--verify",
    ])

    assert output.startswith("{") and "\nEXIT:" not in output, output
    report = json.loads(output)
    assert report["action"] == "check"
    assert report["verify"]["matches"] is True
    assert _schema(path) == before


def test_lite_provenance_current_keeps_existing_schema(tmp_path: Path) -> None:
    """red_proofs.toml#lite-provenance-current-keeps-existing-schema"""
    path = tmp_path / "facts.db"
    with lite(path) as (store, ledger):
        apply(ledger, PARIS, "current")
        with store._write():
            store._conn.execute("DROP INDEX recall_fact_current_events_key_idx")
    before = _schema(path)

    output = run_cli([
        "--dsn", "sqlite:///" + path.as_posix(), "--tenant", TENANT,
        "provenance", "current", "--as-of", NOW.isoformat(),
    ])

    report = json.loads(output)
    assert [row["fact"]["object"] for row in report["facts"]] == [PARIS.object], report
    assert _schema(path) == before
