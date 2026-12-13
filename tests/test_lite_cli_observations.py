"""`recall observations list|remove` on a lite store."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from recall.fact_observations import Observation, SQLiteObservationStore, new_observation_id
from recall.lite import LiteStore
from tests.lite_cli_support import _offline, run_cli  # noqa: F401 (the autouse fixture, by name)

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def test_list_then_remove_then_remove_again(tmp_path: Path) -> None:
    """red_proofs.toml#observation-remove-writes-nothing"""
    path = tmp_path / "memory.db"
    dsn = "sqlite:///" + path.as_posix()
    empty = LiteStore(path, dim=4, tenant="default")
    empty.close()
    listed = json.loads(run_cli(["--dsn", dsn, "observations", "list"]))
    assert listed == {"observations": [], "tenant_id": "default"}
    assert "recall_fact_observations" not in {
        row[0] for row in sqlite3.connect(path).execute("SELECT name FROM sqlite_master")
    }, "a read created the table"

    with LiteStore(path, dim=4, tenant="default") as store:
        target = SQLiteObservationStore(store).append(Observation(
            observation_id=new_observation_id(), tenant_id="default", row_kind="observed",
            namespace="ops", subject="billing service", predicate="port", recorded_at=NOW,
            writer="stdio", value=5433, observed_at=NOW, probe="port", method="probe port",
        ))
    listed = json.loads(run_cli(["--dsn", dsn, "observations", "list"]))
    assert [(o["observation_id"], o["live"]) for o in listed["observations"]] == [(target.observation_id, True)]

    removed = json.loads(run_cli(["--dsn", dsn, "observations", "remove", target.observation_id]))
    assert removed["removed"] == target.observation_id
    listed = json.loads(run_cli(["--dsn", dsn, "observations", "list"]))
    assert [o["live"] for o in listed["observations"]] == [False, False]
    again = run_cli(["--dsn", dsn, "observations", "remove", target.observation_id])
    assert "already removed; nothing was written" in again and "EXIT" in again
    unknown = run_cli(["--dsn", dsn, "observations", "remove", "obs_" + "0" * 32])
    assert "not an observation of tenant 'default'" in unknown


def test_list_keeps_existing_observation_schema(tmp_path: Path) -> None:
    """red_proofs.toml#lite-observations-list-keeps-existing-schema"""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=4, tenant="default") as store:
        target = SQLiteObservationStore(store).append(Observation(
            observation_id=new_observation_id(), tenant_id="default", row_kind="observed",
            namespace="ops", subject="billing service", predicate="port", recorded_at=NOW,
            writer="stdio", value=5433, observed_at=NOW, probe="port", method="probe port",
        ))
        with store._write():
            store._conn.execute("DROP INDEX recall_fact_observations_key_idx")

    output = run_cli(["--dsn", "sqlite:///" + path.as_posix(), "observations", "list"])

    report = json.loads(output)
    assert [(row["observation_id"], row["live"]) for row in report["observations"]] == [
        (target.observation_id, True)
    ]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        restored = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?",
            ("recall_fact_observations_key_idx",),
        ).fetchone()
    assert restored is None, "listing observations recreated a missing index"


def test_observe_runs_the_local_registry_and_prints_a_signed_observation(
    tmp_path: Path, monkeypatch
) -> None:
    """red_proofs.toml#observation-observe-signs-server-provenance"""
    from datetime import UTC, datetime

    from recall.fact_probes import verify_signed

    home = tmp_path / "home"
    (home / ".recall").mkdir(parents=True)
    reading = tmp_path / "port.txt"
    reading.write_text("listening on 5433\n", encoding="utf-8")
    (home / ".recall" / "probes.toml").write_text(
        '[[probe]]\nid = "port"\ntenant = "default"\nnamespace = "ops"\n'
        'subject = "billing service"\npredicate = "port"\nkind = "file"\n'
        f"path = {json.dumps(str(reading))}\n"
        'parser = "number"\npattern = "on (\\\\d+)"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    missing = run_cli(["observe", "port"])
    assert "probe.key cannot be read" in missing and "nothing was signed" in missing

    (home / ".recall" / "probe.key").write_bytes(b"k" * 32)
    printed = json.loads(run_cli(["observe", "port"]))
    assert printed["observation"]["value"] == 5433
    assert printed["observation"]["provenance"] == "captured-local"
    back = verify_signed(printed["signed"], b"k" * 32, now=datetime.now(UTC))
    assert (back.value, back.provenance, back.probe) == (5433, "captured-local", "port")
    assert "is not in" in run_cli(["observe", "nope"])
