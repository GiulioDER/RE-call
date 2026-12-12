"""Lite fact erasure previews report against the existing store."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from recall.lite.facts import LiteEvidenceCardStore
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # pytest registers the autouse fixture by import
from tests.test_fact_current import PARIS, TENANT, apply, card, lite


def test_lite_provenance_erase_preview_leaves_schema_untouched(tmp_path: Path) -> None:
    """red_proofs.toml#lite-provenance-erase-preview-keeps-existing-schema"""
    path = tmp_path / "facts.db"
    with lite(path) as (store, ledger):
        LiteEvidenceCardStore(store).put((card(PARIS, "preview.md"),))
        apply(ledger, PARIS, "preview", source="preview.md")
        with store._write():
            store._conn.execute("DROP INDEX recall_fact_current_events_key_idx")

    output = run_cli(["--dsn", "sqlite:///" + path.as_posix(), "--tenant", TENANT, "provenance", "erase"])

    report = json.loads(output)
    assert report["dry_run"] is True
    assert report["facts_redacted"] == report["cards_redacted"] == 1, report
    assert report["redaction_id"] is None, report
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        restored = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?",
            ("recall_fact_current_events_key_idx",),
        ).fetchone()
    assert restored is None, "the erasure preview recreated a missing index"


def test_lite_provenance_erase_preview_refuses_unreadable_card(tmp_path: Path) -> None:
    """red_proofs.toml#lite-erase-preview-keeps-card-parse-failure"""
    path = tmp_path / "facts.db"
    with lite(path) as (store, ledger):
        LiteEvidenceCardStore(store).put((card(PARIS, "preview.md"),))
        apply(ledger, PARIS, "preview", source="preview.md")
        with store._write():
            store._conn.execute(
                "INSERT INTO recall_evidence_cards (card_id, tenant_id, generation_id, chunk_id, source_digest, card) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("unreadable-card", TENANT, "synthetic-generation", "synthetic-chunk", "synthetic-digest", "{"),
            )

    output = run_cli(["--dsn", "sqlite:///" + path.as_posix(), "--tenant", TENANT, "provenance", "erase"])

    assert output.lstrip().startswith(("EXIT:", "RAISED:")), output
    assert "JSON" in output, output
