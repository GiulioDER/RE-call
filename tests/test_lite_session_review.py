"""Session review exercises local archive admission, ranking and release boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recall.cli import main
from recall.embeddings import HashingEmbedder
from recall.lite.session_review import ARCHIVE_TENANT, _fuse
from recall.lite.store import LiteStore, LiteStoreError
from tests.lite_cli_support import _offline  # noqa: F401  # autouse fixture
from tests.lite_cli_support import run_cli


def _write_export(root: Path, *sessions: dict[str, str]) -> Path:
    export = root / "sessions.jsonl"
    export.write_text("".join(json.dumps(session) + "\n" for session in sessions), encoding="utf-8")
    return export


def _build_args(export: Path, archive: Path) -> list[str]:
    return ["lite", "session-review", "build", "--export", str(export), "--archive", str(archive),
            "--model", "hashing"]


def test_fusion_combines_session_positions() -> None:
    """red_proofs.toml#session-review-fusion-counts-both-lanes"""
    # Agreement beats either lane's first choice. One-lane ties break by input position.
    assert _fuse([2, 8, 3], [1, 8, 4]) == [8, 1, 2, 3, 4]
    assert _fuse(list(range(1, 22)), [21])[-1] == 20


def test_session_review_cli_uses_same_character_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#session-review-bounds-full-session-bodies"""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    sessions = [
        {"source": "new", "date": "2026-03-02T00:00:00+02:00", "title": "Cobalt cobalt cobalt",
         "body": "Cobalt decision is now 4.\n\n"},
        {"source": "old", "date": "2026-02-01", "title": "Cobalt",
         "body": "Old cobalt decision was 2. \n\n" + "η " * 17_000},
    ]
    export = _write_export(tmp_path, *sessions)
    archive = tmp_path / "session.sqlite"
    main(_build_args(export, archive))
    assert json.loads(capsys.readouterr().out)["status"] == "built"
    before = archive.read_bytes()
    for arm in ("bm25", "hybrid", "fusion"):
        main(["lite", "session-review", "search", "--archive", str(archive), "--arm", arm, "cobalt"])
        review = json.loads(capsys.readouterr().out)
        rows = review["sessions"]
        assert review["status"] == "historical_unverified"
        assert review["arm"] == arm
        assert review["body_budget"] == 33_000
        assert sum(len(row["body"]) for row in rows) == review["body_characters"] == 33_000
        assert rows[0]["source"] == "old"
        assert rows[0]["truncated"] is True
        assert rows[0]["body"].startswith(sessions[1]["body"][:27])
        assert [row["date"] for row in rows] == sorted(row["date"] for row in rows)
        if arm == "bm25":
            assert [(row["source"], row["rank"]) for row in rows] == [("old", 2), ("new", 1)]
    assert archive.read_bytes() == before
    assert {path.name for path in tmp_path.iterdir()} == {export.name, archive.name}


def test_session_review_build_refuses_duplicates_and_existing_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#session-review-archive-refuses-duplicate-sources"""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    session = {"source": "one", "date": "2026-12-13", "title": "Example", "body": "An archived decision."}
    archive = tmp_path / "session.sqlite"
    export = _write_export(tmp_path, session, session)
    assert run_cli(_build_args(export, archive)).endswith(
        "EXIT: recall lite session-review: archive source identifiers must be unique"
    )
    assert not archive.exists()
    main(_build_args(_write_export(tmp_path, session), archive))
    before = archive.read_bytes()
    assert run_cli(_build_args(export, archive)).endswith(
        "EXIT: recall lite session-review: choose a new archive path"
    )
    assert archive.read_bytes() == before


def test_session_review_fusion_recovers_a_session_the_fixed_hybrid_pool_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#session-review-hybrid-keeps-the-measured-pool"""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    sessions = [
        {"source": "repeated", "date": "2026-03-01", "title": "", "body": "Cobalt decision.\n\n" * 1_500},
        {"source": "brief", "date": "2026-03-02", "title": "", "body": "The cobalt change came later."},
    ]
    archive = tmp_path / "session.sqlite"
    main(_build_args(_write_export(tmp_path, *sessions), archive))
    assert json.loads(capsys.readouterr().out)["chunks"] > 20

    found = {}
    for arm in ("hybrid", "fusion"):
        main(["lite", "session-review", "search", "--archive", str(archive), "--arm", arm, "cobalt decision"])
        found[arm] = {row["source"] for row in json.loads(capsys.readouterr().out)["sessions"]}
    assert found == {"hybrid": {"repeated"}, "fusion": {"repeated", "brief"}}


def test_session_review_archive_refuses_serving_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#session-review-archive-refuses-serving-store"""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    archive = tmp_path / "session.sqlite"
    session = {"source": "one", "date": "2026-03-01", "title": "", "body": "Cobalt decision."}
    main(_build_args(_write_export(tmp_path, session), archive))
    before = archive.read_bytes()

    try:
        with LiteStore(archive, dim=HashingEmbedder(dim=64).dim, tenant=ARCHIVE_TENANT):
            refusal = None
    except LiteStoreError as exc:
        refusal = str(exc)
    assert refusal == "this file is a session archive, use recall lite session-review"
    assert archive.read_bytes() == before
