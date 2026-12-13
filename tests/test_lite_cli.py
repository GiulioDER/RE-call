"""`recall index` and `recall search` on a `sqlite:///` DSN: no database server, no Docker.

Invariants and the failure each one catches:
- L1 `recall index` then `recall search` work on a lite DSN, and the search answers from the memo
  that was indexed.
- L2 `recall index` on a lite store fits and stores a calibration once the corpus can test itself,
  because a local install has nobody to run one by hand.
- L3 the generation route is refused on a lite DSN with a message that says why and what to set,
  before anything is opened.

Red proof, 2026-10-07, each failing in its intended assertion (JUnit XML), then restored and green:
- B1 (L1, L3) baseline `390447ec`, the commit before this wiring: `recall index` on a lite DSN
  raised from psycopg, so L1 failed "recall index did not index the lite store"; L3 failed
  "the generation route was not refused for the lite store".
- R1 (L2) the `ensure_calibrated` call after indexing removed: "indexing did not calibrate".
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from io import StringIO
from pathlib import Path

import pytest

from recall.cli import main as cli_main
from recall.lite import LiteStore
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_calibration import _write_memos

_MEMOS = {
    "rate.md": "# Rate limit\n\nThe public API rate limit is 100 requests per second per key.\n",
    "deploy.md": "# Deploy day\n\nDeploys go out on Tuesdays from the release branch.\n",
}


# `_run` stays importable under its old name: sibling test modules on other branches use it.
_run = run_cli


def _memos(root: Path, memos: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in memos.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def _dsn(tmp_path: Path) -> str:
    return "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()


def test_index_then_search_on_a_lite_dsn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """L1."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    indexed = _run([*base, "index", str(folder)])
    assert "indexed 2 chunks from 2 files" in indexed, f"recall index did not index the lite store: {indexed}"
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    found = _run([*base, "search", "what is the API rate limit", "-k", "2"])
    hits = [line for line in found.splitlines() if ".md" in line and "cos=" in line]
    assert hits and "rate.md" in hits[0], f"the search did not answer from the indexed memo: {found}"


def test_indexing_a_lite_store_calibrates_it(tmp_path: Path) -> None:
    """L2."""
    folder = tmp_path / "mem"
    _write_memos(folder, 48)  # distinct made-up subjects, so questions can be generated from them
    out = _run(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "index", str(folder)])
    assert "calibration: " in out, f"indexing did not calibrate: {out}"
    with LiteStore(tmp_path / "store" / "memory.db", dim=64) as store:
        assert store.latest_calibration_json() is not None, "indexing did not calibrate"


def test_lite_index_rechecks_embedder_binding_after_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-cli-index-rechecks-writer-binding"""
    from recall.backends import write_session
    from recall.cli_commands import index_cmd
    from recall.embeddings import HashingEmbedder
    from recall.index import IndexStats

    for name in ("RECALL_EMBEDDER", "RECALL_EMBED_PROFILE", "RECALL_SOURCE_POLICY_FILE"):
        monkeypatch.delenv(name, raising=False)
    embedder = HashingEmbedder(dim=64)
    db = tmp_path / "store" / "memory.db"
    with LiteStore(db, dim=embedder.dim) as store:
        store.record_embedder_spec("hashing", profile="")
        with store._write():
            store._conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [("embedder_model", embedder.name), ("embedder_dimension", str(embedder.dim))],
            )

    stages: list[str] = []

    @contextmanager
    def lane_after_switch(store: LiteStore, purpose: str, **kwargs: object) -> Iterator[None]:
        with LiteStore(db, dim=embedder.dim) as other, write_session(other, "prior index"):
            other.record_embedder_spec("other", profile="", model="other-64", dimension=embedder.dim)
        stages.append("switch")
        with write_session(store, purpose, **kwargs):
            yield

    def index_path(*args: object, **kwargs: object) -> IndexStats:
        stages.append("index")
        return IndexStats(files=1, chunks=1)

    monkeypatch.setattr(index_cmd, "_make_embedder", lambda _name: embedder)
    monkeypatch.setattr(index_cmd, "write_session", lane_after_switch)
    monkeypatch.setattr(index_cmd.Indexer, "index_path", index_path)
    monkeypatch.setattr(index_cmd, "_lite_index_upkeep", lambda *args: stages.append("upkeep"))
    folder = _memos(tmp_path / "mem", _MEMOS)

    out = _run(["--dsn", _dsn(tmp_path), "index", str(folder), "--no-commit-stamp"])

    assert stages == ["switch"], f"index or upkeep ran after the embedder changed: {stages}, {out}"
    assert "EXIT" in out and "retry" in out.lower(), out


def test_lite_index_reports_progress_before_an_interrupted_rescue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """red_proofs.toml#lite-index-progress-before-rescue"""
    from recall.lite import atomic

    before_rescue = ""

    def interrupt_rescue(*args: object, **kwargs: object) -> None:
        nonlocal before_rescue
        before_rescue = capsys.readouterr().out
        raise KeyboardInterrupt

    monkeypatch.setattr(atomic, "ensure_rescue_artifact", interrupt_rescue)
    folder = _memos(tmp_path / "mem", _MEMOS)

    with pytest.raises(KeyboardInterrupt):
        cli_main(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "index", str(folder)])

    assert "calibration: " in before_rescue and "stated facts " in before_rescue, before_rescue


def test_lite_index_does_not_force_a_stdout_flush_before_rescue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-index-preserves-stdout-buffering"""
    from recall.lite import atomic

    flushed = False

    class ClosedReader(StringIO):
        def flush(self) -> None:
            nonlocal flushed
            flushed = True
            raise BrokenPipeError("the pipe reader has exited")

    rescue_started = False

    def rescue(*args: object, **kwargs: object) -> None:
        nonlocal rescue_started
        rescue_started = True

    monkeypatch.setattr(atomic, "ensure_rescue_artifact", rescue)
    folder = _memos(tmp_path / "mem", _MEMOS)

    with monkeypatch.context() as output:
        output.setattr("sys.stdout", ClosedReader())
        with suppress(BrokenPipeError):
            cli_main(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "index", str(folder)])

    assert rescue_started, "an explicit stdout flush stopped upkeep before rescue"
    assert not flushed, "Lite index forced a flush on buffered stdout"


@pytest.mark.parametrize("rescue_fails", [False, True])
def test_lite_index_finishes_upkeep_before_raising_a_stdout_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rescue_fails: bool,
) -> None:
    """red_proofs.toml#lite-index-finishes-upkeep-after-stdout-error"""
    from recall.lite import atomic

    error = BrokenPipeError("the pipe reader has exited")

    class ClosedReader(StringIO):
        def write(self, text: str) -> int:
            if text.startswith("calibration: "):
                raise error
            return super().write(text)

    rescue_started: list[bool] = []
    def rescue(*_args, **_kwargs):
        rescue_started.append(True)
        if rescue_fails:
            raise OSError("the rescue output cannot be created")

    monkeypatch.setattr(atomic, "ensure_rescue_artifact", rescue)
    folder = _memos(tmp_path / "mem", _MEMOS)

    with monkeypatch.context() as output:
        output.setattr("sys.stdout", ClosedReader())
        with pytest.raises((BrokenPipeError, SystemExit)) as caught:
            cli_main(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "index", str(folder)])

    assert rescue_started, "a stdout write error stopped upkeep before rescue"
    assert caught.value is error


def test_lite_index_finishes_upkeep_after_the_summary_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-summary-output-error-preserves-upkeep"""
    from recall.lite import atomic

    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    error = BrokenPipeError("the pipe reader has exited")

    class ClosedReader(StringIO):
        def write(self, text: str) -> int:
            if text.startswith("indexed "):
                raise error
            return super().write(text)

    rescue_started: list[bool] = []
    monkeypatch.setattr(atomic, "ensure_rescue_artifact", lambda *args, **kwargs: rescue_started.append(True))
    folder = _memos(tmp_path / "mem", _MEMOS)

    with monkeypatch.context() as output:
        output.setattr("sys.stdout", ClosedReader())
        with pytest.raises(BrokenPipeError) as caught:
            cli_main(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "index", str(folder), "--no-commit-stamp"])

    assert rescue_started, "the failed index summary stopped upkeep before rescue"
    assert caught.value is error


def test_the_generation_route_is_refused_on_a_lite_dsn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """L3."""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    out = _run(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "search", "anything"])
    assert "has no generations" in out and "RECALL_INDEX_MODE=legacy" in out, (
        f"the generation route was not refused for the lite store: {out}"
    )
    assert not (tmp_path / "store" / "memory.db").exists(), "the refused command still created the store"
