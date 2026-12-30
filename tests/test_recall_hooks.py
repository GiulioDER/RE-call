"""Tests for the hook processes themselves.

Two properties matter more than any output these produce. They must **fail open**, because a hook
that runs before every session must never be the reason Claude does not start, and they must not
import the `recall` package, because that costs about a second of every session launch.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import recall_hooks


def _configure(tmp_path: Path, monkeypatch: Any, **values: Any) -> Path:
    config = tmp_path / "recall-hook.json"
    # Fixture alignment: installed local configurations carry an absolute project root.
    # Existing behavior assertions are unchanged. Missing-root refusal has a separate test.
    values.setdefault("project_root", str(tmp_path))
    config.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setattr("recall_hooks.config.config_path", lambda: config)
    return config


def test_session_start_says_nothing_without_a_config(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("recall_hooks.config.config_path", lambda: tmp_path / "absent.json")
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert recall_hooks.session_start({"cwd": str(tmp_path)}) == 0
    assert sys.stdout.getvalue() == ""


def test_session_start_says_nothing_when_the_corpus_is_empty(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _configure(tmp_path, monkeypatch, dsn="postgresql://h/db", chunks=0)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert recall_hooks.session_start({"cwd": str(tmp_path)}) == 0
    assert sys.stdout.getvalue() == ""


def test_session_start_emits_the_documented_envelope(tmp_path: Path, monkeypatch: Any) -> None:
    _configure(tmp_path, monkeypatch, dsn="postgresql://h/db", chunks=1847)
    monkeypatch.setattr(sys, "stdout", io.StringIO())

    assert recall_hooks.session_start({"cwd": "C:/proj/demo"}) == 0

    emitted = json.loads(sys.stdout.getvalue())["hookSpecificOutput"]
    assert emitted["hookEventName"] == "SessionStart"
    assert "1847" in emitted["additionalContext"]
    assert "demo" in emitted["additionalContext"]


def test_session_start_guides_upcoming_answers_after_present_abstention(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """red_proofs.toml#hook-session-start-loses-upcoming-answers"""
    _configure(tmp_path, monkeypatch, chunks=12)
    monkeypatch.setattr(sys, "stdout", io.StringIO())

    assert recall_hooks.session_start({"cwd": str(tmp_path)}) == 0

    context = json.loads(sys.stdout.getvalue())["hookSpecificOutput"]["additionalContext"]
    assert "`abstained: true` as no supported answer about the present" in context
    assert (
        "use a hit listed in `upcoming.candidates` only when that date " "is inside the hit's own period"
        in context
    )
    assert "In a non-degraded search, for a question about a later date" in context
    assert "Cite its `chunk_id` from `recall_search`" in context


def test_session_start_does_not_touch_the_database(tmp_path: Path, monkeypatch: Any) -> None:
    """The count comes from the cache. A DSN pointing at a closed port must cost nothing."""
    _configure(tmp_path, monkeypatch, dsn="postgresql://u:p@127.0.0.1:1/db", chunks=12)

    def explode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("session_start must not open a connection")

    monkeypatch.setattr(recall_hooks, "refresh_stats", explode)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert recall_hooks.session_start({"cwd": "C:/proj/demo"}) == 0


def test_a_corrupt_config_is_survived_rather_than_raised(tmp_path: Path, monkeypatch: Any) -> None:
    config = tmp_path / "recall-hook.json"
    config.write_text("{not json at all", encoding="utf-8")
    monkeypatch.setattr("recall_hooks.config.config_path", lambda: config)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert recall_hooks.load_config() == {}
    assert recall_hooks.session_start({"cwd": str(tmp_path)}) == 0


def test_refresh_stats_keeps_the_last_known_count_when_the_database_is_down(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A stale number beats zero: reporting no memory is worse than reporting yesterday's."""
    _configure(tmp_path, monkeypatch, dsn="postgresql://u:p@127.0.0.1:1/db", chunks=99)
    assert recall_hooks.refresh_stats() == 99


def test_session_end_is_a_noop_outside_a_project(tmp_path: Path, monkeypatch: Any) -> None:
    _configure(tmp_path, monkeypatch, dsn="postgresql://h/db")
    monkeypatch.setattr(recall_hooks, "refresh_stats", lambda config=None: 0)
    assert recall_hooks.session_end({"cwd": str(tmp_path)}) == 0


def test_session_end_stops_the_session_relay_before_indexing(tmp_path: Path, monkeypatch: Any) -> None:
    _configure(tmp_path, monkeypatch, dsn="postgresql://h/db")
    stopped: list[str] = []
    monkeypatch.setattr("recall_hooks.relay.stop", lambda session_id: stopped.append(session_id))
    monkeypatch.setattr(recall_hooks, "refresh_stats", lambda config=None: 0)
    assert recall_hooks.session_end({"cwd": str(tmp_path), "session_id": "session-42"}) == 0
    assert stopped == ["session-42"]


def test_pre_compact_indexes_and_refreshes_like_session_end(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Both want the same thing at different moments: make what was written searchable."""
    _configure(tmp_path, monkeypatch, dsn="postgresql://h/db", embedder="hashing")
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "a.md").write_text("a fact\n", encoding="utf-8")
    indexed: list[Path] = []
    refreshed: list[int] = []
    monkeypatch.setattr(
        "recall.memory_index.index_memory_directory",
        lambda **kw: indexed.append(kw["memory_dir"]),
    )
    monkeypatch.setattr("recall_hooks.config.refresh_stats", lambda config=None: refreshed.append(1))

    assert recall_hooks.pre_compact({"cwd": str(tmp_path)}) == 0

    assert indexed == [tmp_path / "memory"]
    assert refreshed == [1]


def test_local_hook_passes_configured_tenant_and_table_to_indexer(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The local hook must write where its configured MCP service reads.

    Red proof: on the baseline implementation, the captured call omits both values and the
    indexer falls back to its default tenant and table. The production line under test is the
    `index_memory_directory` call, in `recall_hooks._index_and_refresh` then and in
    `recall_hooks.memory_refresh._run` since #1454.
    """
    _configure(
        tmp_path,
        monkeypatch,
        dsn="postgresql://h/db",
        embedder="hashing",
        tenant="project-memory",
        table="project_chunks",
    )
    (tmp_path / "memory").mkdir()
    seen: dict[str, Any] = {}

    def capture(**kwargs: Any) -> None:
        seen.update(kwargs)

    monkeypatch.setattr("recall.memory_index.index_memory_directory", capture)
    monkeypatch.setattr(recall_hooks, "refresh_stats", lambda config=None: 0)

    assert recall_hooks.pre_compact({"cwd": str(tmp_path)}) == 0

    assert seen["tenant"] == "project-memory"
    assert seen["table"] == "project_chunks"


def test_pre_compact_never_returns_a_blocking_exit_code(tmp_path: Path, monkeypatch: Any) -> None:
    """Exit code 2 blocks compaction. No failure here may reach that.

    A session compacting because its context window is full is the worst possible moment to be
    told it may not proceed, and the cause would be a memory tool it never asked about.
    """
    _configure(tmp_path, monkeypatch, dsn="postgresql://u:p@127.0.0.1:1/db", embedder="hashing")
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "a.md").write_text("a fact\n", encoding="utf-8")

    def explode(**kwargs: Any) -> None:
        raise RuntimeError("embedder could not be resolved")

    monkeypatch.setattr("recall.memory_index.index_memory_directory", explode)

    assert recall_hooks.pre_compact({"cwd": str(tmp_path)}) == 0
    # And with nothing configured at all.
    monkeypatch.setattr("recall_hooks.config.config_path", lambda: tmp_path / "absent.json")
    assert recall_hooks.pre_compact({"cwd": str(tmp_path)}) == 0
    assert recall_hooks.pre_compact({}) == 0


def test_main_dispatches_pre_compact(monkeypatch: Any) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"cwd": "C:/proj"}'))
    monkeypatch.setattr(recall_hooks, "pre_compact", lambda payload: seen.append(payload) or 0)
    assert recall_hooks.main(["pre-compact"]) == 0
    assert seen == [{"cwd": "C:/proj"}]


def test_main_survives_stdin_that_is_not_json(monkeypatch: Any) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert recall_hooks.main(["session-start"]) == 0


def test_main_ignores_an_event_it_does_not_handle(monkeypatch: Any) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert recall_hooks.main(["PreToolUse"]) == 0
    assert recall_hooks.main([]) == 0


def test_the_hook_path_does_not_import_the_recall_package() -> None:
    """The reason `recall_hooks` is a separate top-level package.

    `recall/__init__.py` eagerly imports the calibration, evidence and lineage modules, so an
    accidental `from recall.x import y` at module scope here would put roughly a second onto every
    session launch. Nothing in the module's own text would reveal that, so it is asserted.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import recall_hooks, sys; print('recall' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"


_HOOK_SUBMODULES = (
    "recall_hooks.prompt_time",
    "recall_hooks.write_time",
    "recall_hooks.relay",
    "recall_hooks.hosted",
    "recall_hooks.credentials",
    "recall_hooks.screening",
    "recall_hooks.mcp_cleanup",
    "recall_hooks.codex",
)


@pytest.mark.parametrize("module", _HOOK_SUBMODULES)
def test_no_hook_submodule_imports_the_recall_package_or_psycopg(module: str) -> None:
    """Each hook submodule, imported on its own, stays clear of `recall` and `psycopg`.

    Invariant: the per-prompt and per-tool hook paths cost an interpreter start, not a package
    load. `test_the_hook_path_does_not_import_the_recall_package` imports only the package root,
    so a module-scope `from recall.x import y` in a submodule the root loads lazily passed it.

    Red proof, 2026-10-01, against origin/master 5a8fcaba with one mutation per run: adding
    `import recall.errors` at module scope of `recall_hooks/relay.py` failed
    `[recall_hooks.relay]` at the final assertion with `['recall', 'psycopg'] == []` (the package
    init loads psycopg); adding `import psycopg`
    to `recall_hooks/prompt_time.py` failed `[recall_hooks.prompt_time]` the same way with
    `['psycopg'] == []`.
    """
    probe = (
        f"import sys, {module}; "
        "print(','.join(m for m in ('recall', 'psycopg') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == []


def test_the_shared_rules_package_imports_only_the_standard_library() -> None:
    """`recall_rules` is read by the hooks and by the library, so it may load neither of them, nor
    any third party module: red_proofs.toml#recall-rules-imports-only-the-standard-library"""
    probe = (
        "import sys; before = set(sys.modules); import recall_rules; "
        "print(','.join(sorted({m.split('.')[0] for m in set(sys.modules) - before} "
        "- set(sys.stdlib_module_names) - {'recall_rules'})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == []
