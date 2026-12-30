"""`recall forget` and `recall withdraw` keep each phase of their preview-then-erase flow.

Characterisation of `recall.cli_commands.erasure._cmd_remove` for the branches no other test
pins by its output: the generation route's preview (its typo note, its tombstone warning and the
closing line), a withdrawal reaching a memo every generation lost by its recorded name, the
order and arguments `--yes` hands the erasure, the source policy's two refusals on the generation
route, a preflight refusal, a blank source, `--vacuum` refused on PostgreSQL, and `--vacuum`
applied to a lite store. The generation store, control plane, policy and erasure are doubles at
the module boundary, except the lite case, which runs the real CLI on a lite file. Every expected
value is a literal observed on the unsplit code at origin/master 4dddad6a8, except the generation
route's policy refusal, which since 2026-12-18 is the erasure's own and ends "; nothing deleted".

Red proof: red_proofs.toml#cli-erasure-generation-unseen-note and
red_proofs.toml#cli-erasure-yes-passes-unseen-after-targets.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import recall.fact_redaction as fact_redaction
import recall.generation_store as generation_store
import recall.memory_lifecycle as lifecycle
from recall.cli_commands import erasure, provenance_cmd
from recall.lite import LiteStore
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_cli import _MEMOS, _dsn, _memos

PG_DSN = "postgresql://u:p@127.0.0.1:1/recall"

UNSEEN_NOTE = (
    "not present in any generation, manifest, or the adopted v0.8 table, so NOT erased and NOT "
    "tombstoned (check for typos): typo.md"
)
TOMBSTONE_NOTE = (
    "on the generation route each of these is also TOMBSTONED: no future generation build "
    "re-admits it, and nothing deletes a tombstone."
)
CLOSING = "nothing deleted: re-run with --yes to actually delete."


class _GenerationStore:
    """The GenerationStore calls the CLI makes on the generation route, recorded in order."""

    calls: list[tuple[Any, ...]] = []

    def __init__(self, dsn: str, dim: int, *, tenant: str) -> None:
        _GenerationStore.calls = [("open", dsn, dim, tenant)]

    def __enter__(self) -> _GenerationStore:
        return self

    def __exit__(self, *exc: object) -> None:
        _GenerationStore.calls.append(("close",))

    def check_schema(self) -> None:
        _GenerationStore.calls.append(("check_schema",))

    def sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
        _GenerationStore.calls.append(("generations", tuple(names)))
        return {name: [name] for name in names if name in {"memo.md", "empty.md"}}

    def recorded_sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
        _GenerationStore.calls.append(("recorded", tuple(names)))
        return {name: [name] for name in names if name == "gone.md"}

    def pruned_sources_for_erasure(self, names: list[str]) -> dict[str, list[str]]:
        return {}

    sources_once_named = sources_forgotten_as = pruned_sources_for_erasure

    def erasure_subjects(self, targets: list[str], *, recorded: bool) -> dict[str, list[str]]:
        _GenerationStore.calls.append(("subjects", tuple(targets), recorded))
        return {target: [target, f"file:{target}"] for target in targets}

    def _erasure_subject_rows(self, targets: list[str]) -> list[tuple[str, str, str]]:
        return [(target, f"file:{target}", _Policy.digest) for target in targets if target != "gone.md"]


class _Policy:
    digest = "policy-digest"

    def __init__(self, denied: set[str]) -> None:
        self.denied = denied

    def decide(self, name: str, _context: object) -> SimpleNamespace:
        return SimpleNamespace(allowed=name not in self.denied)


@pytest.fixture
def generation_route(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """The generation route with every boundary doubled; returns the log of erasure calls."""
    for name in ("RECALL_SOURCE_POLICY_FILE", "RECALL_EMBEDDER", "RECALL_INDEX_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_ENV", "development")
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    monkeypatch.setattr(generation_store, "GenerationStore", _GenerationStore)
    monkeypatch.setattr(erasure, "_make_embedder", lambda name: SimpleNamespace(dim=8, name=name))
    monkeypatch.setattr(erasure, "ControlPlane", lambda dsn: SimpleNamespace(dsn=dsn))
    removed: list[tuple[Any, ...]] = []

    def remove(kind: str):
        def run(store, names, **kwargs):
            removed.append((kind, store is not None, list(names), kwargs["control_plane"].dsn,
                            kwargs["security_policy"], kwargs["security_context"],
                            kwargs["embedder"].dim))
            return SimpleNamespace(message=f"Removed {len(names)} name(s).", cleanup_incomplete=False)
        return run

    monkeypatch.setattr(lifecycle, "forget_memory", remove("forget"))
    monkeypatch.setattr(lifecycle, "withdraw_memory", remove("withdraw"))
    return removed


def _args(*sources: str, yes: bool = False, vacuum: bool = False, dsn: str = PG_DSN) -> argparse.Namespace:
    return argparse.Namespace(
        dsn=dsn, tenant="t", table="chunks", sources=list(sources), yes=yes, vacuum=vacuum,
        embedder="hashing", _runtime_route=None,
    )


def test_the_generation_preview_names_the_typo_and_the_tombstone(generation_route, capsys) -> None:
    erasure._cmd_remove(_args("memo.md", "typo.md", "memo.md", "empty.md"), withdraw=False)
    assert capsys.readouterr().out.splitlines() == [
        "DRY RUN: would forget 2 source(s): memo.md, empty.md",
        UNSEEN_NOTE,
        TOMBSTONE_NOTE,
        CLOSING,
    ]
    assert _GenerationStore.calls == [
        ("open", PG_DSN, 8, "t"),
        ("check_schema",),
        ("generations", ("memo.md", "typo.md", "empty.md")),
        ("close",),
    ], "forget asked for recorded names, or did not deduplicate the request"
    assert generation_route == []


def test_a_generation_preview_with_nothing_found_prints_none_and_no_tombstone(
    generation_route, capsys
) -> None:
    erasure._cmd_remove(_args("typo.md"), withdraw=False)
    assert capsys.readouterr().out.splitlines() == [
        "DRY RUN: would forget 0 source(s): (none)",
        UNSEEN_NOTE,
        CLOSING,
    ]


def test_a_withdrawal_finds_a_memo_every_generation_lost_by_its_recorded_name(
    generation_route, capsys
) -> None:
    erasure._cmd_remove(_args("gone.md"), withdraw=True)
    assert capsys.readouterr().out.splitlines() == [
        "DRY RUN: would withdraw 1 source(s): gone.md",
        TOMBSTONE_NOTE,
        CLOSING,
    ]
    assert ("recorded", ("gone.md",)) in _GenerationStore.calls


@pytest.mark.parametrize("withdraw", [False, True], ids=["forget", "withdraw"])
def test_yes_erases_the_targets_then_the_unseen_names_and_repeats_the_note(
    generation_route, capsys, withdraw: bool
) -> None:
    erasure._cmd_remove(_args("typo.md", "memo.md", yes=True), withdraw=withdraw)
    assert capsys.readouterr().out.splitlines() == ["removed 2 name(s).", UNSEEN_NOTE]
    assert generation_route == [(
        "withdraw" if withdraw else "forget", True, ["memo.md", "typo.md"], PG_DSN, None, None, 8,
    )], "the erasure did not receive the targets first, then the unseen names"


def test_a_preflight_refusal_exits_naming_the_command(generation_route, monkeypatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise lifecycle.ErasurePreflightRefused("the erasure lock is held")

    monkeypatch.setattr(lifecycle, "withdraw_memory", refuse)
    with pytest.raises(SystemExit) as caught:
        erasure._cmd_remove(_args("memo.md", yes=True), withdraw=True)
    assert str(caught.value) == "withdraw: the erasure lock is held; nothing deleted"


def test_a_blank_source_is_refused_before_any_lookup(generation_route) -> None:
    with pytest.raises(SystemExit) as caught:
        erasure._cmd_remove(_args("memo.md", " "), withdraw=False)
    assert str(caught.value) == (
        "forget: empty source argument (an unset shell variable?); nothing deleted"
    )
    assert _GenerationStore.calls == [("open", PG_DSN, 8, "t"), ("check_schema",), ("close",)]


def test_the_policy_refuses_a_requested_name_before_any_lookup(generation_route, monkeypatch) -> None:
    monkeypatch.setattr(erasure, "load_source_policy", lambda: _Policy({"memo.md"}))
    monkeypatch.setattr(erasure, "access_context_from_environment", lambda tenant, purpose: purpose)
    with pytest.raises(SystemExit) as caught:
        erasure._cmd_remove(_args("memo.md", "typo.md", yes=True), withdraw=False)
    assert str(caught.value) == "forget: source authorization denied for memo.md"
    assert _GenerationStore.calls[-2:] == [("check_schema",), ("close",)]
    assert generation_route == []


def test_the_policy_refuses_a_target_by_any_of_its_subjects(generation_route, monkeypatch) -> None:
    monkeypatch.setattr(erasure, "load_source_policy", lambda: _Policy({"file:memo.md"}))
    monkeypatch.setattr(erasure, "access_context_from_environment", lambda tenant, purpose: purpose)
    with pytest.raises(SystemExit) as caught:
        erasure._cmd_remove(_args("memo.md", yes=True), withdraw=True)
    assert str(caught.value) == (
        "withdraw: source authorization denied for file:memo.md; nothing deleted"
    )
    assert ("subjects", ("memo.md",), True) in _GenerationStore.calls
    assert generation_route == []


def test_an_allowed_erasure_hands_the_policy_and_its_context_on(generation_route, monkeypatch) -> None:
    policy = _Policy(set())
    monkeypatch.setattr(erasure, "load_source_policy", lambda: policy)
    monkeypatch.setattr(erasure, "access_context_from_environment", lambda tenant, purpose: purpose)
    erasure._cmd_remove(_args("memo.md", yes=True), withdraw=False)
    assert generation_route == [("forget", True, ["memo.md"], PG_DSN, policy, "erasure", 8)]


def test_vacuum_is_refused_on_postgres_before_an_embedder_is_built(monkeypatch) -> None:
    """red_proofs.toml#cli-forget-vacuum-refusal-text"""
    for name in ("RECALL_SOURCE_POLICY_FILE", "RECALL_INDEX_MODE"):
        monkeypatch.delenv(name, raising=False)
    built: list[str] = []
    monkeypatch.setattr(erasure, "_make_embedder", built.append)
    with pytest.raises(SystemExit) as caught:
        erasure._cmd_remove(_args("memo.md", yes=True, vacuum=True), withdraw=False)
    assert str(caught.value) == (
        "forget: --vacuum applies to a lite store; on PostgreSQL, dead row versions stay in the table "
        "files until the tables are rewritten (`recall schema compact` on PostgreSQL 19 or later, else "
        "the operator); nothing deleted"
    )
    assert built == []


def test_provenance_erase_vacuum_is_refused_on_postgres_before_a_redactor_is_built(monkeypatch) -> None:
    """red_proofs.toml#cli-provenance-erase-vacuum-refusal-text"""
    built: list[str] = []
    monkeypatch.setattr(provenance_cmd, "_fact_write_targets", lambda dsn, op: built.append(op))
    monkeypatch.setattr(fact_redaction, "PostgresFactRedactor", lambda *a, **k: built.append("redactor"))
    args = argparse.Namespace(dsn=PG_DSN, tenant="t", yes=True, vacuum=True)
    with pytest.raises(SystemExit) as caught:
        provenance_cmd._erase(args, lite=False)
    assert str(caught.value) == (
        "provenance erase: --vacuum applies to a lite store; on PostgreSQL, dead row versions stay in "
        "the table files until the tables are rewritten (`recall schema compact` on PostgreSQL 19 or "
        "later, else the operator); nothing erased"
    )
    assert built == []


def test_vacuum_runs_on_a_lite_store_after_the_erasure(tmp_path: Path) -> None:
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    out = run_cli([*base, "forget", rate, "--yes", "--vacuum"])
    lines = out.splitlines()
    assert lines[0].startswith("forgot 1 chunk(s) from 1 source(s)"), out
    assert lines[-1] == "vacuumed the lite store file", out


@pytest.mark.parametrize(("command", "verb"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_partial_erasure_prints_receipt_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, verb: str,
) -> None:
    """red_proofs.toml#cli-erasure-partial-receipt-exit"""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])

    def fail_cleanup(*_args: object) -> int:
        raise OSError("synthetic staged upload cleanup failure")

    monkeypatch.setattr(lifecycle, "delete_staged_sources", fail_cleanup)
    source = str((folder / "rate.md").resolve())
    output = run_cli([*base, command, source, "--yes"])

    assert output.startswith(f"{verb} 1 chunk(s) from 1 source(s).")
    assert "staged upload cleanup failed" in output
    assert output.endswith("\nEXIT: 1"), output


@pytest.mark.parametrize(("command", "verb"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_finalizer_error_preserves_receipt_and_runs_vacuum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, verb: str,
) -> None:
    """red_proofs.toml#cli-erasure-finalizer-error-receipt"""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])
    source = str((folder / "rate.md").resolve())
    checkpoint = LiteStore.checkpoint
    checkpoint_calls = 0

    def fail_cleanup(*_args: object) -> int:
        raise OSError("synthetic staged upload cleanup failure")

    def fail_first_checkpoint(store: LiteStore) -> bool:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        if checkpoint_calls == 1:
            assert store.source_raw_hash(source) is None, "checkpoint preceded the deletion"
            raise sqlite3.OperationalError("synthetic closing checkpoint failure")
        return checkpoint(store)

    monkeypatch.setattr(lifecycle, "delete_staged_sources", fail_cleanup)
    monkeypatch.setattr(LiteStore, "checkpoint", fail_first_checkpoint)
    output = run_cli([*base, command, source, "--yes", "--vacuum"])
    lines = [line for line in output.splitlines() if line]

    assert lines[0].startswith(f"{verb} 1 chunk(s) from 1 source(s)."), output
    assert "staged upload cleanup failed" in lines[0], output
    assert "SQLite erasure finalization failed" in lines[0], output
    assert lines[1:] == ["vacuumed the lite store file", "EXIT: 1"], output
    assert checkpoint_calls == 2, output


@pytest.mark.parametrize(("command", "verb"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_vacuum_reports_its_blocked_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, verb: str,
) -> None:
    """red_proofs.toml#cli-erasure-vacuum-checkpoint-receipt"""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])
    source = str((folder / "rate.md").resolve())
    checkpoint = LiteStore.checkpoint
    checkpoint_calls = 0

    def block_second_checkpoint(store: LiteStore) -> bool:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        if checkpoint_calls == 2:
            return False
        return checkpoint(store)

    monkeypatch.setattr(LiteStore, "checkpoint", block_second_checkpoint)
    output = run_cli([*base, command, source, "--yes", "--vacuum"])
    lines = [line for line in output.splitlines() if line]

    assert checkpoint_calls == 2, output
    assert lines[0].startswith(f"{verb} 1 chunk(s) from 1 source(s)."), output
    assert lines[1] == "vacuumed the lite store file", output
    assert "the vacuum checkpoint did not finish" in output, output
    assert "deleted bytes may remain in the write-ahead log" in output, output
    assert lines[-1] == "EXIT: 1", output
