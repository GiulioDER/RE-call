"""Branches of the long CLI command bodies that no other test reached.

Each test pins the observed output of one branch of `recall.cli._main`, `recall index`,
`recall search`, `recall provenance` and `recall reasoning`, so a split of those bodies into
helpers keeps them. Lite stores, local SQLite files and fakes only: no database, no network.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import cli
from recall.cli_commands import provenance_cmd, reasoning_cmd
from recall.types import AtomicFact, EvidenceCard
from tests.lite_cli_support import _offline, run_cli  # noqa: F401 (the autouse fixture _offline applies to this module)

_MEMOS = {
    "rate.md": "# Rate limit\n\nThe public API rate limit is 100 requests per second per key.\n",
    "deploy.md": "# Deploy day\n\nDeploys go out on Tuesdays from the release branch.\n",
}


def _lite(tmp_path: Path) -> tuple[list[str], Path]:
    folder = tmp_path / "mem"
    folder.mkdir()
    for name, text in _MEMOS.items():
        (folder / name).write_text(text, encoding="utf-8")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    return ["--embedder", "hashing", "--dsn", dsn], folder


def _outcome(argv: list[str]) -> tuple[str, BaseException | None]:
    out = io.StringIO()
    caught: BaseException | None = None
    try:
        with contextlib.redirect_stdout(out):
            cli.main(argv)
    except BaseException as exc:  # noqa: BLE001 (the escaping exception is the observed outcome)
        caught = exc
    return out.getvalue(), caught


@pytest.mark.parametrize(
    "command",
    [
        ["demo"],
        ["code"],
        ["index", "."],
        ["search", "query"],
        ["forget", "unused"],
        ["withdraw", "unused"],
    ],
    ids=["demo", "code", "index", "search", "forget", "withdraw"],
)
def test_shared_route_commands_report_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, command: list[str],
) -> None:
    """red_proofs.toml#cli-shared-runtime-route-refusal"""
    monkeypatch.setenv("RECALL_INDEX_MODE", "invalid-mode")
    out, caught = _outcome(
        ["--dsn", "postgresql://localhost/unused", "--table", "scratch", *command],
    )
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == (
        f"recall {command[0]}: RECALL_INDEX_MODE='invalid-mode' is invalid; "
        "expected legacy or generation"
    )
    assert out == ""


def _ghost_parser(command: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recall")
    parser.add_argument("--dsn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ghost")
    return parser


@pytest.mark.parametrize("broken_dotenv", [False, True], ids=["readable-dotenv", "broken-dotenv"])
def test_schema_grants_on_an_insecure_remote_dsn_prints_sql(
    monkeypatch: pytest.MonkeyPatch, broken_dotenv: bool,
) -> None:
    """red_proofs.toml#cli-schema-grants-opens-no-database"""
    monkeypatch.delenv("RECALL_ALLOW_INSECURE_DSN", raising=False)
    monkeypatch.delenv("RECALL_IGNORE_BROKEN_DOTENV", raising=False)
    monkeypatch.setattr(cli, "_DOTENV_ERROR", OSError("dotenv unreadable") if broken_dotenv else None)
    dsn = "postgresql://recall:recall@db.example.invalid:5432/recall"
    out, caught = _outcome(["--dsn", dsn, "schema", "grants", "--role", "recall_app"])
    assert caught is None, f"schema grants was refused: {caught!r}"
    assert 'GRANT SELECT ON recall_schema_migrations TO "recall_app";' in out


def test_a_command_without_a_handler_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#cli-command-without-handler"""
    monkeypatch.setattr(cli, "build_parser", _ghost_parser)
    _out, caught = _outcome(["ghost"])
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "no handler registered for command: ghost"


def test_a_stderr_without_reconfigure_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#cli-stderr-without-reconfigure"""
    monkeypatch.setattr(cli, "build_parser", _ghost_parser)
    monkeypatch.setattr("sys.stderr", io.StringIO())
    _out, caught = _outcome(["ghost"])
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "no handler registered for command: ghost"


def test_lite_index_refuses_by_message_when_the_rescue_artifact_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-index-rescue-failure-message"""
    from recall.lite import atomic

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("rescue broke")

    monkeypatch.setattr(atomic, "ensure_rescue_artifact", broken)
    base, folder = _lite(tmp_path)
    _out, caught = _outcome([*base, "index", str(folder)])
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == (
        "recall index: the index committed, but its atomic rescue artifact was not built "
        "(RuntimeError: rescue broke); active searches refuse until `recall index` builds it"
    )


def test_lite_index_raises_a_calibration_failure_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-index-reraises-other-upkeep-failure"""
    from recall.lite import calibration

    error = RuntimeError("calibration broke")

    def broken(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(calibration, "ensure_calibrated", broken)
    base, folder = _lite(tmp_path)
    out, caught = _outcome([*base, "index", str(folder)])
    assert caught is error, repr(caught)
    assert out == "indexed 2 chunks from 2 files\n"


def test_lite_index_prints_the_rescue_artifact_it_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-index-prints-rescue-artifact"""
    from recall.lite import atomic

    monkeypatch.setattr(
        atomic, "ensure_rescue_artifact",
        lambda *args, **kwargs: SimpleNamespace(render=lambda: "atomic rescue: built for this test"),
    )
    base, folder = _lite(tmp_path)
    out, caught = _outcome([*base, "index", str(folder)])
    assert caught is None, repr(caught)
    assert out.endswith("atomic rescue: built for this test\n"), out


def test_lite_index_prints_no_calibration_line_without_an_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#lite-index-progress-without-calibration"""
    from recall.lite import atomic, calibration

    monkeypatch.setattr(calibration, "ensure_calibrated", lambda *args, **kwargs: None)
    monkeypatch.setattr(atomic, "ensure_rescue_artifact", lambda *args, **kwargs: None)
    base, folder = _lite(tmp_path)
    out, caught = _outcome([*base, "index", str(folder)])
    assert caught is None, repr(caught)
    assert out == (
        "indexed 2 chunks from 2 files\n"
        "stated facts off: no memo folder is refreshed and RECALL_STATED_FACT_SOURCES is unset\n"
    )


def test_search_refuses_a_snapshot_with_a_locale(tmp_path: Path) -> None:
    """red_proofs.toml#cli-search-snapshot-refuses-locale"""
    base, _folder = _lite(tmp_path)
    snapshot = tmp_path / "snapshot.db"
    _out, caught = _outcome(
        [*base, "search", "anything", "--sqlite-snapshot", str(snapshot), "--locale", "fr"]
    )
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "recall search: --sqlite-snapshot requires the canonical output; omit --locale"


def test_search_prints_the_localized_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#cli-search-prints-localized-listing"""
    base, folder = _lite(tmp_path)
    run_cli([*base, "index", str(folder)])
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    out, _caught = _outcome([*base, "search", "what is the API rate limit", "-k", "2", "--locale", "fr"])
    assert "[localized:fr provider=disabled translated=False]\n" in out, out
    assert "  warning: Translation is unavailable; canonical values are unchanged.\n" in out, out


class _Store:
    tenant = "default"

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> _Store:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def check_schema(self) -> None:
        pass


def _reasoning_args(command: str, **extra: object) -> argparse.Namespace:
    route = SimpleNamespace(table_refusal=lambda table, name: None, uses_generation=False)
    values: dict[str, object] = {
        "reasoning_cmd": command, "table": "chunks", "embedder": "hashing", "dsn": "postgresql://x",
        "tenant": "default", "_runtime_route": route,
    }
    values.update(extra)
    return argparse.Namespace(**values)


def _query_args(command: str, **extra: object) -> argparse.Namespace:
    return _reasoning_args(
        command, query="who owns rollout", source=None, k=5, max_steps=None, max_graph_nodes=None,
        max_graph_entities=None, max_evidence_tokens=2048, graph_expansion="off", **extra,
    )


@pytest.fixture
def reasoning_fakes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    policy = SimpleNamespace(strict=True)
    monkeypatch.setattr(reasoning_cmd, "PgVectorStore", _Store)
    monkeypatch.setattr(reasoning_cmd, "_make_embedder", lambda name: SimpleNamespace(dim=8))
    monkeypatch.setattr(reasoning_cmd, "_cli_trust", lambda embedder, calibration: (policy, None))
    monkeypatch.setattr(reasoning_cmd, "load_source_policy", lambda: None)
    return SimpleNamespace(policy=policy)


def _reasoning_outcome(args: argparse.Namespace) -> tuple[str, str, BaseException | None]:
    out, err = io.StringIO(), io.StringIO()
    caught: BaseException | None = None
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            reasoning_cmd._cmd_reasoning(args)
    except BaseException as exc:  # noqa: BLE001 (the escaping exception is the observed outcome)
        caught = exc
    return out.getvalue(), err.getvalue(), caught


def test_reasoning_projection_prints_a_trusted_projection(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-projection-prints"""
    from recall.application import graph_projection

    projection = SimpleNamespace(trust_state="trusted", model_dump_json=lambda indent: '{"projection": "trusted"}')
    monkeypatch.setattr(graph_projection, "reasoning_projection", lambda store, **kwargs: projection)
    out, err, caught = _reasoning_outcome(_reasoning_args("projection", include_text=False))
    assert caught is None, repr(caught)
    assert (out, err) == ('{"projection": "trusted"}\n', "")


def test_reasoning_proposals_print_a_trusted_generation(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-proposals-print"""
    from recall.application import reasoning_admin

    result = SimpleNamespace(generation_id="gen-1", model_dump_json=lambda indent: '{"proposals": []}')
    monkeypatch.setattr(reasoning_admin, "reasoning_proposals", lambda store, **kwargs: result)
    out, err, caught = _reasoning_outcome(_reasoning_args("proposals", include_extracted=False))
    assert caught is None, repr(caught)
    assert (out, err) == ('{"proposals": []}\n', "")


def test_reasoning_proposals_refuse_a_legacy_generation_in_strict_mode(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-proposals-legacy-refused"""
    from recall.application import reasoning_admin

    result = SimpleNamespace(generation_id="legacy", model_dump_json=lambda indent: '{"proposals": []}')
    monkeypatch.setattr(reasoning_admin, "reasoning_proposals", lambda store, **kwargs: result)
    out, _err, caught = _reasoning_outcome(_reasoning_args("proposals", include_extracted=False))
    assert isinstance(caught, SystemExit), repr(caught)
    assert str(caught.code).startswith("reasoning inspection refused in strict mode")
    assert out == ""


def test_reasoning_proposals_refusal_is_one_line_and_exit_two(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-proposals-value-error"""
    from recall.application import reasoning_admin

    def refuse(store: object, **kwargs: object) -> None:
        raise ValueError("extraction replay is not persisted")

    monkeypatch.setattr(reasoning_admin, "reasoning_proposals", refuse)
    out, err, caught = _reasoning_outcome(_reasoning_args("proposals", include_extracted=True))
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == 2
    assert (out, err) == ("", "recall reasoning: extraction replay is not persisted\n")


def test_reasoning_rejects_invalid_route_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#cli-shared-runtime-route-refusal"""
    monkeypatch.setenv("RECALL_INDEX_MODE", "invalid-mode")
    out, caught = _outcome(
        ["--dsn", "postgresql://localhost/unused", "reasoning", "projection"],
    )
    assert isinstance(caught, SystemExit), repr(caught)
    assert str(caught.code).startswith("recall reasoning: RECALL_INDEX_MODE=")
    assert "expected legacy or generation" in str(caught.code)
    assert out == ""


def test_reasoning_query_refuses_a_bad_answer_setting_in_one_line(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-answer-setting-refused"""
    from recall import answer_provider

    def refuse() -> None:
        raise ValueError("RECALL_REASONING_ANSWER_PROVIDER is not supported")

    monkeypatch.setattr(answer_provider, "resolve_answer_provider", refuse)
    out, err, caught = _reasoning_outcome(_query_args("query", mode="proposal_assisted"))
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == 2
    assert (out, err) == ("", "recall reasoning: RECALL_REASONING_ANSWER_PROVIDER is not supported\n")


def test_reasoning_query_prints_the_whole_response(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-query-prints-response"""
    from recall import answer_provider
    from recall.application import reasoning_api

    seen: dict[str, object] = {}

    def query(store: object, embedder: object, text: str, **kwargs: object) -> SimpleNamespace:
        seen.update(kwargs, text=text)
        return SimpleNamespace(to_dict=lambda: {"outcome": "answered", "text": text})

    monkeypatch.setattr(answer_provider, "resolve_answer_provider", lambda: None)
    monkeypatch.setattr(answer_provider, "resolve_answer_profile", lambda: "default")
    monkeypatch.setattr(reasoning_api, "reasoning_query", query)
    out, err, caught = _reasoning_outcome(_query_args("query", mode="review_required"))
    assert caught is None, repr(caught)
    assert json.loads(out) == {"outcome": "answered", "text": "who owns rollout"}
    assert err == ""
    assert seen["mode"] == "review_required" and seen["graph_expansion"] == "off"
    assert seen["policy"] is reasoning_fakes.policy and seen["answer_profile"] == "default"


def test_reasoning_audit_prints_its_report(
    reasoning_fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-reasoning-audit-prints"""
    from recall.application import reasoning_api

    monkeypatch.setattr(
        reasoning_api, "reasoning_audit", lambda store, embedder, **kwargs: SimpleNamespace(model_dump_json=lambda indent: '{"audit": "ok"}')
    )
    out, err, caught = _reasoning_outcome(_reasoning_args("audit", query="reasoning audit sentinel"))
    assert caught is None, repr(caught)
    assert (out, err) == ('{"audit": "ok"}\n', "")


def test_an_unknown_reasoning_subcommand_is_refused_by_name(reasoning_fakes: SimpleNamespace) -> None:
    """red_proofs.toml#cli-reasoning-unknown-subcommand"""
    out, _err, caught = _reasoning_outcome(_reasoning_args("bogus"))
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "unknown reasoning subcommand: bogus"
    assert out == ""


def _sqlite_apply(tmp_path: Path, source: str) -> list[str]:
    root = tmp_path / "corpus"
    root.mkdir(exist_ok=True)
    claim = AtomicFact(namespace="memory", subject="service:api", predicate="owner", object="team:platform")
    card = EvidenceCard(
        card_id="", chunk_id="chunk-owner", source=source, source_digest="d" * 64,
        valid_from=None, valid_until=None,
        first_indexed_at=datetime(2026, 9, 1, tzinfo=UTC), indexed_at=datetime(2026, 9, 1, tzinfo=UTC),
        tenant_id="tenant-a", generation_id="generation-a",
        pipeline_fingerprint="p" * 64, corpus_fingerprint="c" * 64,
        calibration_id="calibration-a", calibration_status="certified",
        trust_state="trusted", verdict="ok", confidence=0.99, rank=1, structured_facts=(claim,),
    )
    (tmp_path / "claim.json").write_text(json.dumps(claim.to_payload()), encoding="utf-8")
    (tmp_path / "cards.json").write_text(json.dumps({"cards": [card.to_payload()]}), encoding="utf-8")
    return [
        "--tenant", "tenant-a", "provenance", "apply",
        "--claim", str(tmp_path / "claim.json"), "--cards", str(tmp_path / "cards.json"),
        "--request-id", "branch-1", "--generation", "generation-a",
        "--sqlite-path", str(tmp_path / "provenance.sqlite"), "--source-root", str(root),
    ]


@pytest.mark.parametrize("source", ["missing.md", "../outside.md"])
def test_provenance_apply_reads_an_unreadable_card_source_as_changed(tmp_path: Path, source: str) -> None:
    """red_proofs.toml#cli-provenance-unreadable-source-changed"""
    out, caught = _outcome(_sqlite_apply(tmp_path, source))
    assert caught is None, repr(caught)
    decision = json.loads(out)
    assert (decision["allowed"], decision["decision_code"]) == (False, "SOURCE_CHANGED")


def test_provenance_apply_with_sqlite_path_needs_a_source_root(tmp_path: Path) -> None:
    """red_proofs.toml#cli-provenance-sqlite-needs-source-root"""
    out, caught = _outcome(_sqlite_apply(tmp_path, "owner.md")[:-2])
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "--source-root is required with --sqlite-path"
    assert out == ""


def test_provenance_apply_on_a_lite_store_of_another_tenant_is_refused(tmp_path: Path) -> None:
    """red_proofs.toml#cli-provenance-lite-apply-other-tenant"""
    base, folder = _lite(tmp_path)
    run_cli([*base, "index", str(folder)])
    argv = _sqlite_apply(tmp_path, "rate.md")[:-4]
    out, caught = _outcome([*base, *argv[:1], "other", *argv[2:]])
    assert isinstance(caught, SystemExit), repr(caught)
    store = tmp_path / "store" / "memory.db"
    assert caught.code == f"provenance apply: {store} holds tenant 'default'; pass --tenant default"
    assert out == ""


def test_index_on_the_generation_route_is_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#cli-index-generation-route-refused"""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    dsn = "postgresql://recall:recall@127.0.0.1:1/recall"
    _out, caught = _outcome(["--embedder", "hashing", "--dsn", dsn, "index", str(tmp_path)])
    assert isinstance(caught, SystemExit), repr(caught)
    assert str(caught.code).startswith("mode=generation table=recall_chunks_v1 "), caught.code
    assert str(caught.code).endswith(
        ": local filesystem indexing is unavailable on the generation route; build from an immutable manifest"
    )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param("prune", id="prune-guard"),
        pytest.param("concurrent", id="concurrent-index"),
    ],
)
def test_lite_index_refuses_a_tripped_guard_with_its_own_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    """red_proofs.toml#cli-index-prune-guard-message red_proofs.toml#cli-index-concurrent-message"""
    from recall.index import Indexer, PruneGuardTripped
    from recall.index_lock import ConcurrentIndex

    raised = (
        PruneGuardTripped("the re-index would prune 2 of 2 rows; nothing was deleted")
        if error == "prune"
        else ConcurrentIndex("another process is indexing this corpus")
    )

    def trip(self: object, *args: object, **kwargs: object) -> None:
        raise raised

    monkeypatch.setattr(Indexer, "index_path", trip)
    base, folder = _lite(tmp_path)
    out, caught = _outcome([*base, "index", str(folder)])
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == str(raised)
    assert out == ""


def test_an_unknown_provenance_subcommand_is_refused_by_name() -> None:
    """red_proofs.toml#cli-provenance-unknown-subcommand"""
    args = argparse.Namespace(provenance_cmd="bogus", sqlite_path=None, dsn="postgresql://x")
    caught: BaseException | None = None
    try:
        provenance_cmd._cmd_provenance(args)
    except BaseException as exc:  # noqa: BLE001 (the escaping exception is the observed outcome)
        caught = exc
    assert isinstance(caught, SystemExit), repr(caught)
    assert caught.code == "unknown provenance command 'bogus'"


def test_cli_driver_errors_use_safe_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    """See red_proofs.toml#cli-driver-errors-use-safe-diagnostic."""
    from psycopg import OperationalError

    detail = "synthetic transport detail"

    def fail(_argv: list[str] | None) -> None:
        raise OperationalError(detail)

    monkeypatch.setattr(cli, "_main", fail)
    out, caught = _outcome(["generation", "list"])

    assert isinstance(caught, SystemExit), "the CLI must translate driver errors into an operator diagnostic"
    assert caught.code == "recall: database operation failed. Check the database configuration and connection."
    assert out == ""
    assert caught.__suppress_context__ and caught.__cause__ is None
