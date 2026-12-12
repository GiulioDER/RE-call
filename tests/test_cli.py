
import subprocess
import sys

import pytest

from recall.cli import main
from recall.cli_commands import _shared, scopes_cmd
from recall.cli_commands._shared import EXIT_ABSTAINED

from tests.conftest import TEST_DSN, requires_db


@pytest.fixture(autouse=True)
def _cli_development_mode(monkeypatch):
    """These tests drive the CLI against throwaway tables with no published calibration.

    The CLI is strict by default like everything else, so without this it would refuse before
    reaching the index, forget and supersession behaviour under test. Setting the variable here
    is the same deliberate opt-in a developer makes locally. The strict default itself is covered
    separately in `tests/test_cli_trust_mode.py`.
    """
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")


def test_command_specific_parser_imports_only_its_registration_module(monkeypatch):
    from recall import cli

    imported = []
    real_import_module = cli.importlib.import_module

    def recording_import(module_name):
        if module_name.startswith("recall.cli_commands"):
            imported.append(module_name)
        return real_import_module(module_name)

    monkeypatch.setattr(cli.importlib, "import_module", recording_import)

    parser = cli.build_parser("search")

    assert imported == ["recall.cli_commands.search_cmd"]
    assert parser.parse_args(["search", "query"]).cmd == "search"


def test_lite_parser_does_not_import_search_stack() -> None:
    """red_proofs.toml#lite-parser-keeps-search-lazy"""
    probe = (
        "import sys; from recall.cli import build_parser; "
        "build_parser('lite'); print('recall.trust' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_scopes_does_not_resolve_an_optional_embedder(monkeypatch, capsys):
    class _MetadataStore:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def scope_inventory(self, _dimension):
            return [("", 2, 1)]

        def scope_undeclared_count(self, _dimension):
            return 0

        def check_schema(self):
            pytest.fail("metadata-only scopes must not perform vector schema validation")

    def _no_embedder(_name):
        pytest.fail("metadata-only scopes must not resolve an embedder")

    monkeypatch.setattr(_shared, "_make_embedder", _no_embedder)
    # `scopes_cmd` imports no embedder factory; set one anyway so an added import is covered too.
    monkeypatch.setattr(scopes_cmd, "_make_embedder", _no_embedder, raising=False)
    monkeypatch.setattr(scopes_cmd, "PgVectorStore", _MetadataStore)

    main(["--dsn", TEST_DSN, "scopes"])

    assert "(root)" in capsys.readouterr().out


def test_cli_rejects_an_oversized_batch_before_opening_the_database(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["--dsn", TEST_DSN, "index", str(tmp_path), "--batch-chunks", "65"])

    assert excinfo.value.code == 2



def _search(argv: list[str]) -> None:
    """Run `recall search`, which exits `EXIT_ABSTAINED` when it abstains, as these tiny tables can."""
    try:
        main(argv)
    except SystemExit as exc:
        assert exc.code == EXIT_ABSTAINED, exc.code


@requires_db
def test_cli_index_then_search(tmp_path, capsys, cli_table):
    # Runs against a uuid-named throwaway table via --table, NOT the default `chunks`.
    # Dropping `chunks` was how this suite destroyed a real memory index when RECALL_DSN
    # was exported; a per-test table also makes the run independent of any prior one —
    # notably the FastEmbed demo, which indexes at a different dimension (384 vs 64).
    (tmp_path / "note.md").write_text("the caching layer decision was adopted", encoding="utf-8")
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
          "index", str(tmp_path)])
    out = capsys.readouterr().out
    assert "indexed 1 chunks" in out

    _search(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "search", "caching"])
    out = capsys.readouterr().out
    assert "caching" in out.lower()


@requires_db
def test_cli_forget_without_yes_is_a_dry_run_that_deletes_nothing(tmp_path, capsys, cli_table):
    (tmp_path / "note.md").write_text("the caching layer decision was adopted", encoding="utf-8")
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
          "index", str(tmp_path)])
    capsys.readouterr()

    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
          "forget", str((tmp_path / "note.md").resolve())])
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "nothing deleted" in out

    _search(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "search", "caching"])
    out = capsys.readouterr().out
    assert "caching" in out.lower()  # the dry run must not have removed it


@requires_db
def test_cli_forget_with_yes_deletes_and_reports_not_found_separately(tmp_path, capsys, cli_table):
    (tmp_path / "note.md").write_text("the caching layer decision was adopted", encoding="utf-8")
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
          "index", str(tmp_path)])
    capsys.readouterr()

    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
          "forget", str((tmp_path / "note.md").resolve()), "typo-source", "--yes"])
    out = capsys.readouterr().out
    assert "forgot 1 chunk(s) from 1 source(s)" in out
    assert "not found" in out and "typo-source" in out

    with pytest.raises(SystemExit) as excinfo:
        main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table,
              "search", "caching", "-k", "5"])
    assert excinfo.value.code == EXIT_ABSTAINED
    out = capsys.readouterr().out
    assert "ABSTAIN" in out  # actually gone this time — no hit survives, not even the query echo


@requires_db
def test_cli_demo_shows_supersession_redirect(capsys, cli_table):
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "demo"])
    out = capsys.readouterr().out
    assert "superseded" in out          # the stale rate-limit memory is flagged, not trusted
    assert "rate_limits_v2.md" in out   # the successor is surfaced


@requires_db
def test_cli_legacy_process_global_calibration_form_preserves_the_rejected_artifact(
    tmp_path, monkeypatch
):
    """A rejected calibration must still leave its artifact on disk, with the reason recorded.

    Gated, and pointed at `TEST_DSN`, deliberately. This used to pass neither flag, so it ran
    against whatever the ambient default DSN resolved to. On a machine with a database on
    localhost:5432 that meant it quietly exercised THAT database, which is the same shape of
    mistake the comment on `test_cli_index_then_search` records as having once destroyed a real
    memory index. On a machine without one it failed rather than skipping, so a clean checkout
    reported a red suite for a missing service.
    """
    import json

    (tmp_path / "a.md").write_text("cats purr loudly", encoding="utf-8")
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps(
            [
                {"id": "q1", "query": "cats purr", "answerable": True, "relevant_ids": ["a.md:0"]},
                {"id": "u1", "query": "zebra stripes", "answerable": False, "relevant_ids": []},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["--embedder", "hashing", "--dsn", TEST_DSN, "calibrate", str(queries)])
    assert exc.value.code == 1

    artifact = tmp_path / "calibration.json"
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["certified"] is False
    assert payload["certification_reason"]


@requires_db
def test_cli_tenant_flag_scopes_forget_to_that_tenant(tmp_path, capsys, cli_table):
    """`forget` is the right-to-erasure path; without `--tenant` it could only reach `default`.

    An erasure request against any other tenant reported "not found (check for typos)" and
    deleted nothing — a silent no-op that reads exactly like success, while the data stayed
    indexed and retrievable.
    """
    (tmp_path / "note.md").write_text("the caching layer decision was adopted", encoding="utf-8")
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table]
    main([*base, "--tenant", "acme", "index", str(tmp_path)])
    capsys.readouterr()

    source = str(tmp_path / "note.md")

    # Without the flag the store looks at `default`, where that source does not exist.
    main([*base, "forget", source, "--yes"])
    assert "not found" in capsys.readouterr().out

    # ...and the memory is still there under its own tenant.
    _search([*base, "--tenant", "acme", "search", "caching"])
    assert "caching" in capsys.readouterr().out.lower()

    # With the flag it is actually erased.
    main([*base, "--tenant", "acme", "forget", source, "--yes"])
    out = capsys.readouterr().out
    assert "forgot" in out and "not found" not in out


@requires_db
def test_cli_index_reports_unchanged_and_pruned_counts(tmp_path, capsys, cli_table):
    """A silent destructive step is the thing to avoid here.

    `files` counts what was RE-indexed, so an unchanged re-run printed "indexed 0 chunks from 0
    files" — indistinguishable from an empty index. And pruning, the destructive half of
    `index`, was reported only through a log record the CLI never configured a handler for, so a
    deletion could happen with no output at all.
    """
    (tmp_path / "a.md").write_text("the caching layer decision", encoding="utf-8")
    (tmp_path / "b.md").write_text("the retry policy decision", encoding="utf-8")
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table]
    main([*base, "index", str(tmp_path)])
    capsys.readouterr()

    main([*base, "index", str(tmp_path)])  # nothing changed
    assert "2 unchanged" in capsys.readouterr().out

    (tmp_path / "b.md").unlink()
    main([*base, "index", str(tmp_path)])
    assert "pruned 1 source" in capsys.readouterr().out


@requires_db
def test_cli_logging_goes_to_stderr_not_stdout(tmp_path, capsys, cli_table):
    """`main()` now configures logging, and stdout must stay clean.

    The CLI prints results on stdout and callers pipe them; the MCP server has the sharper
    version of the same constraint (stdout carries JSON-RPC). Log records belong on stderr.
    """
    (tmp_path / "a.md").write_text("the caching layer decision", encoding="utf-8")
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table]
    main([*base, "index", str(tmp_path)])
    capsys.readouterr()

    (tmp_path / "a.md").unlink()
    main([*base, "index", str(tmp_path)])
    captured = capsys.readouterr()
    # Both halves matter. Asserting only the absence would pass vacuously against the old code,
    # where no handler was configured at all and the record went nowhere — which WAS the bug.
    assert "pruning" in captured.err, "the prune log record was emitted nowhere"
    assert "pruning" not in captured.out, "a log record leaked onto stdout"


def test_cli_db_commands_fail_closed_on_insecure_default_dsn(monkeypatch, tmp_path):
    from recall import cli as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "DEFAULT_DSN",
        "postgresql://recall:recall@db.example.com:5432/recall",
    )

    def _blocked(_: str) -> None:
        raise PermissionError("blocked")

    monkeypatch.setattr(cli_mod, "require_secure_dsn", _blocked)

    with pytest.raises(PermissionError, match="blocked"):
        main(["search", "caching"])

    note = tmp_path / "note.md"
    note.write_text("the caching layer decision was adopted", encoding="utf-8")
    monkeypatch.setattr(cli_mod, "require_secure_dsn", _blocked)
    main(["check", str(note)])


@pytest.mark.parametrize("command", ["index", "check"])
def test_the_postgres_credential_guards_never_see_a_lite_dsn(monkeypatch, tmp_path, command):
    """A lite store's `sqlite:///` address is not a libpq DSN, so neither PostgreSQL credential
    guard may be handed one: `index` opens the store (the fail-closed guard), `check` does not
    (the warning). Each guard is replaced by a spy that records its argument, so a lite DSN
    reaching either one fails here at the assertion, whatever psycopg would have raised for it.

    Red proof: `red_proofs.toml#cli-lite-dsn-reaches-require-secure` and
    `red_proofs.toml#cli-lite-dsn-reaches-insecure-warning`.
    """
    from recall import cli as cli_mod

    for name in ("RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_EMBEDDER", "RECALL_ALLOW_INSECURE_DSN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    handed: list[tuple[str, str]] = []

    def _spy(guard: str):
        def _record(dsn: str) -> None:
            handed.append((guard, dsn))

        return _record

    monkeypatch.setattr(cli_mod, "require_secure_dsn", _spy("require_secure_dsn"))
    monkeypatch.setattr(cli_mod, "warn_if_insecure_dsn", _spy("warn_if_insecure_dsn"))
    folder = tmp_path / "memory"
    folder.mkdir()
    note = folder / "note.md"
    note.write_text("# Note\n\nThe caching layer decision was adopted.\n", encoding="utf-8")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    target = str(folder) if command == "index" else str(note)
    main(["--embedder", "hashing", "--dsn", dsn, command, target])
    assert handed == [], f"a PostgreSQL credential guard was handed a lite DSN: {handed}"


def test_broken_dotenv_setup_requires_a_known_database_target(monkeypatch, tmp_path):
    """STAKES-001: a rejected dotenv must not let bare setup mutate its fallback target.

    Red on a6051cac5 at the calls assertion: main exempts every setup invocation.
    Explicit target, environment target and lite repair remain usable controls.
    """
    import os
    import recall.cli as cli
    import recall.setup as setup
    from recall._env import load_dotenv
    from recall.cli_commands import setup_cmd as setup_wizard

    monkeypatch.chdir(tmp_path)
    for name in ("RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_IGNORE_BROKEN_DOTENV", "BROKEN_AUDIT_VALUE"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_bytes(b"RECALL_SERVING_DSN=postgresql://configured:strong@remote.example/recall\n"
                    b"BROKEN_AUDIT_VALUE=bad\x00value\n")
    with pytest.raises(ValueError) as broken:
        load_dotenv(env)
    assert "RECALL_SERVING_DSN" not in os.environ
    fallback = "postgresql://recall:recall@localhost:5432/recall"
    monkeypatch.setattr(cli, "_DOTENV_ERROR", broken.value)
    monkeypatch.setattr(cli, "DEFAULT_DSN", fallback)
    calls = []
    monkeypatch.setattr(setup, "run_setup_wizard", lambda **kw: calls.append(kw["dsn"]))
    refused = False
    try:
        cli.main(["setup"])
    except SystemExit as exc:
        refused = ".env exists but could not be applied" in str(exc)
    assert calls == [], f"setup used its fallback after losing the configured DSN: {calls!r}"
    assert refused
    for option in ("--dsn", "--serving-dsn", "--serving-d"):
        cli.main([f"{option}={fallback}", "setup"])
        assert calls.pop() == fallback
    monkeypatch.setenv("RECALL_SERVING_DSN", fallback)
    cli.main(["setup"])
    assert calls.pop() == fallback
    monkeypatch.delenv("RECALL_SERVING_DSN")
    monkeypatch.setattr(setup_wizard, "_setup_lite", lambda args: calls.append("lite"))
    cli.main(["setup", "--lite"])
    assert calls == ["lite"]
