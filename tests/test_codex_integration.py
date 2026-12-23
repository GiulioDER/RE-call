from __future__ import annotations

import json
import io
import itertools
from types import SimpleNamespace

import pytest

import recall

from recall.codex import install_codex_integration
from recall.wizard import config_lock

# Every variable the cleanup path and the Codex adapter read to decide which session owns a
# transport. A client exports these into the environment a test run inherits, and each one
# outranks the identity a test builds from its own fixture.
_AMBIENT_SESSION_IDENTITY = (
    "CLAUDE_PID",
    "RECALL_MCP_CLIENT",
    "RECALL_MCP_SESSION_ID",
    "RECALL_MCP_KILL_RC",
)


@pytest.fixture(autouse=True)
def _no_ambient_session_identity(monkeypatch) -> None:
    """Keep the running client's session identity out of every test in this file.

    ``close_own_mcp_transports`` prefers ``CLAUDE_PID`` over a marker or session ID, and the
    Codex adapter prefers ``RECALL_MCP_CLIENT`` and ``RECALL_MCP_SESSION_ID`` over the values it
    derives. So a run inside a Claude Code or Codex session judged the fixture's transports by the
    real client's identity instead of the one the test set up. ``RECALL_MCP_KILL_RC`` is cleared
    too because it decides whether a logged kill counts as closed, which two tests assert.

    Red proof, 2026-09-27 at 94551d67, before this fixture existed (the production code was not
    changed; the condition is the inherited environment):

    * ``CLAUDE_PID=10500``, a live ``claude`` process unrelated to the fixture's pids 800 to 802:
      ``test_mcp_cleanup_recovers_marker_from_project_config`` and
      ``test_mcp_cleanup_prefers_the_session_id_over_a_reused_client_mark`` failed with
      ``AssertionError: no transport of this session's (2 belong elsewhere)``,
      ``assert 'none' == 'closed'``.
    * ``RECALL_MCP_CLIENT=ambient-client``, ``CLAUDE_PID`` unset:
      ``test_codex_session_end_passes_a_client_identity_to_shared_cleanup`` failed with
      ``assert 'ambient-client' == 'codex-27536'``, and
      ``test_mcp_cleanup_recovers_marker_from_project_config`` as above.
    * ``RECALL_MCP_SESSION_ID=ambient-session``, ``CLAUDE_PID`` unset:
      ``test_codex_session_end_preserves_the_session_id_for_mcp_cleanup`` failed with
      ``assert 'ambient-session' == 'session-42'``, and both cleanup tests as above.

    With all of them unset the file passed, 13 of 13. With this fixture it passes under each of the
    three conditions above.
    """
    for name in _AMBIENT_SESSION_IDENTITY:
        monkeypatch.delenv(name, raising=False)


def test_codex_plugin_bundle_has_manifest_hooks_and_shared_skills() -> None:
    from recall.codex import codex_plugin_source

    root = codex_plugin_source()
    assert root is not None
    manifest = json.loads((root / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "recall"
    assert manifest["version"] == recall.__version__
    assert manifest["skills"] == "./skills/"
    assert manifest["mcpServers"] == "./.mcp.json"
    assert json.loads((root / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["recall"]
    assert (root / "hooks" / "hooks.json").is_file()
    assert (root / "skills" / "check-memory-before-acting" / "SKILL.md").is_file()
    assert (root / "skills" / "keep-memory-current" / "SKILL.md").is_file()
    assert (root / "skills" / "re-call" / "SKILL.md").is_file()
    session_end = json.loads((root / "hooks" / "hooks.json").read_text(encoding="utf-8"))[
        "hooks"
    ]["SessionEnd"][0]["hooks"][0]
    from recall.codex import SESSION_END_TIMEOUT_SECONDS

    assert session_end["timeout"] == SESSION_END_TIMEOUT_SECONDS


#: `SESSION_END_MAX_TIMEOUT_SEC` in openai/codex `codex-rs/hooks/src/events/session_end.rs`.
CODEX_SESSION_END_CAP_SECONDS = 3


def test_codex_generated_session_end_asks_for_no_more_than_codex_allows() -> None:
    """Invariant: the generated SessionEnd timeout is one Codex honours, not one it clamps.

    Codex clamps a SessionEnd timeout to 1 to 3 s and logs a warning, so the 15 s written before
    #1454 promised the hook a budget it never had. Red proof (2026-11-20):
    `SESSION_END_TIMEOUT_SECONDS = 15` fails the first assertion.
    """
    from recall.codex import SESSION_END_TIMEOUT_SECONDS, _hook_entries

    session_end = _hook_entries("python-test")["SessionEnd"][0]["hooks"][0]
    assert 1 <= SESSION_END_TIMEOUT_SECONDS <= CODEX_SESSION_END_CAP_SECONDS
    assert session_end["timeout"] == SESSION_END_TIMEOUT_SECONDS


def test_codex_install_is_idempotent_and_preserves_user_configuration(tmp_path, monkeypatch) -> None:
    codex_home = tmp_path / "codex"
    marketplace = tmp_path / "agents" / "plugins" / "marketplace.json"
    plugin_destination = marketplace.parent / ".codex" / "plugins" / "recall"
    hooks = codex_home / "hooks.json"
    hooks.parent.mkdir(parents=True)
    hooks.write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "user-hook"}]}]}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    for _ in range(2):
        install_codex_integration(
            dsn="postgresql://example/recall",
            tenant="memory",
            embedder="fastembed:BAAI/bge-large-en-v1.5",
            hooks_path=hooks,
            marketplace_path=marketplace,
            plugin_destination=plugin_destination,
            python_executable="python-test",
            print_fn=lambda *args, **kwargs: None,
        )

    document = json.loads(marketplace.read_text(encoding="utf-8"))
    assert [item["name"] for item in document["plugins"]].count("recall") == 1
    entry = next(item for item in document["plugins"] if item["name"] == "recall")
    assert entry["policy"]["installation"] == "INSTALLED_BY_DEFAULT"
    assert entry["source"]["path"] == "./.codex/plugins/recall"
    assert (plugin_destination / ".codex-plugin" / "plugin.json").is_file()

    hook_document = json.loads(hooks.read_text(encoding="utf-8"))
    assert any(
        group["hooks"][0]["command"] == "user-hook"
        for group in hook_document["hooks"]["UserPromptSubmit"]
    )
    for event in ("SessionStart", "PreCompact", "UserPromptSubmit", "PreToolUse", "SessionEnd"):
        groups = hook_document["hooks"][event]
        assert sum("recall_hooks.codex" in json.dumps(group) for group in groups) == 1

    config = json.loads((codex_home / "re-call" / "recall-hook.json").read_text(encoding="utf-8"))
    # Since CCA ENV-001 (2026-11-04) the Codex installer writes the Claude Code installer's
    # document: this assertion used to pin the reduced one, whose missing `project_root` turned
    # the Codex write-time hook and session-end index off.
    from pathlib import Path

    assert config == {
        "dsn": "postgresql://example/recall",
        "tenant": "memory",
        "embedder": "fastembed:BAAI/bge-large-en-v1.5",
        "table": "chunks",
        "chunks": 0,
        "project_root": str(Path.cwd().resolve()),
        "write_time": {"enabled": True, "connection_mode": "relay"},
        "prompt_time": {"enabled": True},
    }


def test_codex_hook_adapter_normalises_prompt_and_uses_codex_config(tmp_path, monkeypatch) -> None:
    import recall_hooks
    from recall_hooks import codex

    captured = {}

    def fake_main(argv=None):
        captured["argv"] = argv
        captured["payload"] = json.load(codex.sys.stdin)
        return 0

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(recall_hooks, "main", fake_main)
    monkeypatch.setattr(codex.sys, "stdin", codex.io.StringIO(json.dumps({"text": "remember this"})))

    assert codex.main(["user-prompt-submit"]) == 0
    assert captured["argv"] is None
    assert captured["payload"]["prompt"] == "remember this"
    assert captured["payload"]["cwd"]
    assert "RECALL_HOOK_CONFIG_HOME" not in codex.os.environ


def test_codex_session_end_passes_a_client_identity_to_shared_cleanup(monkeypatch) -> None:
    import recall_hooks
    from recall_hooks import codex

    captured = {}

    def fake_main(argv=None):
        captured["payload"] = json.load(codex.sys.stdin)
        return 0

    monkeypatch.setattr(recall_hooks, "main", fake_main)
    monkeypatch.setattr(codex.sys, "stdin", codex.io.StringIO(json.dumps({"cwd": "."})))

    assert codex.main(["session-end"]) == 0
    assert captured["payload"]["_client_pid"].isdigit()
    assert captured["payload"]["_client_mark"] == (
        f"codex-{captured['payload']['_client_pid']}"
    )


def test_codex_session_end_preserves_the_session_id_for_mcp_cleanup(monkeypatch) -> None:
    import recall_hooks
    from recall_hooks import codex

    captured = {}

    def fake_main(argv=None):
        captured["payload"] = json.load(codex.sys.stdin)
        return 0

    monkeypatch.setattr(recall_hooks, "main", fake_main)
    monkeypatch.setattr(
        codex.sys,
        "stdin",
        codex.io.StringIO(json.dumps({"session_id": "session-42", "cwd": "."})),
    )

    assert codex.main(["session-end"]) == 0
    assert captured["payload"]["_client_session_id"] == "session-42"


def test_codex_session_end_cleanup_uses_the_codex_parent_identity(tmp_path, monkeypatch) -> None:
    import recall_hooks

    table = tmp_path / "processes.txt"
    table.write_text(
        "\n".join(
            [
                "800 1 codex.exe app-server",
                "801 800 recall-codex-mcp",
                "802 799 ssh bench-host RECALL_MCP_CLIENT=other-session exec python -m recall_mcp.server",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    killed = tmp_path / "killed.txt"
    monkeypatch.setenv("RECALL_MCP_PS_FILE", str(table))
    monkeypatch.setenv("RECALL_MCP_KILL_FILE", str(killed))
    monkeypatch.setattr(recall_hooks, "_index_and_refresh", lambda payload: 0)
    monkeypatch.setattr("recall_hooks.relay.stop", lambda session_id: None)

    assert recall_hooks.session_end({"_client_pid": "800", "session_id": "codex"}) == 0
    assert killed.read_text(encoding="utf-8").splitlines() == ["801"]


def test_mcp_cleanup_recovers_marker_from_project_config(tmp_path, monkeypatch) -> None:
    from recall_hooks.mcp_cleanup import close_own_mcp_transports

    (tmp_path / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "recall": {
                        "args": [
                            "RECALL_MCP_CLIENT=codex-session",
                            "python -m recall_mcp.server",
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    table = tmp_path / "processes.txt"
    table.write_text(
        "801 800 ssh RECALL_MCP_CLIENT=codex-session python -m recall_mcp.server\n"
        "802 800 ssh RECALL_MCP_CLIENT=other-session python -m recall_mcp.server\n",
        encoding="utf-8",
    )
    killed = tmp_path / "killed.txt"
    monkeypatch.setenv("RECALL_MCP_PS_FILE", str(table))
    monkeypatch.setenv("RECALL_MCP_KILL_FILE", str(killed))

    status, detail = close_own_mcp_transports(cwd=str(tmp_path))
    assert status == "closed", detail
    assert killed.read_text(encoding="utf-8").splitlines() == ["801"]


def test_mcp_cleanup_prefers_the_session_id_over_a_reused_client_mark(tmp_path, monkeypatch) -> None:
    from recall_hooks.mcp_cleanup import close_own_mcp_transports

    (tmp_path / ".mcp.json").write_text(
        json.dumps({
            "mcpServers": {"recall": {"args": [
                "RECALL_MCP_CLIENT=shared-host-checkout",
                "RECALL_MCP_SESSION_ID=session-new",
                "python -m recall_mcp.server",
            ]}}
        }),
        encoding="utf-8",
    )
    table = tmp_path / "processes.txt"
    table.write_text(
        "801 800 ssh RECALL_MCP_CLIENT=shared-host-checkout "
        "RECALL_MCP_SESSION_ID=session-old python -m recall_mcp.server\n"
        "802 800 ssh RECALL_MCP_CLIENT=shared-host-checkout "
        "RECALL_MCP_SESSION_ID=session-new python -m recall_mcp.server\n",
        encoding="utf-8",
    )
    killed = tmp_path / "killed.txt"
    monkeypatch.setenv("RECALL_MCP_PS_FILE", str(table))
    monkeypatch.setenv("RECALL_MCP_KILL_FILE", str(killed))

    status, detail = close_own_mcp_transports(cwd=str(tmp_path))
    assert status == "closed", detail
    assert killed.read_text(encoding="utf-8").splitlines() == ["802"]


@pytest.mark.parametrize("ambiguous", ["markers", "sessions"])
def test_mcp_cleanup_refuses_ambiguous_config_identity(tmp_path, monkeypatch, ambiguous) -> None:
    """Conflicting inferred ownership must never select another session's transports.

    Red proof: both parameterized nodes fail the ``status == 'skipped'`` assertion on
    baseline 29f68af66 at ``_identity_from_config``. Conflicting markers fall through
    to the parent's identity; conflicting session IDs downgrade to the shared marker.
    The identical nodes pass after the refusal boundary is restored. Explicit PID
    and session controls still select only their independently identified transport.
    """
    from recall_hooks.mcp_cleanup import close_own_mcp_transports

    child = tmp_path / "child"
    child.mkdir()
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"parent": {"args": [
            "RECALL_MCP_CLIENT=parent-client RECALL_MCP_SESSION_ID=parent-session",
        ]}}}),
        encoding="utf-8",
    )
    if ambiguous == "markers":
        identities = ["RECALL_MCP_CLIENT=child-one", "RECALL_MCP_CLIENT=child-two"]
    else:
        identities = [
            "RECALL_MCP_CLIENT=shared-child RECALL_MCP_SESSION_ID=child-one",
            "RECALL_MCP_CLIENT=shared-child RECALL_MCP_SESSION_ID=child-two",
        ]
    (child / ".mcp.json").write_text(
        json.dumps({"mcpServers": {
            str(index): {"args": [identity]} for index, identity in enumerate(identities)
        }}),
        encoding="utf-8",
    )
    table = tmp_path / "processes.txt"
    table.write_text(
        "801 100 ssh RECALL_MCP_CLIENT=parent-client "
        "RECALL_MCP_SESSION_ID=parent-session python -m recall_mcp.server\n"
        "802 200 ssh RECALL_MCP_CLIENT=shared-child "
        "RECALL_MCP_SESSION_ID=child-one python -m recall_mcp.server\n"
        "803 200 ssh RECALL_MCP_CLIENT=shared-child "
        "RECALL_MCP_SESSION_ID=child-two python -m recall_mcp.server\n",
        encoding="utf-8",
    )
    killed = tmp_path / "killed.txt"
    monkeypatch.setenv("RECALL_MCP_PS_FILE", str(table))
    monkeypatch.setenv("RECALL_MCP_KILL_FILE", str(killed))

    status, detail = close_own_mcp_transports(cwd=str(child))
    assert status == "skipped", detail
    assert not killed.exists()

    status, detail = close_own_mcp_transports(session_id="child-two", cwd=str(child))
    assert status == "closed", detail
    assert killed.read_text(encoding="utf-8").splitlines() == ["803"]
    killed.unlink()
    status, detail = close_own_mcp_transports(client_pid="100", cwd=str(child))
    assert status == "closed", detail
    assert killed.read_text(encoding="utf-8").splitlines() == ["801"]


def test_codex_mcp_launcher_refuses_missing_configuration(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("RECALL_CODEX_CONFIG", str(tmp_path / "missing.json"))
    from recall_mcp.codex_server import main

    assert main() == 2
    assert "cannot read" in capsys.readouterr().err


@pytest.mark.parametrize("held", ["marketplace", "hooks"])
def test_an_install_writes_nothing_while_another_holds_the_file(tmp_path, monkeypatch, held) -> None:
    """An install waits for another writer of the same file, and gives up without writing to it.

    Both files use the client configuration lock, which writes nothing before it holds the lock: the
    lock this replaced did, and Windows refused that write to a second install. Ledger rows:
    red_proofs.toml#codex-install-marketplace-unlocked and red_proofs.toml#codex-install-hooks-unlocked.
    """
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    files = {"marketplace": tmp_path / "agents" / "marketplace.json", "hooks": tmp_path / "codex" / "hooks.json"}
    plugin = tmp_path / "agents" / "recall"
    files[held].parent.mkdir(parents=True)
    with config_lock.configuration_lock(files[held]):
        clock = itertools.count(step=31.0)
        monkeypatch.setattr(config_lock, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
        with pytest.raises(OSError, match="configuration is busy"):
            install_codex_integration(
                dsn="postgresql://example/recall",
                hooks_path=files["hooks"],
                marketplace_path=files["marketplace"],
                plugin_destination=plugin,
                python_executable="python-test",
                print_fn=lambda *args, **kwargs: None,
            )
    assert not files[held].exists(), "the install wrote the file another writer held"
    assert plugin.exists() == (held == "hooks"), "the plugin is copied under the marketplace lock"


def test_codex_mcp_launcher_uses_installed_config_over_inherited_environment(
    tmp_path, monkeypatch
) -> None:
    from recall_mcp import codex_server

    config = tmp_path / "recall-hook.json"
    config.write_text(
        json.dumps(
            {
                "dsn": "postgresql://installed/recall",
                "tenant": "installed-tenant",
                "embedder": "installed-embedder",
                "table": "installed_chunks",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RECALL_CODEX_CONFIG", str(config))
    monkeypatch.delenv("RECALL_MCP_CLIENT", raising=False)
    monkeypatch.setenv("RECALL_SERVING_DSN", "postgresql://stale/recall")
    monkeypatch.setenv("RECALL_TENANT", "stale-tenant")
    captured = {}
    monkeypatch.setattr(
        "recall_mcp.server.main",
        lambda: captured.update(
            {key: codex_server.os.environ[key] for key in (
                "RECALL_SERVING_DSN", "RECALL_TENANT", "RECALL_EMBEDDER", "RECALL_TABLE",
                "RECALL_MCP_CLIENT",
            )}
        ),
    )

    assert codex_server.main() == 0
    assert captured == {
        "RECALL_SERVING_DSN": "postgresql://installed/recall",
        "RECALL_TENANT": "installed-tenant",
        "RECALL_EMBEDDER": "installed-embedder",
        "RECALL_TABLE": "installed_chunks",
        "RECALL_MCP_CLIENT": f"codex-{codex_server.os.getppid()}",
    }


def test_setup_installs_codex_integration_by_default_when_detected(tmp_path, monkeypatch) -> None:
    from recall.setup import HardwareProbe, run_setup_wizard
    from recall.seed import SeedPlan

    captured = {}
    probe = HardwareProbe(
        cpu_count=8,
        gpu=None,
        free_bytes=100 * 1024**3,
        internet=True,
        fastembed_available=True,
        sentence_transformers_available=False,
    )
    monkeypatch.setattr("recall.setup.probe_hardware", lambda: probe)
    monkeypatch.setattr("recall.setup_choices.module_available", lambda name: True)
    monkeypatch.setattr("recall.setup._prepare_schema_for_embedder", lambda **kwargs: None)
    monkeypatch.setattr("recall.setup.claude_code_detected", lambda: False)
    monkeypatch.setattr("recall.setup.codex_code_detected", lambda: True)
    monkeypatch.setattr(
        "recall.setup.plan_seed",
        lambda root, **kwargs: SeedPlan(root=root, files=(), total_bytes=0),
    )
    monkeypatch.setattr(
        "recall.setup.install_codex_integration",
        lambda **kwargs: captured.update(kwargs),
    )
    answers = iter(["y", "2", "1", "n", "n", "y", "n"])
    output = io.StringIO()

    run_setup_wizard(
        dsn="postgresql://example/recall",
        env_path=tmp_path / ".env",
        input_fn=lambda _prompt="": next(answers),
        print_fn=lambda *args, **kwargs: print(*args, **kwargs, file=output),
    )

    assert captured["dsn"] == "postgresql://example/recall"
    assert captured["embedder"] == "fastembed"
    assert "Codex is wired up" in output.getvalue()


def test_claude_bundle_keeps_claude_hook_entrypoint() -> None:
    from recall.codex import codex_plugin_source

    codex_root = codex_plugin_source()
    assert codex_root is not None
    claude_hooks = json.loads(
        (codex_root.parent / "plugin" / "hooks" / "hooks.json").read_text(encoding="utf-8")
    )
    assert all(
        hook["command"] == "recall-hooks"
        for groups in claude_hooks["hooks"].values()
        for group in groups
        for hook in group["hooks"]
    )
