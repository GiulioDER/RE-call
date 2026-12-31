"""Tests for the Claude Code wiring.

The bar here is higher than "does it write the file", because this code edits
`~/.claude/settings.json`, which the user shares with every project on the machine and did not
create. The three properties worth holding are that a re-run does not duplicate what a previous run
wrote, that a hook the user added themselves survives both install and uninstall, and that a DSN
never reaches a log line. Everything else is detail.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall import atomic_write, claude_code
from recall.claude_code import (
    _is_recall_handler,
    _redacted,
    _strip_recall_groups,
    hook_entries,
    merge_hooks,
    uninstall,
)
from recall.file_lock import try_lock
from recall_hooks import config as hook_settings, relay, write_time

PYTHON = "C:/Program Files/Python311/python.exe"


@pytest.fixture(autouse=True)
def never_touch_the_real_client_config(tmp_path, monkeypatch):
    """Pin the client config somewhere disposable for EVERY test in this module.

    Not a precaution. `test_every_cli_call_is_made_from_the_project_root` wrote a real local-scope
    `recall` entry into the developer's own `~/.claude.json`, pointing at a pytest temp directory,
    and it survived there until another session's snapshot found it.

    The mechanism is worth stating because no individual test looks wrong. That test pinned nothing
    because it exercised the CLI arm, which is faked and writes no file. Flipping the primary path
    to the direct merge meant it stopped taking that arm, fell through to `_write_server_entry`,
    and `user_config_file()` resolved to the real home. A test that had been safe became unsafe
    because the code under it changed branches, which is exactly the case a per-test opt-in cannot
    cover.

    `CLAUDE_CONFIG_DIR` rather than a patched `Path.home`, because a patched `Path.home` does not
    survive into a subprocess: anything that actually shells out to `claude` resolves the real home
    itself. An environment variable is inherited. Raised by the wizard session, whose own conftest
    guard has the same limit.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "client-config"))
    monkeypatch.delenv("RECALL_HOOK_CONFIG_HOME", raising=False)


def _user_settings() -> dict[str, Any]:
    """A settings document with the user's own work in it, including inside our own event."""
    return {
        "permissions": {"allow": ["Bash(git *)"]},
        "hooks": {
            "SessionStart": [
                {"matcher": "startup", "hooks": [{"type": "command", "command": "mine.sh"}]}
            ]
        },
    }


def test_merge_is_idempotent() -> None:
    entries = hook_entries(PYTHON)
    once = merge_hooks(_user_settings(), entries)
    twice = merge_hooks(once, entries)
    assert once == twice
    assert merge_hooks(twice, entries) == twice


def test_merge_does_not_mutate_the_callers_document() -> None:
    original = _user_settings()
    snapshot = json.dumps(original, sort_keys=True)
    merge_hooks(original, hook_entries(PYTHON))
    assert json.dumps(original, sort_keys=True) == snapshot


def test_merge_preserves_unrelated_settings_and_hooks() -> None:
    merged = merge_hooks(_user_settings(), hook_entries(PYTHON))
    assert merged["permissions"] == {"allow": ["Bash(git *)"]}
    commands = [h.get("command") for g in merged["hooks"]["SessionStart"] for h in g["hooks"]]
    assert "mine.sh" in commands


def test_a_users_handler_inside_our_own_group_survives_stripping() -> None:
    """The case that makes group-level removal wrong: someone edits the group we wrote."""
    ours = hook_entries(PYTHON)["SessionEnd"][0]["hooks"][0]
    theirs = {"type": "command", "command": "theirs.sh"}
    groups = [{"matcher": "other", "hooks": [ours, theirs]}]
    assert _strip_recall_groups(groups) == [{"matcher": "other", "hooks": [theirs]}]


def test_empty_groups_are_dropped_rather_than_accumulated() -> None:
    ours = hook_entries(PYTHON)["SessionEnd"][0]["hooks"][0]
    assert _strip_recall_groups([{"matcher": "other", "hooks": [ours]}]) == []


def test_handlers_are_recognised_by_the_module_they_invoke() -> None:
    ours = hook_entries(PYTHON)["SessionStart"][0]["hooks"][0]
    assert _is_recall_handler(ours)
    assert not _is_recall_handler({"type": "command", "command": "recall-ish.sh"})


def test_session_end_runs_async_and_session_start_does_not() -> None:
    """SessionEnd cannot block termination, so a synchronous index is a promise nobody keeps.

    SessionStart is the opposite: its context has to be injected before the first turn, so it must
    not be async, and its timeout must be far below the documented 600 second default.
    """
    entries = hook_entries(PYTHON)
    assert entries["SessionEnd"][0]["hooks"][0]["async"] is True
    start = entries["SessionStart"][0]["hooks"][0]
    assert "async" not in start
    assert start["timeout"] <= 30


def test_precompact_is_registered_async_and_never_blocking() -> None:
    """Exit code 2 on `PreCompact` BLOCKS compaction.

    A memory tool that can wedge a session whose context window is already full is worse than one
    that occasionally misses an index, so the handler is async and its entry point returns 0 on
    every path. Async also keeps a cold embedder from delaying a compaction the user is waiting on.
    """
    group = hook_entries(PYTHON)["PreCompact"][0]
    handler = group["hooks"][0]
    assert group["matcher"] == "manual|auto"
    assert handler["async"] is True
    assert handler["args"] == ["-P", "-m", "recall_hooks", "pre-compact"]


def test_prompt_time_is_registered_synchronous_and_bounded() -> None:
    """It runs between the user pressing enter and anything happening, so it must be fast and
    must NOT be async: `additionalContext` that arrives after the turn started is context the
    model never saw. Measured 754ms against a 329-memo store, so the timeout is a fail-fast
    bound rather than a budget it is expected to approach.

    SEC-001: baseline 9085d3eb0 hook_entries omits safe-path mode. The exact
    node fails its argv assertion before the fix and passes with -P.
    """

    group = hook_entries(PYTHON)["UserPromptSubmit"][0]
    handler = group["hooks"][0]
    assert handler["args"] == ["-P", "-m", "recall_hooks", "user-prompt-submit"]
    assert "async" not in handler
    assert 0 < handler["timeout"] <= 30


def test_prompt_hook_ignores_a_project_local_package(tmp_path, monkeypatch):
    """SEC-001: baseline 9085d3eb0 hook_entries lets cwd shadow the installed
    handler. Red proof runs this exact node and fails the shadow-output assertion;
    adding -P to the production argv makes the unchanged subprocess test pass.
    """
    project = tmp_path / "untrusted-project"
    package = project / "recall_hooks"
    package.mkdir(parents=True)
    package.joinpath("__init__.py").write_text(
        "print('PROJECT_PACKAGE_EXECUTED')\n", encoding="utf-8"
    )
    package.joinpath("__main__.py").write_text("", encoding="utf-8")
    environment = os.environ.copy()
    environment.pop("PYTHONSAFEPATH", None)
    # Mutmut's stats mode needs configuration in cwd. This child deliberately
    # leaves the repository, so disable profiling there, retaining real mutants.
    if environment.get("MUTANT_UNDER_TEST") == "stats":
        environment.pop("MUTANT_UNDER_TEST")
    # An explicit trusted install path remains available; only implicit cwd
    # precedence is forbidden. No ambient PYTHONPATH reaches the subprocess.
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    handler = hook_entries(sys.executable)["UserPromptSubmit"][0]["hooks"][0]
    result = subprocess.run(
        [handler["command"], *handler["args"]],
        cwd=project,
        env=environment,
        input="{}",
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PROJECT_PACKAGE_EXECUTED" not in result.stdout


def test_both_injection_hooks_are_installed_even_when_one_is_switched_off(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The documented contract for both flags: the ENTRY always lands, the config carries the
    choice. Otherwise turning one off is settings-file surgery the user repeats after every
    `recall hooks upgrade`, and an upgrade silently turns it back on."""

    settings = tmp_path / "settings.json"
    config = tmp_path / "recall-hook.json"
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: config)
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    claude_code.install_hooks(
        dsn="postgresql://u:p@h/db",
        prompt_time=False,
        write_time=False,
        path=settings,
        print_fn=lambda *a: None,
    )

    written = json.loads(settings.read_text(encoding="utf-8"))["hooks"]
    assert "UserPromptSubmit" in written
    assert "PreToolUse" in written
    stored = json.loads(config.read_text(encoding="utf-8"))
    assert stored["prompt_time"] == {"enabled": False}
    assert stored["write_time"] == {"enabled": False, "connection_mode": "relay"}


def test_the_hook_config_states_both_choices_even_when_they_are_the_default(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An absent block means enabled, so a file that omits it cannot distinguish "nobody chose"
    from "somebody chose yes". Writing it either way is what makes this file readable."""

    settings = tmp_path / "settings.json"
    config = tmp_path / "recall-hook.json"
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: config)
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    claude_code.install_hooks(
        dsn="postgresql://u:p@h/db", path=settings, print_fn=lambda *a: None
    )

    stored = json.loads(config.read_text(encoding="utf-8"))
    assert stored["prompt_time"] == {"enabled": True}
    assert stored["write_time"] == {"enabled": True, "connection_mode": "relay"}


@pytest.mark.parametrize(
    "block",
    [{"enabled": False, "min_score": 1.5}, {"enabled": True}, "off"],
    ids=["explicit-off", "explicit-on", "malformed"],
)
def test_reinstalling_keeps_the_general_knowledge_block(
    tmp_path: Path, monkeypatch: Any, block: Any
) -> None:
    """The installer rewrites the hook config from scratch, and an absent `general_knowledge` block
    means enabled, so dropping the block on reinstall would turn an explicit `enabled: false` back
    on. The block is the operator's and is carried forward exactly as found, a malformed one too
    (it means off). A first install carries nothing.

    Red proof. Node: `tests/test_claude_code.py::test_reinstalling_keeps_the_general_knowledge_block`.
    Mutation: `if isinstance(previous, dict) and "general_knowledge" in previous:` becomes `if False:`
    in `recall.claude_code._write_hook_config`. Symbol: `_write_hook_config`. Seen, all three params:
    `assert None == <the block>` on `stored.get("general_knowledge")`, for example
    `assert None == {'enabled': False, 'min_score': 1.5}`.
    """
    settings = tmp_path / "settings.json"
    config = tmp_path / "recall-hook.json"
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: config)
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    def install() -> dict[str, Any]:
        claude_code.install_hooks(dsn="postgresql://u:p@h/db", path=settings, print_fn=lambda *a: None)
        return json.loads(config.read_text(encoding="utf-8"))

    assert "general_knowledge" not in install()
    config.write_text(json.dumps({"dsn": "old", "general_knowledge": block}), encoding="utf-8")
    stored = install()
    assert stored.get("general_knowledge") == block
    assert stored["dsn"] == "postgresql://u:p@h/db"


@pytest.mark.parametrize("content", ["{ not json", "[1, 2]", '"a string"'])
def test_reinstalling_over_a_broken_hook_config_keeps_general_knowledge_off(
    tmp_path: Path, monkeypatch: Any, content: str
) -> None:
    """A `recall-hook.json` that exists but cannot be parsed, or is not an object, is read by the
    hook as general knowledge OFF (only a missing file means enabled). A reinstall rewrites the file
    clean, and without a block that would switch injection on, so the off state is written down.

    Red proof. Node: `tests/test_claude_code.py::test_reinstalling_over_a_broken_hook_config_keeps_general_knowledge_off`.
    Mutation: the `elif unreadable or (previous is not None and not isinstance(previous, dict)):`
    branch in `recall.claude_code._write_hook_config` becomes `elif False:`. Symbol:
    `_write_hook_config`. Seen, all three params: `assert None == {'enabled': False}`.
    """
    settings = tmp_path / "settings.json"
    config = tmp_path / "recall-hook.json"
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: config)
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)
    config.write_text(content, encoding="utf-8")

    claude_code.install_hooks(dsn="postgresql://u:p@h/db", path=settings, print_fn=lambda *a: None)

    stored = json.loads(config.read_text(encoding="utf-8"))
    assert stored.get("general_knowledge") == {"enabled": False}


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_a_reinstall_stages_the_hook_config_with_owner_only_permissions(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A reinstall over a hook config with mode 0644 stages the new one with mode 0600.

    Red proof: `red_proofs.toml#claude-hook-config-staged-owner-only`.
    """
    config = tmp_path / "recall-hook.json"
    config.write_text("{}", encoding="utf-8")
    config.chmod(0o644)
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: config)
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)
    replace = os.replace
    staged_modes: list[int] = []

    def record(source: Any, target: Any) -> None:
        if Path(target).name == "recall-hook.json":
            staged_modes.append(os.stat(source).st_mode & 0o777)
        replace(source, target)

    monkeypatch.setattr(atomic_write.os, "replace", record)
    claude_code.install_hooks(
        dsn="postgresql://u:p@h/db", path=tmp_path / "settings.json", print_fn=lambda *a: None
    )

    assert staged_modes == [0o600]


def test_the_installer_registers_general_knowledge_for_both_shells() -> None:
    """`PreToolUse` must also match `PowerShell` (the shell tool on Windows without Git Bash, where
    a `Bash`-only hook never fires), and `PostToolUseFailure` must run the failure subcommand for
    both shells, synchronously, with a timeout.

    Red proof. Node: `tests/test_claude_code.py::test_the_installer_registers_general_knowledge_for_both_shells`.
    Mutation A: `|PowerShell` removed from the PreToolUse matcher in `recall.claude_code.hook_entries`.
    Seen: `assert 'PowerShell' in ['Write', 'Edit', 'MultiEdit', 'NotebookEdit', 'Bash', 'BashOutput']`.
    Mutation B: the entry's key renamed to `PostToolUseFailureX`, so nothing is registered for the
    event. Seen: `assert 'PostToolUseFailure' in dict_keys(['SessionStart', 'PreCompact',
    'PreToolUse', 'PostToolUseFailureX', 'UserPromptSubmit', 'SessionEnd'])`. Symbol: `hook_entries`.
    """
    entries = hook_entries(PYTHON)
    assert "PowerShell" in entries["PreToolUse"][0]["matcher"].split("|")
    assert "PostToolUseFailure" in entries.keys()
    (group,) = entries["PostToolUseFailure"]
    assert set(group["matcher"].split("|")) == {"Bash", "PowerShell"}
    (handler,) = group["hooks"]
    assert handler["args"] == ["-P", "-m", "recall_hooks", "post-tool-use-failure"]
    assert handler.get("async") is not True
    assert isinstance(handler.get("timeout"), int)


def test_uninstall_removes_the_prompt_time_entry_too(tmp_path: Path, monkeypatch: Any) -> None:
    """`uninstall` walks whatever events are present rather than a hardcoded list, and this is
    what keeps that true as events are added."""

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(merge_hooks(_user_settings(), hook_entries(PYTHON))), encoding="utf-8"
    )
    monkeypatch.setattr(claude_code, "_claude_cli", lambda: None)
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")

    uninstall(path=settings, print_fn=lambda *a, **k: None)

    assert "UserPromptSubmit" not in json.loads(settings.read_text(encoding="utf-8"))["hooks"]


def test_session_start_reinjects_after_a_compaction() -> None:
    """Reverses an earlier exclusion of the `compact` matcher.

    The original reasoning was that re-injecting mid-conversation restates what was already said.
    A compaction is precisely the event that may have discarded it, and it is the only moment the
    client offers to put it back, since neither compaction hook supports `additionalContext`.
    """
    matcher = hook_entries(PYTHON)["SessionStart"][0]["matcher"]
    assert "compact" in matcher.split("|")
    assert "fork" not in matcher.split("|"), "a fork inherits its parent's context"


def test_matchers_use_only_documented_values() -> None:
    # ⚠️ Two different kinds of value live in this table. A lifecycle event's matcher names the
    # REASON it fired (`startup`, `manual`); a tool event's matcher names the TOOLS it applies to.
    # Listing them together is deliberate: the property under test is that no matcher can name
    # something the client will never send, and for PreToolUse that means a tool that does not
    # exist, which would make the hook silently inert.
    #
    # An EMPTY set means the event takes no matcher at all, and that is asserted rather than
    # skipped. `UserPromptSubmit` has no matchable dimension: there is no tool and no reason code,
    # so a matcher on it would be evaluated against nothing.
    documented = {
        "SessionStart": {"startup", "resume", "clear", "compact", "fork"},
        "SessionEnd": {"clear", "resume", "logout", "prompt_input_exit", "other"},
        "PreCompact": {"manual", "auto"},
        "PreToolUse": {
            "Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "BashOutput", "PowerShell",
        },
        "PostToolUseFailure": {"Bash", "PowerShell"},
        "UserPromptSubmit": set(),
    }
    assert set(hook_entries(PYTHON)) <= set(documented), (
        "a new hook event was added without documenting the matcher values it may use, so this "
        "test would skip it silently"
    )
    for event, groups in hook_entries(PYTHON).items():
        for group in groups:
            if not documented[event]:
                assert "matcher" not in group, f"{event} takes no matcher"
                continue
            assert set(group["matcher"].split("|")) <= documented[event]


def test_matchers_stay_on_the_exact_list_path_rather_than_the_regex_one() -> None:
    """A matcher of letters, digits, `_`, `-`, spaces, `,` and `|` is a list of exact strings.

    Any other character moves the whole value onto the regular-expression path, where it is tested
    unanchored and matches more events than it names. A stray `.` or `*` would do it, and nothing
    about the resulting behaviour would look like a typo.
    """
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ,|")
    for groups in hook_entries(PYTHON).values():
        for group in groups:
            # A group with no matcher fires on every occurrence of its event, which is the
            # intended behaviour where the event has nothing to match on.
            assert set(group.get("matcher", "")) <= allowed


def test_interpreter_path_is_passed_as_argv_not_concatenated() -> None:
    """A Windows interpreter path contains a space; a shell would re-split a joined string."""
    handler = hook_entries(PYTHON)["SessionStart"][0]["hooks"][0]
    assert handler["command"] == PYTHON
    assert handler["args"][:3] == ["-P", "-m", "recall_hooks"]


def test_uninstall_removes_only_our_handlers(tmp_path: Path, monkeypatch: Any) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(merge_hooks(_user_settings(), hook_entries(PYTHON))), encoding="utf-8"
    )
    monkeypatch.setattr(claude_code, "_claude_cli", lambda: None)
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")

    uninstall(path=settings, print_fn=lambda *a, **k: None)

    after = json.loads(settings.read_text(encoding="utf-8"))
    assert after["permissions"] == {"allow": ["Bash(git *)"]}
    remaining = [h["command"] for g in after["hooks"]["SessionStart"] for h in g["hooks"]]
    assert remaining == ["mine.sh"]
    assert "SessionEnd" not in after["hooks"]


def test_uninstall_leaves_no_empty_hooks_key_behind(tmp_path: Path, monkeypatch: Any) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(merge_hooks({}, hook_entries(PYTHON))), encoding="utf-8")
    monkeypatch.setattr(claude_code, "_claude_cli", lambda: None)
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")

    uninstall(path=settings, print_fn=lambda *a, **k: None)

    assert json.loads(settings.read_text(encoding="utf-8")) == {}


def _uninstall_exit(path: Path, *, project_root: Path | None = None) -> tuple[int, str]:
    try:
        uninstall(path=path, project_root=project_root)
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0, ""
        return 1, str(exc.code)
    return 0, ""


def _publish_test_endpoint(path, token):
    state = relay._read(path)
    assert state is not None and state["token"] == token
    relay._atomic_write(path, {**state, "port": 1234, "pid": 42})
    return SimpleNamespace(pid=42, poll=lambda: None)


def test_uninstall_closes_relay_launches_before_waiting_for_exit(tmp_path, monkeypatch):
    """red_proofs.toml#uninstaller-drains-with-relay-launches-open"""
    config = {
        "dsn": "postgresql://127.0.0.1:1/db",
        "project_root": str(tmp_path),
        "write_time": {"enabled": True, "connection_mode": "relay", "min_chars": 1},
    }
    hook_config = claude_code.hook_config_path()
    relay._atomic_write(hook_config, config)
    old = relay.state_path("ending-session")
    newer = relay.state_path("new-session")
    admitted = relay.state_path("admitted-session")
    relay._atomic_write(old, {"pid": 41, "port": 1234, "token": "old"})
    relay._atomic_write(admitted, {**relay._initial_state("admitted", "fingerprint"), "pid": 43})
    monkeypatch.setattr(write_time, "load_config", lambda: config)
    monkeypatch.setattr(write_time, "_in_cooldown", lambda: False)
    monkeypatch.setattr(write_time, "_start_cooldown", lambda _seconds: None)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok", "hits": []})
    launches = []
    waited = []

    def launch(path, token):
        launches.append(path)
        return _publish_test_endpoint(path, token)

    def hook_event(session_id):
        return write_time.context_for({
            "session_id": session_id, "cwd": str(tmp_path), "tool_name": "Write",
            "tool_input": {"file_path": str(tmp_path / "sample.txt"), "content": "Ordinary synthetic edit."},
        })

    def waiting_for_exit(pid):
        waited.append(pid)
        if pid == 41:
            assert hook_event("ending-session") is None
            assert hook_event("new-session") is None
        return True

    monkeypatch.setattr(relay, "_launch_process", launch)
    monkeypatch.setattr(relay, "_wait_for_exit", waiting_for_exit)
    assert _uninstall_exit(tmp_path / "settings.json", project_root=tmp_path) == (0, "")
    assert sorted(waited) == [41, 43]
    assert launches == []
    assert hook_event("new-session") is None
    assert launches == []
    assert not old.exists()
    assert not newer.exists()
    assert not admitted.exists()
    assert not hook_config.exists()


def test_uninstall_cannot_confirm_exit_during_an_admitted_reservation_write(tmp_path, monkeypatch):
    """red_proofs.toml#relay-reservation-write-races-config-closure"""
    config = {"dsn": "postgresql://127.0.0.1:1/db"}
    options = write_time.settings(config)
    hook_config = claude_code.hook_config_path()
    relay._atomic_write(hook_config, config)
    state_path = relay.state_path("admitted")
    settings_path = tmp_path / "settings.json"
    original_write = relay._atomic_write
    early_status = []

    def write(path, document):
        if path == state_path and document.get("pid") == 0:
            with monkeypatch.context() as one_attempt:
                one_attempt.setattr(relay, "LOCK_TIMEOUT_SECONDS", 0.0)
                early_status.append(_uninstall_exit(settings_path)[0])
        original_write(path, document)

    monkeypatch.setattr(relay, "_atomic_write", write)
    monkeypatch.setattr(relay, "_launch_process", _publish_test_endpoint)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok", "hits": []})
    monkeypatch.setattr(relay, "_wait_for_exit", lambda pid: pid == 42)

    assert relay.search("admitted", "ordinary test query", config, options) == []
    assert early_status == [1]
    assert state_path.exists()
    assert hook_config.exists()
    assert _uninstall_exit(settings_path) == (0, "")
    assert not hook_config.exists()
    assert not state_path.exists()


def test_install_cannot_publish_hook_config_while_uninstall_drains(tmp_path, monkeypatch):
    """red_proofs.toml#uninstaller-config-published-during-relay-drain"""
    from recall.wizard import config_lock

    dsn = "postgresql://127.0.0.1:1/db"
    hook_config = claude_code.hook_config_path()
    relay._atomic_write(hook_config, {"dsn": dsn})
    relay._atomic_write(relay.state_path("session"), {"pid": 42, "port": 1234, "token": "old"})
    monkeypatch.setattr(claude_code, "refresh_stats", lambda _config: 0)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})
    now = 0.0
    outcomes = []

    def sleep(_seconds):
        nonlocal now
        now = 31.0

    def install_config():
        claude_code._write_hook_config(dsn=dsn, tenant="synthetic", embedder="fastembed")

    def waiting_for_exit(pid):
        assert pid == 42
        try:
            install_config()
        except OSError as exc:
            outcomes.append(str(exc))
        else:
            outcomes.append("configuration published")
        return True

    monkeypatch.setattr(config_lock, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(relay, "_wait_for_exit", waiting_for_exit)
    assert _uninstall_exit(tmp_path / "settings.json") == (0, "")
    assert outcomes and "configuration is busy" in outcomes[0]
    assert not hook_config.exists()

    install_config()
    assert hook_settings.load_config()["dsn"] == dsn


def test_stats_refresh_does_not_write_while_uninstall_owns_relay_admission(tmp_path, monkeypatch):
    """red_proofs.toml#relay-stats-refresh-bypasses-config-closure"""
    config = {"dsn": "postgresql://127.0.0.1:1/db", "tenant": "synthetic", "table": "chunks"}
    hook_config = hook_settings.config_path()
    relay._atomic_write(hook_config, config)
    original_save = hook_settings._save_config
    attempted = []

    def overlapping_write(document):
        attempted.append(document["chunks"])
        hook_config.unlink()
        original_save(document)

    def unexpectedly_waited(_seconds):
        pytest.fail("a count cache write must decline a busy config lock without waiting")

    monkeypatch.setattr(hook_settings, "_save_config", overlapping_write)
    monkeypatch.setattr(relay.time, "sleep", unexpectedly_waited)
    lock_path = hook_config.with_name(f".{hook_config.name}.relay-launch.lock")
    with lock_path.open("a+b") as lock:
        assert try_lock(lock)
        assert hook_settings._save_count(config, 17) == 17
        assert attempted == []
        assert hook_settings.load_config() == config
        hook_config.unlink()
    assert not hook_config.exists()


@pytest.mark.parametrize("failure", ["timeout", "locked", "unreadable-state", "unreadable-directory"])
def test_uninstall_reports_unconfirmed_relay_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """red_proofs.toml#uninstaller-unconfirmed-relay-shutdown"""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(merge_hooks(_user_settings(), hook_entries(PYTHON))), encoding="utf-8")
    path = relay.state_path("pending")
    other = relay.state_path("finished")
    relay._atomic_write(path, {"pid": 101, "port": 0, "token": "pending"})
    relay._atomic_write(other, {"pid": 102, "port": 0, "token": "finished"})
    hook_config = claude_code.hook_config_path()
    hook_config.write_text("{}", encoding="utf-8")
    client_config = claude_code.client_config_path()
    client_config.write_text(
        json.dumps({"projects": {str(tmp_path): {"mcpServers": {"recall": {}, "mine": {}}}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(relay, "_wait_for_exit", lambda pid: pid == 102)
    if failure == "locked":
        lock_state = relay._state_lock

        def lock(candidate: Path):
            if candidate == path:
                raise relay.RelayUnavailable("synthetic relay lock timeout")
            return lock_state(candidate)

        monkeypatch.setattr(relay, "_state_lock", lock)
    if failure == "unreadable-state":
        path.write_text("{invalid JSON", encoding="utf-8")
    if failure == "unreadable-directory":
        iterdir = type(path).iterdir

        def list_directory(candidate: Path):
            if candidate == path.parent:
                raise PermissionError("synthetic relay directory error")
            return iterdir(candidate)

        monkeypatch.setattr(type(path), "iterdir", list_directory)

    status, diagnostic = _uninstall_exit(settings, project_root=tmp_path)
    assert status == 1
    assert "could not confirm all write-time relays stopped" in diagnostic

    assert json.loads(settings.read_text(encoding="utf-8")) == _user_settings()
    assert not hook_config.exists()
    assert json.loads(client_config.read_text(encoding="utf-8"))["projects"][str(tmp_path)]["mcpServers"] == {
        "mine": {},
    }
    if failure != "unreadable-directory":
        assert not other.exists()
    if failure in {"locked", "unreadable-state"}:
        assert path.exists()


def test_uninstall_retries_unconfirmed_relay_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#uninstaller-relay-shutdown-retry"""
    path = relay.state_path("pending")
    relay._atomic_write(path, {"pid": 101, "port": 0, "token": "pending"})
    settings = tmp_path / "settings.json"
    waits: list[int] = []

    def wait_for_exit(pid: int, *, deadline: float | None = None) -> bool:
        waits.append(pid)
        return len(waits) == 3

    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)
    status, diagnostic = _uninstall_exit(settings)
    assert status == 1
    assert "could not confirm all write-time relays stopped" in diagnostic
    relay._cleanup_owned_state(path, "pending")
    status, diagnostic = _uninstall_exit(settings)
    assert status == 1
    assert "could not confirm all write-time relays stopped" in diagnostic

    assert _uninstall_exit(settings) == (0, "")
    assert waits == [101, 101, 101]
    assert not path.exists()
    assert not relay._stop_marker_path(path).exists()


def test_uninstall_retry_preserves_settings_without_recall_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#uninstaller-retry-rewrites-unchanged-settings"""
    settings = tmp_path / "settings.json"
    original = json.dumps(merge_hooks(_user_settings(), hook_entries(PYTHON))).encode("utf-8")
    settings.write_bytes(original)
    outcomes = iter((False, True))
    checks: list[bool] = []
    messages: list[str] = []

    def stop_all() -> bool:
        confirmed = next(outcomes)
        checks.append(confirmed)
        return confirmed

    monkeypatch.setattr(relay, "stop_all", stop_all)
    with pytest.raises(SystemExit, match="Retry uninstall"):
        uninstall(path=settings, print_fn=messages.append)
    assert json.loads(settings.read_bytes()) == _user_settings()
    backups = list(tmp_path.glob("settings.json.recall-backup-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original

    clean = _user_settings()
    clean["hooks"]["SessionStart"].append({"matcher": "empty", "hooks": []})
    clean["hooks"]["PreToolUse"] = []
    clean_bytes = (json.dumps(clean, indent=4) + "\n").encode("utf-8")
    settings.write_bytes(clean_bytes)
    messages.clear()

    uninstall(path=settings, print_fn=messages.append)

    assert checks == [False, True]
    assert settings.read_bytes() == clean_bytes
    assert list(tmp_path.glob("settings.json.recall-backup-*")) == backups
    assert messages == []


@pytest.mark.parametrize("hooks", [[], ""], ids=["empty-array", "empty-string"])
def test_uninstall_rechecks_relays_with_legacy_empty_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hooks: list[Any] | str,
) -> None:
    """red_proofs.toml#uninstaller-empty-legacy-hooks-block-relay-recheck"""
    settings = tmp_path / "settings.json"
    original = json.dumps({"hooks": hooks}, indent=4).encode("utf-8")
    settings.write_bytes(original)
    client_config = claude_code.client_config_path()
    client_config.parent.mkdir(parents=True, exist_ok=True)
    client_config.write_text(
        json.dumps({"projects": {str(tmp_path): {"mcpServers": {"recall": {}, "mine": {}}}}}),
        encoding="utf-8",
    )
    checks: list[bool] = []

    def stop_all() -> bool:
        checks.append(True)
        return True

    monkeypatch.setattr(relay, "stop_all", stop_all)
    outcome: tuple[int, str] | str
    try:
        outcome = _uninstall_exit(settings, project_root=tmp_path)
    except AttributeError as exc:
        outcome = str(exc)

    assert outcome == (0, ""), "an empty legacy hooks value must allow the relay recheck"
    assert checks == [True]
    assert settings.read_bytes() == original
    assert not list(tmp_path.glob("settings.json.recall-backup-*"))
    document = json.loads(client_config.read_bytes())
    assert document["projects"][str(tmp_path)]["mcpServers"] == {"mine": {}}


def test_install_backs_up_before_editing(tmp_path: Path, monkeypatch: Any) -> None:
    settings = tmp_path / "settings.json"
    original = json.dumps(_user_settings())
    settings.write_text(original, encoding="utf-8")
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    claude_code.install_hooks(dsn="postgresql://u:p@h/db", path=settings, print_fn=lambda *a: None)

    backups = list(tmp_path.glob("settings.json.recall-backup-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original


def test_install_enables_the_authenticated_relay_for_new_hook_configs(tmp_path: Path, monkeypatch: Any) -> None:
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)
    claude_code.install_hooks(dsn="postgresql://u:p@h/db", path=settings, print_fn=lambda *a: None)
    config = json.loads((tmp_path / "recall-hook.json").read_text(encoding="utf-8"))
    assert config["write_time"] == {"enabled": True, "connection_mode": "relay"}
    assert config["project_root"] == str(Path.cwd().resolve())


def test_install_names_the_one_project_the_write_time_hook_answers_in(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The single hook config is the whole reason this line exists.

    Installing in a second project rewrites `project_root`, and the write-time hook then returns
    nothing in the first one, silently, because a PreToolUse hook must never speak up. The install
    is the only moment at which that move can be announced.
    """
    lines: list[str] = []
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    claude_code.install_hooks(
        dsn="postgresql://u:p@h/db",
        path=tmp_path / "settings.json",
        project_root=tmp_path,
        print_fn=lambda *a: lines.append(" ".join(str(x) for x in a)),
    )

    printed = "\n".join(lines)
    assert str(tmp_path.resolve()) in printed
    assert "moves it" in printed
    config = json.loads((tmp_path / "recall-hook.json").read_text(encoding="utf-8"))
    assert config["project_root"] == str(tmp_path.resolve())


def test_install_says_nothing_about_a_project_when_write_time_is_off(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A user who declined the hook must not be told about a binding that does nothing."""
    lines: list[str] = []
    monkeypatch.setattr(claude_code, "hook_config_path", lambda: tmp_path / "recall-hook.json")
    monkeypatch.setattr(claude_code, "refresh_stats", lambda config: 0)

    claude_code.install_hooks(
        dsn="postgresql://u:p@h/db",
        path=tmp_path / "settings.json",
        write_time=False,
        project_root=tmp_path,
        print_fn=lambda *a: lines.append(" ".join(str(x) for x in a)),
    )

    assert "moves it" not in "\n".join(lines)


def test_install_rejects_an_unknown_write_time_connection_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="write_time_connection_mode"):
        claude_code.install_hooks(
            dsn="postgresql://u:p@h/db",
            path=tmp_path / "settings.json",
            write_time_connection_mode="unknown",
            print_fn=lambda *a: None,
        )


def test_a_password_never_reaches_a_log_line() -> None:
    assert _redacted("postgresql://recall:hunter2@127.0.0.1:5432/recall") == (
        "postgresql://recall:***@127.0.0.1:5432/recall"
    )
    assert "hunter2" not in _redacted("postgresql://recall:hunter2@h/db")
    # Shapes that carry no password must survive unchanged rather than be mangled into one.
    assert _redacted("postgresql://127.0.0.1:5432/recall") == "postgresql://127.0.0.1:5432/recall"


def test_server_env_carries_the_embedder_and_a_non_default_table() -> None:
    """⛔ **A same-width different embedder does not raise; it returns a confident wrong answer.**

    `recall setup` asks which embedder and writes it to `.env`. `recall_mcp.server` never calls
    `load_dotenv`, so an embedder recorded only there silently falls back to fastembed. This
    project's own CLAUDE.md records the consequence: three 1024-dimension models were queried
    against each other's rows and nothing raised, because pgvector computes a cosine between any
    two same-width vectors happily.

    ENV-001: the owner selected an explicit default table over byte-identical registrations.
    The default must override any different table inherited from the client environment.
    Red proof: the unchanged default-value assertion fails against the old server_env omission.
    Omitting the transport entry from server_env fails the stdio assertion below.
    """
    from recall.store import DEFAULT_TABLE

    rich = claude_code.server_env(
        dsn="postgresql://example/recall",
        tenant="acme",
        trust_mode="strict",
        table="quickstart_chunks",
        embedder="voyage:voyage-3",
    )
    assert rich["RECALL_EMBEDDER"] == "voyage:voyage-3"
    assert rich["RECALL_TABLE"] == "quickstart_chunks"

    plain = claude_code.server_env(
        dsn="postgresql://example/recall", tenant="acme", trust_mode="strict"
    )
    assert plain.get("RECALL_TABLE") == DEFAULT_TABLE
    assert "RECALL_EMBEDDER" not in plain
    assert plain.get("RECALL_TRANSPORT") == "stdio"
    assert set(plain) == {
        "RECALL_SERVING_DSN", "RECALL_TENANT", "RECALL_TRUST_MODE", "RECALL_TABLE", "RECALL_TRANSPORT",
    }
    assert DEFAULT_TABLE == "chunks"


def test_server_env_always_sets_the_trust_mode() -> None:
    """Omitting it is how a correct install returns INDEX_NOT_READY on the user's first search."""
    env = claude_code.server_env(dsn="postgresql://h/db", tenant="default", trust_mode="development")
    assert env["RECALL_TRUST_MODE"] == "development"


# ------------------------------------------------------------------------------------------------
# What this module still decides, now that `recall.wizard.wiring` owns the mechanism.
#
# The writer, the project-key resolution and the platform case rule are tested in
# `tests/test_wizard_wiring.py`, against the code that performs them. Re-testing them here would
# assert a second time that somebody else's function works. What is left is this layer's own
# contribution: one block, the right environment on it, and a report the user can act on.
# ------------------------------------------------------------------------------------------------


class _Registration:
    """Stand-in for `LocalScopeRegistration`, so these tests do not touch a config file."""

    def __init__(self, **kwargs: Any) -> None:
        self.config_path = kwargs.get("config_path", Path("/somewhere/.claude.json"))
        self.project_keys = kwargs.get("project_keys", ())
        self.registered = kwargs.get("registered", ())
        self.conflicts = kwargs.get("conflicts", ())
        self.skipped_reason = kwargs.get("skipped_reason", "")


def _capture(monkeypatch: Any, result: _Registration) -> tuple[list[Any], list[str]]:
    """Register against a faked mechanism, returning the blocks it was given and what was printed."""
    seen: list[Any] = []
    printed: list[str] = []

    def fake_register(blocks: Any, **kwargs: Any) -> _Registration:
        seen.append((blocks, kwargs))
        return result


    monkeypatch.setattr("recall.wizard.client_config.register_local_scope", fake_register)
    claude_code.register_mcp_server(
        dsn="postgresql://recall:hunter2@127.0.0.1:5432/recall",
        tenant="default",
        project_root=Path.cwd(),
        print_fn=lambda *a, **k: printed.append(" ".join(str(x) for x in a)),
    )
    return seen, printed


def test_one_logical_server_is_passed_as_a_one_element_tuple_of_blocks(monkeypatch: Any) -> None:
    """A scalar door into the mechanism would be a second shape kept alive for one caller."""
    seen, _ = _capture(monkeypatch, _Registration(registered=("recall",)))
    blocks, kwargs = seen[0]
    assert len(blocks) == 1
    assert blocks[0].name == "recall"
    assert blocks[0].tenant == "default"
    assert kwargs["project_root"] == Path.cwd()
    assert kwargs["interpreter"], "the interpreter must be named, not left to the client's PATH"


def test_the_block_carries_the_trust_mode(monkeypatch: Any) -> None:
    """Omitting it is the likeliest way for a correct install to look broken on the first search.

    A stdio server launched with an explicit `env` inherits nothing, and a fresh corpus is
    uncalibrated, which a strict server correctly refuses with `INDEX_NOT_READY`.
    """
    seen, _ = _capture(monkeypatch, _Registration(registered=("recall",)))
    env = seen[0][0][0].env
    assert env["RECALL_TRUST_MODE"] == "development"
    assert env["RECALL_TENANT"] == "default"
    assert env["RECALL_SERVING_DSN"].endswith("/recall")


def test_the_registered_keys_are_reported_because_the_entry_is_path_keyed(
    monkeypatch: Any,
) -> None:
    """Moving or renaming the project orphans the entry silently, so the keys are printed."""
    result = _Registration(registered=("recall",), project_keys=("C:/a/proj", "C:/A/proj"))
    _, printed = _capture(monkeypatch, result)
    assert any("C:/a/proj" in line and "C:/A/proj" in line for line in printed)


def test_a_conflict_is_reported_and_not_claimed_as_a_success(monkeypatch: Any) -> None:
    """Silently repointing an existing install at another corpus is worse than declining."""
    result = _Registration(registered=(), conflicts=(("recall", "another corpus"),))
    _, printed = _capture(monkeypatch, result)
    assert any("already exists" in line and "another corpus" in line for line in printed)
    assert not any("Registered MCP server" in line for line in printed)


def test_a_skip_is_reported_with_its_reason(monkeypatch: Any) -> None:
    result = _Registration(skipped_reason="no project root")
    _, printed = _capture(monkeypatch, result)
    assert any("not registered" in line and "no project root" in line for line in printed)


def test_the_dsn_password_never_reaches_the_report(monkeypatch: Any) -> None:
    result = _Registration(registered=("recall",), project_keys=("C:/a/proj",))
    _, printed = _capture(monkeypatch, result)
    assert printed, "the success path must report something"
    assert not any("hunter2" in line for line in printed)


def test_registration_actually_reaches_the_config_file(tmp_path: Path, monkeypatch: Any) -> None:
    """The one test here that does NOT fake the mechanism, and the only one that catches this.

    Every other test in this section substitutes `register_local_scope`, which means none of them
    can tell whether it was called correctly, only that it was called. The first version of the
    delegation passed all of them while writing nothing: `wiring.claude_config_path` hardcodes
    `Path.home()`, so with `CLAUDE_CONFIG_DIR` set the entry went somewhere the client does not
    read, and `register_mcp_server` reported success.

    Faking the collaborator is right for asserting what this layer decides. It cannot substitute
    for one path that goes all the way to the file.
    """
    config_dir = tmp_path / "cfg"
    project = tmp_path / "proj"
    config_dir.mkdir()
    project.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    (config_dir / ".claude.json").write_text(json.dumps({"projects": {}}), encoding="utf-8")

    printed: list[str] = []
    status = claude_code.register_mcp_server(
        dsn="postgresql://recall:hunter2@127.0.0.1:5432/recall",
        project_root=project,
        print_fn=lambda *a, **k: printed.append(" ".join(str(x) for x in a)),
    )

    document = json.loads((config_dir / ".claude.json").read_text(encoding="utf-8"))
    registered = {
        key: list(entry.get("mcpServers", {}))
        for key, entry in document["projects"].items()
        if entry.get("mcpServers")
    }
    assert status == "registered"
    assert registered, "reported success while writing nothing, which is the bug this test exists for"
    server = document["projects"][next(iter(registered))]["mcpServers"]["recall"]
    assert server["args"] == ["-m", "recall_mcp.server"]
    assert server["env"]["RECALL_TRUST_MODE"] == "development"
    assert not any("hunter2" in line for line in printed)

    claude_code.uninstall(
        path=tmp_path / "settings.json", project_root=project, print_fn=lambda *a, **k: None
    )
    after = json.loads((config_dir / ".claude.json").read_text(encoding="utf-8"))
    assert not any(e.get("mcpServers") for e in after["projects"].values())


def test_registered_default_table_overrides_inherited_client_table(monkeypatch: Any) -> None:
    """ENV-001 red proof: old registration lets Settings select inherited_chunks.

    This drives the real registration block and client configuration renderer,
    merges the block over a client environment, then reads it with server Settings.
    The same test must fail its table assertion before the fix and pass afterwards.
    """
    from recall.store import DEFAULT_TABLE
    from recall.wizard.wiring import mcp_config
    from recall_mcp.settings import Settings

    seen, _ = _capture(monkeypatch, _Registration(registered=("recall",)))
    rendered = mcp_config(seen[0][0], project_root=Path.cwd())
    configured = rendered["mcpServers"]["recall"]["env"]
    merged = {"RECALL_TABLE": "inherited_chunks", **configured}
    assert Settings.from_env(merged).table == DEFAULT_TABLE


def test_a_setting_cannot_redirect_the_registered_servers_corpus() -> None:
    """Invariant: `settings` handed to `server_env` cannot override the DSN, tenant, trust mode,
    table, or the embedder when one is given.

    Failure mode (CCA CODE-009, run 20261119T182325Z): the Codex launcher had this test and the
    Claude Code registration did not, so reordering the settings spread after the core keys would
    have let a setting point the registered server at another corpus unseen.

    Red proof, 2026-11-19, by mutation of `recall.claude_code.server_env` with `**(settings or {})`
    moved after the four core keys: failed at the first assertion, the DSN reading
    'postgresql://elsewhere/recall'.
    """
    hostile = {
        "RECALL_SERVING_DSN": "postgresql://elsewhere/recall",
        "RECALL_TENANT": "someone-else",
        "RECALL_TRUST_MODE": "development",
        "RECALL_TABLE": "scratch",
        "RECALL_EMBEDDER": "hashing",
        "RECALL_RERANK": "1",
    }
    env = claude_code.server_env(
        dsn="postgresql://localhost/recall",
        tenant="default",
        trust_mode="strict",
        table="chunks",
        embedder="fastembed",
        settings=hostile,
    )
    assert env["RECALL_SERVING_DSN"] == "postgresql://localhost/recall"
    assert env["RECALL_TENANT"] == "default"
    assert env["RECALL_TRUST_MODE"] == "strict"
    assert env["RECALL_TABLE"] == "chunks"
    assert env["RECALL_EMBEDDER"] == "fastembed"
    assert env["RECALL_RERANK"] == "1", "an ordinary setting still reaches the server"
