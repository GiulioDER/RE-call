"""The whole hook table the Claude Code installer writes, pinned literally and in event order."""

from __future__ import annotations

import json
import sys

from recall.claude_code import hook_entries


def _handler(subcommand: str, **extra: object) -> dict[str, object]:
    return {
        "type": "command",
        "command": "PY",
        "args": ["-P", "-m", "recall_hooks", subcommand],
        **extra,
    }


EXPECTED = {
    "SessionStart": [
        {
            "matcher": "startup|resume|clear|compact",
            "hooks": [
                _handler("session-start", timeout=15, statusMessage="Recalling project memory")
            ],
        }
    ],
    "PreCompact": [
        {
            "matcher": "manual|auto",
            "hooks": [
                _handler(
                    "pre-compact", **{"async": True}, statusMessage="Saving memory before compaction"
                )
            ],
        }
    ],
    "PreToolUse": [
        {
            "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash|BashOutput|PowerShell",
            "hooks": [_handler("pre-tool-use", timeout=5)],
        }
    ],
    "PostToolUseFailure": [
        {"matcher": "Bash|PowerShell", "hooks": [_handler("post-tool-use-failure", timeout=5)]}
    ],
    "UserPromptSubmit": [
        {
            "hooks": [
                _handler(
                    "user-prompt-submit", timeout=10, statusMessage="Searching project memory"
                )
            ]
        }
    ],
    "SessionEnd": [
        {
            "matcher": "clear|resume|logout|prompt_input_exit|other",
            "hooks": [
                _handler(
                    "session-end", **{"async": True}, statusMessage="Indexing session into recall"
                )
            ],
        }
    ],
}


def test_the_hook_table_is_pinned_key_for_key_and_in_order() -> None:
    """Cites red_proofs.toml#hook-entries-pre-compact-blocks."""
    entries = hook_entries("PY")
    assert json.dumps(entries) == json.dumps(EXPECTED)


def test_no_interpreter_means_the_running_one() -> None:
    """Cites red_proofs.toml#hook-entries-default-interpreter-not-the-running-one."""
    entries = hook_entries()
    commands = {
        handler["command"]
        for groups in entries.values()
        for group in groups
        for handler in group["hooks"]
    }
    assert commands == {sys.executable}
