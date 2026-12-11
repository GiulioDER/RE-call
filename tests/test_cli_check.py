"""CLI-level checks for `recall check`."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from types import SimpleNamespace

import recall.check
from recall.cli_commands.lint_check import _cmd_check


def test_multi_file_check_enumerates_a_shared_corpus_once(tmp_path, monkeypatch):
    """red_proofs.toml#recall-check-caches-corpus-names"""
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("A memo with no closure marker.", encoding="utf-8")
    second.write_text("Another memo with no closure marker.", encoding="utf-8")

    calls = []
    def count_corpus_names(root, glob=recall.check.DEFAULT_GLOB):
        calls.append((root, glob))
        return set()

    monkeypatch.setattr(recall.check, "corpus_names", count_corpus_names)
    _cmd_check(argparse.Namespace(paths=[str(first), str(second)], corpus=None, strict=False))

    assert calls == [(tmp_path, recall.check.DEFAULT_GLOB)]


def test_precommit_check_enumerates_a_shared_corpus_once(monkeypatch):
    """red_proofs.toml#recall-check-caches-corpus-names"""
    hook = Path(__file__).parents[1] / "hooks" / "pre-commit"
    source = hook.read_text(encoding="utf-8")
    start = source.index("\nimport os\n", source.index("exec python - <<'PY'")) + 1
    snippet = source[start:source.rindex("\nPY\n")]
    calls = []

    def count_corpus_names(root, glob=recall.check.DEFAULT_GLOB):
        calls.append((root, glob))
        return set()

    monkeypatch.setattr(recall.check, "corpus_names", count_corpus_names)
    monkeypatch.setattr(recall.check, "check_file", lambda *_: SimpleNamespace(needs_attention=False))
    monkeypatch.setattr(recall.check, "format_prompt", lambda _result: "")

    def staged_output(command, **_kwargs):
        if command[1:3] == ["diff", "--cached"]:
            return b"notes/first.md\0notes/second.md\0"
        return b"staged memo"

    monkeypatch.setattr(subprocess, "check_output", staged_output)
    try:
        exec(compile(snippet, str(hook), "exec"), {"__name__": "__main__"})  # noqa: S102 - executes the checkout's fixed hook snippet to test its cache path.
    except SystemExit as exc:
        assert not exc.code

    assert calls == [(Path("notes"), recall.check.DEFAULT_GLOB)]
