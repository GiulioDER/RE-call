"""The prompt hook reads the folder the index reads, and never offers a replaced memo as current.

Driven through `user_prompt_submit`, on the text a session receives.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from recall_hooks import prompt_time

PROMPT = "what command runs the juniper staging audit and where is its report"
OLD = "Run make staging-audit for the juniper staging audit. Its report is audit.json."
NEW = "Run make staging-verify for the juniper staging audit. Its report is verify.json."


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An isolated hook config whose memo folder is `tmp_path / "store"`."""

    for name in ("RECALL_HOOK_CONFIG_HOME", "RECALL_PROJECT_CONFIG_HOME", "CLAUDE_CONFIG_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    folder = tmp_path / "store"
    folder.mkdir()
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "recall-hook.json").write_text(json.dumps({"memory_root": str(folder)}), encoding="utf-8")
    write(folder, "lunch-rota.md", "The lunch rota changes on Fridays.")
    write(folder, "printer.md", "The printer on the second floor needs toner.")
    return folder


def write(folder: Path, name: str, body: str, *head: str) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    block = "---\n" + "\n".join(head) + "\n---\n" if head else ""
    path.write_text(block + body + "\n", encoding="utf-8", newline="\n")
    return path


def injected(capsys) -> str:
    """The context the hook adds for PROMPT, or "" when it adds none."""

    assert prompt_time.user_prompt_submit({"prompt": PROMPT, "cwd": ""}) == 0
    out = capsys.readouterr().out
    return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""


def record_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("- [")]


def test_a_memo_in_a_subfolder_is_found(store, capsys):
    """See `red_proofs.toml#prompt-time-subfolders-not-read`."""
    path = write(store, "handoffs/deep/note-0001.md", OLD)

    text = injected(capsys)

    assert str(path) in text
    assert "handoffs/deep/note-0001" in record_lines(text)[0]


def test_two_memos_with_one_name_in_two_folders_are_both_kept(store, capsys):
    """Read twice, so the second answer comes from the cache.

    See `red_proofs.toml#prompt-time-cache-keyed-by-bare-name`.
    """
    first = write(store, "agent-a/note-0001.md", OLD)
    second = write(store, "agent-b/note-0001.md", NEW + " Agent b wrote this longer line.")

    cold = injected(capsys)
    warm = injected(capsys)

    assert str(first) in cold and str(second) in cold
    assert warm == cold


@pytest.mark.parametrize("folder", [".recall", "node_modules", "venv"])
def test_a_folder_the_index_skips_is_not_read(store, capsys, folder):
    """See `red_proofs.toml#prompt-time-reads-folders-the-index-skips`."""
    kept = write(store, "handoffs/note-0001.md", OLD)
    write(store, f"{folder}/note-0002.md", NEW)

    text = injected(capsys)

    assert str(kept) in text
    assert folder not in text


def test_the_skipped_folders_are_the_ones_the_index_skips():
    """See `red_proofs.toml#prompt-time-skipped-folders-drift`."""
    from recall.index_discovery import _DEFAULT_INDEX_EXCLUDED_DIRS

    assert prompt_time.EXCLUDED_DIRS == _DEFAULT_INDEX_EXCLUDED_DIRS


def test_a_linked_folder_is_not_followed(store, capsys, tmp_path):
    """See `red_proofs.toml#prompt-time-follows-a-linked-folder`."""
    outside = tmp_path / "outside"
    write(outside, "note-0002.md", NEW)
    kept = write(store, "handoffs/note-0001.md", OLD)
    link = store / "linked"
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True)
    else:
        os.symlink(outside, link, target_is_directory=True)

    text = injected(capsys)

    assert str(kept) in text
    assert "note-0002" not in text


@pytest.mark.parametrize(
    "reference",
    ["handoffs/note-0001.md", "note-0001", "[[note-0001]]", "[other.md, handoffs/note-0001.md]"],
    ids=["path", "stem", "wikilink", "list"],
)
def test_a_replaced_memo_names_its_successor_and_comes_after_it(store, capsys, reference):
    """The old memo matches the prompt better, so only the edge can put it second.

    See `red_proofs.toml#prompt-time-replaced-memo-shown-as-current` and
    `red_proofs.toml#prompt-time-replaced-memo-ranked-first`.
    """
    write(store, "handoffs/note-0001.md", OLD + " " + OLD)
    successor = write(store, "handoffs/note-0002.md", NEW, f"supersedes: {reference}")

    for _ in ("cold", "warm"):
        first, second = record_lines(injected(capsys))
        assert "handoffs/note-0002" in first and "SUPERSEDED" not in first
        assert "handoffs/note-0001" in second
        assert f"SUPERSEDED by {successor}" in second


def test_a_successor_that_does_not_match_the_prompt_is_still_named(store, capsys):
    """See `red_proofs.toml#prompt-time-replaced-memo-shown-as-current`."""
    write(store, "note-0001.md", OLD)
    successor = write(store, "moved.md", "Retired.", "supersedes: note-0001")

    (line,) = record_lines(injected(capsys))

    assert f"SUPERSEDED by {successor}" in line


def test_a_successor_not_yet_valid_replaces_nothing(store, capsys):
    """See `red_proofs.toml#prompt-time-ignores-the-successor-window`."""
    write(store, "note-0001.md", OLD)
    write(store, "note-0002.md", NEW, "supersedes: note-0001", "valid_from: 2999-01-01")

    text = injected(capsys)

    assert len(record_lines(text)) == 2
    assert "SUPERSEDED by" not in text


def test_a_reference_that_fits_two_memos_is_reported_not_guessed(store, capsys):
    """See `red_proofs.toml#prompt-time-ambiguous-replacement-hidden`."""
    write(store, "agent-a/note-0001.md", OLD)
    write(store, "agent-b/note-0001.md", OLD)
    write(store, "agent-b/moved.md", "Retired.", "supersedes: note-0001")

    text = injected(capsys)

    assert len(record_lines(text)) == 2
    assert all("may be superseded" in line for line in record_lines(text))


def test_a_failed_check_keeps_the_memos_and_says_so(store, capsys, monkeypatch):
    """See `red_proofs.toml#prompt-time-failed-replacement-check-is-silent`."""
    write(store, "note-0001.md", OLD)
    write(store, "note-0002.md", NEW, "supersedes: note-0001")
    monkeypatch.setitem(sys.modules, "recall.supersession", None)

    text = injected(capsys)

    assert len(record_lines(text)) == 2
    assert "could not be checked" in text


def test_the_resolver_is_not_loaded_when_no_match_is_replaced(store, capsys, monkeypatch):
    """The import costs most of a second, so an unrelated `supersedes:` must not pay for it.

    See `red_proofs.toml#prompt-time-resolver-loaded-on-every-prompt`.
    """
    path = write(store, "note-0001.md", OLD)
    write(store, "rota-2.md", "The rota moved.", "supersedes: lunch-rota")
    monkeypatch.setitem(sys.modules, "recall.supersession", None)

    text = injected(capsys)

    assert str(path) in text
    assert "could not be checked" not in text
