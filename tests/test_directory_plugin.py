"""The skills-only plugin under `directory-plugin/`, built for the Anthropic Claude directory.

The directory refused two earlier versions. The full plugin (0.15.0, 2026-11-08) carried hooks and
an MCP server that run on the user's computer, which only Verified organizations may ship. The
setup plugin (0.1.0 at 244d8dc, read 2026-12-22) carried neither, but its text told Claude to
install RE-call, which registers a server: "Plugin text adds a server the plugin does not declare".
`claude plugin validate` passes both, so these tests hold what the directory checks: nothing runs
on its own, and no text installs anything.

Red proof (no ledger row: the targets are Markdown and JSON files, which hold no symbol to mutate):
- `test_the_plugin_is_skills_only`, run 2026-11-20: an `mcpServers` key in the manifest failed at
  the manifest-key assertion; a `hooks/hooks.json` failed at the file-shape assertion.
- `test_no_skill_runs_a_shell_line_when_it_loads`, run 2026-11-20: a line "!`recall --version`" in
  a skill failed at its assertion.
- `test_no_text_installs_software_or_registers_a_server`, run 2026-12-22: the body of the refused
  `install-re-call` skill (244d8dc) appended to a skill failed at its assertion.
- `test_the_readme_gives_three_examples`, run 2026-12-22: a README with two numbered examples
  failed at its assertion (2 >= 3).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "directory-plugin"
MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
FULL_MANIFEST = REPO / "plugin" / ".claude-plugin" / "plugin.json"

#: Manifest keys that make Claude Code start something on the user's machine.
LOCAL_CODE_KEYS = {"hooks", "mcpServers", "lspServers"}

#: Text that installs a package or a plugin, or registers a server, by the command it uses.
INSTALL_TEXT = re.compile(
    r"\b(?:pip|pipx|uv|npm|pnpm|yarn|brew|cargo)\s+(?:install|add|run|tool|dlx)\b"
    r"|\b(?:uvx|npx|bunx)\b"
    r"|\brecall\s+(?:setup|install|quickstart|wizard)\b"
    r"|\brecall-(?:mcp|install|hooks)\b"
    r"|\bmcp\s+add\b|mcpServers|\.mcp\.json"
    r"|/plugin\b|\bplugin\s+(?:install|marketplace)\b",
    re.I,
)


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _skills() -> list[Path]:
    return sorted((PLUGIN / "skills").glob("*/SKILL.md"))


def test_the_plugin_is_skills_only() -> None:
    assert not LOCAL_CODE_KEYS & set(_manifest()), "a hook or server here is refused by the directory"

    files = {p.relative_to(PLUGIN).as_posix() for p in PLUGIN.rglob("*") if p.is_file()}
    allowed = {".claude-plugin/plugin.json", ".claude-plugin/icon.png", "README.md"}
    allowed |= {p.relative_to(PLUGIN).as_posix() for p in _skills()}
    assert files == allowed, f"unexpected files in the directory plugin: {sorted(files - allowed)}"


def test_no_skill_runs_a_shell_line_when_it_loads() -> None:
    """A "!`command`" line in a skill runs at load time, which is local code like a hook."""
    for skill in _skills():
        text = skill.read_text(encoding="utf-8")
        assert not re.search(r"!`", text), f"{skill} runs a command when it loads"


def test_every_skill_has_front_matter_with_a_description() -> None:
    assert len(_skills()) == 2
    for skill in _skills():
        text = skill.read_text(encoding="utf-8")
        header = text.split("---", 2)[1]
        assert f"name: {skill.parent.name}\n" in header
        assert re.search(r"^description: \S", header, re.M), f"{skill} has no description"


def test_every_skill_front_matter_parses_as_yaml() -> None:
    """The directory's validator flagged an unquoted description holding ": " (2026-11-20).

    Claude Code's loader accepted it, so only a strict YAML reader shows the defect.

    Red proof, 2026-11-20: run against `7db648a6a`, where the `install-re-call` description was
    unquoted, this failed at the safe_load call ("mapping values are not allowed here").
    """
    yaml = pytest.importorskip("yaml")
    for skill in _skills():
        header = skill.read_text(encoding="utf-8").split("---", 2)[1]
        data = yaml.safe_load(header)
        assert data["name"] == skill.parent.name
        assert isinstance(data["description"], str)


def test_the_name_is_distinct_from_the_full_plugin_and_the_taken_name() -> None:
    """The directory treats names differing only in case or punctuation as the same name."""
    name = _manifest()["name"]
    folded = re.sub(r"[^a-z0-9]", "", name.lower())
    assert folded != "recall"
    assert name != json.loads(FULL_MANIFEST.read_text(encoding="utf-8"))["name"]


def test_the_license_matches_the_full_plugin() -> None:
    full = json.loads(FULL_MANIFEST.read_text(encoding="utf-8"))
    assert _manifest()["license"] == full["license"]


def test_no_text_installs_software_or_registers_a_server() -> None:
    """The directory's 2026-12-22 finding: an install step in plugin text adds unreviewed tools."""
    texts = [MANIFEST, PLUGIN / "README.md", *_skills()]
    found = {
        path.relative_to(PLUGIN).as_posix(): INSTALL_TEXT.findall(path.read_text(encoding="utf-8"))
        for path in texts
    }
    assert not any(found.values()), f"the directory refuses install steps in plugin text: {found}"


def test_the_readme_gives_three_examples() -> None:
    """Directory policy 3E asks for at least three working examples."""
    text = (PLUGIN / "README.md").read_text(encoding="utf-8")
    examples = text.split("## Examples", 1)[1].split("\n## ", 1)[0]
    assert len(re.findall(r"^\d+\. ", examples, re.M)) >= 3


def test_the_readme_clears_the_directory_minimum() -> None:
    """The directory blocks a README under 40 words, not counting code blocks."""
    text = (PLUGIN / "README.md").read_text(encoding="utf-8")
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    assert len(prose.split()) >= 40
