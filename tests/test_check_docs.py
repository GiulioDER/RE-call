"""The documentation check (``scripts/check_docs.py``): live documents name only what exists,
records say they are records, and dashes used as punctuation may not change unrecorded.

Invariant: a live document fails on a relative link or a backticked repository path that resolves
to nothing tracked; a record fails without ``This is a record`` in its first ten lines; evidence is
never read; and a live file's dash count differs from its baseline in neither direction. Failure
mode caught: an agent reading a pointer to a file that moved, or a dated plan as current fact, with
nothing in CI that notices.

Each test cites its row of the ledger in its docstring (``red_proofs.toml#check-docs-...``), except
one: the title alternative of the module-level ``LINK`` pattern cannot be a
row, because a row's anchor must sit inside a def. Red proof for it, 2026-11-29: ``LINK`` with that
alternative disabled by ``(?!)`` made
``test_a_link_with_a_title_angle_brackets_or_parentheses_is_read`` fail on ``[] == [...]``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("check_docs", Path(__file__).parents[1] / "scripts" / "check_docs.py")
assert SPEC and SPEC.loader
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

TREE = check.known_paths(["recall/index.py", "docs/API.md", "docs/README.md"])
BANNER = "# Title\n\n> This is a record. True as of its date.\n"


def _what(lines: list[str]) -> list[str]:
    """Each problem line without its fix, once every line is shown to name one."""
    assert all("; fix: " in line for line in lines), lines
    return [line.split("; fix: ")[0] for line in lines]


def test_each_document_is_evidence_a_record_or_live() -> None:
    """red_proofs.toml#check-docs-preregistration-name-is-evidence"""
    assert check.kind("docs/preregistrations/2026-01-01-x.md") == "evidence"
    assert check.kind("benchmarks/agent_ab/PREREGISTRATION_SMOKE.md") == "evidence"
    assert check.kind("docs/FOO_DESIGN.md") == "record"
    assert check.kind("docs/archive/OLD.md") == "record"
    assert check.kind("CHANGELOG.md") == "record"
    assert check.kind("docs/archive/README.md") == "live"
    assert check.kind("docs/API.md") == "live"


def test_a_broken_relative_link_in_a_live_document_is_a_finding() -> None:
    """red_proofs.toml#check-docs-link-fragment-dropped"""
    text = "[api](API.md#x) and [web](https://x.test/a.md) and [top](#top) and [gone](GONE.md#top)\n"
    assert _what(check.findings("docs/README.md", text, TREE)) == ["docs/README.md: broken link (GONE.md)"]


def test_a_link_resolves_from_its_document_not_from_the_root() -> None:
    """red_proofs.toml#check-docs-link-not-from-root"""
    assert _what(check.findings("docs/README.md", "[root](docs/API.md)\n", TREE)) == [
        "docs/README.md: broken link (docs/API.md)"
    ]


def test_a_link_with_a_title_angle_brackets_or_parentheses_is_read() -> None:
    tree = check.known_paths(["docs/README.md", "docs/x_(1).md", "docs/my file.md"])
    text = '[a](x_(1).md) [b](<my file.md>) [c](my%20file.md) [d](GONE.md "title")\n'
    assert _what(check.findings("docs/README.md", text, tree)) == ["docs/README.md: broken link (GONE.md)"]


def test_a_link_inside_code_is_not_a_link() -> None:
    """red_proofs.toml#check-docs-link-inside-inline-code"""
    text = "Write `- [Title](file.md)` like this.\n\n```\n[x](missing.md)\n```\n"
    assert _what(check.findings("docs/README.md", text, TREE)) == []


def test_a_missing_path_under_a_tracked_top_level_name_is_a_finding() -> None:
    """red_proofs.toml#check-docs-path-outside-tracked-names"""
    text = "See `recall/index.py:12`, `docs/API.md`, `recall/gone.py`, `.codex/config.toml`.\n"
    assert _what(check.findings("docs/README.md", text, TREE)) == [
        "docs/README.md: names a path that does not exist (`recall/gone.py`)"
    ]


def test_an_allowlisted_prefix_is_not_a_finding() -> None:
    """red_proofs.toml#check-docs-allowlist-honoured"""
    tree = check.known_paths(["benchmarks/x.py", "docs/README.md"])
    assert _what(check.findings("docs/README.md", "`benchmarks/locomo/run.py`\n", tree)) == []


def test_a_record_needs_its_banner_within_ten_lines() -> None:
    """red_proofs.toml#check-docs-banner-within-ten-lines"""
    assert _what(check.findings("docs/X_DESIGN.md", BANNER, TREE)) == []
    late = "# Title\n" + "\n" * 9 + "> This is a record.\n"
    assert _what(check.findings("docs/X_DESIGN.md", late, TREE)) == [
        "docs/X_DESIGN.md: a record without 'This is a record' in its first 10 lines"
    ]


def test_an_entry_under_unreleased_is_a_finding() -> None:
    """red_proofs.toml#check-docs-changelog-unreleased-entry-accepted"""
    pointer = check.changelog_fragments.POINTER
    changelog = f"{BANNER}\n## [Unreleased]\n\n{pointer}\n\n## [0.1.0] (2026-01-01)\n\n* old\n"
    assert _what(check.findings("CHANGELOG.md", changelog, TREE)) == []
    entry = changelog.replace(f"{pointer}\n", f"{pointer}\n\n### Added\n\n* new\n")
    assert _what(check.findings("CHANGELOG.md", entry, TREE)) == [
        "CHANGELOG.md: '## [Unreleased]' holds more than its pointer line"
    ]


def test_a_changelog_without_unreleased_is_told_to_restore_the_heading() -> None:
    """red_proofs.toml#check-docs-missing-unreleased-misreported"""
    changelog = f"{BANNER}\n## [0.1.0] (2026-01-01)\n\n* old\n"
    assert _what(check.findings("CHANGELOG.md", changelog, TREE)) == [
        "CHANGELOG.md: has no '## [Unreleased]' heading"
    ]


def test_the_readme_lists_the_sections_the_release_uses() -> None:
    readme = (Path(__file__).parents[1] / "changelog.d" / "README.md").read_text(encoding="utf-8")
    rows = [line.split("|")[1:3] for line in readme.splitlines() if line.startswith("| `")]
    assert [(suffix.strip().strip("`"), heading.strip()) for suffix, heading in rows] == list(
        check.changelog_fragments.SECTIONS.items()
    )


def test_a_fragment_is_named_for_its_section_and_written_as_bullets() -> None:
    """red_proofs.toml#check-docs-fragment-name-unchecked and red_proofs.toml#check-docs-fragment-in-subfolder-ignored"""
    assert check.kind("changelog.d/x.added.md") == "fragment"
    assert _what(check.findings("changelog.d/sub/x.added.md", "* new\n", TREE)) == [
        "changelog.d/sub/x.added.md: not named <kebab-name>.<section>.md"
    ]
    assert check.kind("changelog.d/README.md") == "live"
    assert _what(check.findings("changelog.d/x.added.md", "* new\n", TREE)) == []
    assert _what(check.findings("changelog.d/x.new.md", "* new\n", TREE)) == [
        "changelog.d/x.new.md: not named <kebab-name>.<section>.md"
    ]
    assert _what(check.findings("changelog.d/x.added.md", "### Added\n\n* new\n", TREE)) == [
        "changelog.d/x.added.md: does not start with '* '"
    ]
    assert _what(check.findings("changelog.d/x.added.md", "* new\n\n### Fixed\n", TREE)) == [
        "changelog.d/x.added.md: holds a heading"
    ]


def test_a_fragment_link_is_read_from_the_changelog() -> None:
    """red_proofs.toml#check-docs-fragment-link-from-own-folder"""
    assert _what(check.findings("changelog.d/x.fixed.md", "* see [api](docs/API.md)\n", TREE)) == []
    assert _what(check.findings("changelog.d/x.fixed.md", "* see [api](../docs/API.md)\n", TREE)) == [
        "changelog.d/x.fixed.md: broken link (../docs/API.md)"
    ]


def test_a_file_in_changelog_d_that_is_not_markdown_is_a_finding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#check-docs-fragment-not-markdown-ignored"""
    monkeypatch.setattr(check, "ALLOWED_MISSING", {})
    _git(tmp_path, "init", "-q")
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "x.added.txt").write_text("* new\n", encoding="utf-8")
    found, _, _ = check.scan(tmp_path)
    assert _what(found) == ["changelog.d/x.added.txt: not named <kebab-name>.<section>.md"]


def test_evidence_is_never_read() -> None:
    """red_proofs.toml#check-docs-evidence-never-read"""
    assert _what(check.findings("results/FINDINGS.md", "[gone](GONE.md) `recall/gone.py`\n", TREE)) == []


def test_dashes_in_code_are_not_counted() -> None:
    """red_proofs.toml#check-docs-dashes-outside-code"""
    assert check.dashes("one — two – three -- four\n`a — b`\n```\nc — d\n```\nx-y\n") == 3


def test_the_ratchet_fails_on_a_rise_and_on_a_fall() -> None:
    """red_proofs.toml#check-docs-ratchet-fails-on-fall"""
    assert _what(check.ratchet({"a.md": 3, "b.md": 1}, {"a.md": 2, "b.md": 1, "c.md": 4})) == [
        "a.md: 3 dashes used as punctuation, baseline 2",
        "c.md: 0 dashes, below baseline 4",
    ]
    assert _what(check.ratchet({"a.md": 2}, {"a.md": 2})) == []


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_command_fails_on_a_finding_and_passes_once_it_is_fixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """red_proofs.toml#check-docs-command-exit-on-finding"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("See [gone](GONE.md). One — two.\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    monkeypatch.setattr(check, "ALLOWED_MISSING", {})

    assert check.main([]) == 1
    out = capsys.readouterr().out
    assert "README.md: broken link (GONE.md)" in out
    assert "README.md: 1 dashes used as punctuation, baseline 0" in out

    (tmp_path / "README.md").write_text("See nothing. One — two.\n", encoding="utf-8")
    assert check.main(["--write-baseline"]) == 0
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"README.md": 1}
    assert check.main([]) == 0


def test_a_document_that_is_not_utf8_refuses_a_clean_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#check-docs-undecodable-refused and red_proofs.toml#check-docs-undecodable-names-fix."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_bytes(b"caf\xe9\n")
    _git(tmp_path, "add", "README.md")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    assert check.main([]) == 2
    assert "README.md: could not be read as UTF-8; fix:" in capsys.readouterr().err


def test_an_allowance_no_live_document_uses_is_a_finding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#check-docs-stale-allowance"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("Quoted from elsewhere: `kept/data.json`.\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    monkeypatch.setattr(check, "ALLOWED_MISSING", {"kept/": "quoted from another tree", "gone/": "no longer quoted"})
    found, _, _ = check.scan(tmp_path)
    assert _what(found) == ["ALLOWED_MISSING: no live document names a path under `gone/` any more"]


def test_an_untracked_document_is_checked_before_it_is_staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#check-docs-reads-untracked-files"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("Start here.\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    (tmp_path / "NEW.md").write_text("See [gone](GONE.md).\n", encoding="utf-8")
    monkeypatch.setattr(check, "ALLOWED_MISSING", {})
    found, _, _ = check.scan(tmp_path)
    assert _what(found) == ["NEW.md: broken link (GONE.md)"]


def test_a_baseline_is_not_written_from_an_untracked_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """red_proofs.toml#check-docs-baseline-ignores-untracked"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("Start here.\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    (tmp_path / "DRAFT.md").write_text("One — two.\n", encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    monkeypatch.setattr(check, "ALLOWED_MISSING", {})
    assert check.main(["--write-baseline"]) == 2
    assert "DRAFT.md: untracked" in capsys.readouterr().err
    assert json.loads(baseline.read_text(encoding="utf-8")) == {}
