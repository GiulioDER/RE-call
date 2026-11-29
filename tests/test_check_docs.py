"""The documentation check (``scripts/check_docs.py``): live documents name only what exists,
records say they are records, and dashes used as punctuation may not change unrecorded.

Invariant: a live document fails on a relative link or a backticked repository path that resolves
to nothing tracked; a record fails without ``This is a record`` in its first ten lines; evidence is
never read; and a live file's dash count differs from its baseline in neither direction. Failure
mode caught: an agent reading a pointer to a file that moved, or a dated plan as current fact, with
nothing in CI that notices.

Red proof, 2026-11-29, on the remote test host: one mutation to ``scripts/check_docs.py`` per test, run alone with
``python -B`` and restored; each failed at its own assertion, then all thirteen passed:

- ``kind`` without the ``PREREGISTRATION`` name rule:
  ``test_each_document_is_evidence_a_record_or_live`` (``'live' == 'evidence'``).
- the ``#fragment`` kept on the target:
  ``test_a_broken_relative_link_in_a_live_document_is_a_finding`` (``GONE.md#top`` reported).
- links accepted from the repository root as well as from the document (the review finding that
  replaced the first version's rule): ``test_a_link_resolves_from_its_document_not_from_the_root``.
- the title alternative of ``LINK`` disabled with ``(?!)``:
  ``test_a_link_with_a_title_angle_brackets_or_parentheses_is_read`` (``[] == [...]``).
- links read before inline code is removed: ``test_a_link_inside_code_is_not_a_link``.
- the tracked top-level name filter removed:
  ``test_a_missing_path_under_a_tracked_top_level_name_is_a_finding`` (a ``.codex`` finding).
- ``ALLOWED_MISSING`` ignored: ``test_an_allowlisted_prefix_is_not_a_finding``.
- ``BANNER_LINES = 11``: ``test_a_record_needs_its_banner_within_ten_lines`` (``[] == [...]``).
- evidence read like a live document: ``test_evidence_is_never_read``.
- dashes counted inside inline code: ``test_dashes_in_code_are_not_counted`` (``4 == 3``).
- the fall branch of ``ratchet`` removed: ``test_the_ratchet_fails_on_a_rise_and_on_a_fall``.
- ``main`` returning 0 on a report:
  ``test_the_command_fails_on_a_finding_and_passes_once_it_is_fixed`` (``0 == 1``).
- documents read with ``errors="replace"``:
  ``test_a_document_that_is_not_utf8_refuses_a_clean_verdict`` (``0 == 2``).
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


def test_each_document_is_evidence_a_record_or_live() -> None:
    assert check.kind("docs/preregistrations/2026-01-01-x.md") == "evidence"
    assert check.kind("benchmarks/agent_ab/PREREGISTRATION_SMOKE.md") == "evidence"
    assert check.kind("docs/FOO_DESIGN.md") == "record"
    assert check.kind("docs/archive/OLD.md") == "record"
    assert check.kind("CHANGELOG.md") == "record"
    assert check.kind("docs/archive/README.md") == "live"
    assert check.kind("docs/API.md") == "live"


def test_a_broken_relative_link_in_a_live_document_is_a_finding() -> None:
    text = "[api](API.md#x) and [web](https://x.test/a.md) and [top](#top) and [gone](GONE.md#top)\n"
    assert check.findings("docs/README.md", text, TREE) == ["docs/README.md: broken link (GONE.md)"]


def test_a_link_resolves_from_its_document_not_from_the_root() -> None:
    assert check.findings("docs/README.md", "[root](docs/API.md)\n", TREE) == [
        "docs/README.md: broken link (docs/API.md)"
    ]


def test_a_link_with_a_title_angle_brackets_or_parentheses_is_read() -> None:
    tree = check.known_paths(["docs/README.md", "docs/x_(1).md", "docs/my file.md"])
    text = '[a](x_(1).md) [b](<my file.md>) [c](my%20file.md) [d](GONE.md "title")\n'
    assert check.findings("docs/README.md", text, tree) == ["docs/README.md: broken link (GONE.md)"]


def test_a_link_inside_code_is_not_a_link() -> None:
    text = "Write `- [Title](file.md)` like this.\n\n```\n[x](missing.md)\n```\n"
    assert check.findings("docs/README.md", text, TREE) == []


def test_a_missing_path_under_a_tracked_top_level_name_is_a_finding() -> None:
    text = "See `recall/index.py:12`, `docs/API.md`, `recall/gone.py`, `.codex/config.toml`.\n"
    assert check.findings("docs/README.md", text, TREE) == [
        "docs/README.md: names a path that does not exist (`recall/gone.py`)"
    ]


def test_an_allowlisted_prefix_is_not_a_finding() -> None:
    tree = check.known_paths(["benchmarks/x.py", "docs/README.md"])
    assert check.findings("docs/README.md", "`benchmarks/locomo/run.py`\n", tree) == []


def test_a_record_needs_its_banner_within_ten_lines() -> None:
    assert check.findings("docs/X_DESIGN.md", BANNER, TREE) == []
    late = "# Title\n" + "\n" * 9 + "> This is a record.\n"
    assert check.findings("docs/X_DESIGN.md", late, TREE) == [
        "docs/X_DESIGN.md: a record without 'This is a record' in its first 10 lines"
    ]


def test_evidence_is_never_read() -> None:
    assert check.findings("results/FINDINGS.md", "[gone](GONE.md) `recall/gone.py`\n", TREE) == []


def test_dashes_in_code_are_not_counted() -> None:
    assert check.dashes("one — two – three -- four\n`a — b`\n```\nc — d\n```\nx-y\n") == 3


def test_the_ratchet_fails_on_a_rise_and_on_a_fall() -> None:
    assert check.ratchet({"a.md": 3, "b.md": 1}, {"a.md": 2, "b.md": 1, "c.md": 4}) == [
        "a.md: 3 dashes used as punctuation, baseline 2",
        "c.md: 0 dashes, below baseline 4; lower it with --write-baseline",
    ]
    assert check.ratchet({"a.md": 2}, {"a.md": 2}) == []


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_command_fails_on_a_finding_and_passes_once_it_is_fixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("See [gone](GONE.md). One — two.\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)

    assert check.main([]) == 1
    out = capsys.readouterr().out
    assert "README.md: broken link (GONE.md)" in out
    assert "README.md: 1 dashes used as punctuation, baseline 0" in out

    (tmp_path / "README.md").write_text("See nothing. One — two.\n", encoding="utf-8")
    assert check.main(["--write-baseline"]) == 0
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"README.md": 1}
    assert check.main([]) == 0


def test_a_document_that_is_not_utf8_refuses_a_clean_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_bytes(b"caf\xe9\n")
    _git(tmp_path, "add", "README.md")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", baseline)
    assert check.main([]) == 2
