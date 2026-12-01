"""``scripts/new`` and ``scripts/check``: the two commands an agent is told to run.

Invariant: ``scripts/new <kind> <id>`` writes a stub map entry and verify file that the map check
refuses, field by field and with a fix on each line, until every placeholder is filled; and
``scripts/check`` rewrites the generated page from its source, reports each check's failure with a
``; fix: `` line, and passes only when every check does. Failure mode caught: a stub committed
unfilled, a page an agent is left to regenerate by hand, and a failure that says what is wrong but
not what to do, which sends the next agent into the checker's source.

Each test runs against a small fixture repository (``tests.test_feature_map._repo``), never the
live tree, so a correct edit to the real map cannot fail it. Each behaviour test cites the row of
``tests/red_proofs.toml`` whose mutation it was seen failing under.
"""

from __future__ import annotations

import importlib.util
import shutil
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from tests.test_feature_map import FEATURE, REPO, _problems, _repo, fmap


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


new = _module("contract_new")
check = _module("contract_check")


INDEX = ".claude/skills/verify-recall/references/features/README.md"


def _tooled(tmp_path: Path, toml: str = FEATURE) -> Path:
    """The fixture repository, under ``tmp_path/repo``, with the map tool, the check it loads and
    an index of verify files."""
    toml = toml.replace('"scripts/*"', f'"scripts/*", "tools/*", "{INDEX}"')
    root = _repo(tmp_path / "repo", toml, {INDEX: "# Verify\n\n## Features\n\n- [search](search.md): Search.\n"})
    (root / "tools").mkdir(exist_ok=True)
    shutil.copy(REPO / "tools" / "feature_map.py", root / "tools" / "feature_map.py")
    shutil.copy(REPO / "scripts" / "check_docs.py", root / "scripts" / "check_docs.py")
    return root


def _checker(tmp_path: Path, name: str, code: int, text: str) -> list[str]:
    """A stand-in check outside the fixture repository, so the map check does not see it."""
    script = tmp_path / f"{name}.py"
    script.write_text(f"print({text!r})\nraise SystemExit({code})\n", encoding="utf-8")
    return [str(script)]


def test_new_writes_stubs_the_map_check_refuses_until_filled(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """red_proofs.toml#contract-new-stub-is-refused"""
    root = _tooled(tmp_path)
    assert new.main(["command", "ping"], root) == 0
    out = capsys.readouterr().out
    assert "Starting example of kind command: search" in out and "  - CHANGELOG.md" in out
    verify = ".claude/skills/verify-recall/references/features/ping.md"
    ids = [f["id"] for f in tomllib.loads((root / fmap.SOURCE).read_text(encoding="utf-8"))["feature"]]
    assert ids == ["search", "ping"]
    found = _problems(root)
    flagged = {line.split(":")[0].split(".", 1)[1] for line in found if line.startswith("ping.")}
    assert flagged == {"area", "name", "summary", "scripts", "cli", "mcp", "modules", "tests", "docs", "change"}
    assert f"ping: {verify} still holds the placeholder {fmap.PLACEHOLDER} on line 1, 3, 7, 14, 23" in found
    assert f"{INDEX} still holds the placeholder {fmap.PLACEHOLDER} on line 6" in found
    assert "- [ping](ping.md): " in (root / INDEX).read_text(encoding="utf-8")
    assert all(line.startswith(("ping", INDEX)) for line in found), found


def test_new_refuses_an_unknown_kind_and_a_taken_id(tmp_path: Path) -> None:
    root = _tooled(tmp_path)
    before = (root / fmap.SOURCE).read_text(encoding="utf-8")
    assert new.main(["widget", "ping"], root) == 2
    assert new.main(["command", "search"], root) == 2
    assert new.main(["command", "Bad_Id"], root) == 2
    assert (root / fmap.SOURCE).read_text(encoding="utf-8") == before


def test_check_rewrites_the_page_and_passes_a_clean_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-check-rewrites-the-page"""
    root = _tooled(tmp_path)
    (root / fmap.OUTPUT).write_text("stale\n", encoding="utf-8")
    monkeypatch.setattr(check, "PAGES", {"map check": ["tools/feature_map.py"]})
    monkeypatch.setattr(check, "INDEPENDENT", {"fake": (_checker(tmp_path, "fake", 0, "clean"), "unused")})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 0, "clean"))
    assert check.failures(root) == []
    features, kinds = fmap.load(root)
    assert (root / fmap.OUTPUT).read_text(encoding="utf-8") == fmap.render(features, kinds)


def test_check_names_a_fix_for_every_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-check-names-each-fix"""
    root = _tooled(tmp_path, FEATURE.replace('change = ["docs/SEARCH.md"]', 'change = ["docs/SEARCH.md", "docs/GONE.md"]'))
    monkeypatch.setattr(check, "PAGES", {"map check": ["tools/feature_map.py"]})
    monkeypatch.setattr(check, "INDEPENDENT", {"fake": (_checker(tmp_path, "fake", 1, "fake.py:3 escape-note"), "do the work")})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 1, "README.md: broken link (X.md); fix: point it at X"))
    assert check.failures(root) == [
        "map check: search: change `docs/GONE.md` does not exist; fix: correct the path, or remove the item",
        "doc check: README.md: broken link (X.md); fix: point it at X",
        "fake: fake.py:3 escape-note",
        "fake: failed (its output is above); fix: do the work",
    ]
    assert check.main(root) == 1


def test_the_commands_hand_over_to_their_modules() -> None:
    """A deliberately nonbehavioral control, with no ledger row: both launchers exist and name the
    module that does their work."""
    for name in ("check", "new"):
        text = (REPO / "scripts" / name).read_text(encoding="utf-8")
        assert text.startswith("#!/usr/bin/env python3\n") and f"contract_{name}.py" in text
