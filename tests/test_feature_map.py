"""The feature map (``tools/feature_map.py``): docs/FEATURE_MAP.md stays generated from
docs/feature_map.toml, and that source stays true of the code.

Invariant: every console script, ``recall`` command, MCP tool and file is claimed by a feature; no
file is claimed whole by two features' modules; every name, glob, anchor and verify file a feature
lists exists; every kind has exactly one example and that example meets the standard; and the
committed page equals the render. Failure mode caught: a map written once and left to drift, which
is the largest class of defect in this repository's audit history (stale documentation), and an
example that teaches the next agent a defect.

Red proof, 2026-11-25, one mutation to ``tools/feature_map.py`` per test, run alone and restored;
each failed at its own assertion:

- ``render`` dropping each feature's summary: ``test_the_committed_map_is_current``.
- the unclaimed-module line removed from ``problems``: ``test_a_module_no_feature_claims_is_reported``.
- the unclaimed-surface line removed: ``test_a_command_tool_or_script_no_feature_claims_is_reported``.
- the "does not exist" append removed: ``test_a_name_that_does_not_exist_is_reported``.
- the "matches no tracked file" append removed: ``test_a_glob_that_matches_nothing_is_reported``.
- the duplicate-id append removed: ``test_a_duplicate_id_is_reported``.
- ``cli_commands`` reading the module name instead of the command set:
  ``test_commands_and_tools_are_read_from_the_source``.
- ``--which`` matching ``modules`` only: ``test_which_names_the_features_of_a_file``.
- ``--check`` returning 0 for a stale page: ``test_check_refuses_a_stale_page``.

The tests added on 2026-11-30 for the v3.1 contract cite their rows of ``tests/red_proofs.toml``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("feature_map", REPO / "tools" / "feature_map.py")
assert SPEC and SPEC.loader
fmap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fmap)

VERIFY = ".claude/skills/verify-recall/references/features/search.md"

KINDS = """
[kinds.command]
summary = "A command."
change = ["CHANGELOG.md"]
"""

FEATURE = """
[[feature]]
id = "search"
area = "Read path"
name = "Search"
summary = "Find things."
kind = "command"
exemplar = true
verify = ".claude/skills/verify-recall/references/features/search.md"
scripts = ["recall"]
cli = ["search", "index"]
mcp = ["recall_search", "recall_index"]
modules = ["recall/*", "recall_mcp/*", "pyproject.toml", "scripts/*", ".claude/skills/verify-recall/walk.py"]
tests = ["tests/test_search.py"]
docs = ["docs/SEARCH.md", "CHANGELOG.md"]
change = ["docs/SEARCH.md"]
"""

#: A second feature of the same kind, claiming its own files, for the tests that need two.
OTHER = """
[[feature]]
id = "other"
area = "Read path"
name = "Other"
summary = "Other things."
kind = "command"
verify = ".claude/skills/verify-recall/references/features/search.md"
modules = ["other/thing.py"]
change = ["docs/SEARCH.md"]
"""


def _repo(tmp_path: Path, toml: str = FEATURE, extra: dict[str, str] | None = None, kinds: str = KINDS) -> Path:
    files = {
        "pyproject.toml": '[project]\nname = "x"\n[project.scripts]\nrecall = "recall.cli:main"\n',
        "recall/__init__.py": "",
        "recall/cli.py": textwrap.dedent("""
            _COMMAND_REGISTRATIONS: tuple = (
                (frozenset({"search"}), "recall.cli_commands.search", "register"),
                (frozenset({"index"}), "recall.cli_commands.index", "register"),
            )
        """),
        "recall_mcp/tool_surface.py": 'ALL_TOOL_NAMES: frozenset[str] = frozenset({"recall_search", "recall_index"})\n',
        "tests/test_search.py": "",
        "docs/SEARCH.md": "# Search\n",
        "CHANGELOG.md": "# Changelog\n",
        VERIFY: "# Search\n\n```verify\ntrue\n```\n",
        "docs/feature_map.toml": kinds + toml,
        **(extra or {}),
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "scripts").mkdir(exist_ok=True)
    shutil.copy(REPO / "scripts" / "check_comment_ratchet.py", tmp_path / "scripts" / "check_comment_ratchet.py")
    shutil.copy(REPO / fmap.WALKER, tmp_path / fmap.WALKER)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    return tmp_path


def _problems(root: Path) -> list[str]:
    """The map check's problem lines without their fixes, once every line is shown to name one."""
    features, kinds = fmap.load(root)
    found = fmap.problems(features, kinds, root, fmap.tracked(root))
    assert all("; fix: " in line for line in found), found
    return [line.split("; fix: ")[0] for line in found]


def test_the_committed_map_is_current() -> None:
    assert fmap.main(["--check"]) == 0


def test_the_fixture_map_is_clean(tmp_path: Path) -> None:
    assert _problems(_repo(tmp_path)) == []


def test_a_module_no_feature_claims_is_reported(tmp_path: Path) -> None:
    root = _repo(tmp_path, FEATURE.replace('"recall/*"', '"recall/cli.py", "recall/__init__.py"'),
                 {"recall/orphan.py": ""})
    assert _problems(root) == ["module `recall/orphan.py` is in no feature's modules", "file `recall/orphan.py` is in no feature"]


def test_a_command_tool_or_script_no_feature_claims_is_reported(tmp_path: Path) -> None:
    toml = FEATURE.replace('cli = ["search", "index"]', 'cli = ["search"]').replace(
        'mcp = ["recall_search", "recall_index"]', 'mcp = ["recall_search"]').replace('scripts = ["recall"]\n', "")
    assert _problems(_repo(tmp_path, toml)) == [
        "scripts `recall` is in no feature", "cli `index` is in no feature", "mcp `recall_index` is in no feature",
    ]


def test_a_name_that_does_not_exist_is_reported(tmp_path: Path) -> None:
    toml = FEATURE.replace('mcp = ["recall_search", "recall_index"]', 'mcp = ["recall_search", "recall_index", "recall_gone"]')
    assert _problems(_repo(tmp_path, toml)) == ["search: mcp `recall_gone` does not exist"]


def test_a_glob_that_matches_nothing_is_reported(tmp_path: Path) -> None:
    toml = FEATURE.replace('tests = ["tests/test_search.py"]', 'tests = ["tests/test_search.py", "tests/test_moved*.py"]')
    assert _problems(_repo(tmp_path, toml)) == ["search: tests `tests/test_moved*.py` matches no file"]


def test_a_duplicate_id_is_reported(tmp_path: Path) -> None:
    second = OTHER.replace('id = "other"', 'id = "search"')
    assert _problems(_repo(tmp_path, FEATURE + second, {"other/thing.py": ""})) == ["search: duplicate id"]


def test_commands_and_tools_are_read_from_the_source(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert (fmap.cli_commands(root), fmap.mcp_tools(root)) == ({"search", "index"}, {"recall_search", "recall_index"})


def test_which_names_the_features_of_a_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _repo(tmp_path)
    assert fmap.main(["--which", "tests/test_search.py"], root) == 0
    assert capsys.readouterr().out == "search: Search\n"
    assert fmap.main(["--which", "elsewhere/file.py"], root) == 1


def test_check_refuses_a_stale_page(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert fmap.main([], root) == 0
    assert fmap.main(["--check"], root) == 0
    page = root / fmap.OUTPUT
    page.write_text(page.read_text(encoding="utf-8").replace("Find things.", "Find other things."), encoding="utf-8")
    assert fmap.main(["--check"], root) == 1


def test_a_file_no_feature_claims_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-every-file-is-claimed"""
    root = _repo(tmp_path, extra={"infra/deploy.yml": "x: 1\n"})
    assert _problems(root) == ["file `infra/deploy.yml` is in no feature"]


def test_an_untracked_file_is_read_before_it_is_staged(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-reads-untracked-files"""
    root = _repo(tmp_path)
    (root / "notes.md").write_text("new\n", encoding="utf-8")
    (root / ".gitignore").write_text("ignored.md\n", encoding="utf-8")
    (root / "ignored.md").write_text("never\n", encoding="utf-8")
    assert "notes.md" in fmap.tracked(root) and "ignored.md" not in fmap.tracked(root)


def test_a_file_two_features_claim_whole_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-one-owner-per-file"""
    toml = FEATURE + OTHER.replace('modules = ["other/thing.py"]', 'modules = ["other/thing.py", "pyproject.toml"]')
    assert _problems(_repo(tmp_path, toml, {"other/thing.py": ""})) == [
        "`pyproject.toml` is claimed whole by the modules of other, search",
    ]


def test_an_exact_path_wins_over_another_features_glob(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-exact-path-wins"""
    toml = FEATURE + OTHER.replace('modules = ["other/thing.py"]', 'modules = ["other/thing.py", "recall/__init__.py"]')
    assert _problems(_repo(tmp_path, toml, {"other/thing.py": ""})) == []


def test_parts_of_one_file_may_belong_to_two_features(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-anchor-text-must-exist"""
    toml = (FEATURE.replace('"recall/*"', '"recall/__init__.py", "recall/cli.py#search"')
            + OTHER.replace('modules = ["other/thing.py"]', 'modules = ["other/thing.py", "recall/cli.py#index"]'))
    root = _repo(tmp_path, toml, {"other/thing.py": ""})
    assert _problems(root) == []
    (root / "recall" / "cli.py").write_text("_COMMAND_REGISTRATIONS: tuple = ((frozenset({'search'}),),)\n", encoding="utf-8")
    assert "other: modules `recall/cli.py#index`: the text after `#` is not in recall/cli.py" in _problems(root)


def test_a_whole_claim_and_a_part_claim_on_one_file_are_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-whole-and-part-conflict"""
    toml = FEATURE + OTHER.replace('modules = ["other/thing.py"]', 'modules = ["other/thing.py", "recall/cli.py#index"]')
    assert _problems(_repo(tmp_path, toml, {"other/thing.py": ""})) == [
        "`recall/cli.py` is claimed whole by search and in part by other",
    ]


def test_a_kind_needs_exactly_one_example(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-one-example-per-kind"""
    none = _repo(tmp_path / "none", FEATURE.replace("exemplar = true\n", ""))
    assert _problems(none) == ["kinds.command: 0 features marked `exemplar` (none)"]
    two = _repo(tmp_path / "two", FEATURE + OTHER.replace('kind = "command"', 'kind = "command"\nexemplar = true'),
                {"other/thing.py": ""})
    assert "kinds.command: 2 features marked `exemplar` (search, other)" in _problems(two)


def test_an_example_with_a_bare_suppression_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-example-meets-the-standard"""
    root = _repo(tmp_path, extra={"recall/bad.py": "import os  # noqa\n"})
    assert _problems(root) == ["search: an example carries an escape comment, recall/bad.py:1 bare-suppression"]


def test_a_verify_file_without_a_block_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-verify-needs-a-block"""
    root = _repo(tmp_path, extra={VERIFY: "# Search\n\nRun it by hand.\n"})
    assert _problems(root) == [f"search: verify `{VERIFY}` has no ```verify block"]


def test_a_verify_fence_the_walker_does_not_run_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-verify-fence-is-the-walkers"""
    root = _repo(tmp_path, extra={VERIFY: "# Search\n\n```verify-x\ntrue\n```\n"})
    assert _problems(root) == [f"search: verify `{VERIFY}` has no ```verify block"]


def test_a_verify_file_the_walker_does_not_read_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-verify-is-walked"""
    root = _repo(tmp_path, FEATURE.replace(VERIFY, "docs/verify.md"), {"docs/verify.md": "```verify\ntrue\n```\n"})
    assert f"search: verify `docs/verify.md` is not a file {fmap.WALKER} reads" in _problems(root)


def test_an_example_test_file_with_a_bare_suppression_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-example-tests-are-read"""
    root = _repo(tmp_path, extra={"tests/test_search.py": "import os  # noqa\n"})
    assert _problems(root) == ["search: an example carries an escape comment, tests/test_search.py:1 bare-suppression"]


def test_a_change_path_that_does_not_exist_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-change-paths-exist"""
    toml = FEATURE.replace('change = ["docs/SEARCH.md"]', 'change = ["docs/SEARCH.md", { path = "docs/GONE.md", when = "x" }]')
    assert _problems(_repo(tmp_path, toml)) == ["search: change `docs/GONE.md` does not exist"]


def test_the_page_names_each_kinds_example(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-page-names-the-example"""
    root = _repo(tmp_path)
    features, kinds = fmap.load(root)
    assert "| command | A command. | [Search](#search) |" in fmap.render(features, kinds)


def test_a_kind_table_with_a_wrong_or_missing_key_is_reported(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-kind-keys-checked"""
    root = _repo(tmp_path, kinds=KINDS.replace("change =", "chnage ="))
    assert _problems(root) == ["kinds.command: missing `change`", "kinds.command: unknown key `chnage`"]
