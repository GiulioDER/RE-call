"""Run the fast, database-free contract tests selected by a checkout diff."""

import argparse
from fnmatch import fnmatchcase
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]

ROUTES = (
    (
        ("README.md", "docs/*.md", "results/CLAIMS_BASELINE.json",
         "tests/test_doc_citations.py", "tests/test_published_numbers_have_artifacts.py"),
        (
            "tests/test_doc_citations.py::test_every_citation_in_the_docs_still_resolves",
            "tests/test_published_numbers_have_artifacts.py::test_every_baseline_entry_is_still_present_and_still_unmarked",
            "tests/test_published_numbers_have_artifacts.py::test_no_new_unmarked_numbers",
        ),
    ),
    (
        ("recall_mcp/*.py", "recall_agent/_descriptions.py", "docs/API.md", "plugin/skills/*",
         "codex-plugin/skills/*", "tests/fixtures/mcp_*.json", "tests/test_mcp_concurrency.py",
         "tests/test_recall_skill_contract.py"),
        (
            "tests/test_mcp_concurrency.py::test_every_tool_is_async",
            "tests/test_recall_skill_contract.py::test_reference_routes_every_mcp_tool_exactly_once",
        ),
    ),
    (
        ("recall/settings.py", "recall/settings_*.py", "recall/config.py", ".env.example",
         "docs/ENVIRONMENT*.md", "scripts/generate_env_docs.py", "tests/test_settings.py",
         "tests/test_env_example_parity.py"),
        (
            "tests/test_settings.py::test_generated_environment_reference_comes_from_the_schema",
            "tests/test_env_example_parity.py",
        ),
    ),
    (
        ("recall/migrations/*", "recall/schema.py", "recall/schema_*.py", "docs/MIGRATIONS.md",
         "tests/test_schema_migrations.py"),
        (
            "tests/test_schema_migrations.py::test_packaged_migrations_have_committed_checksums_and_explicit_modes",
        ),
    ),
    (
        ("recall/cli.py", "recall/cli_commands/*", "tests/fixtures/cli_*.json",
         "tests/test_cli_parser_golden.py"),
        ("tests/test_cli_parser_golden.py::test_the_index_search_parser_tree_matches_the_golden_file",),
    ),
    (
        (".github/workflows/*", ".github/scripts/*", "scripts/contract_*.py", "scripts/check",
         "tests/test_ci_preflight.py", "tests/test_contract_commands.py"),
        ("tests/test_ci_preflight.py", "tests/test_contract_commands.py"),
    ),
)


def changed_paths(root: Path, base: str) -> set[str]:
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"], cwd=root,
    ).decode("ascii").strip()
    fork = subprocess.check_output(["git", "merge-base", "HEAD", revision], cwd=root).decode("ascii").strip()
    tracked = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", fork, "--"], cwd=root,
    )
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=root,
    )
    return {os.fsdecode(name) for name in (tracked + untracked).split(b"\0") if name}


def selected_tests(paths: set[str]) -> list[str]:
    return list(dict.fromkeys(
        test
        for patterns, tests in ROUTES
        if any(fnmatchcase(path, pattern) for path in paths for pattern in patterns)
        for test in tests
    ))


def run_tests(root: Path, tests: list[str]) -> int:
    env = {**os.environ, "RECALL_TEST_DSN": "", "RECALL_RUN_PAID_TESTS": "0", "PYTEST_ADDOPTS": ""}
    print("Selected preflight contracts:", *tests, sep="\n", flush=True)
    with TemporaryDirectory(prefix="recall-preflight-") as directory:
        report = Path(directory) / "tests.xml"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", f"--junitxml={report}", *tests],
            cwd=root, env=env, check=False,
        )
        if result.returncode:
            return result.returncode
        cases = ElementTree.parse(report).iter("testcase")  # noqa: S314 (pytest writes this private report)
        skipped = [case.get("name") for case in cases if case.find("skipped") is not None]
        if skipped:
            print("Selected preflight contracts were skipped:", *skipped, sep="\n", file=sys.stderr)
        return int(bool(skipped))


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/master", help="Compare against the merge base with this ref.")
    parser.add_argument("--plan", action="store_true", help="List selected pytest targets without running them.")
    args = parser.parse_args(argv)
    try:
        paths = changed_paths(root, args.base)
    except subprocess.CalledProcessError:
        print(f"Preflight could not resolve the diff against {args.base!r}. Fetch the target ref.", file=sys.stderr)
        return 2
    tests = selected_tests(paths)
    if args.plan:
        for test in tests:
            print(test)
        return 0
    if not tests:
        print("No preflight contracts matched the changed files.")
        return 0
    return run_tests(root, tests)


if __name__ == "__main__":
    raise SystemExit(main())
