"""Run the fast, database-free contract tests selected by a checkout diff."""

import argparse
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import string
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
        ("recall_mcp/assistant.py", "recall_mcp/server_assistant.py", "recall_mcp/server_memory_admin.py",
         "recall/exact_erasure.py", "recall/lite/assistant_memos.py", "recall/memory_lifecycle.py",
         "recall/security_policy.py", "tests/test_assistant_erasure_names.py"),
        (
            "tests/test_assistant_erasure_names.py::test_a_caller_the_policy_keeps_from_the_other_memory_is_not_told_of_it",
            "tests/test_assistant_erasure_names.py::test_only_a_caller_who_may_erase_the_stored_memory_is_told_its_address",
            "tests/test_assistant_erasure_names.py::test_memo_file_erasure_respects_its_full_path_policy",
        ),
    ),
    (
        ("recall/control_plane.py", "recall/exact_erasure.py", "recall/memory_lifecycle.py", "recall/security_policy.py",
         "recall_mcp/assistant.py", "recall_mcp/server_assistant.py", "recall_mcp/server_memory_admin.py",
         "tests/test_exact_address_erasure.py"),
        (
            "tests/test_exact_address_erasure.py::test_exact_erasure_sends_authorized_addresses_to_cleanup",
            "tests/test_exact_address_erasure.py::test_exact_erasure_policy_refusal_leaves_data_unchanged",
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


def changed_paths(root: Path, base: str, *, head: str | None = None) -> set[str]:
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"], cwd=root,
    ).decode("ascii").strip()
    fork = subprocess.check_output(["git", "merge-base", head or "HEAD", revision], cwd=root).decode("ascii").strip()
    commits = [fork, head] if head else [fork]
    tracked = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", *commits, "--"], cwd=root,
    )
    untracked = b"" if head else subprocess.check_output(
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


#: Phrases that fill a place in a brief and state nothing. `_states` compares the whole text with them.
EMPTY_PHRASES = frozenset({"n/a", "not run", "tbd", "todo"})
MAX_LISTED_PATHS = 10
MAX_SHOWN_HEAD_CHARS = 80


def _states(value: object) -> bool:
    """Whether `value` is text other than an empty phrase, a lone letter or bare punctuation.

    It cannot judge truth: any other text passes, however short.
    """
    if not isinstance(value, str) or not any(char.isalnum() for char in value):
        return False
    words = " ".join(value.split()).strip(string.punctuation + " ").casefold()
    return words not in EMPTY_PHRASES and not (len(words) == 1 and words.isalpha())


def _checks_problem(checks: object) -> str | None:
    needed = "each check needs observed evidence before the first PR"
    if not isinstance(checks, list) or not checks:
        return f"{needed}; checks must list at least one check"
    for number, item in enumerate(checks, 1):
        for field in ("check", "evidence"):
            if not isinstance(item, dict) or not _states(item.get(field)):
                return f'{needed}; check {number} has no "{field}" text, or only an empty phrase'
    return None


def _path_list(names: set[str]) -> str:
    """`names` as JSON strings, which escape control characters and paste back into the brief."""
    ordered = sorted(names)
    shown = ", ".join(json.dumps(name) for name in ordered[:MAX_LISTED_PATHS])
    rest = len(ordered) - MAX_LISTED_PATHS
    return f"{shown} and {rest} more" if rest > 0 else shown


def _paths_problem(listed: object, paths: set[str]) -> str | None:
    problem = "paths must match the candidate diff"
    if not isinstance(listed, list) or not all(isinstance(item, str) for item in listed):
        return f"{problem}; write them as a list of strings"
    given = set(listed)
    differences = (("missing from the brief", paths - given), ("not in the diff", given - paths))
    named = [f"{label}: {_path_list(names)}" for label, names in differences if names]
    return "; ".join([problem, *named]) if named else None


def brief_problem(root: Path, path: Path, head: str, paths: set[str]) -> str | None:
    """Check that the local implementer brief covers the candidate being opened."""
    from recall.rule_scope import normalize_rule_scope, rule_scope_form_problem

    try:
        brief = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return "readable JSON is required"
    if not isinstance(brief, dict):
        return "a JSON object is required"
    scope = brief.get("scope")
    if not isinstance(scope, str):
        return "scope must say where the invariant applies"
    scope, problem = normalize_rule_scope(scope)
    problem = problem or rule_scope_form_problem(scope)
    if problem or not _states(scope):
        return f"scope: {problem or 'say where the invariant applies; it is empty or only an empty phrase'}"
    if not _states(brief.get("invariant")):
        return "the invariant is missing or only an empty phrase"
    problem = _checks_problem(brief.get("checks"))
    if problem:
        return problem
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root):
        return "verify a committed candidate in a clean checkout"
    if brief.get("head") != head:
        given = json.dumps(brief.get("head"))
        if len(given) > MAX_SHOWN_HEAD_CHARS:
            given = given[:MAX_SHOWN_HEAD_CHARS] + "..."
        return f'head does not match the candidate commit; expected "{head}", the brief has {given}'
    return _paths_problem(brief.get("paths"), paths)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/master", help="Compare against the merge base with this ref.")
    parser.add_argument("--plan", action="store_true", help="List selected pytest targets without running them.")
    parser.add_argument("--implementer-brief", type=Path, help="Verify the local brief before opening the first PR.")
    args = parser.parse_args(argv)
    try:
        head = None
        problem = None
        if args.implementer_brief:
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode("ascii").strip()
        paths = changed_paths(root, args.base, head=head)
        if args.implementer_brief and head:
            problem = brief_problem(root, args.implementer_brief, head, paths)
    except subprocess.CalledProcessError:
        print(f"Preflight could not resolve the diff against {args.base!r}. Fetch the target ref.", file=sys.stderr)
        return 2
    if problem:
        print(f"Implementer brief: {problem}.", file=sys.stderr)
        return 2
    if args.implementer_brief and not args.plan:
        print("Implementer brief covers the candidate diff.")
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
