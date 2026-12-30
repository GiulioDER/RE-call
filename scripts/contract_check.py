"""The body of ``scripts/check``: regenerate the maps and report the repository checks' findings.

``scripts/check`` first rewrites the two generated pages (``docs/FEATURE_MAP.md`` from
``docs/feature_map.toml``, ``docs/ARCHITECTURE_MAP_GENERATED.md`` from the import graph), then runs
the documentation check and, side by side, these static gates of CI's: lint, the citation
checks, the size, comment and unconfined path ratchets, the red proof ledger, broad exceptions, import contracts,
dead code and dependencies. The map and the documentation checks end every problem line with
``; fix: ``; for the others this module adds one fix line per failing check, after its output. A
check whose tool or git history is missing is named in a note and left to CI.

It runs no tests. Every verify block and every checker test here is pytest, which this repository
runs in CI and on its test host rather than wherever an agent happens to be; CI runs the checkers'
tests and, on a pull request that touches the verify-recall skill or the map, the verify walk. Types
are ``python -m mypy``. The public tree check, which needs a private deny list, the ast-grep and
migration lint rules, the optional import profiles and the requirements hashes also run in CI only.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The two generators; each also checks what it generates from, and writes only when that passes.
PAGES = {
    "map check": ["tools/feature_map.py"],
    "import graph": ["tools/architecture_map.py"],
}
PACKAGES = ["recall", "recall_mcp", "recall_agent", "recall_hooks", "recall_rules"]
#: Checks that read no generated page, started at once beside the generators.
INDEPENDENT = {
    "lint": (["-m", "ruff", "check", "."],
             "correct each line above; `python -m ruff check . --fix` applies the safe ones"),
    "citations": (["scripts/check_doc_citations.py"],
                  "write the line number each finding above gives, once you have confirmed it"),
    "citation anchors": (["scripts/check_citation_anchors.py"],
                         "point each citation at the line that holds the name beside it"),
    "function length": (["scripts/check_function_length.py"], "split the function; the baseline does not rise"),
    "module size": (["scripts/check_module_size.py"], "split the module; the baseline does not rise"),
    "broad exceptions": (["scripts/check_broad_exception_intent.py"],
                         "catch the specific exceptions, or state the policy with the marker named above"),
    # `python -m importlinter.cli` exits 0 without checking anything, so the command is called.
    "import contracts": (["-c", "from importlinter.cli import lint_imports_command; lint_imports_command()"],
                         "remove the import that breaks the contract named above"),
    "dead code": (["-m", "vulture", *PACKAGES, "--min-confidence", "80", "--sort-by-size"], "delete the unused code"),
    "dependencies": (["-m", "deptry", *PACKAGES, "--no-ansi"],
                     "declare the dependency in pyproject.toml, or remove the one nothing imports"),
    "comment ratchet": (["scripts/check_comment_ratchet.py"],
                        "do the work a new TODO, FIXME, XXX or 'for now' defers, or give the suppression "
                        "its specific code and a reason on the same line"),
    "unconfined paths": (["scripts/check_unconfined_paths.py"],
                         "take the path from recall.confinement, or give the reason it needs none, as "
                         "`# UNCONFINED: <reason>`, on the one comment line directly above the line where "
                         "the call starts"),
    "red proof ledger": (["scripts/red_proof_ledger.py", "check"],
                         "correct the row of tests/red_proofs.toml that each line above names"),
    "red proof prose": (["scripts/red_proof_ledger.py", "prose-ratchet"],
                        "replace the new prose red proof with a row of tests/red_proofs.toml, cited from the "
                        "test's docstring as red_proofs.toml#<id>"),
}
#: Reported as notes, never as a failure: the owner can approve a rise with a label that only CI sees.
ADVISORY = {"ratchet rise": ["scripts/check_ratchet_rise.py", "--merge-base", "origin/master"]}
#: The module a check needs and the extra that installs it.
REQUIRES = {
    "import graph": ("grimp", "analysis"),
    "lint": ("ruff", "dev"),
    "import contracts": ("importlinter", "analysis"),
    "dead code": ("vulture", "analysis"),
    "dependencies": ("deptry", "analysis"),
}
#: Reads every Markdown file, the generated pages included, so it starts once they are written.
DOCS = ["scripts/check_docs.py"]
FIX = "; fix: "
#: Changes under these paths are what CI's checker tests and the verify walk guard.
TESTED_ELSEWHERE = ("tools/", "scripts/check", "scripts/contract_", ".claude/skills/verify-recall/", "docs/verify/")


def _start(args: list[str], root: Path) -> subprocess.Popen[str]:
    return subprocess.Popen([sys.executable, "-B", *args], cwd=root, stdout=subprocess.PIPE,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")


def _finish(process: subprocess.Popen[str]) -> tuple[int, list[str]]:
    output, _ = process.communicate()
    return process.returncode, output.splitlines()


def _fixed(name: str, lines: list[str]) -> list[str]:
    """The lines of a check whose every problem names its fix; anything else is reported whole."""
    problems = [f"{name}: {line}" for line in lines if FIX in line]
    return problems or [f"{name}: {line}" for line in lines] + [
        f"{name}: failed without a line naming its fix; fix: read its output above"]


def changed(root: Path) -> set[str]:
    """Files that differ from the merge base with origin/master (else HEAD), and new untracked ones."""
    def git(*args: str) -> list[str]:
        run = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return run.stdout.splitlines() if run.returncode == 0 else []

    base = git("merge-base", "HEAD", "origin/master") or ["HEAD"]
    return set(git("diff", "--name-only", base[0])) | set(git("ls-files", "--others", "--exclude-standard"))


def unrunnable(root: Path) -> dict[str, str]:
    """The checks this interpreter or this clone cannot run, with the reason; CI's own jobs still run them."""
    missing = {
        name: f"{module} is not installed (pip install -e .[{extra}]); CI checks it"
        for name, (module, extra) in REQUIRES.items() if importlib.util.find_spec(module) is None
    }
    shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=root, capture_output=True, text=True)
    if shallow.stdout.strip() == "true":
        missing["citations"] = "a shallow clone has no history to compare with (git fetch --unshallow); CI checks it"
    return missing


def failures(root: Path) -> list[str]:
    skipped = unrunnable(root)
    for name, reason in skipped.items():
        print(f"note: {name} not checked: {reason}")
    independent = {name: (_start(args, root), fix) for name, (args, fix) in INDEPENDENT.items() if name not in skipped}
    advisory = {name: _start(args, root) for name, args in ADVISORY.items()}
    pages = {name: _start(args, root) for name, args in PAGES.items() if name not in skipped}
    found: list[str] = []
    for name, process in pages.items():
        code, lines = _finish(process)
        if code != 0:
            found += _fixed(name, lines)
    code, lines = _finish(_start(DOCS, root))
    if code != 0:
        found += _fixed("doc check", lines)
    for name, (process, fix) in independent.items():
        code, lines = _finish(process)
        if code != 0:
            found += [f"{name}: {line}" for line in lines] + [f"{name}: failed (its output is above){FIX}{fix}"]
    for name, process in advisory.items():
        code, lines = _finish(process)
        if code != 0:
            print("\n".join(f"note: {name}: {line}" for line in lines))
    return found


def main(root: Path = ROOT) -> int:
    found = failures(root)
    for line in found:
        print(line)
    if any(path.startswith(TESTED_ELSEWHERE) for path in changed(root)):
        print("note: this change touches the checkers or the verify walk; their tests run in CI on the pull request")
    print(f"scripts/check: {len(found)} failure(s)" if found else "scripts/check: all checks that ran passed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
