"""The body of ``scripts/check``: regenerate the maps and report the repository checks' findings.

``scripts/check`` first rewrites the two generated pages (``docs/FEATURE_MAP.md`` from
``docs/feature_map.toml``, ``docs/ARCHITECTURE_MAP_GENERATED.md`` from the import graph), then runs
the documentation check, the escape-comment ratchet and the red proof ledger's two checks. The map
and the documentation checks end every problem line with ``; fix: ``; for the others this module
adds one fix line per failing check, after its output.

It runs no tests. Every verify block and every checker test here is pytest, which this repository
runs in CI and on its test host rather than wherever an agent happens to be; CI runs the checkers'
tests and, on a pull request that touches the verify-recall skill or the map, the verify walk. The
citation checks (about a minute) and the public tree check (which needs a private deny list) also
run in CI only.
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
#: Checks that read no generated page, started at once beside the generators.
INDEPENDENT = {
    "comment ratchet": (["scripts/check_comment_ratchet.py"],
                        "do the work a new TODO, FIXME, XXX or 'for now' defers, or give the suppression "
                        "its specific code and a reason on the same line"),
    "red proof ledger": (["scripts/red_proof_ledger.py", "check"],
                         "correct the row of tests/red_proofs.toml that each line above names"),
    "red proof prose": (["scripts/red_proof_ledger.py", "prose-ratchet"],
                        "replace the new prose red proof with a row of tests/red_proofs.toml, cited from the "
                        "test's docstring as red_proofs.toml#<id>"),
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


def unrunnable() -> dict[str, str]:
    """The generators this interpreter cannot run, with the reason; CI's own jobs still run them."""
    if importlib.util.find_spec("grimp") is None:
        return {"import graph": "grimp is not installed (pip install -e .[analysis]); the architecture job in CI checks it"}
    return {}


def failures(root: Path) -> list[str]:
    independent = {name: (_start(args, root), fix) for name, (args, fix) in INDEPENDENT.items()}
    skipped = unrunnable()
    for name, reason in skipped.items():
        print(f"note: {name} not checked: {reason}")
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
