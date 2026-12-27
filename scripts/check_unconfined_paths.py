"""Refuse new file access on a path joined or walked under a root by hand.

``recall.confinement`` decides whether a path really lies under a root, on the resolved target, and
returns the path to read. The ast-grep rule ``containment-via-confined`` refuses a containment check
written another way, but it cannot see a check that was never written: ``root / name`` opened as it
is follows a link out of the root. This check reports each such access in the production packages.

What it sees, inside one function: a path built with ``/`` or ``joinpath`` from a name that says it
is a root (``ROOT_NAME``), or yielded by a walk over one, that is then opened, read, written,
listed, moved, deleted or tested for existence. A path returned by ``confined``, ``within`` or
``resolved_within`` is not reported. Checking a path and then using the original still is, because
the helper's answer holds for the path it returned.

What it does not see: a root under another name, a path joined in one function and opened in
another, and a path assembled as text (a URL, ``os.path.join``).

A new site takes its path from the helper, or says on the line above why it needs none:

    # UNCONFINED: the folder is RE-call's own, created with this name two lines up

RATCHETED: ``scripts/unconfined_paths_baseline.json`` records, per file, how many sites the tree held
when the check was added (2026-12-27). A file over its count fails. ``--write-baseline`` rewrites the
record; a count may fall freely, and a rise is argued for in the pull request that makes it.

    python scripts/check_unconfined_paths.py                   # the production packages
    python scripts/check_unconfined_paths.py --write-baseline  # record the current counts
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("unconfined_paths_baseline.json")

#: The packages `containment-via-confined` covers.
PACKAGES = (
    "recall", "recall_mcp", "recall_hooks", "recall_rules", "recall_agent", "recall_interop", "recall_consistency",
)
#: The helper itself, and the evaluation harnesses, which run by hand on their author's own files.
SKIPPED = ("recall/confinement.py", "recall/eval/")

ROOT_NAME = re.compile(r"(?:^|_)(?:root|folder|corpus|project|workspace|repo|home|dir|directory|base)$", re.IGNORECASE)
WALKS = frozenset({"iterdir", "glob", "rglob", "walk", "scandir"})
#: Calls that hand back the same path in another form.
SAME_PATH = frozenset({"resolve", "expanduser", "absolute", "with_name", "with_suffix"})
WRAPPERS = frozenset({"Path", "str", "fspath", "sorted", "list", "enumerate", "tuple", "set", "next"})
METHODS = WALKS | {
    "open", "read_text", "read_bytes", "write_text", "write_bytes", "stat", "lstat", "exists", "is_file", "is_dir",
    "unlink", "mkdir", "touch", "rename", "replace", "chmod",
    "rmdir", "symlink_to", "hardlink_to",
}
FUNCTIONS = frozenset({
    "open", "io.open", "os.open", "os.stat", "os.scandir", "os.walk", "os.replace", "os.unlink", "os.remove",
    "shutil.copy", "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.rmtree", "sqlite3.connect",
    "os.listdir", "os.lstat", "os.chmod", "os.access", "os.mkdir", "os.makedirs", "os.rename", "os.rmdir",
    "os.link", "os.symlink", "os.path.exists", "os.path.lexists", "os.path.isfile", "os.path.isdir", "shutil.copy2",
})
MARKER = re.compile(r"#\s*UNCONFINED:\s*(?=.*[A-Za-z]{3})")

Finding = tuple[str, int, str]


def _leaf(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


class _Scope(ast.NodeVisitor):
    """The accesses of one function, or of a module outside its functions, in source order."""

    def __init__(self) -> None:
        self.by_hand: set[str] = set()
        self.found: list[ast.Call] = []

    def _is_root(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in SAME_PATH:
                return self._is_root(node.func.value)
            return _leaf(node.func) == "Path" and bool(node.args) and self._is_root(node.args[0])
        return bool(ROOT_NAME.search(_leaf(node)))

    def _under(self, node: ast.expr) -> bool:
        return self._is_root(node) or self._by_hand(node)

    def _by_hand(self, node: ast.expr) -> bool:
        """Whether `node` is a path placed under a root with no helper."""
        if isinstance(node, ast.Name):
            return node.id in self.by_hand
        if isinstance(node, ast.Attribute):
            return node.attr in {"parent", "path"} and self._by_hand(node.value)
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, ast.Div) and self._under(node.left)
        if isinstance(node, ast.IfExp):
            return self._by_hand(node.body) or self._by_hand(node.orelse)
        if isinstance(node, ast.ListComp | ast.SetComp | ast.GeneratorExp):
            return self._yields_by_hand(node)
        if not isinstance(node, ast.Call):
            return False
        name = _leaf(node.func)
        if name in WRAPPERS and node.args:
            return self._by_hand(node.args[0])
        if not isinstance(node.func, ast.Attribute):
            return False
        on = node.func.value
        if name in WALKS:
            walked = node.args[0] if _leaf(on) == "os" and node.args else on
            return self._under(walked)
        return (name == "joinpath" and self._under(on)) or (name in SAME_PATH and self._by_hand(on))

    def _yields_by_hand(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp) -> bool:
        """Whether the element is by hand, with the comprehension's targets bound for this question only."""
        outside = self.by_hand.copy()
        for generator in node.generators:
            self._bind(generator.target, generator.iter)
        by_hand = self._by_hand(node.elt)
        self.by_hand = outside
        return by_hand

    def _bind(self, target: ast.expr, value: ast.expr) -> None:
        by_hand = self._by_hand(value)
        for node in ast.walk(target):
            if isinstance(node, ast.Name):
                (self.by_hand.add if by_hand else self.by_hand.discard)(node.id)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._bind(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            self._bind(node.target, node.value)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._bind(node.target, node.value)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._bind(node.target, node.iter)
        for statement in (*node.body, *node.orelse):
            self.visit(statement)

    def visit_withitem(self, node: ast.withitem) -> None:
        self.visit(node.context_expr)
        if node.optional_vars is not None:
            self._bind(node.optional_vars, node.context_expr)

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp) -> None:
        for generator in node.generators:
            self.visit(generator.iter)
            self._bind(generator.target, generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for part in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            self.visit(part)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        name = _leaf(node.func)
        given = [*node.args, *(keyword.value for keyword in node.keywords)]
        paths: list[ast.expr] = []
        if ast.unparse(node.func) in FUNCTIONS or name.startswith(("atomic_write", "atomic_create")):
            paths = given
        elif isinstance(node.func, ast.Attribute) and name in METHODS:
            paths = [node.func.value]
            if name in {"replace", "rename"} and len(given) == 1:
                paths += given
        if any(self._by_hand(path) for path in paths):
            self.found.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """A function inside this scope is a scope of its own (`findings`)."""

    visit_AsyncFunctionDef = visit_FunctionDef


def findings(path: str, text: str) -> list[Finding]:
    """Every unmarked access in one file, as (path, line, call). Raises SyntaxError on a bad file."""
    tree = ast.parse(text)
    lines = text.splitlines()
    out: list[Finding] = []
    for scope in ast.walk(tree):
        if not isinstance(scope, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        visitor = _Scope()
        for statement in scope.body:
            visitor.visit(statement)
        for call in visitor.found:
            above = lines[call.lineno - 2].strip() if call.lineno >= 2 else ""
            if not (above.startswith("#") and MARKER.search(above)):
                out.append((path, call.lineno, ast.unparse(call)))
    return sorted(out, key=lambda finding: finding[1])


def production_files(root: Path) -> list[str]:
    names = (path.relative_to(root).as_posix() for package in PACKAGES for path in (root / package).rglob("*.py"))
    return sorted(name for name in names if not name.startswith(SKIPPED))


def scan(root: Path) -> list[Finding]:
    return [
        finding for name in production_files(root)
        for finding in findings(name, (root / name).read_text(encoding="utf-8"))
    ]


def over_baseline(found: Iterable[Finding], baseline: dict[str, int]) -> tuple[list[Finding], int]:
    """The findings of each file over its recorded count, and how far the baseline could fall.

    Every finding of such a file is reported: a count cannot say which one is new.
    """
    found = list(found)
    now = Counter(path for path, _, _ in found)
    slack = sum(max(0, recorded - now[path]) for path, recorded in baseline.items())
    return [finding for finding in found if now[finding[0]] > baseline.get(finding[0], 0)], slack


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-baseline", action="store_true", help="record the current per-file counts")
    args = parser.parse_args()
    found = scan(ROOT)
    if not found and not production_files(ROOT):
        print(f"no production package under {ROOT}; refusing a clean verdict.", file=sys.stderr)
        return 2
    if args.write_baseline:
        counts = Counter(path for path, _, _ in found)
        BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE.name}: {len(found)} site(s) in {len(counts)} file(s)")
        return 0
    report, slack = over_baseline(found, json.loads(BASELINE.read_text(encoding="utf-8")))
    for path, line, call in report:
        print(f"{path}:{line}: unconfined path: {call[:120]}")
    if report:
        print(
            f"\n{len(report)} site(s) in file(s) over {BASELINE.name}. Take the path from "
            "recall.confinement.confined(root, name) or within(root, path) and use the path it returns, "
            "or say on the line above why it needs no check: `# UNCONFINED: <reason>`.",
            file=sys.stderr,
        )
        return 1
    note = f"; {BASELINE.name} could fall by {slack}, rerun with --write-baseline" if slack else ""
    print(f"no new unconfined paths: {len(found)} recorded site(s) within the baseline{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
