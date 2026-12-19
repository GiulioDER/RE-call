"""Refuse growth of functions in the shipped packages past LIMIT lines of their own.

Splitting modules under 1,500 lines (``scripts/check_module_size.py``) left long functions behind,
and nothing stopped them growing. This check holds every function and method in the shipped
packages (``PACKAGES``), test code excluded, to ``LIMIT`` lines of its own, or to its recorded count
when it was already over the limit.

A function's own lines are its span, from the ``def`` line to its last line, minus the spans of
the functions defined inside it, so a nested function counts toward itself only. Decorators are not
counted. An entry is keyed ``<path>::<qualified name>``; a second function with the same qualified
name in one file (a property setter, a conditional definition) is keyed with ``[2]``, ``[3]`` in
source order.

The count is RATCHETED: ``scripts/function_length_baseline.json`` records, per function over the
limit, its own line count when the check was added (2026-12-09), and a function over its count
fails. A function moved or renamed is a new key, so it is held to the limit until it is recorded. A
change that legitimately grows a recorded function (a bug fix inside it) reruns
``--write-baseline`` and argues for the rise in its pull request, which fails CI
(``scripts/check_ratchet_rise.py``) until the owner labels it, as with the module ratchet; a count
may fall freely.

    python scripts/check_function_length.py                   # every function in PACKAGES
    python scripts/check_function_length.py --write-baseline  # record the current counts
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("function_length_baseline.json")
LIMIT = 100
PACKAGES = (
    "recall",
    "recall_mcp",
    "recall_hooks",
    "recall_rules",
    "recall_agent",
    "recall_consistency",
    "recall_interop",
    "integrations",
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def is_test_code(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1]
    return "tests" in parts[:-1] or name.startswith("test_") or name == "conftest.py"


def tracked() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", *PACKAGES], cwd=ROOT, capture_output=True, check=True
    )
    names = (os.fsdecode(name) for name in result.stdout.split(b"\0") if name)
    return [name for name in names if name.endswith(".py") and not is_test_code(name)]


def _span(node: FunctionNode) -> int:
    assert node.end_lineno is not None
    return node.end_lineno - node.lineno + 1


def _functions(node: ast.AST, prefix: str) -> Iterator[tuple[str, int]]:
    """(qualified name, own lines) for every function under ``node``, in source order."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = list(_nested(child))
            yield f"{prefix}{child.name}", _span(child) - sum(_span(fn) for fn in inner)
            yield from _functions(child, f"{prefix}{child.name}.")
        else:
            yield from _functions(child, prefix)


def _nested(node: ast.AST) -> Iterator[FunctionNode]:
    """The functions directly inside ``node``'s body, looking through classes and statements."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child
        else:
            yield from _nested(child)


def function_lengths(source: str, path: str) -> dict[str, int]:
    """Own line count per function in ``source``, keyed ``<path>::<qualified name>``."""
    lengths: dict[str, int] = {}
    seen: dict[str, int] = {}
    for name, lines in _functions(ast.parse(source, filename=path), ""):
        seen[name] = seen.get(name, 0) + 1
        key = f"{path}::{name}" if seen[name] == 1 else f"{path}::{name}[{seen[name]}]"
        lengths[key] = lines
    return lengths


def measure(paths: Iterable[str], base: Path) -> tuple[dict[str, int], list[str]]:
    """Own line count per function, and the files that could not be read or parsed."""
    lengths: dict[str, int] = {}
    unread: list[str] = []
    for path in paths:
        try:
            lengths.update(function_lengths((base / path).read_text(encoding="utf-8"), path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            unread.append(path)
    return lengths, unread


def over_baseline(lengths: dict[str, int], baseline: dict[str, int]) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Functions over what they are allowed, as (key, lines, allowed), and recorded ones that shrank."""
    over = [
        (key, n, max(LIMIT, baseline.get(key, 0)))
        for key, n in sorted(lengths.items())
        if n > max(LIMIT, baseline.get(key, 0))
    ]
    shrank = [key for key, recorded in sorted(baseline.items()) if lengths.get(key, 0) < recorded]
    return over, shrank


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-baseline", action="store_true", help="record the current per-function counts")
    args = parser.parse_args()
    lengths, unread = measure(tracked(), ROOT)
    if unread:
        for path in unread:
            print(f"{path}: could not be read or parsed", file=sys.stderr)
        print(f"{len(unread)} file(s) not checked; refusing a clean verdict.", file=sys.stderr)
        return 2
    if args.write_baseline:
        table = {key: n for key, n in sorted(lengths.items()) if n > LIMIT}
        BASELINE.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE.name}: {len(table)} function(s) over {LIMIT} lines")
        return 0
    baseline: dict[str, int] = json.loads(BASELINE.read_text(encoding="utf-8"))
    over, shrank = over_baseline(lengths, baseline)
    for key, n, allowed in over:
        print(f"{key}: {n} lines, allowed {allowed}")
    if over:
        print(
            f"\n{len(over)} function(s) over {LIMIT} lines or over their count in {BASELINE.name}. "
            "Move code into a new function instead of growing this one. A justified rise is "
            "recorded with --write-baseline and argued for in the pull request.",
            file=sys.stderr,
        )
        return 1
    note = f"; {len(shrank)} recorded function(s) shrank, rerun with --write-baseline" if shrank else ""
    print(f"no function grew: {len(baseline)} function(s) over {LIMIT} lines held at their recorded count{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
