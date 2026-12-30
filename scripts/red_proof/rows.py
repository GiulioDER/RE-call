"""Red proof ledger rows: loading and static validation.

A row names a mutation (an exact anchor in a target file, inside one symbol: a def, a method, or
a module or class level assignment) and the test nodes that must fail under it. This module only reads and checks; it mutates nothing and imports nothing
outside the standard library.

Red proof for its tests: the rows listed in `tests/test_red_proof_rows.py`'s module docstring.
"""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

EXPECT_VALUES = ("assertion", "did-not-raise")
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
CITATION = re.compile(r"red_proofs\.toml#([a-z0-9]+(?:-[a-z0-9]+)*)(?![a-z0-9-])")
DEFAULT_TIMEOUT_SECONDS = 240

_REQUIRED = {
    "id": str,
    "label": str,
    "target": str,
    "symbol": str,
    "find": str,
    "replace": str,
    "tests": list,
    "recorded": str,
}
_OPTIONAL = {"expect": str, "db": bool, "timeout_seconds": int}


class LedgerError(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Row:
    id: str
    label: str
    target: str
    symbol: str
    find: str
    replace: str
    tests: tuple[str, ...]
    expect: Literal["assertion", "did-not-raise"]
    db: bool
    timeout_seconds: int
    recorded: str


def _row_from_table(index: int, table: dict[str, Any]) -> tuple[Row | None, list[str]]:
    name = table.get("id") if isinstance(table.get("id"), str) else f"proof #{index + 1}"
    problems = [f"{name}: unknown key {key!r}" for key in table if key not in _REQUIRED | _OPTIONAL]
    for key, kind in (_REQUIRED | _OPTIONAL).items():
        if key not in table:
            if key in _REQUIRED:
                problems.append(f"{name}: missing key {key!r}")
        elif not isinstance(table[key], kind) or (kind is int and isinstance(table[key], bool)):
            problems.append(f"{name}: key {key!r} must be {kind.__name__}")
    if not problems and not all(isinstance(t, str) for t in table["tests"]):
        problems.append(f"{name}: key 'tests' must hold strings")
    if problems:
        return None, problems
    row = Row(
        id=table["id"],
        label=table["label"],
        target=table["target"],
        symbol=table["symbol"],
        find=table["find"],
        replace=table["replace"],
        tests=tuple(table["tests"]),
        expect=table.get("expect", "assertion"),
        db=table.get("db", False),
        timeout_seconds=table.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
        recorded=table["recorded"],
    )
    return row, []


def load_ledger(path: Path) -> list[Row]:
    return parse_ledger(path.read_bytes().decode("utf-8"))


def parse_ledger(text: str) -> list[Row]:
    data = tomllib.loads(text)
    problems = [f"ledger: unknown top level key {key!r}" for key in data if key != "proof"]
    rows: list[Row] = []
    for index, table in enumerate(data.get("proof", [])):
        row, row_problems = _row_from_table(index, table)
        problems.extend(row_problems)
        if row is not None:
            rows.append(row)
    if problems:
        raise LedgerError(problems)
    return rows


def _assigned_names(node: ast.stmt) -> list[str]:
    """Plain names an `Assign` (every target of a chain) or an `AnnAssign` binds; none otherwise."""
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return []
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [node.name]
    return _assigned_names(node)


@lru_cache(maxsize=None)
def _tree(source: str) -> ast.Module:
    """The parsed source, shared by every row that reads it, so a caller must not change the tree.

    The ledger's thousands of rows name a few hundred files, and parsing each file again for each
    row was most of the check's time.
    """
    return ast.parse(source)


def symbol_span(source: str, symbol: str) -> range | None:
    """Lines (1-based) of a def or an assigned name, at module level or in a class, decorators included.

    `symbol` is `name` or `Class.name`; the name is a function, or the plain target of an assignment
    such as `_PATTERN = re.compile(...)` or `TABLE: dict[str, int] = {...}`. The first binding wins.
    """
    scope: list[ast.stmt] = _tree(source).body
    *owners, leaf = symbol.split(".")
    for owner in owners:
        classes = [n for n in scope if isinstance(n, ast.ClassDef) and n.name == owner]
        if not classes:
            return None
        scope = classes[0].body
    found = [n for n in scope if leaf in _names(n)]
    if not found:
        return None
    node = found[0]
    decorators = node.decorator_list if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
    first = min([node.lineno, *(d.lineno for d in decorators)])
    assert node.end_lineno is not None
    return range(first, node.end_lineno + 1)


def _anchor_problems(row: Row, root: Path) -> list[str]:
    target = root / row.target
    if not target.is_file():
        return [f"{row.id}: target {row.target} does not exist"]
    data = target.read_bytes()
    needle = row.find.encode("utf-8")
    count = data.count(needle)
    if count != 1:
        return [f"{row.id}: anchor found {count} times in {row.target}, expected exactly once"]
    try:
        span = symbol_span(data.decode("utf-8"), row.symbol)
    except (SyntaxError, ValueError) as error:
        return [f"{row.id}: target {row.target} cannot be parsed: {error}"]
    if span is None:
        return [f"{row.id}: symbol {row.symbol} not found in {row.target}"]
    start = data.index(needle)
    first_line = data[:start].count(b"\n") + 1
    last_line = first_line + needle.rstrip(b"\n").count(b"\n")
    if first_line not in span or last_line not in span:
        return [
            f"{row.id}: anchor at lines {first_line} to {last_line} is outside symbol "
            f"{row.symbol} ({span.start} to {span.stop - 1})"
        ]
    return []


def _is_parametrize(decorator: ast.expr) -> bool:
    called = decorator.func if isinstance(decorator, ast.Call) else decorator
    return isinstance(called, ast.Attribute) and called.attr == "parametrize"


def _parametrized(source: str, names: list[str]) -> bool:
    """Whether the test `names` (classes, then the function) carries a parametrize mark."""
    scope: list[ast.stmt] = _tree(source).body
    marked = False
    for name in names:
        kinds = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        found = [n for n in scope if isinstance(n, kinds) and n.name == name]
        if not found:
            return False
        node = found[0]
        marked = marked or any(_is_parametrize(d) for d in node.decorator_list)
        if isinstance(node, ast.ClassDef):
            scope = node.body
    return marked


def _parametrize_problems(row: Row, root: Path, sources: dict[str, str | None]) -> list[str]:
    problems: list[str] = []
    for test in row.tests:
        file, _, rest = test.partition("::")
        if not rest or "[" in rest:
            continue
        if file not in sources:
            path = root / file
            sources[file] = path.read_bytes().decode("utf-8", "replace") if path.is_file() else None
        source = sources[file]
        try:
            marked = source is not None and _parametrized(source, rest.split("::"))
        except (SyntaxError, ValueError):
            marked = False
        if marked:
            problems.append(
                f"{row.id}: {test} is a parametrized test named without a parameter id, and the"
                " JUnit report holds only the parametrized nodes; fix: list the node ids the"
                f" mutation fails, from `python -m pytest --collect-only -q {test}`"
            )
    return problems


def order_problems(rows: list[Row]) -> list[str]:
    """Rows of the ledger file out of id order; a selection of rows to run may be in any order."""
    problems: list[str] = []
    previous = ""
    for row in rows:
        # Rows sorted by id put each new row at its own place in the file, so two pull requests that
        # add rows rarely touch the same lines; appended rows all collided at the end.
        if row.id < previous:
            problems.append(f"{row.id}: out of id order, after {previous}; move the row to its sorted place")
        previous = max(previous, row.id)
    return problems


def citation_problems(rows: list[Row], root: Path) -> list[str]:
    """Test files that cite a row the ledger does not hold. A family (`#row-*`, `#row-...`) is not checked."""
    ids = {row.id for row in rows}
    return [
        f"{path.relative_to(root).as_posix()}: cites red_proofs.toml#{cited}, which is no row of the ledger"
        for path in sorted([*root.glob("tests/**/*.py"), *root.glob("integrations/*/tests/**/*.py")])
        for cited in dict.fromkeys(CITATION.findall(path.read_text(encoding="utf-8", errors="replace")))
        if cited not in ids
    ]


def validate(rows: list[Row], root: Path) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    sources: dict[str, str | None] = {}
    for row in rows:
        if row.id in seen:
            problems.append(f"{row.id}: duplicate id")
        seen.add(row.id)
        if not KEBAB.match(row.id):
            problems.append(f"{row.id}: id is not kebab case")
        if row.replace == row.find:
            problems.append(f"{row.id}: replace must differ from find")
        if row.expect not in EXPECT_VALUES:
            problems.append(f"{row.id}: expect must be one of {', '.join(EXPECT_VALUES)}")
        if not row.tests:
            problems.append(f"{row.id}: tests is empty")
        problems.extend(
            f"{row.id}: {test} is a bare file, list a node ID (file::test)"
            for test in row.tests
            if "::" not in test
        )
        problems.extend(
            f"{row.id}: {test} has a backslash in its file part, use / separators"
            for test in row.tests
            if "\\" in test.split("::", 1)[0]
        )
        problems.extend(_anchor_problems(row, root))
        problems.extend(_parametrize_problems(row, root, sources))
    _tree.cache_clear()
    return problems
