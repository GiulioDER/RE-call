"""Compatibility modules pass public names on, never private ones."""

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _compatibility_modules() -> dict[str, ast.Module]:
    """The modules that only import names, and those whose first docstring line says they pass some on."""
    found: dict[str, ast.Module] = {}
    for path in sorted(_ROOT.glob("recall*/**/*.py")):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_bytes())
        summary = (ast.get_docstring(tree) or "").partition("\n")[0].lower()
        only_imports = bool(tree.body) and all(
            isinstance(node, (ast.Import, ast.ImportFrom))
            or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
            or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__")
            for node in tree.body
        )
        if only_imports or "compatibility imports" in summary:
            found[path.relative_to(_ROOT).as_posix()] = tree
    return found


def _private_names(tree: ast.Module) -> list[str]:
    return sorted(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name.startswith("_") and not alias.name.startswith("__")
    )


@pytest.mark.parametrize("module", ["recall/scope.py", "recall/atomic_rescue.py", "recall_mcp/provenance.py"])
def test_the_scan_finds_the_compatibility_modules(module: str) -> None:
    """A nonbehavioral control: without it, a scan that finds nothing would pass the check below."""
    assert module in _compatibility_modules()


def test_compatibility_modules_pass_on_no_private_name() -> None:
    """Import a private name from the module that defines it. Cites
    red_proofs.toml#compatibility-modules-refuse-private-names."""
    passed_on = {
        module: names for module, tree in _compatibility_modules().items() if (names := _private_names(tree))
    }
    assert passed_on == {}
