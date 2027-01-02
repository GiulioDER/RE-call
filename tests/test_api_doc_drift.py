"""docs/API.md must name exactly the registered CLI commands and MCP tools.

The page drifted in both directions before this existed: 10 of 16 MCP tools documented, and
the CLI table missing the command the README leads with (`quickstart`). The same failure mode
as a stale deployed hook, and the same fix shape as the hook-drift assertions in scripts/:
diff the document against the registration, so a surface cannot ship undocumented or linger
in the supported list after removal.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

from recall.cli import build_parser
from tests.server_modules import server_tree

API_MD = Path(__file__).resolve().parent.parent / "docs" / "API.md"

#: Cell parser tolerant of trailing HTML-comment markers, the same shape
#: tests/test_h2h_artifact_backs_findings.py uses for its tables.
_ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|")


def _table_commands(section: str) -> list[str]:
    """First-column backticked names from the table under `## <section>`."""
    text = API_MD.read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(section)}$(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert match, f"docs/API.md has no '## {section}' section"
    return [m.group(1) for line in match.group(1).splitlines() if (m := _ROW.match(line))]


def _registered_mcp_tools() -> list[str]:
    """Tool names in registration (tools/list) order, from the module AST.

    AST rather than build_server(): enumerating must not require auth config or a database,
    and the decorator's `name=` constant is the registration.
    """
    tree = server_tree()
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", None) == "tool":
                    names.extend(
                        k.value.value
                        for k in dec.keywords
                        if k.arg == "name"
                        and isinstance(k.value, ast.Constant)
                        and isinstance(k.value.value, str)
                    )
    return names


def _registered_cli_commands() -> list[str]:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return list(sub.choices.keys())


def _documented_python_symbols() -> list[str]:
    """Return the dotted symbols in the Python table, including shorthand names."""
    text = API_MD.read_text(encoding="utf-8")
    match = re.search(r"^## Python$(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert match, "docs/API.md has no '## Python' section"
    symbols: list[str] = []
    for line in match.group(1).splitlines():
        columns = line.split("|")
        if len(columns) < 4:
            continue
        imports = re.findall(r"`([^`]+)`", columns[2])
        if not imports:
            continue
        first = imports[0]
        module_name, _ = first.rsplit(".", 1)
        symbols.append(first)
        for shorthand in imports[1:]:
            symbols.append(shorthand if "." in shorthand else f"{module_name}.{shorthand}")
    return symbols


def test_the_documented_python_symbols_are_importable_or_intentionally_optional() -> None:
    """The supported Python table cannot drift away from the package surface.

    Optional host frameworks may be absent from the test environment. In that case, the adapter
    source still has to define the documented symbol so an extra cannot silently lose its API.
    """
    missing: list[str] = []
    for dotted in _documented_python_symbols():
        module_name, symbol = dotted.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            getattr(module, symbol)
        except ModuleNotFoundError:
            spec = importlib.util.find_spec(module_name)
            if spec is None or spec.origin in (None, "built-in"):
                missing.append(dotted)
                continue
            tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
            defined = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef))
            }
            if symbol not in defined:
                missing.append(dotted)
        except AttributeError:
            missing.append(dotted)
    assert not missing, "docs/API.md names missing Python symbols: " + "; ".join(missing)


def _executable_cli_commands() -> list[str]:
    """Read the command names from the installed executable path without opening a database."""
    result = subprocess.run(
        [sys.executable, "-m", "recall.cli", "--help"],
        cwd=API_MD.parent.parent,
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"\{([^}]*)\}", result.stdout, re.S)
    assert match, "the executable help has no top-level command set"
    return [name.strip() for name in match.group(1).replace("\n", " ").split(",")]


def test_the_mcp_table_names_exactly_the_registered_tools() -> None:
    documented = [name for name in _table_commands("MCP") if name.startswith("recall_")]
    registered = _registered_mcp_tools()
    missing = sorted(set(registered) - set(documented))
    stale = sorted(set(documented) - set(registered))
    assert not missing and not stale, (
        f"docs/API.md's MCP table is out of date. Undocumented tools: {missing or 'none'}; "
        f"documented but not registered: {stale or 'none'}. Add or remove the rows."
    )
    assert documented == registered, (
        "docs/API.md's MCP table is complete but out of order; it documents tools/list order, "
        f"which is {registered}"
    )


def test_the_cli_table_names_exactly_the_registered_commands() -> None:
    documented = [
        name.removeprefix("recall ")
        for name in _table_commands("Command Line")
        if name.startswith("recall ")  # `recall-enterprise` is its own binary, checked below
    ]
    registered = _registered_cli_commands()
    missing = sorted(set(registered) - set(documented))
    stale = sorted(set(documented) - set(registered))
    assert not missing and not stale, (
        f"docs/API.md's Command Line table is out of date. Undocumented commands: "
        f"{missing or 'none'}; documented but not registered: {stale or 'none'}."
    )


def test_the_executable_and_parser_command_sets_stay_identical() -> None:
    """The parser used for introspection must describe the executable users actually run."""
    assert _executable_cli_commands() == _registered_cli_commands()


def test_the_enterprise_binary_stays_documented() -> None:
    assert "recall-enterprise" in _table_commands("Command Line"), (
        "docs/API.md dropped the recall-enterprise row; it is a shipped console script"
    )


def test_the_outbox_receipt_documents_fresh_key_recovery() -> None:
    text = API_MD.read_text(encoding="utf-8")
    bullets = re.findall(r"^- [^\n]+(?:\n  [^\n]+)*", text, re.M)
    receipt = next((" ".join(bullet.split()) for bullet in bullets if "`outbox_events_scrubbed`" in bullet), "")
    _, failure, recovery = receipt.partition("`-1`")
    assert failure, "the outbox receipt must document the failure count"
    key_guidance = next((sentence for sentence in recovery.split(".") if "`idempotency_key`" in sentence), "")
    assert re.search(r"\bnew\s+`idempotency_key`", key_guidance) and re.search(r"\bif\b", key_guidance, re.I)
    assert re.search(r"\bbefore\b[^.]*\bmigration replay\b", recovery)
    assert set(re.findall(r"`(recall_[a-z_]+)`", receipt)) == {"recall_forget", "recall_withdraw"}


def test_the_cli_table_names_every_nested_subcommand() -> None:
    """A grouped command documents its leaves in its Purpose cell, so `recall generation gc`
    cannot exist undocumented behind a documented `recall generation`."""
    text = API_MD.read_text(encoding="utf-8")
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    undocumented: list[str] = []
    for name, p in sub.choices.items():
        nested = [a for a in p._actions if isinstance(a, argparse._SubParsersAction)]
        if not nested:
            continue
        row = re.search(rf"^\|\s*`recall {re.escape(name)}`\s*\|(.*)\|$", text, re.M)
        assert row, f"no table row for grouped command `recall {name}`"
        undocumented += [
            f"recall {name} {leaf}" for leaf in nested[0].choices if f"`{leaf}`" not in row.group(1)
        ]
    assert not undocumented, (
        f"nested subcommands missing from their Purpose cells: {undocumented}"
    )
