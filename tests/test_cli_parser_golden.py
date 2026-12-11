"""The argparse tree `recall.cli_commands.index_search.register` builds is pinned in a golden file.

Invariant: the `index`, `forget`, `withdraw`, `search` and `scopes` subcommands keep exactly the
arguments in `tests/fixtures/cli_parser_tree.json`: each option string, dest, default, type,
choices, nargs, required flag, metavar, help text and action, each parser's description, its
one line help in `recall --help`, its `set_defaults` and its argument groups.

Failure mode caught: splitting or reordering the registration drops or renames an argument,
changes a default or a help string, or moves a `set_defaults`, and every handler test still
passes because each builds its own namespace or passes one flag.

To change the tree on purpose, regenerate the file and review its diff like any API change:

    RECALL_REGENERATE_CLI_GOLDEN=1 python -m pytest tests/test_cli_parser_golden.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pytest

from recall.cli_commands import erasure, index_cmd, scopes_cmd, search_cmd

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "cli_parser_tree.json"
REGENERATE = "RECALL_REGENERATE_CLI_GOLDEN"


def _value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_value(item) for item in value]
    qualname = getattr(value, "__qualname__", None)
    if qualname is not None:
        return f"{getattr(value, '__module__', '')}.{qualname}"
    return repr(value)


def _action(action: argparse.Action) -> dict[str, Any]:
    return {
        "class": type(action).__name__,
        "option_strings": list(action.option_strings),
        "dest": action.dest,
        "default": _value(action.default),
        "type": _value(action.type),
        "choices": _value(action.choices),
        "nargs": _value(action.nargs),
        "const": _value(action.const),
        "required": action.required,
        "metavar": _value(action.metavar),
        "help": action.help,
    }


def _parser(parser: argparse.ArgumentParser) -> dict[str, Any]:
    return {
        "prog": parser.prog,
        "description": parser.description,
        "epilog": parser.epilog,
        "defaults": {key: _value(value) for key, value in sorted(parser._defaults.items())},
        "actions": [_action(action) for action in parser._actions],
        "groups": [
            {
                "title": group.title,
                "description": group.description,
                "dests": [action.dest for action in group._group_actions],
            }
            for group in parser._action_groups
        ],
        "mutually_exclusive": [
            {"required": group.required, "dests": [a.dest for a in group._group_actions]}
            for group in parser._mutually_exclusive_groups
        ],
    }


def _tree() -> dict[str, Any]:
    root = argparse.ArgumentParser(prog="recall")
    sub = root.add_subparsers(dest="cmd", required=True)
    for owner in (index_cmd, erasure, search_cmd, scopes_cmd):
        owner.register(sub)
    helps = {choice.dest: choice.help for choice in sub._choices_actions}
    return {
        "order": list(sub.choices),
        "commands": {
            name: {"help": helps.get(name), "parser": _parser(parser)}
            for name, parser in sub.choices.items()
        },
    }


def _render(tree: dict[str, Any]) -> str:
    return json.dumps(tree, indent=2, ensure_ascii=False) + "\n"


def test_the_index_search_parser_tree_matches_the_golden_file() -> None:
    """Pins the registered tree; red proof: red_proofs.toml#cli-index-search-parser-golden."""
    rendered = _render(_tree())
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    built = json.loads(rendered)
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert built["order"] == expected["order"], "the subcommands or their order changed"
    for name in expected["order"]:
        assert built["commands"][name] == expected["commands"][name], (
            f"`recall {name}` no longer matches its golden parser tree"
        )
