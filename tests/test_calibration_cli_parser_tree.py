"""`recall calibrate` and `recall calibration` keep the exact parser tree `register` built.

Invariant: every subcommand, its order, its help, every argument's option strings, dest, action,
default, required flag, type, nargs, const, choices and help text, every parser default and every
mutually exclusive group stay as recorded below. The failure it catches: splitting `register`
into one helper per subcommand drops, reorders or alters an argument, which nothing else checks
until an operator's command line stops parsing. `query-review` is registered by
`recall.cli_commands.query_review` and is pinned here only by its place among the subcommands.

The expected tree is the literal dump of the parser built by the unsplit `register` on
origin/master 4dddad6a8. Red proof: red_proofs.toml#calibration-parser-drift-mutual-exclusion.
"""

from __future__ import annotations

import argparse
from typing import Any

from recall.cli_commands import calibration_cmd

_EXTERNAL = frozenset({"calibration query-review"})


def _action_row(action: argparse.Action) -> tuple[Any, ...]:
    return (
        ",".join(action.option_strings) or "<positional>",
        action.dest,
        type(action).__name__,
        action.default,
        action.required,
        getattr(action.type, "__name__", action.type),
        action.nargs,
        action.const,
        action.choices,
        action.help,
    )


def _parser_tree(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], prefix: str = ""
) -> dict[str, dict[str, Any]]:
    """Every parser under `sub`, keyed by its command path, in registration order."""
    helps = {choice.dest: choice.help for choice in sub._choices_actions}
    tree: dict[str, dict[str, Any]] = {}
    for name, parser in sub.choices.items():
        path = f"{prefix}{name}"
        if path in _EXTERNAL:
            tree[path] = {"help": helps.get(name)}
            continue
        node: dict[str, Any] = {
            "help": helps.get(name),
            "defaults": {
                key: getattr(value, "__name__", value) for key, value in sorted(parser._defaults.items())
            },
            "actions": [],
            "groups": [
                (group.required, tuple(action.dest for action in group._group_actions))
                for group in parser._mutually_exclusive_groups
            ],
        }
        children: dict[str, dict[str, Any]] = {}
        for action in parser._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            if isinstance(action, argparse._SubParsersAction):
                node["actions"].append(("<subparsers>", action.dest, action.required))
                children = _parser_tree(action, f"{path} ")
                continue
            node["actions"].append(_action_row(action))
        tree[path] = node
        tree.update(children)
    return tree


def _built_tree() -> dict[str, dict[str, Any]]:
    parser = argparse.ArgumentParser(prog="recall")
    calibration_cmd.register(parser.add_subparsers(dest="command"))
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return _parser_tree(sub)


EXPECTED: dict[str, dict[str, Any]] = {
    "calibrate": {
        "help": "calibrate the abstention threshold for this embedder against labeled queries",
        "defaults": {"_opens_db": True, "func": "_cmd_calibrate"},
        "actions": [
            (
                "<positional>", "queries", "_StoreAction", None, True, None, None, None, None,
                "JSON list of {query, answerable, relevant_ids} entries",
            ),
            (
                "--corpus", "corpus", "_StoreAction", None, False, None, None, None, None,
                "corpus dir (default: the built-in eval corpus)",
            ),
            (
                "--out", "out", "_StoreAction", None, False, None, None, None, None,
                "output path (default: calibration.json)",
            ),
        ],
        "groups": [],
    },
    "calibration": {
        "help": "inspect or transfer calibration artifacts",
        "defaults": {"_opens_db": True, "func": "_cmd_calibration"},
        "actions": [
            ("<subparsers>", "calibration_cmd", True),
        ],
        "groups": [],
    },
    "calibration query-review": {
        "help": "review opt-in captures from one tenant",
    },
    "calibration calibrate": {
        "help": "measure a calibration bound to one immutable generation",
        "defaults": {},
        "actions": [
            (
                "--generation", "generation", "_StoreAction", None, True, None, None, None, None,
                None,
            ),
            ("--queries", "query_file", "_StoreAction", None, True, None, None, None, None, None),
            ("--publish", "publish", "_StoreTrueAction", False, False, None, 0, True, None, None),
        ],
        "groups": [],
    },
    "calibration carry-forward": {
        "help": "re-verify a published threshold against a rebuilt generation, without refitting it",
        "defaults": {},
        "actions": [
            (
                "--generation", "generation", "_StoreAction", None, True, None, None, None, None,
                "the NEW generation to bind the threshold to",
            ),
            (
                "--from", "parent_calibration_id", "_StoreAction", None, False, None, None, None, None,
                "calibration to carry forward (default: this tenant's most recently published one"
                " on another generation)",
            ),
            (
                "--max-corpus-delta", "max_corpus_delta", "_StoreAction", None, False, "float", None, None, None,
                "refuse if more than this fraction of sources changed (default 0.25). Lower it "
                "per tenant; the default is a ceiling on the mechanism, not a measured safe "
                "distance",
            ),
            (
                "--max-error", "max_error", "_StoreAction", None, False, "float", None, None, None,
                "reject if the inherited threshold misclassifies more than this fraction of "
                "either labelled class on the new generation (default 0.1). This is the check "
                "separability cannot make. A looser value serves here, but an export of the "
                "result will not import elsewhere: import judges at no more than the default",
            ),
            ("--publish", "publish", "_StoreTrueAction", False, False, None, 0, True, None, None),
        ],
        "groups": [],
    },
    "calibration drift": {
        "help": "ask whether the corpus has moved far enough to need recalibrating",
        "defaults": {},
        "actions": [
            (
                "--generation", "generation", "_StoreAction", None, False, None, None, None, None,
                "an already-built generation to compare and, unless --no-probe, to re-score against",
            ),
            (
                "--path", "path", "_StoreAction", None, False, None, None, None, None,
                "a live corpus directory. Compared, never probed: nothing has indexed it yet, so "
                "the strongest verdict this can reach is a recommendation",
            ),
            (
                "--glob", "glob", "_StoreAction", None, False, None, None, None, None,
                "glob for --path (default: the indexing default)",
            ),
            (
                "--screen-delta", "screen_delta", "_StoreAction", None, False, "_screen_delta", None, None, None,
                "corpus delta below which no probe is spent (default 0.05). Low on purpose: "
                "firing costs one probe, staying quiet costs a threshold that has silently "
                "stopped deciding, and the smallest measured failure was at a delta of 0.945 "
                "(docs/preregistrations/2026-08-21-calibration-drift-trigger.md)",
            ),
            (
                "--no-probe", "probe", "_StoreFalseAction", True, False, None, 0, False, None,
                "screen only. A triggered screen can report RECALIBRATE_RECOMMENDED at most. "
                "With --strict, a recommendation exits with status 1",
            ),
            (
                "--json", "json", "_StoreTrueAction", False, False, None, 0, True, None,
                "machine-readable report",
            ),
            (
                "--strict", "strict", "_StoreTrueAction", False, False, None, 0, True, None,
                "exit 1 when recalibration is recommended or required, for use in CI",
            ),
        ],
        "groups": [(True, ("generation", "path"))],
    },
    "calibration auto": {
        "help": (
            "re-establish a certified calibration on a rebuilt generation without asking for "
            "labels: carry the threshold forward, or refit it on the same stored evidence"
        ),
        "defaults": {},
        "actions": [
            (
                "--generation", "generation", "_StoreAction", None, True, None, None, None, None,
                None,
            ),
            (
                "--no-publish", "publish", "_StoreFalseAction", True, False, None, 0, False, None,
                "write the artifact but leave it a draft, so an operator chooses when it serves",
            ),
            ("--json", "json", "_StoreTrueAction", False, False, None, 0, True, None, None),
        ],
        "groups": [],
    },
    "calibration near-miss": {
        "help": (
            "score held-out in-domain near-miss questions against a calibration; a report, never "
            "a gate (without --queries, print the stored report)"
        ),
        "defaults": {},
        "actions": [
            (
                "--calibration", "calibration_id", "_StoreAction", None, False, None, None, None, None,
                "calibration to measure (default: the one serving the active generation)",
            ),
            (
                "--queries", "query_file", "_StoreAction", None, False, None, None, None, None,
                "JSON array of {query, answerable: false}, reviewed by a person and held out from"
                " any fit; its text is never stored, only its digest",
            ),
            (
                "--no-record", "record", "_StoreFalseAction", True, False, None, 0, False, None,
                "measure and print without appending the report to the audit ledger",
            ),
            ("--json", "json", "_StoreTrueAction", False, False, None, 0, True, None, None),
        ],
        "groups": [],
    },
    "calibration served-gap": {
        "help": (
            "compare the best cosine serving returns with the exact best cosine calibration "
            "samples, over the calibration's own labelled queries; a report, never a gate"
        ),
        "defaults": {},
        "actions": [
            (
                "--calibration", "calibration_id", "_StoreAction", None, False, None, None, None, None,
                "calibration to measure (default: the one serving the active generation)",
            ),
            (
                "-k", "k", "_StoreAction", 5, False, "int", None, None, None,
                "hits served per search (default %(default)s)",
            ),
            (
                "--tolerance", "tolerance", "_StoreAction", None, False, "_tolerance", None, None, None,
                "maxima closer than this agree (default 0.001); widen it for an embedder whose "
                "repeated calls differ",
            ),
            ("--json", "json", "_StoreTrueAction", False, False, None, 0, True, None, None),
        ],
        "groups": [],
    },
    "calibration list": {
        "help": None,
        "defaults": {},
        "actions": [],
        "groups": [],
    },
    "calibration show": {
        "help": None,
        "defaults": {},
        "actions": [
            (
                "<positional>", "calibration_id", "_StoreAction", None, True, None, None, None, None,
                None,
            ),
        ],
        "groups": [],
    },
    "calibration export": {
        "help": None,
        "defaults": {},
        "actions": [
            (
                "<positional>", "calibration_id", "_StoreAction", None, True, None, None, None, None,
                None,
            ),
            ("--output", "output", "_StoreAction", None, True, None, None, None, None, None),
        ],
        "groups": [],
    },
    "calibration import": {
        "help": (
            "store a calibration bundle after re-scoring YOUR labelled queries on its generation "
            "with --embedder (one embedding call per query); a legacy file is stored unbound"
        ),
        "defaults": {},
        "actions": [
            ("<positional>", "path", "_StoreAction", None, True, None, None, None, None, None),
            (
                "--labels", "labels_file", "_StoreAction", None, False, None, None, None, None,
                "your labelled query set (the one the bundle was fitted on, digest checked); "
                "required for a v2 bundle, whose own labels are not evidence",
            ),
        ],
        "groups": [],
    },
}


def test_the_calibration_parser_tree_is_unchanged() -> None:
    """The built tree matches the recorded parser contract. Red proof: red_proofs.toml#calibration-drift-reports-invalid-screen-delta."""
    built = _built_tree()
    assert list(built) == list(EXPECTED), "a calibration subcommand was added, dropped or reordered"
    for path, expected in EXPECTED.items():
        assert built[path] == expected, f"the parser for `recall {path}` changed"
