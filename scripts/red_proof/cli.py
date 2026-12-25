"""Command line for the red proof ledger: `check`, `run`, `shards`, `discover` and `prose-ratchet`.

Exit codes: 0 when every selected row is killed (or broken on base, under `run --changed`); 1 when
any row survived, was inconclusive or stale, or `discover` found no failing node; 2 when the ledger
cannot be loaded or is invalid, or the prose ratchet is over its baseline; 3 on a restore failure.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from scripts.red_proof.base import recheck_on_base
from scripts.red_proof.classify import MESSAGE_PREFIXES, RESULT_TAGS, Status
from scripts.red_proof.prose import BASELINE, check_ratchet, prose_counts, update_baseline, write_baseline
from scripts.red_proof.rows import LedgerError, Row, citation_problems, load_ledger, order_problems, validate
from scripts.red_proof.run import (
    CHILD_ENV, OUTPUT_TAIL_CHARS, RestoreError, RowResult, mutated, run_nodes, run_rows,
)
from scripts.red_proof.select import select_rows
from scripts.red_proof.shard import parse_shard, shard_count, shard_rows

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "tests/red_proofs.toml"
PASSING = (Status.KILLED, Status.BROKEN_ON_BASE)


def _load(ledger: Path) -> list[Row] | None:
    try:
        return load_ledger(ledger)
    except LedgerError as error:
        problems = error.problems
    except (OSError, tomllib.TOMLDecodeError) as error:
        problems = [f"{ledger}: {error}"]
    for problem in problems:
        print(problem)
    return None


def _collect(rows: list[Row], root: Path) -> int:
    nodes = list(dict.fromkeys(test for row in rows for test in row.tests))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", *nodes],
        cwd=root, env={**os.environ, **CHILD_ENV}, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    if done.returncode != 0:
        print(done.stdout[-OUTPUT_TAIL_CHARS:] + done.stderr[-OUTPUT_TAIL_CHARS:])
        return 2
    collected = {line.strip() for line in done.stdout.splitlines() if "::" in line}
    problems = [
        f"{row.id}: {test} collects only as parametrized nodes, and the JUnit report holds only"
        f" those; fix: list the ones the mutation fails, from: {', '.join(expanded)}"
        for row in rows
        for test in row.tests
        if test not in collected
        and (expanded := sorted(node for node in collected if node.startswith(test + "[")))
    ]
    for problem in problems:
        print(problem)
    if problems:
        return 2
    print(f"collected every one of {len(nodes)} nodes")
    return 0


def _valid_rows(ledger: Path, root: Path) -> list[Row] | None:
    rows = _load(ledger)
    if rows is None:
        return None
    problems = validate(rows, root) + order_problems(rows) + citation_problems(rows, root)
    for problem in problems:
        print(problem)
    return None if problems else rows


def _check(args: argparse.Namespace) -> int:
    rows = _valid_rows(args.ledger or args.root / LEDGER, args.root)
    if rows is None:
        return 2
    print(f"{len(rows)} rows valid")
    return _collect(rows, args.root) if args.collect else 0


def _json_row(result: RowResult) -> dict[str, object]:
    row: dict[str, object] = {
        "row_id": result.row_id,
        "status": result.status.value,
        "reason": result.reason,
        "seconds": round(result.seconds, 3),
    }
    if result.status not in PASSING:
        row["output_tail"] = result.output_tail
    return row


def _report(results: list[RowResult], args: argparse.Namespace) -> None:
    report = json.dumps([_json_row(result) for result in results], indent=1)
    if args.json_file is not None:
        args.json_file.write_text(report + "\n", encoding="utf-8", newline="\n")
    if args.json:
        print(report)
        return
    for result in results:
        print(f"{result.status.value:<15} {result.row_id} ({result.seconds:.1f} s): {result.reason}")
        if result.status not in PASSING and result.output_tail:
            print(result.output_tail)
    counts = Counter(result.status for result in results)
    tally = " ".join(f"{status.name.lower()}={counts[status]}" for status in Status)
    print(f"summary: total={len(results)} {tally}")


def _selection(args: argparse.Namespace, rows: list[Row], ledger: Path) -> list[Row] | None:
    if args.all:
        return rows
    if args.changed is not None:
        selected, reason = select_rows(rows, args.changed, args.root, ledger)
        print(f"selected {len(selected)} of {len(rows)} rows: {reason}", file=sys.stderr)
        return selected
    by_id = {row.id: row for row in rows}
    unknown = [row_id for row_id in args.id if row_id not in by_id]
    for row_id in unknown:
        print(f"{row_id}: no such row in {ledger}")
    return None if unknown else [by_id[row_id] for row_id in args.id]


def _run(args: argparse.Namespace) -> int:
    ledger = args.ledger or args.root / LEDGER
    rows = _load(ledger)
    if rows is None:
        return 2
    selected = _selection(args, rows, ledger)
    if selected is None:
        return 2
    if args.shard is not None:
        selected = shard_rows(selected, *args.shard)
        print(f"shard {args.shard[0]}/{args.shard[1]}: {len(selected)} rows", file=sys.stderr)
    results: list[RowResult] = []
    try:
        results = run_rows(selected, args.root)
        if args.changed is not None:
            failed = [result for result in results if result.status is not Status.KILLED]
            rechecked = recheck_on_base(failed, selected, args.changed, args.root, ledger)
            by_id = {result.row_id: result for result in rechecked}
            results = [by_id.get(result.row_id, result) for result in results]
    except RestoreError as error:
        _report(results or error.results, args)
        print(f"restore failure: {error}", file=sys.stderr)
        return 3
    _report(results, args)
    return 0 if all(result.status in PASSING for result in results) else 1


def _shards(args: argparse.Namespace) -> int:
    ledger = args.ledger or args.root / LEDGER
    rows = _load(ledger)
    if rows is None:
        return 2
    selected = _selection(args, rows, ledger)
    if selected is None:
        return 2
    print(json.dumps(list(range(1, shard_count(len(selected)) + 1))))
    return 0


def _shard_argument(text: str) -> tuple[int, int]:
    try:
        return parse_shard(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _node_id(classname: str, name: str, modules: dict[str, str]) -> str:
    for module in sorted(modules, key=len, reverse=True):
        if classname == module or classname.startswith(module + "."):
            classes = classname[len(module) + 1 :].split(".") if classname != module else []
            return "::".join([modules[module], *classes, name])
    return f"{classname}::{name}"


def junit_results(junit_xml: str, files: list[str]) -> list[tuple[str, str, str, str]]:
    """(node ID, outcome, message, JUnit time) per testcase; an error or skip outranks a failure."""
    modules = {file.removesuffix(".py").replace("/", "."): file for file in files}
    results: list[tuple[str, str, str, str]] = []
    for case in ET.fromstring(junit_xml).iter("testcase"):  # noqa: S314 (XML is pytest's own output and defusedxml is not stdlib)
        found = {child.tag: child.get("message", "") for child in case if child.tag in RESULT_TAGS}
        outcome = next((tag for tag in ("error", "skipped", "failure") if tag in found), "passed")
        node = _node_id(case.get("classname", ""), case.get("name", ""), modules)
        results.append((node, outcome, found.get(outcome, ""), case.get("time", "")))
    return results


def _failure_kind(message: str) -> str | None:
    for kind in ("did-not-raise", "assertion"):
        if message.startswith(MESSAGE_PREFIXES[kind]):
            return kind
    return None


def _discover(args: argparse.Namespace) -> int:
    ledger = args.ledger or args.root / LEDGER
    rows = _valid_rows(ledger, args.root)
    if rows is None:
        return 2
    row = next((row for row in rows if row.id == args.id), None)
    if row is None:
        print(f"{args.id}: no such row in {ledger}")
        return 2
    files = list(dict.fromkeys(test.split("::", 1)[0] for test in row.tests))
    baseline, output, timed_out = run_nodes(args.root, tuple(files), row.timeout_seconds)
    if timed_out or baseline is None:
        print(f"{row.id}: the baseline run timed out or wrote no JUnit XML")
        print(output[-OUTPUT_TAIL_CHARS:])
        return 1
    passed: set[str] = set()
    for node, outcome, _, _ in junit_results(baseline, files):
        if outcome == "passed":
            passed.add(node)
        else:
            print(f"red at baseline: {node} ({outcome})", file=sys.stderr)
    try:
        with mutated(args.root / row.target, row.find.encode("utf-8"), row.replace.encode("utf-8")):
            junit, output, timed_out = run_nodes(args.root, tuple(files), row.timeout_seconds)
    except RestoreError as error:
        print(f"restore failure: {error}", file=sys.stderr)
        return 3
    if timed_out or junit is None:
        print(f"{row.id}: the mutated run timed out or wrote no JUnit XML")
        print(output[-OUTPUT_TAIL_CHARS:])
        return 1
    under_mutation = junit_results(junit, files)
    found = [
        (node, kind, seconds)
        for node, outcome, message, seconds in under_mutation
        if outcome == "failure" and node in passed and (kind := _failure_kind(message)) is not None
    ]
    for node, kind, seconds in found:
        print(f"{node}\t{kind}\t{seconds}")
    kinds = sorted({kind for _, kind, _ in found})
    if len(kinds) > 1:
        print(f"{row.id}: mixed kinds {' and '.join(kinds)}; split the row by kind", file=sys.stderr)
    killed = {node for node, _, _ in found}
    for node, outcome, message, _ in under_mutation:
        if node not in passed or node in killed:
            continue
        if outcome == "passed":
            print(f"passed under mutation: {node}", file=sys.stderr)
            continue
        first_line = (message.splitlines() or [""])[0].replace("\t", " ")[:200]
        print(f"other: {node}\t{outcome}\t{first_line}", file=sys.stderr)
    if not found:
        print(f"{row.id}: no node failed with an assertion or did-not-raise under the mutation")
    return 0 if found else 1


def _prose_ratchet(args: argparse.Namespace) -> int:
    path = args.root / BASELINE
    baseline = json.loads(path.read_text(encoding="utf-8"))
    counts = prose_counts(args.root)
    if args.update:
        baseline = update_baseline(counts, baseline)
        write_baseline(path, baseline)
    problems = check_ratchet(counts, baseline)
    for problem in problems:
        print(problem)
    if problems:
        return 2
    print(f"prose ratchet holds: {sum(counts.values())} lines in {len(counts)} files")
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this one)")
    common.add_argument("--ledger", type=Path, help=f"ledger file (default: ROOT/{LEDGER})")
    parser = argparse.ArgumentParser(prog="red_proof_ledger.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", parents=[common], help="load and validate the ledger")
    check.add_argument("--collect", action="store_true", help="also collect every node")
    check.set_defaults(handler=_check)
    select = argparse.ArgumentParser(add_help=False)
    which = select.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true")
    which.add_argument("--changed", metavar="BASE", help="rows a change against BASE touches")
    which.add_argument("--id", action="append", metavar="ID")
    run = commands.add_parser("run", parents=[common, select], help="mutate and run rows")
    run.add_argument(
        "--shard", type=_shard_argument, metavar="K/N", help="run only shard K of N of the selection"
    )
    run.add_argument("--json", action="store_true", help="print a JSON report instead of lines")
    run.add_argument(
        "--json-file", type=Path, metavar="PATH", help="also write the JSON report to PATH"
    )
    run.set_defaults(handler=_run)
    shards = commands.add_parser(
        "shards", parents=[common, select], help="print the shard numbers the selection needs, as JSON"
    )
    shards.set_defaults(handler=_shards)
    discover = commands.add_parser(
        "discover", parents=[common], help=f"print the nodes a row's mutation fails (default ledger {LEDGER})"
    )
    discover.add_argument("--id", required=True, metavar="ID")
    discover.set_defaults(handler=_discover)
    ratchet = commands.add_parser("prose-ratchet", parents=[common], help="the docstring ratchet")
    ratchet.add_argument("--update", action="store_true", help="write the lowered baseline")
    ratchet.set_defaults(handler=_prose_ratchet)
    return parser


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    return args.handler(args)
