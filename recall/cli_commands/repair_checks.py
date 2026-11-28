"""Prepare a selector and relay observed repair checks through a local JSON interface."""

from __future__ import annotations

import argparse
import json
from typing import TypeVar

from pydantic import TypeAdapter

from recall.cli_commands._input import read_input_bytes
from recall.repair_checks import (
    MAX_INPUT_BYTES,
    OBSERVATIONS,
    REQUEST,
    SELECTION,
    RepairChecksError,
    feedback_payload,
    parse_document,
    prompt_payload,
    resolve_checks,
)

_T = TypeVar("_T")


def _read_json(spec: str, label: str, adapter: TypeAdapter[_T]) -> _T:
    try:
        raw = read_input_bytes(spec, MAX_INPUT_BYTES)
    except OSError as exc:
        raise SystemExit(f"recall repair-checks: could not read {label}") from exc
    try:
        return parse_document(raw, label, adapter)
    except RepairChecksError as exc:
        raise SystemExit(f"recall repair-checks: {exc}") from exc


def _run(args: argparse.Namespace) -> None:
    paths = [args.request, getattr(args, "selection", None), getattr(args, "observations", None)]
    if paths.count("-") > 1:
        raise SystemExit("recall repair-checks: read only one input from stdin")
    request = _read_json(args.request, "request", REQUEST)
    if args.phase == "prompt":
        print(json.dumps(prompt_payload(request)))
        return

    selection = _read_json(args.selection, "selection", SELECTION)
    try:
        checks = resolve_checks(request, selection)
        if args.phase == "resolve":
            print(json.dumps({"checks": [check.model_dump() for check in checks]}))
            return
        observations = _read_json(args.observations, "observations", OBSERVATIONS)
        print(json.dumps(feedback_payload(checks, observations)))
    except RepairChecksError as exc:
        raise SystemExit(f"recall repair-checks: {exc}") from exc


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    command = sub.add_parser(
        "repair-checks",
        help="select and report checks for a repair retry",
        description=(
            "Build a selector prompt for a fixed menu after a failed repair. Validate the selection "
            "before running checks and turn their observed results into feedback for the retry."
        ),
    )
    phases = command.add_subparsers(dest="phase", required=True)
    for name, help_text in (
        ("prompt", "build the check selection prompt and response schema"),
        ("resolve", "validate the selection and list the chosen checks"),
        ("feedback", "build retry feedback from the observed check results"),
    ):
        phase = phases.add_parser(name, help=help_text)
        phase.add_argument("request", help="UTF-8 JSON request path, or - for stdin")
        if name != "prompt":
            phase.add_argument("selection", help="UTF-8 JSON selection path, or - for stdin")
        if name == "feedback":
            phase.add_argument("observations", help="UTF-8 JSON observations path, or - for stdin")
        phase.set_defaults(func=_run, _opens_db=False)
