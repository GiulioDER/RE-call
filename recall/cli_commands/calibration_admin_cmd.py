"""Administrative calibration artifact commands."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationRepository
    from recall.embeddings import Embedder


def register_admin(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register list, show, and export in their established order."""
    commands.add_parser("list")
    show = commands.add_parser("show")
    show.add_argument("calibration_id")
    export = commands.add_parser("export")
    export.add_argument("calibration_id")
    export.add_argument("--output", required=True)


def register_import(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register import after the administrative subcommands."""
    parser = commands.add_parser(
        "import",
        help="store a calibration bundle after re-scoring YOUR labelled queries on its generation "
        "with --embedder (one embedding call per query); a legacy file is stored unbound",
    )
    parser.add_argument("path")
    parser.add_argument(
        "--labels",
        dest="labels_file",
        default=None,
        help="your labelled query set (the one the bundle was fitted on, digest checked); "
        "required for a v2 bundle, whose own labels are not evidence",
    )


def cmd_admin(args: argparse.Namespace) -> None:
    """Run list, show, or export against the selected calibration store."""
    from recall.calibration_admin import open_calibration_admin
    from recall.calibration_v2 import CalibrationError

    route = getattr(args, "_runtime_route", None)
    try:
        with open_calibration_admin(
            args.dsn, args.tenant, table=getattr(args, "table", None), route=route
        ) as admin:
            if args.calibration_cmd == "list":
                listing = admin.list_records()
                print(json.dumps(listing.records, indent=2, default=str))
                for problem in listing.problems:
                    print(problem, file=sys.stderr)
            elif args.calibration_cmd == "show":
                print(json.dumps(admin.show_record(args.calibration_id), indent=2, default=str))
            else:
                try:
                    exported = admin.export(args.calibration_id, args.output)
                except OSError as exc:
                    raise SystemExit(f"cannot export calibration to {args.output!r}: {exc}") from exc
                print(exported.path)
                if exported.note:
                    print(exported.note)
    except CalibrationError as exc:
        raise SystemExit(str(exc)) from exc


def cmd_import(
    args: argparse.Namespace,
    repository: CalibrationRepository,
    *,
    make_embedder: Callable[[str], Embedder],
) -> None:
    """Store a bundle only after the supplied labels re-score against it."""
    from recall.calibration_v2 import load_query_set

    labels = load_query_set(args.labels_file)[0] if args.labels_file else None
    print(
        repository.import_bundle(
            args.path,
            labels=labels,
            make_embedder=lambda: make_embedder(args.embedder),
        )
    )
