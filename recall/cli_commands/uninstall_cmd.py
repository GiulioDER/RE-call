"""CLI registration and handler for uninstall."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_uninstall(sub)


def _register_uninstall(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_uninstall = sub.add_parser(
        "uninstall",
        help="remove an install's containers, stack files and MCP registrations. Never removes the "
        "folders it was indexing.",
        description=(
            "Remove an install's client registrations and any wizard-managed stack. "
            "Pass --data-root to identify the install. Corpus folders and existing databases "
            "are kept."
        ),
    )
    p_uninstall.set_defaults(func=_cmd_uninstall)
    p_uninstall.add_argument(
        "--data-root",
        required=True,
        help="the managed data folder, or the folder containing wizard.json for an existing database.",
    )
    p_uninstall.add_argument(
        "--purge-data",
        action="store_true",
        help="also remove the database volume holding the built indexes. Off by default: they are "
        "reproducible by re-indexing and expensive to rebuild.",
    )
    p_uninstall.add_argument(
        "--yes",
        action="store_true",
        help="skip the confirmation. Without it the plan is printed and you are asked.",
    )
    p_uninstall.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be removed and stop.",
    )


def _cmd_uninstall(args: argparse.Namespace) -> None:
    from recall.wizard.uninstall import UninstallRefusal, execute, plan_uninstall

    try:
        plan = plan_uninstall(
            data_root=Path(args.data_root).expanduser(), purge_data=args.purge_data
        )
    except UninstallRefusal as exc:
        raise SystemExit(str(exc)) from exc
    print(plan.render())
    if args.dry_run:
        return
    if not args.yes:
        # ⚠️ Asked AFTER the plan is printed, never before. A confirmation offered ahead of the
        # list is a confirmation of nothing, and this removes containers and rewrites the MCP
        # client's config.
        if not sys.stdin.isatty():
            raise SystemExit(
                "\nrefusing to uninstall without confirmation, and this session has no "
                "terminal to ask in. Re-run with --yes if you meant it, or --dry-run to see "
                "the plan without acting on it."
            )
        answer = input("\nProceed? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            raise SystemExit("cancelled; nothing was removed")
    try:
        uninstall_report = execute(plan, purge_data=args.purge_data)
    except (UninstallRefusal, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(uninstall_report.render())
    if uninstall_report.failed:
        raise SystemExit(1)


