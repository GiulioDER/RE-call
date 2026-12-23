"""`recall supersession`: the person's side of the hold on agent-written `supersedes:` declarations."""

from __future__ import annotations

import argparse
import getpass
from collections.abc import Sequence

from recall.backends import lite_route_refusal, open_legacy_store, write_session
from recall.cli_commands._shared import _runtime_route
from recall.cli_commands.erasure import _check_lite_forget_target
from recall.cli_commands.policy import _refuse_under_source_policy
from recall.lite import is_lite_dsn
from recall.store import PgVectorStore
from recall.supersession_hold import HeldSupersession, SupersessionNotHeld, claims_named
from recall.trust import terminal_safe


def _open_store(args: argparse.Namespace) -> PgVectorStore:
    """The store the served route reads. No embedder is loaded: nothing here reads a vector, so
    PostgreSQL gets a sentinel width and a lite file its own."""
    from recall.generation_store import GenerationStore
    from recall.runtime_route import RouteConfigurationError

    command = "recall supersession"
    _refuse_under_source_policy(command, "the listing cannot enforce source authorization")
    try:
        route = _runtime_route(args)
    except RouteConfigurationError as exc:
        raise SystemExit(f"{command}: {exc}") from exc
    if (refusal := route.table_refusal(args.table, command)) is not None:
        raise SystemExit(refusal)
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        width = int(_check_lite_forget_target(args.dsn, args.tenant, command)["dim"])
        return open_legacy_store(args.dsn, dim=width, table=args.table, tenant=args.tenant)
    if route.uses_generation:
        return GenerationStore(args.dsn, 1, tenant=args.tenant)
    return open_legacy_store(args.dsn, dim=1, table=args.table, tenant=args.tenant)


def _line(claim: HeldSupersession) -> str:
    return (
        f"{terminal_safe(claim.file)} claims to replace {terminal_safe(', '.join(claim.targets))}"
        f"  source={terminal_safe(claim.source)!r}"
    )


def _selected(claims: Sequence[HeldSupersession], names: Sequence[str]) -> list[HeldSupersession]:
    chosen: list[HeldSupersession] = []
    for name in names:
        found = claims_named(claims, name)
        if not found:
            raise SystemExit(f"supersession: {name!r} holds no declaration that waits; nothing approved")
        if len({claim.source for claim in found}) > 1:
            raise SystemExit(
                f"supersession: {name!r} names several sources; nothing approved. Name one of: "
                + ", ".join(terminal_safe(claim.source) for claim in found)
            )
        chosen += [claim for claim in found if claim not in chosen]
    return chosen


def _cmd_list(args: argparse.Namespace) -> None:
    with _open_store(args) as store:
        claims = store.held_supersessions()
    for claim in claims:
        print(_line(claim))
    print(f"{len(claims)} declaration(s) wait for approval" + (
        "; approve one with `recall supersession approve <source>`" if claims else ""
    ))


def _cmd_approve(args: argparse.Namespace) -> None:
    if bool(args.sources) == args.all:
        raise SystemExit("supersession: name the source(s) to approve, or pass --all")
    with _open_store(args) as store, write_session(store, "approve"):
        claims = store.held_supersessions()
        for claim in claims if args.all else _selected(claims, args.sources):
            try:
                store.approve_supersession(claim, approved_by=getpass.getuser())
            except SupersessionNotHeld as exc:
                raise SystemExit(f"supersession: {terminal_safe(str(exc))}") from None
            print(f"approved: {_line(claim)}")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "supersession",
        help="list and approve the supersedes declarations agents wrote through MCP tools",
        description=(
            "A `supersedes:` declaration that arrives through the MCP tools `recall_ingest` or "
            "`recall_index` is stored and has no effect until a person approves it here, or in the "
            "dialog `recall_approve_supersession` opens. Until then both memories are served."
        ),
    )
    actions = parser.add_subparsers(dest="supersession_command", required=True)
    listing = actions.add_parser("list", help="the declarations that wait, and what each would replace")
    listing.set_defaults(_opens_db=True, func=_cmd_list)
    approve = actions.add_parser(
        "approve",
        help="put declarations into effect",
        description="Put the named sources' declarations into effect. To undo one, `recall withdraw` the source.",
    )
    approve.set_defaults(_opens_db=True, func=_cmd_approve)
    approve.add_argument("sources", nargs="*", help="the source or file name `list` shows")
    approve.add_argument(
        "--all", action="store_true",
        help="approve every declaration that waits, such as after first indexing your own folder with recall_index",
    )
