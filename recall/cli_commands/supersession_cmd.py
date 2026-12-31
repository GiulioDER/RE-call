"""`recall supersession`: the person's side of the hold on agent-written `supersedes:` declarations."""

from __future__ import annotations

import argparse
import getpass
import sys
from collections.abc import Sequence

from recall.backends import lite_route_refusal, open_legacy_store, write_session
from recall.cli_commands._shared import _runtime_route
from recall.cli_commands.erasure import _check_lite_forget_target
from recall.index_lock import ConcurrentIndex
from recall.lite import is_lite_dsn
from recall.memory_inspection import reviewable_supersessions
from recall.security_policy import (
    AccessContext, SourceSecurityPolicy, access_context_from_environment, load_source_policy,
)
from recall.store import PgVectorStore
from recall.supersession_hold import HeldSupersession, SupersessionNotHeld, claims_named
from recall.trust import terminal_safe


def _open_store(args: argparse.Namespace) -> PgVectorStore:
    """The store the served route reads. No embedder is loaded: nothing here reads a vector, so
    PostgreSQL gets a sentinel width and a lite file its own."""
    from recall.generation_store import GenerationStore
    from recall.runtime_route import RouteConfigurationError

    command = "recall supersession"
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


def _source_policy(tenant: str) -> tuple[SourceSecurityPolicy | None, AccessContext | None]:
    """The configured source policy, and the operator it judges as `recall search` does."""
    try:
        policy = load_source_policy()
        return policy, None if policy is None else access_context_from_environment(tenant)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            "recall supersession: cannot load the source policy, or RECALL_CLEARANCE or "
            f"RECALL_EGRESS_ALLOWED is invalid ({type(exc).__name__})"
        ) from exc


def _line(claim: HeldSupersession) -> str:
    return (
        f"{terminal_safe(claim.file)} claims to replace {terminal_safe(', '.join(claim.targets))}"
        f"  source={terminal_safe(claim.source)!r}  revision={terminal_safe(claim.revision or '<unavailable>')}"
    )


def _selected(claims: Sequence[HeldSupersession], names: Sequence[str], note: str) -> list[HeldSupersession]:
    chosen: list[HeldSupersession] = []
    for name in names:
        found = claims_named(claims, name)
        if not found:
            raise SystemExit(f"supersession: {name!r} holds no declaration that waits; nothing approved{note}")
        if len({claim.source for claim in found}) > 1:
            raise SystemExit(
                f"supersession: {name!r} names several sources; nothing approved. Name one of: "
                + ", ".join(terminal_safe(claim.source) for claim in found)
            )
        chosen += [claim for claim in found if claim not in chosen]
    return chosen


def _cmd_list(args: argparse.Namespace) -> None:
    policy, context = _source_policy(args.tenant)
    with _open_store(args) as store:
        claims = reviewable_supersessions(store, security_policy=policy, access_context=context)
    for claim in claims:
        print(_line(claim))
    print(f"{len(claims)} declaration(s) wait for approval" + (
        "; approve one with `recall supersession approve <source> --revision <revision>`" if claims else ""
    ))
    if policy is not None:
        print(
            "A source policy is configured: this lists only the declarations this operator may read "
            "(RECALL_PRINCIPAL, RECALL_CLEARANCE, and RECALL_EGRESS_ALLOWED=1 for a rule that sets "
            "allow_egress), indexed under the current policy, whose targets are "
            "indexed and readable too. A reference without the target's own folder is listed only for an "
            "operator the policy lets read every source its rules name. Otherwise, if the target is in a folder, "
            "write the reference with it and index the note again through recall_index or recall_ingest"
        )


def _confirm_review(claims: Sequence[HeldSupersession]) -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit(
            "supersession: approval requires interactive review or one source with the full --revision from list"
        )
    for claim in claims:
        print(_line(claim))
    try:
        answer = input("Approve these declarations? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        raise SystemExit("supersession: approval cancelled")


def _cmd_approve(args: argparse.Namespace) -> None:
    if bool(args.sources) == args.all:
        raise SystemExit("supersession: name the source(s) to approve, or pass --all")
    if args.revision is not None and len(args.sources) != 1:
        raise SystemExit("supersession: --revision requires exactly one source")
    policy, context = _source_policy(args.tenant)
    note = "" if policy is None else (
        "\nA source policy is configured, so only declarations this operator may decide on are considered; "
        "`recall supersession list` names the settings."
    )
    with _open_store(args) as store:
        claims = reviewable_supersessions(store, security_policy=policy, access_context=context)
        chosen = tuple(claims if args.all else _selected(claims, args.sources, note))
        if args.revision is not None:
            chosen = tuple(claim for claim in chosen if claim.revision == args.revision)
            if not chosen:
                raise SystemExit(f"supersession: that revision does not wait for this source; run list again{note}")
        if not chosen:
            print(f"No supersession declarations wait for approval.{note}")
            return
        if any(not claim.revision for claim in chosen):
            raise SystemExit("supersession: a selected declaration has no revision; reindex its source")
        if args.revision is None:
            _confirm_review(chosen)
        with write_session(store, "approve"):
            for claim in chosen:
                try:
                    store.approve_supersession(claim, approved_by=getpass.getuser())
                except SupersessionNotHeld as exc:
                    raise SystemExit(f"supersession: {terminal_safe(str(exc))}") from None
                except ConcurrentIndex as exc:
                    holder = terminal_safe(str(exc).partition("\n")[0])
                    raise SystemExit(
                        f"supersession: {terminal_safe(claim.source)} was not approved, nor any declaration "
                        f"after it: {holder} Retry once that run ends. Any approval printed above stands."
                    ) from None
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
    listing = actions.add_parser("list", help="show the held declarations and their full revisions")
    listing.set_defaults(_opens_db=True, func=_cmd_list)
    approve = actions.add_parser(
        "approve",
        help="put declarations into effect",
        description="Put the named sources' declarations into effect. To undo one, `recall withdraw` the source.",
    )
    approve.set_defaults(_opens_db=True, func=_cmd_approve)
    approve.add_argument("sources", nargs="*", help="the source or file name `list` shows")
    approve.add_argument("--revision", help="the full revision shown by `list` for one source")
    approve.add_argument(
        "--all", action="store_true",
        help="review and approve all waiting declarations in a terminal",
    )
