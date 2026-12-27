"""`recall forget-requests`: find a user's forget requests in a stored conversation, and decide them."""

from __future__ import annotations

import argparse
import getpass
import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from recall.backends import lite_route_refusal
from recall.cli_commands._shared import _lite_read_embedder, _make_embedder, _runtime_route
from recall.cli_commands.erasure import _check_lite_forget_target
from recall.cli_commands.search_cmd import _search_store
from recall.cli_commands.supersession_cmd import _open_store
from recall.control_plane import ControlPlane
from recall.forget_requests import (
    ENABLE_VARIABLE,
    ForgetRequestError,
    Outcome,
    ScanReport,
    confirm_request,
    dismiss_request,
    forget_requests_enabled,
    message_from_mapping,
    open_requests,
    review_request,
    scan_conversation,
)
from recall.lite import is_lite_dsn
from recall.memory_lifecycle_results import erasure_complete
from recall.trust import terminal_safe

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.store import PgVectorStore

COMMAND = "recall forget-requests"
_NOT_SENTENCES = "Erasing removes each whole memory for good, not only the sentence that was meant."
_REPORT = {
    "ask": "hides nothing: a person must choose",
    "unclear": "hides nothing: what to forget could not be read with certainty",
    "no_match": "hides nothing: no memory stored before it matches",
    "decided": "was already decided",
    "unavailable": "hides nothing: this memory has no certified trust cutoff; it was not recorded, so scan again once it has",
    "over_limit": "hides nothing: too many requests already wait for a person",
}


def _searchable(args: argparse.Namespace) -> tuple[AbstractContextManager[PgVectorStore], Embedder]:
    """The store the served route searches, and the embedder it is searched with."""
    route = _runtime_route(args)
    for refusal in (route.table_refusal(args.table, COMMAND), lite_route_refusal(args.dsn, route)):
        if refusal is not None:
            raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        _check_lite_forget_target(args.dsn, args.tenant, COMMAND)
    embedder = _make_embedder(_lite_read_embedder(args, "forget-requests"))
    return _search_store(args, route, embedder.dim), embedder


def _names(names: tuple[str, ...]) -> str:
    return "\n".join(f"    {terminal_safe(name)}" for name in names)


def _print_outcome(outcome: Outcome, *, recorded: bool) -> None:
    label = outcome.id if outcome.id and recorded else "request"
    if outcome.hidden and outcome.state != "decided":
        print(f"{label} {'hides' if recorded else 'would hide'} {len(outcome.hidden)} memories:\n{_names(outcome.hidden)}")
    else:
        print(f"{label} {_REPORT[outcome.state]}")
    if outcome.asked and outcome.state != "decided":
        print(f"  not touched, but may be meant:\n{_names(outcome.asked)}")


def _print_unread(report: ScanReport) -> None:
    for count, what in (
        (report.messages_unread, "messages"), (report.chars_unread, "characters of long messages"),
        (report.requests_unread, "requests"),
    ):
        if count:
            print(f"NOT READ, over the limit for one scan: {count} {what}")


def _cmd_scan(args: argparse.Namespace) -> None:
    if not forget_requests_enabled():
        raise SystemExit(f"{COMMAND}: off; set {ENABLE_VARIABLE}=1 to use it")
    try:
        raw = json.loads(Path(args.conversation).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{COMMAND}: cannot read {terminal_safe(args.conversation)}: {exc}") from exc
    if not isinstance(raw, list):
        raise SystemExit(f"{COMMAND}: the conversation must be a JSON list of messages")
    messages = [message_from_mapping(item) for item in raw]
    opened, embedder = _searchable(args)
    with opened as store:
        report = scan_conversation(store, embedder, messages, record=args.yes)
    for outcome in report.outcomes:
        _print_outcome(outcome, recorded=args.yes)
    _print_unread(report)
    print(f"{len(report.outcomes)} request(s) by the user in {len(messages)} message(s)")
    if report.outcomes and not args.yes:
        print("DRY RUN: nothing was hidden or recorded; re-run with --yes.")


def _cmd_list(args: argparse.Namespace) -> None:
    with _open_store(args, COMMAND) as store:
        waiting = open_requests(store)
    for request in waiting:
        print(
            f"{request.id}  {request.created_at}  {request.state}  hidden={len(request.hidden)}  "
            f"may be meant={len(request.asked)}  asked in {terminal_safe(request.source)!r}"
        )
    print(f"{len(waiting)} request(s) wait for a person" + (
        f"; see one with `{COMMAND} confirm <id>`" if waiting else ""
    ))


def _cmd_confirm(args: argparse.Namespace) -> None:
    opened, embedder = _searchable(args)
    with opened as store:
        if not args.yes:
            _print_review(store, args.request, embedder)
            return
        control_plane = ControlPlane(args.dsn) if _runtime_route(args).uses_generation else None
        result = confirm_request(
            store, args.request, sources=args.source or None, decided_by=getpass.getuser(),
            control_plane=control_plane, embedder=embedder,
        )
    print(result.message)
    if not erasure_complete(result.message):
        raise SystemExit(f"{COMMAND}: the request stays open; do what the message says, then run the same command again")


def _print_review(store: PgVectorStore, request_id: str, embedder: Embedder) -> None:
    review = review_request(store, request_id, embedder)
    print(f"The user wrote: {terminal_safe(review.message)!r}")
    for memory in review.memories:
        print(f"{'hidden' if memory.hidden else 'may be meant'}: {terminal_safe(memory.source)}")
        print(f"    {terminal_safe(memory.excerpt)!r}")
        if memory.unshown_chars > 0:
            print(f"    and {memory.unshown_chars} more characters, erased with it")
    if review.added is None:
        print("The words of the request could not be searched for again, so newer matches are not shown.")
    elif review.added:
        print(f"matches it does not cover:\n{_names(review.added)}")
    print(
        f"{_NOT_SENTENCES}\nDRY RUN: nothing was erased. --yes erases the hidden ones; name others with "
        f"--source. `{COMMAND} dismiss {request_id} --yes` shows them again."
    )


def _cmd_dismiss(args: argparse.Namespace) -> None:
    with _open_store(args, COMMAND) as store:
        if not args.yes:
            hidden = review_request(store, args.request).request.hidden
            print(f"DRY RUN: would close {args.request} and show {len(hidden)} memories again:\n{_names(hidden)}")
            return
        request = dismiss_request(store, args.request, decided_by=getpass.getuser())
    print(f"dismissed {request.id}: {len(request.hidden)} memories are served again unless another request hides them")


def _reported(command: Callable[[argparse.Namespace], None]) -> Callable[[argparse.Namespace], None]:
    def run(args: argparse.Namespace) -> None:
        from recall.memory_lifecycle import ErasurePreflightRefused

        try:
            command(args)
        except (ForgetRequestError, ErasurePreflightRefused) as exc:
            raise SystemExit(f"{COMMAND}: {terminal_safe(str(exc))}") from None

    return run


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "forget-requests",
        help="honour a user's request, inside a stored conversation, to forget something",
        description=(
            "When a user says in a conversation that something should be forgotten, hide the memories "
            "they mean until a person erases them or shows them again. Nothing is ever erased without "
            "`confirm --yes`."
        ),
    )
    actions = parser.add_subparsers(dest="forget_requests_command", required=True)
    scan = actions.add_parser(
        "scan", help="find the user's requests in one conversation and hide what they name",
        description=(
            f"Needs {ENABLE_VARIABLE}=1. The file is a JSON list of messages, oldest first, each with "
            "`role`, `text` and `source` (the memory it is stored as), and optionally `session` and an "
            "ISO `time`. Only a role of exactly `user` can make a request."
        ),
    )
    scan.add_argument("conversation", help="the JSON file")
    scan.set_defaults(_opens_db=True, func=_reported(_cmd_scan))
    listing = actions.add_parser("list", help="show the requests that wait for a person")
    listing.set_defaults(_opens_db=True, func=_reported(_cmd_list))
    confirm = actions.add_parser("confirm", help="show a request's memories, and with --yes erase them for good")
    confirm.add_argument("--source", action="append", help="erase this memory instead of the hidden ones; repeatable")
    confirm.set_defaults(_opens_db=True, func=_reported(_cmd_confirm))
    dismiss = actions.add_parser("dismiss", help="with --yes, close a request and show its memories again")
    dismiss.set_defaults(_opens_db=True, func=_reported(_cmd_dismiss))
    for action in (confirm, dismiss):
        action.add_argument("request", help="the id `list` shows")
    for action in (scan, confirm, dismiss):
        action.add_argument("--yes", action="store_true", help="do it, instead of a preview")
