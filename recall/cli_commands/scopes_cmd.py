from __future__ import annotations

from recall.cli_commands.policy import _refuse_under_source_policy

import argparse
import sys
from typing import cast
from recall.backends import lite_route_refusal, open_legacy_store
from recall.lite import LiteStore, is_lite_dsn, lite_dsn_path
from recall.store import PgVectorStore
from recall.trust import terminal_safe
from recall.cli_commands._shared import (
    _runtime_route,
)

def _register_scopes(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_scopes = sub.add_parser(
        "scopes",
        help="list the folders or facets you can filter a search by",
        description=(
            "Print what --folder and --facet can be given for this corpus, with the number of "
            "chunks and documents behind each. Cheap and changes no memory: no embedder, no "
            "query, no vectors (opening a lite file still sets its journal mode and records its "
            "identity, as every lite command does). Run it before guessing a scope, because a scope that does not exist "
            "returns an empty result and an empty result is also what a corpus with no answer "
            "returns."
        ),
    )
    p_scopes.set_defaults(_opens_db=True, func=_cmd_scopes)
    p_scopes.add_argument(
        "--dimension",
        choices=("folder", "facet"),
        default="folder",
        help="folder = where the file sits (from its `file` provenance); facet = the `type:` its "
        "frontmatter declares. Default: folder.",
    )

def _cmd_scopes(args: argparse.Namespace) -> None:
    # Inventory aggregates cannot currently apply source authorization. Refuse before reading
    # even Lite metadata: labels and counts can reveal sources that this caller cannot retrieve.
    _refuse_under_source_policy(
        "recall scopes", "scope inventory cannot enforce source authorization"
    )
    # Scope inventory reads only provenance and counts. It deliberately does not resolve an
    # embedder, because the command is documented as a cheap metadata listing and must work on a
    # minimal install without optional embedding packages. The sentinel dimension is unused here;
    # schema compatibility is checked by embedding commands that actually consume vectors.
    metadata_dimension = 1
    from recall.runtime_route import RouteConfigurationError

    try:
        # The same route `search` filters, so a folder listed here is one search can find; the
        # environment alone disagreed with it under RECALL_INDEX_MODE=generation in development.
        route = _runtime_route(args)
    except RouteConfigurationError as exc:
        raise SystemExit(f"recall scopes: {exc}") from exc
    if (refusal := route.table_refusal(args.table, "recall scopes")) is not None:
        raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        from recall.cli_commands._lite import lite_read_meta

        if (refusal := lite_route_refusal(args.dsn, route)) is not None:
            raise SystemExit(refusal)
        meta = lite_read_meta("recall scopes", args)
        if meta is None:
            # Listing must not create the file.
            _print_scopes(args.dimension, [], 0)
            return
        path = lite_dsn_path(args.dsn)
        if meta.get("tenant") != args.tenant:
            # As on PostgreSQL, a tenant with no rows lists nothing; a lite file holds one tenant.
            held = terminal_safe(meta.get("tenant"))
            print(f"{path} holds tenant {held!r}; pass --tenant {held} to list it", file=sys.stderr)
            _print_scopes(args.dimension, [], 0)
            return
        with open_legacy_store(args.dsn, dim=int(meta["dim"]), table=args.table, tenant=args.tenant) as store:
            rows, undeclared = cast("LiteStore", store).scope_summary(args.dimension)
        _print_scopes(args.dimension, rows, undeclared)
        return
    if route.uses_generation:
        from recall.generation_store import GenerationStore

        store_context: PgVectorStore = GenerationStore(
            args.dsn, metadata_dimension, tenant=args.tenant
        )
    else:
        store_context = PgVectorStore(
            args.dsn, dim=metadata_dimension, table=args.table, tenant=args.tenant
        )
    with store_context as store:
        rows = store.scope_inventory(args.dimension)
        undeclared = store.scope_undeclared_count(args.dimension)
    _print_scopes(args.dimension, rows, undeclared)

def _print_scopes(dimension: str, rows: list[tuple[str, int, int]], undeclared: int) -> None:
    label = "folder" if dimension == "folder" else "facet"
    if not rows:
        print(f"no {label} values in this corpus")
    else:
        # Values come from indexed metadata, so a file name or facet can carry terminal escapes:
        # printed as text, never interpreted. The root folder's value is the empty string, which
        # prints as nothing and reads as a rendering bug, so it is named.
        shown_rows = [(terminal_safe(value) if value else "(root)", chunks, documents) for value, chunks, documents in rows]
        # The header is a row too: values shorter than it would leave its columns misaligned.
        width = max(len(label), *(len(shown) for shown, _c, _d in shown_rows))
        print(f"{label:<{width}}  {'chunks':>7}  {'docs':>5}")
        for shown, chunks, documents in shown_rows:
            print(f"{shown:<{width}}  {chunks:>7}  {documents:>5}")
    if undeclared:
        # Stated as its own line, never as a row: "no facet" is not a facet, and a corpus indexed
        # before facets were read looks identical to one whose authors declare none. A large
        # number here beside an empty listing means the corpus needs rebuilding, not re-authoring.
        print(f"\n{undeclared} chunk(s) declare no {label} and no --{label} filter will match them")



def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_scopes(sub)
