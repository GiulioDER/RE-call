"""CLI registration and handlers for setup."""

from __future__ import annotations

import argparse
import sys

from recall.store import DEFAULT_TABLE, DEFAULT_TENANT
from recall.cli_commands._shared import _make_embedder

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_setup(sub)


def _register_setup(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Deliberately does NOT say "wizard": `recall wizard` is a different command, and `recall
    # --help` listed both describing themselves as the install wizard with no way to tell which.
    p_setup = sub.add_parser(
        "setup",
        help="configure recall interactively and write a local .env file",
        # The canonical install, and the one the README and the epilogue in `recall.cli` both send
        # people to, so it says what it will DO to the machine before it starts asking. It had no
        # description at all, which meant `recall setup --help` printed four lines and none of them
        # mentioned that it writes `.env`, touches the schema, or edits the Claude Code config.
        description=(
            "The guided install. Asks which embedder and reranker you need, "
            "prepares the database schema at that embedder's width, and offers to register the MCP "
            "server and session hooks with Claude Code. Without --lite it does not calibrate. "
            "Writes a local .env with the answers; every step that touches something outside "
            "this directory is asked for first. Run `recall doctor` afterwards "
            "to check the result. To build and promote a calibrated generation, use the separate "
            "`recall wizard` pipeline, interactively or from a saved JSON config."
        ),
    )
    p_setup.set_defaults(
        _opens_db=True,  # setup connects to prepare the schema and to seed or index memory
        func=_cmd_setup,
    )
    p_setup.add_argument(
        "--lite",
        action="store_true",
        help="no database server and no Docker: keep this project's memory in one SQLite file "
        "(.recall/memory.db), index the memory folder, calibrate it, and register the MCP server "
        "for this project. Asks nothing.",
    )
    p_setup.add_argument(
        "--memory",
        default=None,
        help="with --lite: the folder of notes to index (default: RECALL_INDEX_ROOT, else the "
        "current directory)",
    )
    p_setup.add_argument(
        "--store",
        default=None,
        help="with --lite: the SQLite file (default: .recall/memory.db in the current directory)",
    )
    p_setup.add_argument(
        "--no-register",
        action="store_true",
        help=(
            "with --lite: build and calibrate the store, and write no client configuration "
            "(Claude Code or Codex servers, hooks or skills)"
        ),
    )


def _refuse_ignored_setup_flags(args: argparse.Namespace) -> None:
    """Refuse a flag `recall setup` would accept and then not apply (#1402, #1403, #1404).

    `--tenant` is refused on the PostgreSQL path too, rather than threaded through: only the
    scaffolded memory and the Codex wiring took it, while the seed, the Claude Code server and its
    hooks used `default`, so the registered server could not see the memory setup had just written.
    """
    command = "recall setup --lite" if args.lite else "recall setup"

    def refuse(flag: str, why: str) -> None:
        raise SystemExit(f"`{command}` does not accept {flag}: {why}, so {flag} would be ignored.")

    if args.lite:
        if args.tenant != DEFAULT_TENANT:
            refuse("--tenant", f"a Lite store has one tenant, {DEFAULT_TENANT!r}")
        if args.table != DEFAULT_TABLE:
            refuse("--table", "a Lite store has one table; use --store <file> instead")
        # A typed sqlite:/// DSN names a Lite store, and Lite builds the one --store names, so it
        # would be ignored (CCA BUG-003). Typed only, since the flag defaults from the
        # environment; a PostgreSQL DSN is credentials Lite does not use, and is ignored on
        # purpose (tests/test_lite_setup_boundaries.py).
        from recall.backends import is_lite_dsn

        if getattr(args, "dsn_given", False) and is_lite_dsn(args.dsn):
            refuse("--serving-dsn", "Lite builds the store named by --store <file>; use that")
        return
    if getattr(args, "embedder_given", False):
        refuse("--embedder", "the interview asks which embedder to use")
    if args.tenant != DEFAULT_TENANT:
        refuse("--tenant", f"the seed, the Claude Code server and its hooks use {DEFAULT_TENANT!r}")
    for flag, given in (
        ("--memory", args.memory is not None),
        ("--store", args.store is not None),
        ("--no-register", args.no_register),
    ):
        if given:
            raise SystemExit(f"`recall setup` takes {flag} only with --lite; without it "
                             f"{flag} would be ignored.")


def _cmd_setup(args: argparse.Namespace) -> None:
    _refuse_ignored_setup_flags(args)
    if args.lite:
        _setup_lite(args)
        return
    from recall.setup import run_setup_wizard

    # Pass the caller's table through: the wizard checks the chosen embedder's width against
    # it, and checking a different table than the one in use is worse than not checking.
    run_setup_wizard(
        dsn=args.dsn,
        migration_dsn=args.migration_dsn,
        table=args.table,
    )


def _setup_lite(args: argparse.Namespace) -> None:
    """`recall setup --lite`: see `recall.lite.setup`."""
    import os
    from pathlib import Path

    from recall.lite import LiteWriterBusy
    from recall.lite.setup import run_lite_setup
    from recall.lite.writer_lock import queued_notice

    project_root = Path.cwd()
    memory = Path(args.memory or os.environ.get("RECALL_INDEX_ROOT") or project_root)
    if not (args.memory or os.environ.get("RECALL_INDEX_ROOT")):
        # The folder was defaulted to wherever the terminal happened to open, which on Windows is
        # the home folder: setup would embed the whole profile, with no budget, as the memo store.
        resolved = memory.resolve()
        if resolved == Path.home().resolve() or resolved == Path(resolved.anchor):
            raise SystemExit(
                f"recall setup --lite would index all of {resolved}. Run it inside a project, "
                "or pass --memory <folder of notes>."
            )
        from recall.index_budget import budget_from_env
        from recall.lite.refresh import over_budget, snapshot

        try:
            refusal = over_budget(snapshot([resolved]), budget_from_env(os.environ))
        except ValueError as exc:
            raise SystemExit(f"recall setup --lite: {exc}") from exc
        if refusal is not None:
            print(
                f"warning: {refusal.removesuffix(' Nothing was indexed.')} Setup indexes it "
                "anyway, because you ran it; pass --memory <folder of notes> to index less.",
                file=sys.stderr,
            )
    try:
        embedder = _make_embedder(args.embedder)
    except SystemExit as exc:
        # `_make_embedder` already turns every failure into its one-line diagnostic, which names
        # one extra. The lite path also registers an MCP server, so it names both.
        raise SystemExit(
            f"recall setup --lite: the embedder {args.embedder!r} is not usable here.\n{exc.code}\n"
            'The local default needs: pip install "recall-rag[fastembed,mcp]"'
        ) from exc
    try:
        report = run_lite_setup(
            project_root=project_root,
            memory=memory,
            embedder=embedder,
            embedder_name=args.embedder,
            store_path=Path(args.store) if args.store else None,
            register=not args.no_register,
            on_queued=queued_notice("recall setup --lite"),
        )
    except NotADirectoryError as exc:
        raise SystemExit(f"recall setup --lite: {exc}; pass --memory <folder of notes>") from exc
    except LiteWriterBusy as exc:
        # Another client (a running MCP server indexing, say) holds the store; the message names
        # it and says to retry, which is advice, not a traceback.
        raise SystemExit(f"recall setup --lite: {exc}") from exc
    except ValueError as exc:
        raise SystemExit(f"recall setup --lite: {exc}") from exc
    print(report.render())
    print()
    if report.registration is not None and report.registration.recorded:
        print("Restart Claude Code in this project to load the server.")
    if report.followup_env:
        print("Use the configured commands above to check the store and open its dashboard.")
    else:
        print("Set this store's DSN and model settings before running recall doctor or recall dashboard.")


