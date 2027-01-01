"""`recall schema`: inspect or apply versioned database migrations."""

from __future__ import annotations

import argparse

from recall.schema_target import schema_cli_dsn as schema_cli_dsn
from recall.cli_commands._shared import _make_embedder


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_schema = sub.add_parser("schema", help="inspect or apply versioned database migrations")

    p_schema.set_defaults(_opens_db=True, func=_cmd_schema)
    p_schema.add_argument(
        "--dim",
        type=int,
        default=None,
        help="embedding dimension (default: infer from --embedder)",
    )
    schema_sub = p_schema.add_subparsers(dest="schema_cmd", required=True)
    schema_sub.add_parser("status", help="show installed and required schema versions")
    schema_sub.add_parser("plan", help="show pending migrations without changing the database")
    schema_sub.add_parser("apply", help="apply pending migrations with the migration role")
    schema_sub.add_parser(
        "compact",
        help="rewrite the chunk and fact tables into new files with the migration role, so "
        "erased bytes leave them (PostgreSQL 19 or later; run nightly after generation gc)",
    )
    p_schema_grants = schema_sub.add_parser(
        "grants",
        help="print the GRANT statements a serving role needs (prints SQL, runs none)",
    )
    p_schema_grants.add_argument("--role", required=True, help="the serving role name")
    p_schema_grants.add_argument(
        "--enterprise",
        action="store_true",
        help="also grant the enterprise control-plane tables and their sequence",
    )
    p_schema_grants.add_argument(
        "--team-decisions", action="store_true", help="print extra grants for the team decision server",
    )
    p_schema_grants.add_argument(
        "--controller",
        action="store_true",
        help="print least-privilege grants for the isolated fact controller role",
    )
    p_schema_grants.add_argument(
        "--strict",
        action="store_true",
        help=(
            "make the serving role's fact ledger, outbox, and current facts read-only. "
            "Run --controller separately for the controller role."
        ),
    )


def _cmd_schema(args: argparse.Namespace) -> None:
    from recall.schema import apply_migrations, schema_plan, schema_status

    if args.schema_cmd == "grants":
        # Prints SQL for an operator to run as the object owner; touches no database, so
        # it needs neither a DSN nor an embedder.
        from recall.schema import controller_grants, serving_grants, team_decision_grants

        if args.controller and (args.enterprise or args.strict):
            raise SystemExit("--controller cannot be combined with --enterprise or --strict")
        if args.team_decisions:
            if args.controller or args.enterprise or args.strict:
                raise SystemExit("--team-decisions prints extra grants and must be run separately")
            for statement in team_decision_grants(args.role):
                print(statement)
            return
        statements = (
            controller_grants(args.role)
            if args.controller
            else serving_grants(args.role, table=args.table, enterprise=args.enterprise, strict=args.strict)
        )
        for statement in statements:
            print(statement)
        return
    dsn = schema_cli_dsn(args)
    if args.schema_cmd == "compact":
        from recall.schema import compact_tables

        if not dsn:
            raise SystemExit(
                "schema compact requires --migration-dsn or RECALL_MIGRATION_DSN; only the "
                "tables' owner may rewrite them, and the serving role must not own them"
            )
        for line in compact_tables(dsn, table=args.table):
            print(line)
        return
    if args.schema_cmd == "apply" and not dsn:
        raise SystemExit(
            "schema apply requires --migration-dsn or RECALL_MIGRATION_DSN; "
            "the serving DSN is never used for DDL"
        )
    assert dsn is not None
    dim = args.dim if args.dim is not None else _make_embedder(args.embedder).dim
    if args.schema_cmd == "status":
        status = schema_status(dsn, table=args.table, dim=dim)
        print(f"table: {status.table}")
        print(f"current: {status.current_version or 'none'}")
        print(f"required: {status.required_version}")
        print(f"compatible: {'yes' if status.compatible else 'no'}")
        for migration in status.migrations:
            print(f"{migration.version} {migration.state:<7} {migration.filename}")
        if not status.compatible:
            raise SystemExit(1)
        return
    if args.schema_cmd == "plan":
        pending = schema_plan(dsn, table=args.table, dim=dim)
        if not pending:
            print("schema is current; no changes planned")
        else:
            for migration in pending:
                print(f"would apply {migration.version} {migration.filename}")
        return
    applied = apply_migrations(dsn, table=args.table, dim=dim)
    if not applied:
        print("schema is current; nothing applied")
    else:
        for migration in applied:
            print(f"applied {migration.version} {migration.filename}")
