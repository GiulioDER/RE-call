"""Operator entry points for the PostgreSQL decision project."""

from __future__ import annotations

import argparse
import getpass
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from recall.generation_types import GenerationError
from recall.lite import is_lite_dsn
from recall.security_policy import access_context_from_environment, load_source_policy
from recall.team_decisions import DecisionError, TeamDecisions, decision_source
from recall.trust import terminal_safe


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    team = sub.add_parser("team", help="manage a reviewed decision corpus on PostgreSQL")
    team.set_defaults(_opens_db=True, func=_run)
    commands = team.add_subparsers(dest="team_action", required=True)
    commands.add_parser("init", help="initialize proposal storage for the tenant")
    commands.add_parser("enable", help="reserve this new generation tenant for reviewed decisions")
    commands.add_parser("status", help="show review inventory and publication status")
    build = commands.add_parser("build", help="build and validate the current approved inventory")
    build.add_argument("--embedder-revision")
    build.add_argument("--embedder-artifact-digest")
    stage = commands.add_parser("propose", help="stage a decision revision outside retrieval")
    stage.add_argument("key")
    stage.add_argument("file", type=Path)
    stage.add_argument("--expected")
    stage.add_argument("--revision")
    stage.add_argument("--valid-from", type=date.fromisoformat)
    stage.add_argument("--valid-until", type=date.fromisoformat)
    inspect = commands.add_parser("inspect", help="read one exact proposal")
    inspect.add_argument("revision")


def _run(args: argparse.Namespace) -> None:
    if is_lite_dsn(args.dsn):
        raise SystemExit("recall team requires PostgreSQL")
    service = TeamDecisions(args.dsn, args.tenant, actor=f"operator:{getpass.getuser()}")
    try:
        if args.team_action == "init":
            service.initialize()
            print(json.dumps({"initialized": True, "tenant": args.tenant}))
            return
        if args.team_action == "enable":
            service.enable()
            print(json.dumps({"enabled": True, "tenant": args.tenant}))
            return
        if args.team_action == "status":
            print(json.dumps(service.status()))
            return
        policy = load_source_policy()
        purpose = "indexing" if args.team_action in {"propose", "build"} else "retrieval"
        access = access_context_from_environment(args.tenant, purpose=purpose)

        def allowed(source: str) -> bool:
            return policy is None or policy.decide(source, access).allowed

        if args.team_action == "build":
            from recall.application.generation_build import BuildRequest
            from recall.application.team_generation import build_team_candidate
            from recall.cli_commands._shared import _make_embedder
            from recall.generations import GenerationManager

            manager = GenerationManager(args.dsn, args.tenant, actor=service.actor)
            candidate = build_team_candidate(
                manager, _make_embedder(args.embedder),
                BuildRequest(revision=args.embedder_revision,
                             artifact_digest=args.embedder_artifact_digest, commit_root=None),
                security_policy=policy, security_context=access,
            )
            print(json.dumps(asdict(candidate)))
            return
        if args.team_action == "propose":
            if not allowed(decision_source(args.tenant, args.key)):
                raise DecisionError("decision source is unavailable")
            with args.file.open("rb") as stream:
                text = stream.read(65537).decode("utf-8")
            if policy is not None:
                text, _ = policy.redact(decision_source(args.tenant, args.key), text, access)
            decision = service.propose(
                args.key, text, expected=args.expected, revision=args.revision,
                valid_from=args.valid_from, valid_until=args.valid_until,
            )
        else:
            decision = service.inspect(args.revision, may_read=allowed)
        print(json.dumps(asdict(decision)))
    except (DecisionError, GenerationError, OSError, ValueError) as exc:
        raise SystemExit(f"recall team: {terminal_safe(str(exc))}") from None
