"""`recall secret`: verify staged ECS task secret versions without printing values."""

from __future__ import annotations

import argparse
import json


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "secret",
        help="verify runtime secret rotation state",
        description=(
            "Verify that every running ECS task reports the intended secret version identifiers "
            "without printing secret values."
        ),
    )
    parser.set_defaults(func=_cmd_secret)
    commands = parser.add_subparsers(dest="secret_cmd", required=True)
    verify = commands.add_parser("verify", help="verify every running task has intended versions")
    verify.add_argument("--cluster", required=True)
    verify.add_argument("--service", required=True)
    verify.add_argument("--versions", required=True, help="JSON object mapping secret names to version IDs")
    verify.add_argument("--region", default=None)


def _unique_versions(pairs: list[tuple[str, object]]) -> dict[str, object]:
    versions: dict[str, object] = {}
    for name, value in pairs:
        if name in versions:
            raise SystemExit("--versions contains a repeated secret name")
        versions[name] = value
    return versions


def _cmd_secret(args: argparse.Namespace) -> None:
    if args.secret_cmd != "verify":  # noqa: S105 - parser subcommand, not a credential
        raise SystemExit(f"unknown secret subcommand: {args.secret_cmd}")
    try:
        versions = json.loads(args.versions, object_pairs_hook=_unique_versions)
    except json.JSONDecodeError as exc:
        raise SystemExit("--versions must be a JSON object") from exc
    if not isinstance(versions, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in versions.items()):
        raise SystemExit("--versions must be a JSON object mapping names to version IDs")
    if not versions:
        raise SystemExit("--versions must contain at least one expected secret version")
    from recall.ops.rotation import EcsSecretRotator

    rotator = EcsSecretRotator(region=args.region)
    checks = rotator.verify_tasks(args.cluster, args.service, versions)
    print(json.dumps([check.to_dict() for check in checks], indent=2))
    try:
        rotator.require_all_tasks_healthy(checks)
    except RuntimeError:
        raise SystemExit(1) from None
