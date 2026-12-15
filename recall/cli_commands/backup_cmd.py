"""`recall backup`: inspect, create, verify, and stage Aurora recovery operations."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.ops.backup import BackupManager


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "backup",
        help="manage Aurora backups and upload snapshot receipts",
        description=(
            "Inspect continuous backup status, create encrypted snapshots and optionally upload "
            "receipts, verify snapshot metadata, or restore a new isolated Aurora cluster."
        ),
    )
    parser.set_defaults(func=_cmd_backup)
    commands = parser.add_subparsers(dest="backup_cmd", required=True)

    status = commands.add_parser("status", help="show continuous backup and PITR status")
    status.add_argument("--cluster", required=True, dest="cluster_identifier")
    status.add_argument("--region", default=None)

    create = commands.add_parser("create", help="create an encrypted cluster snapshot")
    create.add_argument("--cluster", required=True, dest="cluster_identifier")
    create.add_argument("--snapshot", required=True, dest="snapshot_identifier")
    create.add_argument("--region", default=None)
    create.add_argument(
        "--receipt-bucket", type=_receipt_destination, default=None,
        help="destination S3 bucket for the receipt. Configure default Object Lock retention for immutability.",
    )
    create.add_argument(
        "--receipt-key",
        type=_receipt_destination,
        default=None,
        help="object key for the receipt in --receipt-bucket (default receipts/<snapshot>.json); "
        "refused without --receipt-bucket",
    )

    verify = commands.add_parser("verify", help="verify snapshot metadata and cluster ownership")
    verify.add_argument("--cluster", required=True, dest="cluster_identifier")
    verify.add_argument("--snapshot", required=True, dest="snapshot_identifier")
    verify.add_argument("--region", default=None)

    restore = commands.add_parser("restore", help="restore into a new isolated Aurora cluster")
    restore.add_argument("--source-cluster", required=True)
    restore.add_argument("--target-cluster", required=True)
    restore.add_argument("--subnet-group", required=True)
    restore.add_argument("--kms-key-id", required=True)
    restore.add_argument("--region", default=None)
    restore.add_argument("--restore-time", type=_restore_timestamp, default=None, help="UTC ISO 8601 point in time")
    restore.add_argument("--confirm", choices=["RESTORE_NEW_CLUSTER"], required=True)


def _receipt_destination(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be blank")
    return value


def _restore_timestamp(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an ISO 8601 timestamp") from exc


def _manager(region: str | None) -> BackupManager:
    from recall.ops.backup import BackupManager

    return BackupManager(region=region)


def _cmd_backup(args: argparse.Namespace) -> None:
    if args.backup_cmd == "status":
        print(json.dumps(_manager(args.region).status(args.cluster_identifier), indent=2, default=str))
        return
    if args.backup_cmd == "create":
        # Refused before the snapshot: the key is read only with a bucket, so without one the
        # snapshot was taken and the receipt the caller asked for was silently not written.
        if args.receipt_key is not None and args.receipt_bucket is None:
            raise SystemExit(
                "--receipt-key names the receipt's object in --receipt-bucket; without a bucket "
                "no receipt is written. Pass --receipt-bucket, or drop --receipt-key."
            )
        from recall.ops.backup import BackupEncryptionError

        manager = _manager(args.region)
        try:
            snapshot = manager.create_snapshot(args.cluster_identifier, args.snapshot_identifier)
        except BackupEncryptionError as exc:
            raise SystemExit(str(exc)) from exc
        result: dict[str, object] = {"snapshot": snapshot}
        if args.receipt_bucket is not None:
            from recall.ops.backup import receipt_from_metadata

            receipt = receipt_from_metadata(
                database_identifier=args.cluster_identifier,
                backup_identifier=args.snapshot_identifier,
                backup_type="manual_snapshot",
                region=manager.region,
                active_generation=None,
                row_counts={},
                checksums={},
                configuration={"cluster": args.cluster_identifier},
            )
            key = args.receipt_key if args.receipt_key is not None else f"receipts/{args.snapshot_identifier}.json"
            manager.put_receipt(args.receipt_bucket, key, receipt)
            result["receipt"] = receipt.to_dict()
        print(json.dumps(result, indent=2, default=str))
        return
    if args.backup_cmd == "verify":
        manager = _manager(args.region)
        snapshot = manager.verify_snapshot(args.snapshot_identifier)
        passed = (
            bool(snapshot.get("encrypted"))
            and snapshot.get("cluster_identifier") == args.cluster_identifier
            and snapshot.get("status") == "available"
        )
        print(json.dumps({"verified": passed, "snapshot": snapshot}, indent=2, default=str))
        if not passed:
            raise SystemExit(1)
        return
    if args.backup_cmd == "restore":
        result = _manager(args.region).restore_pitr(
            args.source_cluster,
            args.target_cluster,
            restore_time=args.restore_time,
            subnet_group_name=args.subnet_group,
            kms_key_id=args.kms_key_id,
            confirmation=args.confirm,
        )
        print(json.dumps(result, indent=2, default=str))
        return
    raise SystemExit(f"unknown backup subcommand: {args.backup_cmd}")
