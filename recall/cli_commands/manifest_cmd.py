"""`recall manifest`: create or verify immutable corpus manifests."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from recall.index_discovery import DEFAULT_MEMO_GLOB as DEFAULT_GLOB


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_manifest = sub.add_parser("manifest", help="create or verify immutable corpus manifests")
    p_manifest.set_defaults(func=_cmd_manifest)
    manifest_sub = p_manifest.add_subparsers(dest="manifest_cmd", required=True)
    p_manifest_create = manifest_sub.add_parser(
        "create", help="create a manifest from an object inventory"
    )
    p_manifest_create.add_argument("--corpus-version", required=True)
    p_manifest_create.add_argument("--objects", required=True, help="JSON array of object entries")
    p_manifest_create.add_argument("--output", required=True)
    # The producer for `create --objects`. Without it, `file://` manifests were reachable only by
    # hand-writing a JSON array with a correct sha256 per file, which is why a corpus in a
    # directory could not realistically become a generation, and therefore could not be calibrated.
    p_manifest_inventory = manifest_sub.add_parser(
        "inventory", help="build a file:// object inventory from a local directory"
    )
    p_manifest_inventory.add_argument("path")
    p_manifest_inventory.add_argument(
        "--glob",
        default=DEFAULT_GLOB,
        help="file glob to inventory — e.g. '**/*.py' for code. Default: markdown.",
    )
    p_manifest_inventory.add_argument("--output", required=True)
    p_manifest_verify = manifest_sub.add_parser("verify", help="verify local or S3 objects in a manifest")
    p_manifest_verify.add_argument("manifest")
    p_manifest_verify.add_argument(
        "--version-id", help="the S3 manifest's object version; refused for a local manifest"
    )
    p_manifest_verify.add_argument(
        "--sha256", help="the manifest file's SHA-256, compared for a local manifest too"
    )
    p_manifest_verify.add_argument(
        "--size", type=int, help="the manifest file's size in bytes, compared for a local one too"
    )


def _cmd_manifest(args: argparse.Namespace) -> None:
    from recall.lineage import IndexManifestV1
    from recall.object_readers import load_inventory

    if args.manifest_cmd == "inventory":
        # Handled before anything tenant- or reader-shaped is built. An inventory describes a
        # directory and belongs to no tenant yet; `create` is where a tenant is attached.
        from recall.corpus_inventory import write_inventory

        try:
            report = write_inventory(args.path, args.output, args.glob)
        except (ValueError, OSError, NotImplementedError, MemoryError) as exc:
            # `candidate_files` and `build_inventory_report` both refuse loudly and their
            # messages name the way forward (the glob, the path). Re-raising as SystemExit
            # keeps that message and drops a traceback nobody running an install wizard can
            # act on. `NotImplementedError` is in the set because `Path.glob` raises it for a
            # non-relative pattern, and `MemoryError` because a wide glob can meet a file
            # larger than RAM; neither is a ValueError or an OSError, so both used to escape.
            # `str(MemoryError())` is the empty string, so re-raising the message alone would
            # exit 1 printing a blank line: the one member of this tuple for which "keeps that
            # message" was false. The class name is the diagnosis when there is no message.
            raise SystemExit(
                str(exc)
                or f"{type(exc).__name__} while building the inventory from {args.path!r}. "
                "Narrow --glob, or free memory."
            ) from exc
        skipped = (
            f", {report.vanished} skipped (disappeared while reading)" if report.vanished else ""
        )
        print(f"wrote {args.output} objects={report.written}{skipped}")
        return

    if args.manifest_cmd == "create":
        manifest = IndexManifestV1(
            args.tenant,
            args.corpus_version,
            load_inventory(args.objects),
        )
        from recall.atomic_write import atomic_publish_bytes

        data = manifest.to_json().replace("\n", os.linesep).encode("utf-8")
        try:
            atomic_publish_bytes(Path(args.output), data)
        except OSError as exc:
            raise SystemExit(f"cannot publish manifest: {exc}") from exc
        print(
            f"wrote {args.output} sha256={manifest.digest} objects={len(manifest.objects)} "
            f"{_file_pins(data)}"
        )
        return

    _verify_manifest(args)


def _verify_manifest(args: argparse.Namespace) -> None:
    from recall.cli_commands.generation_cmd import _decode_manifest, _verify_local_manifest
    from recall.lineage import ManifestObjectV1
    from recall.manifest_readers import reader_for_manifest
    from recall.object_readers import S3ObjectReader

    # Chosen from the manifest's own objects rather than assumed. `manifest verify` on a
    # file:// manifest previously failed with an S3 allowlist error before reading anything.
    base_reader: S3ObjectReader | None = None
    pins = ""
    if args.manifest.startswith("s3://"):
        if args.version_id is None or args.sha256 is None or args.size is None:
            raise SystemExit("an S3 manifest requires --version-id, --sha256 and --size")
        reference = ManifestObjectV1(
            args.manifest,
            args.version_id,
            "application/json",
            args.size,
            args.sha256,
        )
        base_reader = S3ObjectReader.from_environment()
        manifest = _decode_manifest(
            base_reader.fetch(reference).data, command="recall manifest verify",
        )
    else:
        if args.version_id is not None:
            raise SystemExit(
                "--version-id pins an S3 object version, and a local manifest has none. "
                "Pin a local manifest with --sha256 and --size instead."
            )
        # "development" because production's admission rule (both pins required) governs
        # builds; verify compares the pins it is given, and the reader still enforces
        # RECALL_LOCAL_ALLOWLIST on every object.
        data = _verify_local_manifest(
            args.manifest, sha256=args.sha256, size=args.size, environment="development"
        )
        manifest = _decode_manifest(data, command="recall manifest verify")
        pins = f" {_file_pins(data)}"
    if manifest.tenant_id != args.tenant:
        raise SystemExit(
            f"manifest tenant {manifest.tenant_id!r} does not match --tenant {args.tenant!r}"
        )
    if base_reader is None:
        reader = reader_for_manifest(manifest)
    else:
        s3_reader = base_reader
        reader = reader_for_manifest(
            manifest, s3_factory=lambda: s3_reader, required_scheme="s3",
        )
    reader.verify(manifest)
    print(f"verified sha256={manifest.digest} objects={len(manifest.objects)}{pins}")


def _file_pins(data: bytes) -> str:
    """The values `--sha256` and `--size` compare for a local manifest: its file's own bytes.

    `sha256=` in the same line is the manifest's canonical digest, a different number (the file
    adds a newline, and Windows writes it as CRLF), so a pin copied from it is always refused.
    """
    return f"file_sha256={hashlib.sha256(data).hexdigest()} size={len(data)}"
