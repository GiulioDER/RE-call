"""`recall generation`: manage immutable blue green generations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, get_args

from recall.build_progress import BuildProgressReporter
from recall.embeddings import Embedder
from recall.index import (
    ChunkerKind,
    DEFAULT_MAX_CHARS,
    DEFAULT_OVERLAP_CHARS,
)

from recall.cli_commands._shared import _make_embedder, _positive_int, _rescue_embedder
from recall.cli_commands import generation_lifecycle_cmd as _lifecycle
from recall.security_policy import access_context_from_environment, load_source_policy

if TYPE_CHECKING:
    from recall.application.generation_build import BuildRequest
    from recall.generations import GenerationManager
    from recall.lineage import IndexManifestV1
    from recall.object_readers import ObjectReader

def _verify_local_manifest(
    path: str, *, sha256: str | None, size: int | None, environment: str
) -> bytes:
    """Hold a `file://` manifest to the integrity the `s3://` path already gets.

    ⛔ **`--manifest-sha256` and `--manifest-size` were ACCEPTED AND IGNORED on the local path.**
    They were read only to build the `ManifestObjectV1` reference that fetches an `s3://` manifest;
    a local build parsed the file and checked nothing. `bin/build_generation_voyage.sh` passes both
    on every run, so an operator watching those digests scroll past believed the manifest was
    being verified. Silently discarding a checksum somebody supplied is worse than never accepting
    one, because it manufactures exactly the confidence it fails to earn. They are verified in
    every environment now, whenever they are given.

    🔑 **What production additionally requires, and why this is not the S3 rule in disguise.** The
    gate here used to be "production needs a versioned S3 manifest", full stop, which made a local
    corpus unbuildable in production and left `RECALL_ENV=development` as the only route. That
    variable also selects which table is read, so the workaround for this gate is what split
    indexing from serving; the sibling half of that story is in `recall/lineage.py`.

    The S3 path provides three properties: the objects are allowlisted, the objects are
    content-verified, and the bytes are pinned forever by object versioning. `LocalObjectReader`
    already delivers the first two — it refuses without `RECALL_LOCAL_ALLOWLIST`, resolves symlinks
    and `..` before the containment check, and hashes every object it reads. It cannot deliver the
    third, and says so in its own docstring: a local file can be rewritten after its manifest is
    written, so this is DETECTION, not prevention.

    Production therefore requires the two properties that are achievable and refuses to pretend
    about the one that is not. Nothing here claims a local build is immutable.
    """
    import hashlib
    import os
    from pathlib import Path

    if environment == "production":
        if not os.environ.get("RECALL_LOCAL_ALLOWLIST", "").strip():
            raise SystemExit(
                "a local manifest in production requires RECALL_LOCAL_ALLOWLIST: without it a "
                "manifest could name any file on the machine"
            )
        if sha256 is None or size is None:
            raise SystemExit(
                "a local manifest in production requires --manifest-sha256 and --manifest-size, "
                "so the manifest is verified rather than merely parsed"
            )
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise SystemExit(f"cannot read manifest {path}: {exc}") from exc
    if size is not None and len(data) != size:
        raise SystemExit(f"manifest size mismatch for {path}: expected {size}, read {len(data)}")
    if sha256 is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest.lower() != sha256.lower():
            raise SystemExit(
                f"manifest checksum mismatch for {path}: expected {sha256}, read {digest}. "
                "The pin is the SHA-256 of the file's bytes, printed as file_sha256= by "
                "`recall manifest create` and `verify`, not the manifest's sha256= digest."
            )
    return data


def _non_negative_int(value: str) -> int:
    """A count where zero is meaningful but a negative one is not.

    `--overlap` is the case: 0 means "no shared context between adjacent pieces", which is a real
    choice, while a negative value is written verbatim into an immutable lineage record describing
    a pipeline nothing can have run.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if number < 0:
        raise argparse.ArgumentTypeError(f"cannot be negative, got {number}")
    return number


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_generation = sub.add_parser("generation", help="manage immutable blue green generations")

    p_generation.set_defaults(_opens_db=True, func=_cmd_generation)
    generation_sub = p_generation.add_subparsers(dest="generation_cmd", required=True)
    p_build = generation_sub.add_parser("build", help="create and build a generation")
    p_build.add_argument("manifest")
    p_build.add_argument(
        "--manifest-version-id",
        help="the S3 manifest's object version; refused for a local manifest",
    )
    p_build.add_argument("--manifest-sha256")
    p_build.add_argument("--manifest-size", type=int)
    p_build.add_argument("--embedder-provider", default=None)
    p_build.add_argument("--embedder-revision", default=None)
    p_build.add_argument("--embedder-artifact-digest", default=None)
    p_build.add_argument("--unverified-development", action="store_true")
    p_build.add_argument(
        "--project",
        default=None,
        help="stamp every chunk with the project that produced it, as `recall index --project` "
             "does. A calibrated generation without it cannot say where a hit came from.",
    )
    p_build.add_argument(
        "--no-commit-stamp",
        action="store_true",
        help="do not record the repository HEAD on each chunk.",
    )
    # `choices` read off the same `Literal` the builder validates against, rather than repeated
    # here. This was the last of four hand-written copies of the vocabulary, and it is the one at
    # the gate users actually reach, so a chunker added to `ChunkerKind` would have been accepted
    # by `BuildRequest` while this still exited 2.
    p_build.add_argument(
        "--chunker", choices=list(get_args(ChunkerKind)), default="text"
    )
    # `_positive_int`, not bare `int`. `--max-chars 0` reached `manager.create`, wrote the
    # generation row, and only then failed inside `build` on the text path — while on the code path
    # it did not fail at all and recorded `{"max_chars": 0}` for one unsplit chunk.
    p_build.add_argument("--max-chars", type=_positive_int, default=DEFAULT_MAX_CHARS)
    # Default None, so an overlap the operator typed can be told from the default: the code
    # chunker takes none, and refusing the default would refuse every code build (#1438).
    p_build.add_argument("--overlap", type=_non_negative_int, default=None)
    _lifecycle.register(generation_sub)


def _report_drift_after_validation(
    args: argparse.Namespace, manager: GenerationManager, generation_id: str,
) -> tuple[str, ...]:
    """Apply the drift policy before returning lines for the CLI to print."""
    from recall.drift import AutoCalibrationMode

    try:
        mode = AutoCalibrationMode.from_env()
    except ValueError as exc:
        print(f"drift: {exc}", file=sys.stderr)
        return ()
    if mode is AutoCalibrationMode.OFF:
        return ()

    from recall.calibration_v2 import CalibrationRepository, _require_runtime_embedder
    from recall.drift import auto_recalibrate, evaluate_drift

    @cache
    def make_embedder() -> Embedder:
        try:
            embedder = _make_embedder(args.embedder)
        except SystemExit as exc:
            raise RuntimeError(f"the embedder could not be built: {exc}") from exc
        with manager._connect() as conn:
            _, pipeline = manager._load_identity(conn, generation_id)
        _require_runtime_embedder(pipeline, embedder)
        return embedder

    try:
        repository = CalibrationRepository(args.dsn, args.tenant)
        report = evaluate_drift(
            repository,
            generation_id=generation_id,
            embedder=make_embedder,
        )
    except Exception as exc:  # noqa: BLE001 (the advisory cannot undo committed validation)  # BROAD-CATCH: fail-open
        print(f"drift: could not measure drift for {generation_id}: {exc}", file=sys.stderr)
        return ()

    outcome = None
    if mode is AutoCalibrationMode.AUTO:
        try:
            outcome = auto_recalibrate(repository, generation_id, make_embedder)
        except Exception as exc:  # noqa: BLE001 (the advisory cannot undo committed validation)  # BROAD-CATCH: fail-open
            print(f"drift: automatic recalibration failed for {generation_id}: {exc}", file=sys.stderr)

    lines = ("", report.format())
    if mode is AutoCalibrationMode.WARN and report.needs_action:
        return (*lines, "", (
            "RECALL_AUTO_CALIBRATE=auto would re-establish this automatically; "
            f"or run `recall --tenant {args.tenant} calibration auto "
            f"--generation {generation_id}`"
        ))
    if outcome is not None:
        return (*lines, "", f"auto-calibrate: {outcome.action} ({outcome.reason})")
    return lines


def _cmd_generation(args: argparse.Namespace) -> None:
    from recall.generations import GenerationManager

    _refuse_before_opening(args)
    manager = GenerationManager(args.dsn, args.tenant)
    handlers: dict[str, Callable[[argparse.Namespace, GenerationManager], None]] = {
        **_lifecycle.handlers(),
        "rescue": _cmd_rescue,
        "rollback": _cmd_rollback,
        "promote": _cmd_promote,
        "validate": _cmd_validate,
    }
    handlers.get(args.generation_cmd, _cmd_build)(args, manager)


def _refuse_before_opening(args: argparse.Namespace) -> None:
    """Refuse a `--table` and every build flag combination knowable before the manager opens."""
    from recall.runtime_route import generations_table_refusal

    if (refusal := generations_table_refusal(getattr(args, "table", None), "recall generation")) is not None:
        raise SystemExit(refusal)
    if args.generation_cmd == "build" and args.chunker == "code" and args.overlap is not None:
        raise SystemExit(
            "recall generation build: --overlap would be ignored: the code chunker splits on "
            "max_chars alone and takes no overlap. Nothing was built. Drop --overlap, or use "
            "--chunker text."
        )
    # Refused before anything opens: `_verify_local_manifest` cannot pin a local file to a
    # version, so the flag would otherwise be accepted and checked against nothing.
    if (
        args.generation_cmd == "build"
        and args.manifest_version_id is not None
        and not args.manifest.startswith("s3://")
    ):
        raise SystemExit(
            "--manifest-version-id pins an S3 object version, and a local manifest has none. "
            "Pin a local manifest with --manifest-sha256 and --manifest-size instead."
        )


def _cmd_rescue(args: argparse.Namespace, manager: GenerationManager) -> None:
    _lifecycle._cmd_rescue(args, manager, _make_embedder)


def _cmd_rollback(args: argparse.Namespace, manager: GenerationManager) -> None:
    _lifecycle._cmd_rollback(args, manager, _rescue_embedder)


def _cmd_promote(args: argparse.Namespace, manager: GenerationManager) -> None:
    _lifecycle._cmd_promote(args, manager, _rescue_embedder)


def _cmd_validate(args: argparse.Namespace, manager: GenerationManager) -> None:
    result = manager.validate(args.generation_id)
    drift_lines = _report_drift_after_validation(args, manager, result.generation_id)
    print(f"ready {result.generation_id}: {result.sources} sources, {result.chunks} chunks")
    for line in drift_lines:
        print(line)


def _cmd_build(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation build`: read the manifest and build the generation."""
    from recall.application.generation_build import build_generation

    manifest, reader = _read_manifest(args, manager.environment)
    embedder = _make_embedder(args.embedder)
    security_policy = load_source_policy()
    security_context = (
        access_context_from_environment(args.tenant, purpose="indexing")
        if security_policy is not None
        else None
    )
    build_request = _build_request(args)
    # Progress goes to STDERR, as plain lines: the host's refresh scripts send both streams to one
    # log file, and stdout carries the one summary line below that those scripts parse.
    with BuildProgressReporter(sys.stderr) as progress:
        if security_policy is None:
            generation_stats = build_generation(
                manager, manifest, reader, embedder, build_request, progress=progress
            )
        else:
            generation_stats = build_generation(
                manager,
                manifest,
                reader,
                embedder,
                build_request,
                security_policy=security_policy,
                security_context=security_context,
                progress=progress,
            )
    print(
        f"built {generation_stats.generation_id}: {generation_stats.objects} objects, "
        f"{generation_stats.chunks} chunks, {generation_stats.reused_objects} objects "
        "reused; run `recall --tenant TENANT generation validate GENERATION_ID` with "
        f"tenant {args.tenant!r} and generation {generation_stats.generation_id!r}, "
        "using the same database selection"
    )


def _decode_manifest(data: bytes, *, command: str) -> IndexManifestV1:
    from recall.lineage import IndexManifestV1

    try:
        return IndexManifestV1.from_json(data)
    except (OverflowError, TypeError, ValueError) as exc:
        raise SystemExit(f"{command}: {exc}") from exc


def _read_manifest(
    args: argparse.Namespace, environment: str
) -> tuple[IndexManifestV1, ObjectReader]:
    """The build's manifest, verified as its pins allow, and the reader for its objects."""
    from recall.lineage import ManifestObjectV1
    from recall.manifest_readers import reader_for_manifest
    from recall.object_readers import S3ObjectReader

    # The reader is chosen AFTER the manifest is known, not before. Building the S3 reader
    # up front needs boto3 and RECALL_S3_ALLOWLIST, so a local-only user hit an S3
    # configuration error while doing nothing that involved S3.
    if args.manifest.startswith("s3://"):
        if (
            args.manifest_version_id is None
            or args.manifest_sha256 is None
            or args.manifest_size is None
        ):
            raise SystemExit(
                "an S3 manifest requires --manifest-version-id, --manifest-sha256 and "
                "--manifest-size"
            )
        reference = ManifestObjectV1(
            args.manifest,
            args.manifest_version_id,
            "application/json",
            args.manifest_size,
            args.manifest_sha256,
        )
        # An s3:// manifest needs the S3 reader to fetch the manifest itself.
        base_reader = S3ObjectReader.from_environment()
        manifest = _decode_manifest(
            base_reader.fetch(reference).data, command="recall generation build",
        )
        reader = reader_for_manifest(
            manifest, s3_factory=lambda: base_reader, required_scheme="s3",
        )
        return manifest, reader

    manifest_data = _verify_local_manifest(
        args.manifest,
        sha256=args.manifest_sha256,
        size=args.manifest_size,
        environment=environment,
    )
    manifest = _decode_manifest(manifest_data, command="recall generation build")
    return manifest, reader_for_manifest(manifest)


def _build_request(args: argparse.Namespace) -> BuildRequest:
    """The chunking, embedder identity and provenance a build records, from its flags."""
    from recall.application.generation_build import BuildRequest

    # The assembly itself lives in `recall.generation_build`, because the installation wizard
    # builds generations too and a second copy of it would mean two provenance vocabularies
    # drifting apart with nothing failing. The strings it writes are pinned by
    # `tests/test_generation_build_assembly.py`.
    return BuildRequest(
            chunker=args.chunker,
            max_chars=args.max_chars,
            overlap=DEFAULT_OVERLAP_CHARS if args.overlap is None else args.overlap,
            provider=args.embedder_provider,
            revision=args.embedder_revision,
            artifact_digest=args.embedder_artifact_digest,
            unverified=args.unverified_development,
            # Same provenance the index path stamps. Without this a CALIBRATED generation
            # carries no record of which project produced each chunk, and the generation path
            # is the only one calibration can use.
            project=args.project,
            # `"."` rather than the corpus: a manifest names objects, not a working tree, and
            # an s3:// one has no local root at all. This is the pre-existing behaviour and is
            # NOT the same root `recall index` uses, which stamps the directory being indexed.
            commit_root=None if args.no_commit_stamp else ".",
    )
