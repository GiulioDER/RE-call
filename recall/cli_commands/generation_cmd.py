"""`recall generation`: manage immutable blue green generations."""

from __future__ import annotations

import argparse
import functools
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar, get_args

from recall.build_progress import BuildProgressReporter
from recall.embeddings import Embedder
from recall.index import (
    ChunkerKind,
    DEFAULT_MAX_CHARS,
    DEFAULT_OVERLAP_CHARS,
)

from recall.cli_commands._shared import _make_embedder, _positive_int, _rescue_embedder
from recall.security_policy import access_context_from_environment, load_source_policy

if TYPE_CHECKING:
    from recall.generation_build import BuildRequest
    from recall.generations import GenerationManager
    from recall.lineage import IndexManifestV1
    from recall.manifest import ObjectReader

T = TypeVar("T")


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
    p_validate = generation_sub.add_parser("validate", help="validate a built generation")
    p_validate.add_argument("generation_id")
    p_promote = generation_sub.add_parser("promote", help="promote a ready generation")
    p_promote.add_argument("generation_id")
    p_promote.add_argument("--unsafe-development-promotion", action="store_true")
    # The reclaim route for a generation that built and validated and was then never promoted.
    # Without it such a generation was unreachable: `fail` refuses READY, and `gc` collects only
    # `retired` and `failed`, so its full copy of the corpus's chunk rows could never be released.
    # Every uncertified wizard build lands there, which is the ordinary first-install outcome.
    p_abandon = generation_sub.add_parser(
        "abandon",
        help="release a ready-but-unpromoted generation so `gc` can reclaim its rows",
    )
    p_abandon.add_argument("generation_id")
    p_abandon.add_argument(
        "--reason", default="abandoned by operator", help="recorded on the generation row"
    )
    generation_sub.add_parser("rollback", help="atomically restore the previous generation")
    p_rescue = generation_sub.add_parser(
        "rescue",
        help="build the atomic rescue artifact a generation serves with, under "
        "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT (the active generation by default)",
    )
    p_rescue.add_argument("generation_id", nargs="?")
    generation_sub.add_parser("list", help="list immutable generation history")
    p_hold = generation_sub.add_parser(
        "hold", help="keep a generation from every gc until it is released"
    )
    p_hold.add_argument("generation_id")
    p_hold.add_argument("--reason", required=True, help="recorded in the audit trail")
    p_release = generation_sub.add_parser(
        "release", help="end a generation's hold, so gc may collect it"
    )
    p_release.add_argument("generation_id")
    p_gc = generation_sub.add_parser("gc", help="collect expired retired generations")
    p_gc.add_argument("--retention-days", type=int, default=7)
    p_gc.add_argument("--retain-previous", type=int, default=2)
    p_stated = generation_sub.add_parser(
        "stated-facts",
        help="record the facts a generation's memos state (RECALL_STATED_FACT_SOURCES); "
        "the active generation by default",
    )
    p_stated.add_argument("generation_id", nargs="?", default=None)


def _report_drift_after_build(args: argparse.Namespace, generation_id: str) -> None:
    """Say what the new generation did to the calibration serving this tenant, per policy.

    Runs after a build reports success and **can never turn that success into a failure**. A build
    that wrote every chunk correctly has succeeded whether or not the advisory afterwards can reach
    a model, a query set or a database, so every failure here is logged and swallowed. The opposite
    choice would make a corpus unbuildable because a monitor was misconfigured.

    `RECALL_AUTO_CALIBRATE` decides how far this goes:

    * `off` does nothing at all, including opening a connection;
    * `warn`, the default, reports and leaves the decision to the operator;
    * `auto` re-establishes the calibration by carrying the threshold forward, or refitting it on
      the same stored labelled evidence when the threshold has to move.

    ⚠️ **The probe runs here, and the screen alone would not be enough.** A build is exactly the
    moment the new generation IS indexed, so the decisive check is available for the price of one
    retrieval per labelled query; declining to spend that would report a screen result at the one
    moment a real answer was cheap.
    """
    from recall.drift import AutoCalibrationMode

    try:
        mode = AutoCalibrationMode.from_env()
    except ValueError as exc:
        print(f"drift: {exc}", file=sys.stderr)
        return
    if mode is AutoCalibrationMode.OFF:
        return

    from recall.calibration_v2 import CalibrationRepository
    from recall.drift import auto_recalibrate, evaluate_drift

    # Memoised, and passed as a FACTORY rather than as an embedder. Two properties at once:
    # `evaluate_drift` calls it only if it reaches the probe, so a build whose delta is under the
    # screen loads no model at all; and when both the probe and the automatic recalibration below
    # need one, they get the same instance rather than two loads of the same weights.
    @functools.cache
    def build_embedder() -> Embedder:
        return _make_embedder(args.embedder)

    repository = CalibrationRepository(args.dsn, args.tenant)
    try:
        report = evaluate_drift(
            repository,
            generation_id=generation_id,
            embedder=build_embedder,
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring: advice never fails a build  # BROAD-CATCH: fail-open
        print(f"drift: could not measure drift for {generation_id}: {exc}", file=sys.stderr)
        return
    print()
    print(report.format())
    if mode is AutoCalibrationMode.WARN or not report.needs_action:
        if report.needs_action:
            print()
            print(
                "RECALL_AUTO_CALIBRATE=auto would re-establish this automatically; "
                f"or run `recall --tenant {args.tenant} calibration auto "
                f"--generation {generation_id}`"
            )
        return
    try:
        outcome = auto_recalibrate(repository, generation_id, build_embedder())
    except Exception as exc:  # noqa: BLE001 - as above  # BROAD-CATCH: fail-open
        print(f"drift: automatic recalibration failed for {generation_id}: {exc}", file=sys.stderr)
        return
    print()
    print(f"auto-calibrate: {outcome.action} ({outcome.reason})")


def _report_stated_facts(count: int) -> None:
    """What an activation recorded from the facts its memos state, the way `gc` reports retractions."""
    if count > 0:
        print(f"stated facts: {count} recorded")
    elif count < 0:
        print(
            "WARNING: recording the facts the memos state failed; "
            "`recall generation stated-facts` retries it"
        )


def _serve(args: argparse.Namespace, action: str, call: Callable[[Callable[[str, str], None]], T]) -> T:
    """Run a promotion or rollback of `recall.generation_promotion`, refusing `action` when its rescue fails.

    `call` receives the `on_step` it passes to `recall.generation_promotion`. Under an active rescue with
    RECALL_ATOMIC_RESCUE_WHEN_MISSING=refuse (the default) a generation without its artifact refuses
    every unscoped search, so a build that fails refuses `action` rather than doing it.
    """
    from recall.atomic_rescue import AtomicRescueArtifactError

    building: list[str] = []

    def on_step(step: str, generation_id: str) -> None:
        building[:] = [generation_id] if step == "rescue" else []

    try:
        return call(on_step)
    except (AtomicRescueArtifactError, RuntimeError, OSError) as exc:
        if not building:
            raise
        raise SystemExit(
            f"not {action}: the atomic rescue is active for tenant {args.tenant!r} and generation "
            f"{building[0]}'s artifact could not be built: {exc}. Fix that and run this again. To "
            "serve it without the rescue, turn the rescue off for this tenant in its MCP server's "
            "configuration AND here, with tenant:off in RECALL_ATOMIC_RESCUE_MODE_BY_TENANT (an "
            "entry there, which the setup wizard writes to the project .env, overrides "
            "RECALL_ATOMIC_RESCUE_MODE=off); turned off here only, a server with "
            "RECALL_ATOMIC_RESCUE_WHEN_MISSING=refuse (the default) would refuse every unscoped "
            "search on it."
        ) from exc


def _cmd_rescue(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation rescue`: build one artifact by hand, whatever the rescue mode.

    Whatever the mode, so an operator can build the artifacts of the active and the previous
    generation BEFORE turning the rescue on, which is the order that never refuses a search.
    """
    from recall.atomic_rescue import AtomicRescueArtifactError
    from recall.generation_rescue import build_artifact
    from recall.rescue_build import ROOT_ENV, artifact_root

    root = artifact_root()
    if root is None:
        raise SystemExit(f"recall generation rescue needs {ROOT_ENV} set to an absolute path")
    generation_id = args.generation_id or manager.active_generation_id()
    try:
        print(f"atomic rescue: {build_artifact(args.dsn, args.tenant, generation_id, _make_embedder(args.embedder), root)}")
    except (AtomicRescueArtifactError, RuntimeError, OSError) as exc:
        raise SystemExit(f"atomic rescue not built for {generation_id}: {exc}") from exc


def _cmd_generation(args: argparse.Namespace) -> None:
    from recall.generations import GenerationManager

    _refuse_before_opening(args)
    manager = GenerationManager(args.dsn, args.tenant)
    handlers: dict[str, Callable[[argparse.Namespace, GenerationManager], None]] = {
        "list": _cmd_list,
        "hold": _cmd_hold,
        "release": _cmd_release,
        "rescue": _cmd_rescue,
        "rollback": _cmd_rollback,
        "stated-facts": _cmd_stated_facts,
        "gc": _cmd_gc,
        "validate": _cmd_validate,
        "promote": _cmd_promote,
        "abandon": _cmd_abandon,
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


def _cmd_list(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation list`: every generation, its state and fingerprints, and any hold."""
    holds = manager.holds()
    for generation in manager.list_generations():
        held = generation.generation_id in holds
        print(
            f"{generation.generation_id} {generation.state.value:<18} "
            f"pipeline={generation.pipeline_fingerprint} "
            f"corpus={generation.corpus_fingerprint}"
            + (f" held={holds[generation.generation_id]!r}" if held else "")
        )


def _cmd_hold(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation hold`: keep a generation from every gc."""
    manager.hold(args.generation_id, args.reason)
    print(f"held {args.generation_id}; gc keeps it until `recall generation release`")


def _cmd_release(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation release`: end a hold, refused when there is none to end."""
    from recall.generation_types import InvalidGenerationTransition

    try:
        manager.release_hold(args.generation_id)
    except InvalidGenerationTransition as exc:
        raise SystemExit(f"not released: {exc}") from exc
    print(f"released {args.generation_id}; the next gc may collect it")


def _cmd_rollback(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation rollback`: build the previous generation's rescue, then restore it."""
    from recall.generation_types import InvalidGenerationTransition

    from recall import generation_promotion as promotion
    from recall.generation_types import NoActiveGeneration

    try:
        restored, built = _serve(
            args, "rolled back",
            lambda on_step: promotion.rollback(manager, _rescue_embedder(args.embedder), on_step=on_step),
        )
    except (InvalidGenerationTransition, NoActiveGeneration) as exc:
        raise SystemExit(f"not rolled back: {exc}") from exc
    if built:
        print(f"atomic rescue: {built}")
    print(f"active generation: {restored}")
    _report_stated_facts(manager.last_stated_facts)


def _cmd_stated_facts(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation stated-facts`: record the facts a generation's memos state."""
    # A promote records them on its own; this is for a corpus promoted before stating was
    # turned on, or whose recording failed, which an unchanged corpus never re-promotes.
    generation_id = getattr(args, "generation_id", None) or manager.active_generation_id()
    count = manager.record_stated_facts(generation_id)
    print(f"stated facts: {max(count, 0)} recorded for {generation_id}")
    if count < 0:
        raise SystemExit("recording the stated facts failed; see the warning above")


def _cmd_gc(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation gc`: collect, then remove their artifacts and retract their facts."""
    collected = manager.gc(
        retention_days=args.retention_days,
        retain_previous=args.retain_previous,
    )
    print(f"collected {len(collected)} generation(s): {', '.join(collected) or '(none)'}")
    for generation_id, reason in sorted(manager.holds().items()):
        print(f"held, not collected: {generation_id} ({reason})")
    from recall.atomic_rescue import AtomicRescueArtifactError
    from recall.generation_rescue import remove_artifacts

    try:
        # Every generation any gc of this tenant collected, not only this one's, so an artifact
        # an earlier gc could not remove is retried: its row is gone, and no forget lists it.
        removed = remove_artifacts(set(collected) | manager.collected_generation_ids())
    except AtomicRescueArtifactError as exc:
        # The generations are gone; their artifacts are what is left, and the next gc retries.
        print(f"WARNING: {exc}; the next gc removes them")
    else:
        if removed:
            print(f"removed {removed} atomic rescue artifact(s) of the collected generation(s)")
    retracted = getattr(manager, "last_gc_facts_retracted", 0)
    if retracted > 0:
        print(f"retracted {retracted} fact(s) whose memos no generation holds any more")
    elif retracted < 0:
        print("WARNING: retracting the facts of the collected generations failed; the next gc retries it")


def _cmd_validate(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation validate`: check a built generation and mark it ready."""
    generation_validation = manager.validate(args.generation_id)
    print(
        f"ready {generation_validation.generation_id}: "
        f"{generation_validation.sources} sources, "
        f"{generation_validation.chunks} chunks"
    )


def _cmd_promote(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation promote`: build the generation's rescue, then serve it."""
    from recall import generation_promotion as promotion

    built = _serve(
        args, "promoted",
        lambda on_step: promotion.promote(
            manager, args.generation_id, _rescue_embedder(args.embedder),
            unsafe_development=args.unsafe_development_promotion, on_step=on_step,
        ),
    )
    if built:
        print(f"atomic rescue: {built}")
    print(f"active generation: {args.generation_id}")
    _report_stated_facts(manager.last_stated_facts)


def _cmd_abandon(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation abandon`: release a ready, unpromoted generation to gc."""
    manager.abandon(args.generation_id, args.reason)
    print(f"abandoned {args.generation_id}; `recall generation gc` can now reclaim it")


def _cmd_build(args: argparse.Namespace, manager: GenerationManager) -> None:
    """`recall generation build`: read the manifest, build the generation, then report drift."""
    from recall.generation_build import build_generation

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
        f"reused; run `recall generation validate {generation_stats.generation_id}`"
    )
    _report_drift_after_build(args, generation_stats.generation_id)


def _read_manifest(
    args: argparse.Namespace, environment: str
) -> tuple[IndexManifestV1, ObjectReader]:
    """The build's manifest, verified as its pins allow, and the reader for its objects."""
    from recall.lineage import IndexManifestV1, ManifestObjectV1
    from recall.manifest import (
        ExtractingS3ObjectReader,
        S3ObjectReader,
        reader_for_manifest,
    )

    # The reader is chosen AFTER the manifest is known, not before. Building the S3 reader
    # up front needs boto3 and RECALL_S3_ALLOWLIST, so a local-only user hit an S3
    # configuration error while doing nothing that involved S3.
    reader: ObjectReader | None = None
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
        manifest = IndexManifestV1.from_json(base_reader.fetch(reference).data)
        reader = ExtractingS3ObjectReader(base_reader)
    else:
        manifest_data = _verify_local_manifest(
            args.manifest,
            sha256=args.manifest_sha256,
            size=args.manifest_size,
            environment=environment,
        )
        manifest = IndexManifestV1.from_json(manifest_data)
    if reader is None:
        reader = reader_for_manifest(manifest)
    return manifest, reader


def _build_request(args: argparse.Namespace) -> BuildRequest:
    """The chunking, embedder identity and provenance a build records, from its flags."""
    from recall.generation_build import BuildRequest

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
