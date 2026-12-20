"""`recall calibrate` and `recall calibration`: fit, inspect and transfer calibrations."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

# Eager, NOT to defer a cost: `recall.store` is imported at module level elsewhere in the CLI
# and already pulls in psycopg and pgvector, so nothing would be saved by a function-local
# import. `register` reads these for its help strings and the handlers reuse the same bindings
# rather than importing them again.
from recall.calibration_v2 import (
    DEFAULT_MAX_CARRY_FORWARD_ERROR,
    DEFAULT_MAX_CORPUS_DELTA,
)
from recall.drift import DRIFT_SCREEN_DELTA
from recall.setup import CalibrationResult

from recall.cli_commands._shared import CALIBRATION_DOC_URL, _make_embedder, _rescue_embedder
from recall.cli_commands.calibration_admin_cmd import register_admin as _add_admin_parsers
from recall.cli_commands.calibration_admin_cmd import register_import as _add_import_parser
from recall.cli_commands.calibration_reports_cmd import (
    active_generation as _reports_active_generation,
    cmd_near_miss as _reports_cmd_near_miss,
    cmd_served_gap as _reports_cmd_served_gap,
    register_near_miss as _add_near_miss_parser,
    register_served_gap as _register_served_gap,
    serving_calibration_id as _reports_serving_calibration_id,
    tolerance as _reports_tolerance,
)

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationRepository
    from recall.calibration_v2_artifact import CalibrationArtifactV2
    from recall.embeddings import Embedder


def _rescue_after_publish(
    args: argparse.Namespace, generation_id: str, make_embedder: Callable[[], Embedder] | None = None,
) -> None:
    """Rebuild the generation's atomic rescue for the calibration just published, when it is active.

    An artifact names its calibration, so without this every unscoped search on a serving
    generation refuses after a recalibration (`recall.generation_rescue.after_publish`).
    """
    from recall.application.generation_artifacts import after_publish

    # The publication has committed, so a failed construction is reported with the retry command.
    if make_embedder is None:
        make_embedder = _rescue_embedder(args.embedder)
    line = after_publish(args.dsn, args.tenant, generation_id, make_embedder)
    if line:
        # Under --json stdout is one JSON document, which this line would break (CCA BUG-003).
        quiet = line.startswith("WARNING") or getattr(args, "json", False)
        print(line, file=sys.stderr if quiet else sys.stdout)


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Top-level `calibrate` is the INSTALL-TIME step: it fits the abstention threshold to the
    # operator's own corpus, which is the only thing that makes the shipped default meaningful.
    # The generation-bound measurement is an enterprise operation and lives under `calibration`,
    # beside the artifacts it produces.
    _add_calibrate_parser(sub)
    p_calibration = sub.add_parser("calibration", help="inspect or transfer calibration artifacts")

    p_calibration.set_defaults(_opens_db=True, func=_cmd_calibration)
    calibration_sub = p_calibration.add_subparsers(dest="calibration_cmd", required=True)
    from recall.cli_commands.query_review import register_query_review

    register_query_review(calibration_sub)
    _add_measure_parser(calibration_sub)
    _add_carry_forward_parser(calibration_sub)
    _add_drift_parser(calibration_sub)
    _add_auto_parser(calibration_sub)
    _add_near_miss_parser(calibration_sub)
    _add_served_gap_parser(calibration_sub)
    _add_admin_parsers(calibration_sub)
    _add_import_parser(calibration_sub)


def _add_calibrate_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """`recall calibrate`: the install-time fit against labelled queries."""
    p_cal = sub.add_parser(
        "calibrate",
        help="calibrate the abstention threshold for this embedder against labeled queries",
    )
    p_cal.set_defaults(_opens_db=True, func=_cmd_calibrate)
    p_cal.add_argument("queries", help="JSON list of {query, answerable, relevant_ids} entries")
    p_cal.add_argument(
        "--corpus", default=None, help="corpus dir (default: the built-in eval corpus)"
    )
    p_cal.add_argument("--out", default=None, help="output path (default: calibration.json)")


def _add_measure_parser(
    calibration_sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """`recall calibration calibrate`: a calibration bound to one generation."""
    p_cal_measure = calibration_sub.add_parser(
        "calibrate", help="measure a calibration bound to one immutable generation"
    )
    p_cal_measure.add_argument("--generation", required=True)
    p_cal_measure.add_argument("--queries", dest="query_file", required=True)
    p_cal_measure.add_argument("--publish", action="store_true")


def _add_carry_forward_parser(
    calibration_sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """`recall calibration carry-forward`."""
    p_cal_carry = calibration_sub.add_parser(
        "carry-forward",
        help="re-verify a published threshold against a rebuilt generation, without refitting it",
    )
    p_cal_carry.add_argument(
        "--generation", required=True, help="the NEW generation to bind the threshold to"
    )
    p_cal_carry.add_argument(
        "--from",
        dest="parent_calibration_id",
        default=None,
        help="calibration to carry forward (default: this tenant's most recently published one "
        "on another generation)",
    )
    p_cal_carry.add_argument(
        "--max-corpus-delta",
        type=float,
        default=None,
        help=f"refuse if more than this fraction of sources changed (default "
        f"{DEFAULT_MAX_CORPUS_DELTA}). Lower it per tenant; the default is a ceiling on the "
        f"mechanism, not a measured safe distance",
    )
    p_cal_carry.add_argument(
        "--max-error",
        type=float,
        default=None,
        help=f"reject if the inherited threshold misclassifies more than this fraction of either "
        f"labelled class on the new generation (default {DEFAULT_MAX_CARRY_FORWARD_ERROR}). This "
        f"is the check separability cannot make. A looser value serves here, but an export of "
        f"the result will not import elsewhere: import judges at no more than the default",
    )
    p_cal_carry.add_argument("--publish", action="store_true")


def _screen_delta(value: str) -> float:
    error_message = "must be a finite fraction between 0 and 1"
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(error_message) from exc
    if not 0.0 <= fraction <= 1.0:
        raise argparse.ArgumentTypeError(error_message)
    return fraction


def _add_drift_parser(calibration_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """`recall calibration drift`."""
    p_cal_drift = calibration_sub.add_parser(
        "drift",
        help="ask whether the corpus has moved far enough to need recalibrating",
    )
    # Exactly one of the two, enforced by argparse rather than by a runtime check, because the
    # difference is not a preference: a generation can be probed and a directory cannot.
    drift_target = p_cal_drift.add_mutually_exclusive_group(required=True)
    drift_target.add_argument(
        "--generation",
        default=None,
        help="an already-built generation to compare and, unless --no-probe, to re-score against",
    )
    drift_target.add_argument(
        "--path",
        default=None,
        help="a live corpus directory. Compared, never probed: nothing has indexed it yet, so the "
        "strongest verdict this can reach is a recommendation",
    )
    p_cal_drift.add_argument(
        "--glob", default=None, help="glob for --path (default: the indexing default)"
    )
    p_cal_drift.add_argument(
        "--screen-delta",
        type=_screen_delta,
        default=None,
        help=f"corpus delta below which no probe is spent (default {DRIFT_SCREEN_DELTA}). Low on "
        f"purpose: firing costs one probe, staying quiet costs a threshold that has silently "
        f"stopped deciding, and the smallest measured failure was at a delta of 0.945 "
        f"(docs/preregistrations/2026-08-21-calibration-drift-trigger.md)",
    )
    p_cal_drift.add_argument(
        "--no-probe",
        dest="probe",
        action="store_false",
        help="screen only. A triggered screen can report RECALIBRATE_RECOMMENDED at most. "
        "With --strict, a recommendation exits with status 1",
    )
    p_cal_drift.add_argument("--json", action="store_true", help="machine-readable report")
    p_cal_drift.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when recalibration is recommended or required, for use in CI",
    )


def _add_auto_parser(calibration_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """`recall calibration auto`."""
    p_cal_auto = calibration_sub.add_parser(
        "auto",
        help="re-establish a certified calibration on a rebuilt generation without asking for "
        "labels: carry the threshold forward, or refit it on the same stored evidence",
    )
    p_cal_auto.add_argument("--generation", required=True)
    p_cal_auto.add_argument(
        "--no-publish",
        dest="publish",
        action="store_false",
        help="write the artifact but leave it a draft, so an operator chooses when it serves",
    )
    p_cal_auto.add_argument("--json", action="store_true")


def _add_served_gap_parser(
    calibration_sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Compatibility wrapper retaining the original parser type binding."""
    _register_served_gap(calibration_sub, tolerance_type=_tolerance)


#: The `recall calibration` subcommands either store serves, through `recall.calibration_admin`.
#: The rest are bound to PostgreSQL generations and labelled query sets, which a lite file does not have.
_ADMIN_COMMANDS = frozenset({"list", "show", "export"})


def _cmd_calibration_admin(args: argparse.Namespace) -> None:
    """`recall calibration list`, `show` and `export`, on whichever store the DSN names."""
    from recall.cli_commands.calibration_admin_cmd import cmd_admin

    cmd_admin(args)


def _refuse_on_lite(args: argparse.Namespace) -> NoReturn:
    """`recall calibration` on a `sqlite:///` DSN for a subcommand only PostgreSQL serves: refused by name."""
    from recall.backends import lite_route_refusal
    from recall.runtime_route import resolve_runtime_route

    route = getattr(args, "_runtime_route", None) or resolve_runtime_route()
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    if args.calibration_cmd == "near-miss":
        raise SystemExit(
            f"recall calibration near-miss: not available on a lite store ({args.dsn}). A lite "
            "store measures its own near-miss coverage every time it calibrates and reports it "
            "in recall_calibration_status and beside every `recall search`; scoring a held-out "
            "near-miss set needs the full (PostgreSQL) install."
        )
    raise SystemExit(
        f"recall calibration {args.calibration_cmd}: not available on a lite store ({args.dsn}). A lite "
        "store calibrates itself when it is indexed (`recall index`, `recall setup --lite`, or "
        "recall_index over MCP; recall_calibration_run refits it on demand); generations, "
        "carry-forward, drift and labelled query sets need the full "
        "(PostgreSQL) install. `recall calibration list`, `show` and `export` work here."
    )


def _cmd_calibration(args: argparse.Namespace) -> None:
    from recall.backends import is_lite_dsn
    from recall.calibration_v2 import CalibrationError, CalibrationRepository
    from recall.runtime_route import generations_table_refusal

    if args.calibration_cmd in _ADMIN_COMMANDS:
        _cmd_calibration_admin(args)
        return
    if is_lite_dsn(args.dsn):
        _refuse_on_lite(args)
    if (refusal := generations_table_refusal(getattr(args, "table", None), "recall calibration")) is not None:
        raise SystemExit(refusal)
    repository = CalibrationRepository(args.dsn, args.tenant)
    try:
        if args.calibration_cmd == "import":
            _cmd_calibration_import(args, repository)
        elif args.calibration_cmd == "near-miss":
            _cmd_near_miss(args, repository)
        elif args.calibration_cmd == "served-gap":
            _cmd_served_gap(args, repository)
        elif args.calibration_cmd == "calibrate":
            _cmd_calibration_calibrate(args, repository)
        elif args.calibration_cmd == "carry-forward":
            _cmd_carry_forward(args, repository)
        elif args.calibration_cmd == "drift":
            _cmd_drift(args, repository)
        elif args.calibration_cmd == "auto":
            _cmd_auto(args, repository)
        else:  # unreachable while argparse constrains the choices, but never guess a default
            raise SystemExit(f"unknown calibration subcommand: {args.calibration_cmd}")
    except CalibrationError as exc:
        raise SystemExit(str(exc)) from exc


def _cmd_calibration_import(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """`recall calibration import`: store a bundle once the operator's labels re-score it."""
    from recall.cli_commands.calibration_admin_cmd import cmd_import

    # Keep the original module binding as the monkeypatch seam used by callers and tests.
    cmd_import(args, repository, make_embedder=_make_embedder)


def _cmd_calibration_calibrate(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """`recall calibration calibrate`: fit on one generation, and publish it if asked."""
    from recall.calibration_v2 import load_query_set

    labels, _digest = load_query_set(args.query_file)
    embedder = _make_embedder(args.embedder)
    artifact = repository.calibrate(args.generation, labels, embedder)
    if args.publish:
        artifact = repository.publish(artifact.calibration_id)
        _rescue_after_publish(args, artifact.generation_id, lambda: embedder)
    print(f"calibration: {artifact.calibration_id}")
    print(f"status: {artifact.status.value}")
    print(f"generation: {artifact.generation_id}")
    print(f"pipeline: {artifact.pipeline_fingerprint}")
    print(f"corpus: {artifact.corpus_fingerprint}")
    print(f"queries: {artifact.query_set_digest}")
    from recall.calibration_near_miss import coverage_summary

    # Fail-open: the fit is saved; an unreadable optional report must not fail the command.
    print(coverage_summary(repository.near_miss_coverage, artifact.calibration_id)[1])


def _cmd_carry_forward(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """`recall calibration carry-forward`: re-verify, refuse if it no longer certifies, publish."""
    bound = (
        DEFAULT_MAX_CORPUS_DELTA
        if args.max_corpus_delta is None
        else args.max_corpus_delta
    )
    error_bound = (
        DEFAULT_MAX_CARRY_FORWARD_ERROR
        if args.max_error is None
        else args.max_error
    )
    embedder = _make_embedder(args.embedder)
    artifact = repository.carry_forward(
        args.generation,
        embedder,
        parent_calibration_id=args.parent_calibration_id,
        max_corpus_delta=bound,
        max_error=error_bound,
    )
    _print_carry_forward(artifact, bound, error_bound)
    if not artifact.certified:
        print(f"NOT certified: {artifact.certification_reason}")
        raise SystemExit(
            "the inherited threshold no longer certifies on this generation; "
            "the evidence is retained as a rejected artifact. Recalibrate with "
            "`recall calibration calibrate`."
        )
    if args.publish:
        artifact = repository.publish(artifact.calibration_id)
        _rescue_after_publish(args, artifact.generation_id, lambda: embedder)
        print(f"published: {artifact.calibration_id}")


def _print_carry_forward(artifact: CalibrationArtifactV2, bound: float, error_bound: float) -> None:
    """The carried artifact, its corpus delta, and how the inherited threshold decides here."""
    provenance = dict(artifact.carry_forward or {})
    print(f"calibration: {artifact.calibration_id}")
    print(f"status: {artifact.status.value}")
    print(f"generation: {artifact.generation_id}")
    print(f"carried forward from: {provenance.get('parent_calibration_id')}")
    print(
        f"corpus delta: {provenance.get('corpus_delta'):.4f} "
        f"(+{provenance.get('sources_added')} "
        f"-{provenance.get('sources_removed')} "
        f"~{provenance.get('sources_modified')} "
        f"of {provenance.get('sources_union')} sources, bound {bound})"
    )
    print(f"inherited threshold: {artifact.threshold}")
    # Printed next to the inherited number precisely because it is NOT applied. An
    # operator watching these two diverge over a chain of rebuilds has the warning
    # that the next carry-forward is the one that will fail.
    print(f"a refit here would have chosen: {provenance.get('refit_threshold')}")
    print(
        f"separability on this generation: {artifact.separability:.4f} "
        f"CI [{artifact.separability_ci[0]:.4f}, {artifact.separability_ci[1]:.4f}] "
        f"over {artifact.n_answerable} answerable / "
        f"{artifact.n_unanswerable} unanswerable"
    )
    # Printed beside separability because they answer a different question and can
    # disagree with it: an ordering can stay perfect while the fixed cut stops
    # deciding anything. Reading only the AUC is how that gets missed.
    print(
        f"at the inherited threshold: false abstain "
        f"{provenance.get('false_abstain_rate', 0.0):.1%} of {artifact.n_answerable}, "
        f"false confirm {provenance.get('false_confirm_rate', 0.0):.1%} of "
        f"{artifact.n_unanswerable} (bound {error_bound:.1%})"
    )


def _cmd_drift(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """`recall calibration drift`: screen the corpus delta, probing only when it is worth it."""
    if args.path is None and args.glob is not None:
        raise SystemExit("--glob requires --path")
    from recall.drift import (
        corpus_objects_for_directory,
        evaluate_drift,
    )

    screen = (
        DRIFT_SCREEN_DELTA if args.screen_delta is None else args.screen_delta
    )
    # A FACTORY, not an embedder. `evaluate_drift` calls it only if it reaches the
    # probe, so a delta below the screen (the common case on a live corpus) costs no
    # model load at all: seconds on a warm machine, a download on a cold one.
    probing = args.probe and args.generation is not None
    drift_report = evaluate_drift(
        repository,
        generation_id=args.generation,
        corpus_objects=(
            corpus_objects_for_directory(args.path, args.glob)
            if args.path is not None
            else None
        ),
        candidate_label=args.path or args.generation,
        embedder=(lambda: _make_embedder(args.embedder)) if probing else None,
        screen_delta=screen,
        probe=args.probe,
    )
    print(
        json.dumps(drift_report.to_dict(), indent=2)
        if args.json
        else drift_report.format()
    )
    if args.strict and drift_report.needs_action:
        raise SystemExit(1)


def _cmd_auto(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """`recall calibration auto`: carry forward or refit without labels; exit 1 only on failure."""
    from recall.drift import auto_recalibrate

    @cache
    def make_embedder() -> Embedder:
        return _make_embedder(args.embedder)

    outcome = auto_recalibrate(
        repository,
        args.generation,
        make_embedder,
        publish=args.publish,
    )
    if outcome.published:
        _rescue_after_publish(args, args.generation, make_embedder)
    if args.json:
        print(json.dumps(outcome.to_dict(), indent=2))
    else:
        print(f"action: {outcome.action}")
        print(f"calibration: {outcome.calibration_id or 'none'}")
        print(f"published: {'yes' if outcome.published else 'no'}")
        print(f"reason: {outcome.reason}")
    # `failed` is the only exit-1 case. `skipped` is a correct, expected outcome for a
    # tenant whose first calibration has not been made yet, and exiting non-zero on it
    # would make a post-index hook look broken on every fresh install.
    if outcome.action == "failed":
        raise SystemExit(1)


def _tolerance(value: str) -> float:
    """Compatibility wrapper for the served-gap argparse type."""
    return _reports_tolerance(value)


def _active_generation(args: argparse.Namespace) -> str:
    """Compatibility wrapper for report callers that patch this module binding."""
    return _reports_active_generation(args)


def _serving_calibration_id(
    args: argparse.Namespace, repository: CalibrationRepository, active: str | None = None
) -> str:
    """Compatibility wrapper preserving the report helper's original patch seam."""
    return _reports_serving_calibration_id(
        args, repository, active, get_active_generation=_active_generation
    )


def _cmd_served_gap(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """Compatibility wrapper for the extracted served-gap command."""
    _reports_cmd_served_gap(
        args,
        repository,
        make_embedder=_make_embedder,
        get_active_generation=_active_generation,
        get_serving_calibration_id=_serving_calibration_id,
    )


def _cmd_near_miss(args: argparse.Namespace, repository: CalibrationRepository) -> None:
    """Compatibility wrapper for the extracted near-miss command."""
    _reports_cmd_near_miss(
        args,
        repository,
        make_embedder=_make_embedder,
        get_serving_calibration_id=_serving_calibration_id,
    )


def _cmd_calibrate(args: argparse.Namespace) -> None:
    from recall.calibration import ENV_VAR
    from recall.runtime_route import throwaway_table_refusal
    from recall.setup import calibrate_from_files

    if (refusal := throwaway_table_refusal(
        getattr(args, "table", None), getattr(args, "tenant", None), "recall calibrate"
    )) is not None:
        raise SystemExit(refusal)
    try:
        calibration_result: CalibrationResult = calibrate_from_files(
            dsn=args.dsn,
            # The SPEC the operator typed (`fastembed`, `voyage:voyage-4`), not a built
            # embedder's `.name`.
            #
            # ⛔ This used to pass `_make_embedder(args.embedder).name`, and that round trip does
            # not close: `fastembed` builds an embedder whose `.name` is
            # `BAAI/bge-small-en-v1.5`, which `resolve_embedder` cannot parse, because a bare
            # model name is not one of the accepted spellings. So `recall calibrate` failed for
            # the DEFAULT embedder -- the exact command the site and README hand a new user --
            # with `unknown embedder: 'BAAI/bge-small-en-v1.5'`. A name is what an embedder calls
            # itself; a spec is how you ask for one. They are not the same string and only one of
            # them is an input.
            #
            # Passing the spec also stops the model being loaded twice: this used to build the
            # embedder here and `calibrate_from_files` built it again, which for a 1.3 GB local
            # ONNX model is a real cost paid for nothing.
            embedder_name=args.embedder,
            queries_path=Path(args.queries),
            corpus_dir=Path(args.corpus) if args.corpus else None,
            out=Path(args.out) if args.out else None,
        )
    except ValueError as exc:
        # Printed, not swallowed. `raise SystemExit(2) from exc` alone exits with code 2 and NO
        # output on either stream -- `from exc` sets the cause for a traceback that is never
        # rendered, because SystemExit prints nothing. Every one of these ValueErrors is an
        # operator-fixable message ("queries file needs at least one answerable AND one
        # unanswerable entry", "unknown embedder: ..."), so the one case that most needs the text
        # was the one case that discarded it.
        raise SystemExit(f"calibration failed: {exc}") from exc
    measured = calibration_result.report
    cal = calibration_result.calibration
    path = calibration_result.path
    print(f"embedder:  {cal.embedder}")
    print(f"threshold: {cal.threshold} (scale {cal.scale})")
    sep = "n/a" if cal.separability is None else f"{cal.separability:.3f}"
    ci = cal.separability_ci
    # The interval, not just the point, because the bar is applied to its lower bound — a
    # reader who sees only "0.95" cannot reconstruct why a certification failed.
    sep_ci = "" if ci is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    print(
        f"separability (AUC): {sep}{sep_ci} over {cal.n_answerable} answerable / "
        f"{cal.n_unanswerable} unanswerable"
    )
    print(
        f"FCR at default 0.50: {measured.fcr_at_050:.2f} -> at calibrated: "
        f"{measured.fcr_at_suggested:.2f}"
    )
    print(f"saved: {path}")
    # ⛔ This used to print "searches load calibration.json by default — set RECALL_CALIBRATION=…
    # for this file to be used". BOTH halves are false, and the sentence sent an operator who had
    # just calibrated correctly off to set a variable that changes nothing.
    #
    # `_cmd_search` sets `calibration = None` unconditionally and deliberately (see the comment
    # there): a legacy artifact carries no tenant, generation, pipeline, corpus or query-set
    # binding, so passing one would set `calibration_status="legacy_unbound"` and make a STRICT
    # policy refuse searches on a deployment that has a properly certified calibration. The file
    # is therefore never consulted by the search path, with or without the variable.
    #
    # It is also keyed under `embedder.name` (`BAAI/bge-small-en-v1.5`) while the trust path looks
    # a calibration up by PROFILE ID (`bge-small-symmetric-v1`), so `load_for` would reject it as
    # belonging to a different embedder even if something did consult it. Two independent reasons,
    # and neither is visible from a successful run -- which is why the note has to say so.
    #
    # Where install-time calibration should bind is an open design question, recorded in
    # `_cmd_search`. Until it is answered, the honest thing is to say what this file is (a
    # measurement you can read) and what it is not (a setting that takes effect).
    print(
        "\nnote: this file is a MEASUREMENT, not a setting. The search path does not load it —\n"
        f"      not by default and not via {ENV_VAR}, which is why no such instruction follows.\n"
        "      To make a threshold actually serve, bind one to an immutable generation:\n"
        "        recall --tenant T calibration calibrate --generation G --queries FILE --publish\n"
        "      Read this file to judge whether your corpus separates at all; see\n"
        f"      {CALIBRATION_DOC_URL}."
    )

    # Exit non-zero on a threshold the data does not support. The file is still written: the
    # artifact records `certified: false` and the reason, and refusing to write would destroy
    # the evidence of WHY. What changes is that a calibration step can now fail — measured on
    # LongMemEval, an uncertified threshold refused 44% of the questions retrieval had just
    # answered correctly, and neither the API nor the file said anything was wrong.
    if cal.certified is False:
        print(f"\nNOT CERTIFIED: {cal.certification_reason}", file=sys.stderr)
        print(
            "Saved anyway — there is no better threshold for this data — but abstention on "
            "this corpus is not trustworthy. Do NOT read an abstention as evidence that the "
            "answer is absent.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if cal.certified is None:
        print(f"\nnot judged: {cal.certification_reason}", file=sys.stderr)
