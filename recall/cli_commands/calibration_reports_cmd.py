"""Read-only near-miss and served-gap calibration reports."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Callable

from recall.security_policy import source_policy_configured

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationRepository
    from recall.embeddings import Embedder

SERVED_GAP_DEFAULT_K = 5


def register_near_miss(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the near-miss report command."""
    parser = commands.add_parser(
        "near-miss",
        help="score held-out in-domain near-miss questions against a calibration; a report, "
        "never a gate (without --queries, print the stored report)",
    )
    parser.add_argument(
        "--calibration", dest="calibration_id", default=None,
        help="calibration to measure (default: the one serving the active generation)",
    )
    parser.add_argument(
        "--queries", dest="query_file", default=None,
        help="JSON array of {query, answerable: false}, reviewed by a person and held out from "
        "any fit; its text is never stored, only its digest",
    )
    parser.add_argument(
        "--no-record", dest="record", action="store_false",
        help="measure and print without appending the report to the audit ledger",
    )
    parser.add_argument("--json", action="store_true")


def tolerance(value: str) -> float:
    """Parse a finite nonnegative tolerance."""
    import math

    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not (math.isfinite(number) and number >= 0):
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {value!r}")
    return number


def register_served_gap(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    tolerance_type: Callable[[str], float] = tolerance,
) -> None:
    """Register the served-gap report command."""
    parser = commands.add_parser(
        "served-gap",
        help="compare the best cosine serving returns with the exact best cosine calibration "
        "samples, over the calibration's own labelled queries; a report, never a gate",
    )
    parser.add_argument(
        "--calibration", dest="calibration_id", default=None,
        help="calibration to measure (default: the one serving the active generation)",
    )
    from recall.served_gap import DEFAULT_TOLERANCE

    parser.add_argument(
        "-k", type=int, default=SERVED_GAP_DEFAULT_K,
        help="hits served per search (default %(default)s)",
    )
    parser.add_argument(
        "--tolerance", type=tolerance_type, default=None,
        help=f"maxima closer than this agree (default {DEFAULT_TOLERANCE}); widen it for an "
        "embedder whose repeated calls differ",
    )
    parser.add_argument("--json", action="store_true")


def active_generation(args: argparse.Namespace) -> str:
    from recall.generations import GenerationManager, NoActiveGeneration

    try:
        return GenerationManager(args.dsn, args.tenant).active_generation_id()
    except NoActiveGeneration as exc:
        raise SystemExit(f"no active generation for tenant {args.tenant!r}; pass --calibration") from exc


def serving_calibration_id(
    args: argparse.Namespace,
    repository: CalibrationRepository,
    active: str | None = None,
    *,
    get_active_generation: Callable[[argparse.Namespace], str] = active_generation,
) -> str:
    """Resolve explicit calibration or the certified artifact serving the active generation."""
    from recall.calibration_v2 import CalibrationStatus

    if args.calibration_id is not None:
        return str(args.calibration_id)
    resolution = repository.resolve(
        get_active_generation(args) if active is None else active
    )
    if resolution.status is not CalibrationStatus.CERTIFIED or resolution.artifact is None:
        raise SystemExit(
            f"the active generation's calibration is {resolution.status.value}, not serving a "
            "certified threshold; pass --calibration to measure a specific artifact"
        )
    return resolution.artifact.calibration_id


def cmd_served_gap(
    args: argparse.Namespace,
    repository: CalibrationRepository,
    *,
    make_embedder: Callable[[str], Embedder],
    get_active_generation: Callable[[argparse.Namespace], str],
    get_serving_calibration_id: Callable[..., str],
) -> None:
    """Compare served results with exact calibration samples; this is never a gate."""
    import os

    from recall.decision_ledger import LEDGER_ENV, REVIEW_TENANTS_ENV
    from recall.generation_store import GenerationStore
    from recall.served_gap import describe
    from recall.trust_policy import TrustPolicy
    from recall.application.trusted_retrieval import _retrieve_trusted

    active = get_active_generation(args)
    calibration_id = get_serving_calibration_id(args, repository, active)
    generation_id = repository.get(calibration_id).generation_id
    if generation_id != active:
        raise SystemExit(
            f"calibration {calibration_id} is bound to {generation_id}, which is not the active "
            "generation; serving searches only the active one, so the two would not be comparable"
        )
    if source_policy_configured():
        raise SystemExit(
            "recall calibration served-gap: RECALL_SOURCE_POLICY_FILE is set, and a served search "
            "under a source policy depends on the caller's access context, which a CLI run does not "
            "have; the diagnostic measures unconstrained searches only. Unset it to run."
        )
    embedder = make_embedder(args.embedder)
    env = {**os.environ, LEDGER_ENV: "0", REVIEW_TENANTS_ENV: ""}
    policy = TrustPolicy.from_env(env)
    store = GenerationStore(args.dsn, embedder.dim, tenant=args.tenant)

    def search(query: str) -> tuple[float | None, bool]:
        result = _retrieve_trusted(
            store, embedder, query, None, args.k, None, policy, env=env
        ).result
        scores = [hit.cosine for hit in result.hits]
        return (max(scores) if scores else None), bool(result.abstained)

    try:
        report = repository.served_gap(calibration_id, embedder, search, tolerance=args.tolerance)
    finally:
        store.close()
    if get_active_generation(args) != generation_id:
        raise SystemExit(
            f"the active generation moved off {generation_id} while served-gap ran; the served "
            "and exact sides read different generations, so no report is printed. Run it again."
        )
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return
    print(f"calibration: {calibration_id}")
    print(f"generation: {generation_id}")
    print(f"labelled queries: {report['n']} (searched at k={args.k} through the shared retrieval path)")
    print(describe(report))
    for flip in report["flips"]:
        kind = "answerable" if flip["answerable"] else "unanswerable"
        print(f"  flip: {kind} query, exact {flip['exact']}, served {flip['served']}")


def cmd_near_miss(
    args: argparse.Namespace,
    repository: CalibrationRepository,
    *,
    make_embedder: Callable[[str], Embedder],
    get_serving_calibration_id: Callable[..., str],
) -> None:
    """Measure or print the near-miss certificate; this is never a gate."""
    from recall.calibration_v2 import load_query_set
    from recall.calibration_near_miss_certificate import CERTIFICATE_POPULATION, describe

    calibration_id = get_serving_calibration_id(args, repository)
    if args.query_file is None:
        try:
            report = repository.near_miss_report(calibration_id)
        except Exception as exc:  # BROAD-CATCH: fail-open when the optional report is unavailable
            if args.json:
                print(json.dumps({"calibration_id": calibration_id, "near_miss_certificate": None,
                                  "error": type(exc).__name__}, indent=2))
                return
            print(f"calibration: {calibration_id}")
            print(f"near-miss certificate unavailable: the stored report could not be read "
                  f"({type(exc).__name__})")
            return
    else:
        labels, _digest = load_query_set(args.query_file)
        report = repository.measure_near_miss(
            calibration_id, labels, make_embedder(args.embedder), record=args.record
        )
    if args.json:
        print(json.dumps({"calibration_id": calibration_id, "near_miss_certificate": report},
                         indent=2, default=str))
        return
    print(f"calibration: {calibration_id}")
    if report is not None:
        print(f"generation: {report.get('generation_id')}")
        print(f"near-miss set: {report.get('query_set_digest')}")
        rate = report.get("false_confirm_rate")
        if rate is not None:
            print(f"false confirm at the threshold: {rate:.1%} of {report['in_vocabulary']['n']}")
        print(f"certificate: {report.get('certification_reason')}")
    print(describe(report))
    print(f"the calibration's own certificate: {CERTIFICATE_POPULATION}")
    if args.query_file is not None:
        print("recorded in the audit ledger" if args.record else "not recorded (--no-record)")
