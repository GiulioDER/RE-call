"""Lifecycle commands for immutable blue green generations."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from recall.cli_commands._shared import _rescue_embedder

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generations import GenerationManager

T = TypeVar("T")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add generation lifecycle parsers in their established help order."""
    p_validate = sub.add_parser("validate", help="validate a built generation")
    p_validate.add_argument("generation_id")
    p_promote = sub.add_parser("promote", help="promote a ready generation")
    p_promote.add_argument("generation_id")
    p_promote.add_argument("--unsafe-development-promotion", action="store_true")
    p_abandon = sub.add_parser(
        "abandon",
        help="release a ready-but-unpromoted generation so `gc` can reclaim its rows",
    )
    p_abandon.add_argument("generation_id")
    p_abandon.add_argument(
        "--reason", default="abandoned by operator", help="recorded on the generation row"
    )
    sub.add_parser("rollback", help="atomically restore the previous generation")
    p_rescue = sub.add_parser(
        "rescue",
        help="build the atomic rescue artifact a generation serves with, under "
        "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT (the active generation by default)",
    )
    p_rescue.add_argument("generation_id", nargs="?")
    sub.add_parser("list", help="list immutable generation history")
    p_hold = sub.add_parser("hold", help="keep a generation from every gc until it is released")
    p_hold.add_argument("generation_id")
    p_hold.add_argument("--reason", required=True, help="recorded in the audit trail")
    p_release = sub.add_parser("release", help="end a generation's hold, so gc may collect it")
    p_release.add_argument("generation_id")
    p_gc = sub.add_parser("gc", help="collect expired retired generations")
    p_gc.add_argument("--retention-days", type=int, default=7)
    p_gc.add_argument("--retain-previous", type=int, default=2)
    p_stated = sub.add_parser(
        "stated-facts",
        help="record the facts a generation's memos state (RECALL_STATED_FACT_SOURCES); "
        "the active generation by default",
    )
    p_stated.add_argument("generation_id", nargs="?", default=None)


def _serve(
    args: argparse.Namespace,
    action: str,
    call: Callable[[Callable[[str, str], None]], T],
) -> T:
    from recall.atomic_artifact import AtomicRescueArtifactError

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


def _cmd_rescue(
    args: argparse.Namespace,
    manager: GenerationManager,
    make_embedder: Callable[[str], Embedder],
) -> None:
    from recall.atomic_artifact import AtomicRescueArtifactError
    from recall.generation_rescue_store import build_artifact
    from recall.rescue_build import ROOT_ENV, artifact_root

    root = artifact_root()
    if root is None:
        raise SystemExit(f"recall generation rescue needs {ROOT_ENV} set to an absolute path")
    generation_id = args.generation_id or manager.active_generation_id()
    try:
        artifact = build_artifact(
            args.dsn, args.tenant, generation_id, make_embedder(args.embedder), root
        )
        print(f"atomic rescue: {artifact}")
    except (AtomicRescueArtifactError, RuntimeError, OSError) as exc:
        raise SystemExit(f"atomic rescue not built for {generation_id}: {exc}") from exc


def _report_stated_facts(count: int, tenant: str, generation_id: str) -> None:
    if count > 0:
        print(f"stated facts: {count} recorded")
    elif count < 0:
        print(
            "WARNING: recording the facts the memos state failed; "
            "retry `recall --tenant TENANT generation stated-facts GENERATION_ID` with "
            f"tenant {tenant!r} and generation {generation_id!r}, using the same database selection"
        )


def _report_state_changes(counts: dict[str, int] | None) -> None:
    if counts is None:
        print("WARNING: recording what this activation changed failed; the log says why")
    elif counts:
        print(
            "state changes: "
            + ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in counts.items())
        )


def _cmd_list(args: argparse.Namespace, manager: GenerationManager) -> None:
    holds = manager.holds()
    for generation in manager.list_generations():
        held = generation.generation_id in holds
        print(
            f"{generation.generation_id} {generation.state.value:<18} "
            f"pipeline={generation.pipeline_fingerprint} corpus={generation.corpus_fingerprint}"
            + (f" held={holds[generation.generation_id]!r}" if held else "")
        )


def _cmd_hold(args: argparse.Namespace, manager: GenerationManager) -> None:
    manager.hold(args.generation_id, args.reason)
    print(f"held {args.generation_id}; gc keeps it until `recall generation release`")


def _cmd_release(args: argparse.Namespace, manager: GenerationManager) -> None:
    from recall.generation_types import InvalidGenerationTransition

    try:
        manager.release_hold(args.generation_id)
    except InvalidGenerationTransition as exc:
        raise SystemExit(f"not released: {exc}") from exc
    print(f"released {args.generation_id}; the next gc may collect it")


def _cmd_rollback(
    args: argparse.Namespace,
    manager: GenerationManager,
    rescue_embedder: Callable[[str], Callable[[], Embedder]] = _rescue_embedder,
) -> None:
    from recall.generation_types import InvalidGenerationTransition, NoActiveGeneration
    from recall.application import generation_promotion as promotion

    try:
        restored, built = _serve(
            args, "rolled back",
            lambda on_step: promotion.rollback(manager, rescue_embedder(args.embedder), on_step=on_step),
        )
    except (InvalidGenerationTransition, NoActiveGeneration) as exc:
        raise SystemExit(f"not rolled back: {exc}") from exc
    if built:
        print(f"atomic rescue: {built}")
    print(f"active generation: {restored}")
    _report_stated_facts(manager.last_stated_facts, args.tenant, restored)
    _report_state_changes(manager.last_state_changes)


def _cmd_stated_facts(args: argparse.Namespace, manager: GenerationManager) -> None:
    generation_id = getattr(args, "generation_id", None) or manager.active_generation_id()
    count = manager.record_stated_facts(generation_id)
    print(f"stated facts: {max(count, 0)} recorded for {generation_id}")
    if count < 0:
        raise SystemExit("recording the stated facts failed; see the warning above")


def _cmd_gc(args: argparse.Namespace, manager: GenerationManager) -> None:
    from recall.generation_types import InvalidGenerationTransition

    try:
        collected = manager.gc(
            retention_days=args.retention_days,
            retain_previous=args.retain_previous,
        )
    except InvalidGenerationTransition as exc:
        raise SystemExit(f"not collected: {exc}") from exc
    print(f"collected {len(collected)} generation(s): {', '.join(collected) or '(none)'}")
    for generation_id, reason in sorted(manager.holds().items()):
        print(f"held, not collected: {generation_id} ({reason})")
    from recall.atomic_artifact import AtomicRescueArtifactError
    from recall.generation_rescue_store import remove_artifacts

    try:
        removed = remove_artifacts(set(collected) | manager.collected_generation_ids())
    except AtomicRescueArtifactError as exc:
        print(f"WARNING: {exc}; the next gc removes them")
    else:
        if removed:
            print(f"removed {removed} atomic rescue artifact(s) of the collected generation(s)")
    retracted = getattr(manager, "last_gc_facts_retracted", 0)
    if retracted > 0:
        print(f"retracted {retracted} fact(s) whose memos no generation holds any more")
    elif retracted < 0:
        print(
            "WARNING: retracting the facts of the collected generations failed; "
            "the next gc retries it"
        )


def _cmd_promote(
    args: argparse.Namespace,
    manager: GenerationManager,
    rescue_embedder: Callable[[str], Callable[[], Embedder]] = _rescue_embedder,
) -> None:
    from recall.application import generation_promotion as promotion

    built = _serve(
        args, "promoted",
        lambda on_step: promotion.promote(
            manager, args.generation_id, rescue_embedder(args.embedder),
            unsafe_development=args.unsafe_development_promotion, on_step=on_step,
        ),
    )
    if built:
        print(f"atomic rescue: {built}")
    print(f"active generation: {args.generation_id}")
    _report_stated_facts(manager.last_stated_facts, args.tenant, args.generation_id)
    _report_state_changes(manager.last_state_changes)


def _cmd_abandon(args: argparse.Namespace, manager: GenerationManager) -> None:
    manager.abandon(args.generation_id, args.reason)
    print(f"abandoned {args.generation_id}; `recall generation gc` can now reclaim it")


def handlers() -> dict[str, Callable[..., None]]:
    return {
        "list": _cmd_list, "hold": _cmd_hold, "release": _cmd_release,
        "rollback": _cmd_rollback, "stated-facts": _cmd_stated_facts,
        "gc": _cmd_gc, "promote": _cmd_promote,
        "abandon": _cmd_abandon,
    }
