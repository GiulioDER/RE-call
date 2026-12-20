"""Make a generation serve, with what it needs to serve built first.

`GenerationManager.promote` and `rollback` swap the active pointer in one transaction (ADR 0002).
What a generation needs before it serves is built here, outside that transaction, because a build
embeds and can take minutes: its compiled graph when that is on for the tenant, and its atomic
rescue artifact (`recall.application.generation_artifacts.ensure_for_promotion`), which raises to refuse the
promotion when it cannot be built. The transaction then checks the artifact is there, so a caller
that skips this module is refused rather than served without one.

A certified promotion builds the rescue whenever it is active. A development promotion builds it
only for a generation with a certified calibration, the only kind an artifact can serve beside;
without one it builds the compiled graph alone. The settings are read from `manager.rescue_env`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from recall.generation_types import NoActiveGeneration

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generations import GenerationManager

__all__ = ["promote", "rollback"]


def promote(
    manager: GenerationManager,
    generation_id: str,
    make_embedder: Callable[[], Embedder],
    *,
    unsafe_development: bool | None = None,
    on_step: Callable[[str, str], None] | None = None,
) -> str:
    """Build what `generation_id` needs, then promote it; returns what the rescue build reported.

    `unsafe_development` is an operator's explicit consent to a development promotion, which
    `GenerationManager.promote` checks against the serving environment; None takes the mode that
    environment requires. `on_step` is called with the step and the generation id: "rescue" before
    the builds and "promote" before the transaction, so a caller can say which one failed.
    Exceptions propagate unchanged.
    """
    step = on_step or (lambda _name, _generation_id: None)
    step("rescue", generation_id)
    built = _prepare(manager, generation_id, make_embedder)
    step("promote", generation_id)
    manager.promote(
        generation_id,
        unsafe_development=(
            not manager.certification_required if unsafe_development is None else unsafe_development
        ),
    )
    return built


def rollback(
    manager: GenerationManager,
    make_embedder: Callable[[], Embedder],
    *,
    on_step: Callable[[str, str], None] | None = None,
) -> tuple[str, str]:
    """Build what the previous generation needs, then restore it; returns it and the rescue report.

    The target is read before the build and passed as `expected_target`, so a promote landing
    during the build refuses the rollback instead of activating a generation nothing built for.
    `on_step` is called with "rescue" and then "rollback", each with the target.
    """
    target = manager.previous_generation_id()
    if target is None:
        raise NoActiveGeneration("this tenant has no previous generation to roll back to")
    step = on_step or (lambda _name, _generation_id: None)
    step("rescue", target)
    built = _prepare(manager, target, make_embedder)
    step("rollback", target)
    return manager.rollback(expected_target=target), built


def _prepare(manager: GenerationManager, generation_id: str, make_embedder: Callable[[], Embedder]) -> str:
    """Build the compiled graph and, where an artifact can serve, the atomic rescue."""
    from recall.application import generation_artifacts
    from recall.rescue_build import rescue_active

    env = manager.rescue_env
    if (
        manager.certification_required
        or not rescue_active(manager.tenant_id, env)
        or manager.calibration_status_for(generation_id) == "certified"
    ):
        built = generation_artifacts.ensure_for_promotion(
            manager.dsn, manager.tenant_id, generation_id, make_embedder, env=env
        )
        return built or ""
    from recall.compiled_graph.service import ensure_for_generation

    ensure_for_generation(manager.dsn, manager.tenant_id, generation_id, make_embedder, env)
    return ""
