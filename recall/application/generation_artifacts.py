"""Prepare derived artifacts around promotion and calibration publication."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from recall import generation_rescue_store
from recall.atomic_artifact import AtomicRescueArtifactError, atomic_rescue_when_missing
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.embeddings import Embedder

_log = get_logger("generation_rescue")


def ensure_for_promotion(
    dsn: str,
    tenant: str,
    generation_id: str,
    make_embedder: Callable[[], Embedder],
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Build `generation_id`'s artifact when the rescue is active for `tenant`; None when it is not.

    Raises when it cannot, an active rescue with no root included, so the caller refuses the
    promotion: promoted without one, the
    generation would refuse every unscoped search. `env` is the environment the server resolves
    its mode from; the default is this process's. The compiled graph, when it is on for `tenant`, is
    built first, which may call the paid compile provider; that build never raises. `make_embedder`
    is called only when one of the two builds runs, so a promotion with both off loads no model.
    """
    from recall.compiled_graph.service import ensure_for_generation

    # Every promotion that can have an artifact passes here (`recall.generation_promotion`; one
    # that cannot calls `ensure_for_generation` itself), so the compiled graph is built before the
    # generation serves, whether or not the rescue is on.
    compiled = ensure_for_generation(
        dsn, tenant, generation_id, make_embedder, os.environ if env is None else env
    )
    if compiled:
        _log.info(compiled)
    root = generation_rescue_store.active_rescue_root(tenant, env)
    if root is None:
        return None
    return generation_rescue_store.build_artifact(dsn, tenant, generation_id, make_embedder(), root)


def after_publish(
    dsn: str,
    tenant: str,
    generation_id: str,
    make_embedder: Callable[[], Embedder],
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Rebuild `generation_id`'s artifact for the calibration just published, and say what happened.

    An artifact names the calibration it serves beside. Until it is rebuilt, eligible unscoped
    searches under `skip` continue without it, and under `refuse` they require it.
    The calibration is already published, so report any rebuild failure with the retry command.
    "" when the rescue is off for `tenant`.
    """
    try:
        built = ensure_for_promotion(dsn, tenant, generation_id, make_embedder, env=env)
    except Exception as exc:  # BROAD-CATCH: error-translation  # the publication stands; the operator must see this
        values = os.environ if env is None else env
        try:
            skip = atomic_rescue_when_missing(values) == "skip"
        except AtomicRescueArtifactError as policy_error:
            impact = f"Search configuration is invalid ({policy_error})."
        else:
            impact = (
                "Eligible unscoped searches continue without the rescue"
                if skip
                else "Unscoped searches refuse"
            )
            impact += " until the artifact is available."
        return (
            f"WARNING: the atomic rescue is active for tenant {tenant!r} and its artifact for "
            f"{generation_id} could not be rebuilt for the new calibration ({exc}). {impact} "
            f"Retry with `recall --tenant {tenant} generation rescue {generation_id}`"
        )
    return f"atomic rescue: {built}" if built else ""
