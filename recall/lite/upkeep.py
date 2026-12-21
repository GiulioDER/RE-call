"""Shared upkeep after Lite indexing and refresh.

A write changes a lite store's corpus, and what is derived from the corpus has to follow it before a
search can rely on the store again. `after_write` brings it all along, in this order:

| step | what it keeps current | stage named on failure |
|---|---|---|
| calibrate | the calibration in force (`ensure_calibrated`: carry forward, or refit) | `calibration` |
| embedder spec | the embedder the store resolves (`LiteStore.record_embedder_spec`), when one is named | `embedder spec` |
| stated facts | the facts the memos state (`reconcile_stated_facts`, whose report says what failed) | none |
| rescue artifact | the atomic rescue artifact and the compiled graph (`ensure_rescue_artifact`) | `atomic rescue` |
| semantic graph | the navigation graph (`LiteStore.rebuild_semantic_graph`), when asked | `semantic graph` |

The rescue artifact names the calibration in force and describes the write's bookkeeping, so it
follows both, and a failed build cannot skip either. The graph is last, so a failed build skips
none of the others (CCA STAKES-001, the owner's decision of 2026-11-15).

`after_write` puts exceptions from calibration, embedder recording, rescue and graph upkeep in
`Upkeep.failure` and stops at that stage. Stated-facts reconciliation reports its errors in
`Upkeep.stated` and upkeep continues. Callers decide how to report those outcomes. Setup records
its embedder spec after its refresh succeeds.

`is_current` checks the stated-facts marker, semantic graph and any configured atomic rescue
artifact when refresh considers skipping an unchanged folder.

A calibration fit that is not a write (`recall.lite.calibration.run_report`, the background refit)
builds the rescue artifact itself.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.lite.calibration import _RefitJob, _UpkeepRequest
    from recall.embeddings import Embedder
    from recall.lite.atomic import BuildReport
    from recall.lite.calibration import CalibrationOutcome
    from recall.lite.store import LiteStore
    from recall.stated_facts import StatedFactsReport

__all__ = [
    "ATOMIC_RESCUE", "CALIBRATION", "EMBEDDER_SPEC", "SEMANTIC_GRAPH",
    "Upkeep", "after_write", "is_current", "stated_marker",
]

_log = logging.getLogger(__name__)

CALIBRATION = "calibration"
EMBEDDER_SPEC = "embedder spec"
ATOMIC_RESCUE = "atomic rescue"
SEMANTIC_GRAPH = "semantic graph"


@dataclass
class Upkeep:
    """What one `after_write` did. A step that did not run leaves its field None."""

    calibration: CalibrationOutcome | None = None
    stated: StatedFactsReport | None = None
    #: The rescue build's report; None also while the rescue is off.
    atomic: BuildReport | None = None
    #: The corpus the semantic graph was verified for, read in the same snapshot as that check.
    generation_id: str | None = None
    corpus_version: int | None = None
    #: The stage that failed, and its exception; the steps after it did not run.
    failure: tuple[str, Exception] | None = None


def after_write(
    store: LiteStore,
    embedder: Embedder,
    *,
    env: Mapping[str, str] | None = None,
    write_env: Mapping[str, str] | None = None,
    background_calibration: bool = False,
    roots: Sequence[Path] | None = None,
    record_spec: str | None = None,
    record_profile: str | None = None,
    graph: bool = False,
    progress: Callable[[Upkeep], None] | None = None,
    erasure: bool = False,
) -> Upkeep:
    """Bring everything derived from `store`'s corpus up to its last write. See the module docstring.

    `env` is the environment a background refit and the rescue artifact are built under (None: the
    process environment); `write_env` is where the stated facts' controller DSN is read
    (`reconcile_stated_facts`); `roots` are the memo folders the facts are stated for.
    `record_spec` and `record_profile` are recorded as the store's embedder, with `embedder`'s
    model and width. `graph` also rebuilds the semantic graph, and verifies it for the corpus as it
    is when the build ends. `progress` receives the partial result after calibration and
    after stated-facts reconciliation. Erasure upkeep uses the store's existing embedding binding,
    captured with the calibration snapshot, before it embeds anything.
    """
    # Looked up at each call, from their modules, so a test that replaces one replaces it here.
    from recall.lite.atomic import ensure_rescue_artifact
    from recall.calibration_v2 import CalibrationStatus
    from recall.embedding_core import profile_lineage_mismatch
    from recall.lite.calibration import CalibrationOutcome, ensure_calibrated
    from recall.lite.refresh_state import profile_mismatch
    from recall.stated_facts import reconcile_stated_facts

    done = Upkeep()
    try:
        snapshot = store.calibration_snapshot() if erasure else None
        if snapshot is not None:
            bound, recorded_profile = snapshot.binding
            settings = os.environ if env is None else env
            restore = profile_mismatch(recorded_profile, settings.get("RECALL_EMBED_PROFILE", "").strip())
            if restore is not None:
                done.calibration = CalibrationOutcome(
                    CalibrationStatus.STALE, f"The stored embedding profile differs. {restore}, then run `recall lite refresh`.",
                )
                return done
            if mismatch := profile_lineage_mismatch(embedder, recorded_profile):
                done.calibration = CalibrationOutcome(CalibrationStatus.STALE, mismatch)
                return done
            if bound is not None and bound != (str(embedder.name), int(embedder.dim)):
                done.calibration = CalibrationOutcome(
                    CalibrationStatus.STALE,
                    f"The store is bound to the model {bound[0]!r}, not {embedder.name!r}. Run `recall lite refresh`.",
                )
                return done
        done.calibration = ensure_calibrated(store, embedder, background=background_calibration, env=env, snapshot=snapshot)
    except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
        done.failure = (CALIBRATION, exc)
        return done
    if progress is not None:
        progress(done)
    if record_spec is not None:
        try:
            store.record_embedder_spec(
                record_spec, profile=record_profile, model=str(embedder.name), dimension=int(embedder.dim)
            )
        except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
            done.failure = (EMBEDDER_SPEC, exc)
            return done
    done.stated = reconcile_stated_facts(store, roots=roots, write_env=write_env)
    if progress is not None:
        progress(done)
    try:
        if snapshot is None:
            done.atomic = ensure_rescue_artifact(store, embedder, env=env)
        else:
            done.atomic = ensure_rescue_artifact(store, embedder, env=env, snapshot=snapshot)
    except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
        done.failure = (ATOMIC_RESCUE, exc)
        return done
    if not graph:
        return done
    try:
        # Any write above cleared it (`recall.lite.graph`), so it is built here, where the writer
        # has already paid for reading the corpus, rather than on the next read.
        if not store.graph_readiness().ready:
            store.rebuild_semantic_graph()
        with store.snapshot():
            # Another writer can make the builder discard its projection. A current projection
            # built by a concurrent refresh is also a valid winner.
            if not store.graph_readiness().ready:
                raise RuntimeError("the corpus changed while its semantic graph was built")
            done.generation_id = store.lite_generation_id()
            done.corpus_version = store.corpus_revision()
    except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
        done.failure = (SEMANTIC_GRAPH, exc)
    return done


def stated_marker(store: LiteStore, roots: Sequence[Path]) -> str | None:
    """`recall.stated_facts.stated_marker` for these roots; None when it cannot be computed, so a
    marker problem forces a refresh rather than hiding one."""
    from recall.stated_facts import stated_marker as marker_of

    try:
        return marker_of(store, roots=roots)
    except Exception:  # BROAD-CATCH: fail-open  # a refresh runs; nothing is skipped on its account
        _log.warning("stated facts marker for %s could not be computed", store.path, exc_info=True)
        return None


def is_current(
    store: LiteStore, roots: Sequence[Path], *, stated: str | None, root: Path | None
) -> bool:
    """Whether the stated-facts marker, semantic graph and configured rescue artifact are current.

    The caller checks the folder, corpus and policy. `stated` is the marker recorded at the last
    successful refresh. `root` is the configured rescue artifact root.
    """
    from recall.lite.atomic import artifact_in_force

    # A store upgraded with its memos in place, or a stating rule changed, has facts to record
    # although no memo changed (`recall.stated_facts.stated_marker`).
    marker = stated_marker(store, roots)
    if marker is None or marker != stated:
        return False
    # A store upgraded from a release before the graph, or a rebuild a write raced, has no graph
    # although no memo changed (CCA BUG-007).
    if not store.graph_current():
        return False
    # A write run without the rescue's settings (a person's `recall lite refresh`) built no
    # artifact, and with the rescue on every unscoped search refuses until one does.
    return root is None or artifact_in_force(store, root)


def _upkeep(request: _UpkeepRequest, job: _RefitJob) -> None:
    done = after_write(request.store, request.embedder, env=request.env, write_env=request.env, erasure=True)
    if done.calibration is not None:
        job.outcome = done.calibration
    if done.failure is not None:
        stage, error = done.failure
        job.error = f"{stage}: {type(error).__name__}"
        _log.warning("background upkeep of %s failed: %s", request.store.path, job.error)


def schedule_upkeep(store: LiteStore, embedder: Embedder, *, env: Mapping[str, str] | None = None) -> bool:
    """Run the whole `recall.lite.upkeep.after_write` for `store` in the background thread
    `schedule_refit` uses, for a write that must not wait for the provider (an MCP erasure, which
    stores its receipt and releases its lane first). A refit already waiting with the same embedder
    and `env` is folded into it; one with other settings still runs after it."""
    from recall.lite.calibration import _UpkeepRequest, _schedule

    return _schedule(_UpkeepRequest(store, embedder, env, full=_upkeep))
