"""What follows every write to a lite store: one order, one failure rule, one list of what it keeps.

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

`after_write` never raises for a step. The first step that fails stops the steps after it, nothing
done is undone, and `Upkeep.failure` names the stage. Each writer reports it its own way: a refresh
writes a FAILED report (`recall.lite.refresh`), `recall index` exits non-zero, and `recall_index`
keeps the committed write and says what failed in its reply.

`is_current` is the same list as checks, for a refresh of a folder with nothing new to index: a
step added above needs its check there, or an unchanged folder would never run it.

A calibration fit that is not a write (`recall.lite.calibration.run_report`, the background refit)
builds the rescue artifact itself.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
) -> Upkeep:
    """Bring everything derived from `store`'s corpus up to its last write. See the module docstring.

    `env` is the environment a background refit and the rescue artifact are built under (None: the
    process environment); `write_env` is where the stated facts' controller DSN is read
    (`reconcile_stated_facts`); `roots` are the memo folders the facts are stated for.
    `record_spec` and `record_profile` are recorded as the store's embedder, with `embedder`'s
    model and width. `graph` also rebuilds the semantic graph, and verifies it for the corpus as it
    is when the build ends.
    """
    # Looked up at each call, from their modules, so a test that replaces one replaces it here.
    from recall.lite.atomic import ensure_rescue_artifact
    from recall.lite.calibration import ensure_calibrated
    from recall.stated_facts import reconcile_stated_facts

    done = Upkeep()
    try:
        done.calibration = ensure_calibrated(store, embedder, background=background_calibration, env=env)
    except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
        done.failure = (CALIBRATION, exc)
        return done
    if record_spec is not None:
        try:
            store.record_embedder_spec(
                record_spec, profile=record_profile, model=str(embedder.name), dimension=int(embedder.dim)
            )
        except Exception as exc:  # BROAD-CATCH: fail-closed  # returned as the failure; the caller reports or raises it
            done.failure = (EMBEDDER_SPEC, exc)
            return done
    done.stated = reconcile_stated_facts(store, roots=roots, write_env=write_env)
    try:
        done.atomic = ensure_rescue_artifact(store, embedder, env=env)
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
    store: LiteStore, roots: Sequence[Path], *, stated: str | None, env: Mapping[str, str] | None = None
) -> bool:
    """Whether `after_write(..., graph=True)` would leave everything as it is, for a corpus that has
    not changed since it last ran: the caller checks the corpus.

    `stated` is the marker (`stated_marker`) recorded when it last ran; `env` is the rescue's
    environment, as `after_write` takes it. The calibration and the embedder spec follow the
    corpus alone, so an unchanged corpus has them current.
    """
    from recall.lite.atomic import artifact_in_force, configured_root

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
    root = configured_root(store.tenant, env)
    return root is None or artifact_in_force(store, root)
