"""`recall.lite.upkeep`: what follows every lite write, tested at its own interface.

The writers that call it (refresh, setup, `recall index`, `recall_index`) keep their own tests,
which drive them as a person or a client does; these pin the order, the failure rule and the
current check that those writers now share.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import recall.lite.atomic as atomic_mod
import recall.lite.calibration as calibration_mod
import recall.stated_facts as stated_facts_mod
from recall.atomic_rescue import clear_atomic_rescue_artifact_cache
from recall.calibration_v2 import CalibrationStatus
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.atomic import manifest_path
from recall.lite.upkeep import (
    ATOMIC_RESCUE,
    CALIBRATION,
    EMBEDDER_SPEC,
    SEMANTIC_GRAPH,
    after_write,
    is_current,
    stated_marker,
)
from tests.test_lite_atomic_rescue import _corpus, _env
from tests.test_lite_calibration import DIM, ContentWordEmbedder

#: Each step as the spies below name it, in the order `after_write` must run them.
STEPS = [CALIBRATION, EMBEDDER_SPEC, "stated facts", ATOMIC_RESCUE, SEMANTIC_GRAPH]


@pytest.fixture(autouse=True)
def _fresh_artifact_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_atomic_rescue_artifact_cache()
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    for name in ("RECALL_ATOMIC_RESCUE_MODE", "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT"):
        monkeypatch.delenv(name, raising=False)


def _written(tmp_path: Path) -> tuple[LiteStore, ContentWordEmbedder, Path]:
    """A store just written to, with nothing derived from it yet."""
    store = LiteStore(tmp_path / "memory.db", dim=DIM)
    embedder = ContentWordEmbedder()
    memos = _corpus(tmp_path)
    Indexer(store, embedder, env={}).index_path(memos)
    return store, embedder, memos


def _spy(calls: list[str], name: str, real: Callable[..., Any], failing: str | None) -> Callable[..., Any]:
    def step(*args: Any, **kwargs: Any) -> Any:
        calls.append(name)
        if name == failing:
            raise RuntimeError(f"{name} broke")
        return real(*args, **kwargs)

    return step


@pytest.mark.parametrize("failing", [None, *[step for step in STEPS if step != "stated facts"]])
def test_the_steps_run_in_order_and_the_first_failure_stops_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str | None
) -> None:
    """red_proofs.toml#upkeep-calibration-failure-runs-later-steps,
    red_proofs.toml#upkeep-rescue-failure-runs-the-graph,
    red_proofs.toml#upkeep-stated-facts-before-embedder-spec"""
    store, embedder, memos = _written(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        calibration_mod, "ensure_calibrated", _spy(calls, CALIBRATION, calibration_mod.ensure_calibrated, failing)
    )
    monkeypatch.setattr(store, "record_embedder_spec", _spy(calls, EMBEDDER_SPEC, store.record_embedder_spec, failing))
    monkeypatch.setattr(
        stated_facts_mod,
        "reconcile_stated_facts",
        _spy(calls, "stated facts", stated_facts_mod.reconcile_stated_facts, failing),
    )
    monkeypatch.setattr(
        atomic_mod, "ensure_rescue_artifact", _spy(calls, ATOMIC_RESCUE, atomic_mod.ensure_rescue_artifact, failing)
    )
    monkeypatch.setattr(
        store, "rebuild_semantic_graph", _spy(calls, SEMANTIC_GRAPH, store.rebuild_semantic_graph, failing)
    )

    done = after_write(store, embedder, roots=[memos], record_spec=str(embedder.name), record_profile="", graph=True)

    ran = STEPS if failing is None else STEPS[: STEPS.index(failing) + 1]
    assert calls == ran, f"expected the steps {ran}, ran {calls}"
    if failing is None:
        assert done.failure is None, done.failure
        assert done.generation_id == store.lite_generation_id(), "the graph step did not name the corpus it verified"
        assert done.corpus_version == store.corpus_revision()
    else:
        assert done.failure is not None and done.failure[0] == failing, done.failure
        assert str(done.failure[1]) == f"{failing} broke", done.failure


def test_without_the_graph_the_steps_stop_at_the_rescue(tmp_path: Path) -> None:
    """`recall index` and `recall_index` pass no `graph`: the graph stays as the write left it, and
    refresh rebuilds it (owner decision 2026-12-01).

    red_proofs.toml#upkeep-graph-built-unasked"""
    store, embedder, _ = _written(tmp_path)
    done = after_write(store, embedder)
    assert done.failure is None and done.calibration is not None and done.stated is not None, done
    assert not store.graph_current()
    assert done.generation_id is None


@pytest.mark.parametrize("stale", [None, "stated facts", SEMANTIC_GRAPH, ATOMIC_RESCUE])
def test_is_current_turns_false_for_each_item_left_stale_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: str | None
) -> None:
    """red_proofs.toml#upkeep-current-ignores-the-stated-marker,
    red_proofs.toml#upkeep-current-ignores-the-graph,
    red_proofs.toml#upkeep-current-ignores-the-rescue-artifact"""
    store, embedder, memos = _written(tmp_path)
    env = _env(tmp_path / "atomic")
    done = after_write(store, embedder, env=env, roots=[memos], graph=True)
    assert done.failure is None, done.failure
    assert done.calibration is not None and done.calibration.status is CalibrationStatus.CERTIFIED, done.calibration
    marker = stated_marker(store, [memos])
    if stale == "stated facts":
        marker = "a stating rule from before an upgrade"
    elif stale == SEMANTIC_GRAPH:
        monkeypatch.setattr(store, "graph_current", lambda: False)
    elif stale == ATOMIC_RESCUE:
        resolution = store.resolve_calibration()
        assert resolution.artifact is not None
        root = Path(env["RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT"])
        manifest = manifest_path(root, store, store.lite_generation_id(), resolution.artifact.calibration_id)
        shutil.rmtree(manifest.parent)

    current = is_current(store, [memos], stated=marker, env=env)

    assert current is (stale is None), f"with {stale or 'nothing'} stale, is_current said {current}"
