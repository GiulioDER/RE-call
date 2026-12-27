"""Bounded dependency traversal and inferred-cycle regression proof."""
from __future__ import annotations

import random

import pytest

from recall import dependency_invalidation
from recall.dependency_invalidation import build_dependency_projection
from recall.types import Chunk


def _chunk(name, authority="tool_observation", depends_on=()):
    return Chunk(name, name, name, {"file": name, "recall_graph": {
        "authority": authority, "depends_on": list(depends_on),
    }})


@pytest.mark.parametrize("missing", [False, True])
def test_inference_cycle_keeps_external_prerequisites(missing):
    """STAKES-001: skip only the inferred backedge, retaining other prerequisites.

    Baseline 76a0b36ea, build_dependency_projection.walk returns None at the
    inferred cycle and fails the 'hid an external prerequisite' assertion.
    The pure inferred-cycle assertion is a compatibility control in this proof.
    """
    cycle = [_chunk("b.md", "model_inference", ["c.md"]),
             _chunk("c.md", "model_inference", ["b.md"])]
    assert not build_dependency_projection(cycle, tenant_id="t", generation_id="g").invalidations
    chunks = [_chunk("a.md", "policy", ["b.md"]), cycle[0],
              _chunk("c.md", "model_inference", ["b.md", "z.md"])]
    if not missing:
        chunks.append(_chunk("z.md"))
    projection = build_dependency_projection(chunks, tenant_id="t", generation_id="g",
                                             base_states={"z.md": "expired"})
    for source in ("a.md", "b.md", "c.md"):
        reason = projection.reason_for(source)
        assert reason is not None, "ignored inference cycle hid an external prerequisite"
        assert reason.dependency == "z.md"
        assert reason.cause == ("unresolved" if missing else "expired")


def test_healthy_dag_revisits_are_bounded():
    """PERF-001: count graph visits without a wall-time benchmark.

    Baseline 76a0b36ea, build_dependency_projection.walk revisits shared healthy
    descendants exponentially and fails the state-read bound below.
    """
    class CountedStates(dict):
        calls = 0

        def get(self, key, default=None):
            self.calls += 1
            return super().get(key, default)

    layers = 12
    chunks = [_chunk(f"n{level:02}-{side}.md", depends_on=(
        [f"n{level+1:02}-0.md", f"n{level+1:02}-1.md"] if level + 1 < layers else []
    )) for level in range(layers) for side in range(2)]
    states = CountedStates({chunk.source: "current" for chunk in chunks})
    projection = build_dependency_projection(chunks, tenant_id="t", generation_id="g", base_states=states)
    assert not projection.invalidations
    assert states.calls <= len(chunks) * layers * 3, "shared healthy prerequisites were traversed exponentially"


@pytest.mark.parametrize("last", [(), ("x.md",)], ids=["beside-a-cycle", "into-a-cycle"])
def test_a_permitted_cycle_leaves_the_walk_bounded(monkeypatch, last):
    """red_proofs.toml#dependency-walk-memo-off-beside-a-cycle,
    red_proofs.toml#dependency-walk-memo-off-above-a-cycle,
    red_proofs.toml#dependency-bad-now-walks-the-graph-again
    """
    calls, walk = 0, dependency_invalidation._walk

    def counted(*args):
        nonlocal calls
        calls += 1
        assert calls <= 2000, "shared healthy prerequisites were traversed exponentially"
        return walk(*args)

    monkeypatch.setattr(dependency_invalidation, "_walk", counted)
    layers = 19
    future = [_chunk("plan.md", depends_on=["n00-0.md", "n00-1.md"])] + [
        _chunk(f"n{level:02}-{side}.md", depends_on=(
            [f"n{level+1:02}-0.md", f"n{level+1:02}-1.md"] if level + 1 < layers else last
        )) for level in range(layers) for side in range(2)]
    chunks = future + [_chunk("x.md", "model_inference", ["y.md"]), _chunk("y.md", "model_inference", ["x.md"])]
    present = build_dependency_projection(chunks, tenant_id="t", generation_id="g",
                                          base_states={chunk.source: "not_yet_valid" for chunk in future})
    calls = 0
    assert not present.bad_now
    assert calls == 0, "the present check walked the graph again"
    assert not build_dependency_projection(chunks, tenant_id="t", generation_id="g").invalidations


def _random_corpus(rng):
    """Three to six memos, some inferred, and their states; a few name themselves or a missing memo."""
    names = [f"n{index}.md" for index in range(rng.randint(3, 6))]
    solid, unhealthy = rng.choice([0, 0.2, 0.5]), rng.choice([0, 0, 0.2])
    chunks = [_chunk(name, "policy" if rng.random() < solid else "model_inference", [
        other for other in [*names, "missing.md"]
        if rng.random() < (0.35 if other in names and other != name else 0.03)
    ]) for name in names]
    states = {name: rng.choice(["expired", "superseded"]) if rng.random() < unhealthy
              else rng.choice(["current", "current", "not_yet_valid"]) for name in names}
    return chunks, states


def test_the_memo_changes_no_projection(monkeypatch):
    """red_proofs.toml#dependency-walk-memo-on-a-cycle"""
    class NoMemo(set):
        def add(self, _key):
            pass

    rng, build_walk = random.Random(20261226), dependency_invalidation._Walk
    for _ in range(400):
        chunks, states = _random_corpus(rng)
        kept = build_dependency_projection(chunks, tenant_id="t", generation_id="g", base_states=states)
        with monkeypatch.context() as patched:
            patched.setattr(dependency_invalidation, "_Walk",
                            lambda *args: build_walk(*args, healthy_dag_states=NoMemo()))
            plain = build_dependency_projection(chunks, tenant_id="t", generation_id="g", base_states=states)
        assert kept.invalidations == plain.invalidations, "a healthy verdict was reused on another path"
        assert kept.projection_id == plain.projection_id


def test_bad_now_is_what_would_be_invalid_had_every_period_started():
    """red_proofs.toml#dependency-bad-now-forgets-a-missing-prerequisite,
    red_proofs.toml#dependency-bad-now-refuses-an-upcoming-node,
    red_proofs.toml#dependency-bad-now-stops-at-an-upcoming-node
    """
    rng = random.Random(20261226)
    for _ in range(400):
        chunks, states = _random_corpus(rng)
        started = {name: "current" if state == "not_yet_valid" else state for name, state in states.items()}
        now, then = (build_dependency_projection(chunks, tenant_id="t", generation_id="g", base_states=known)
                     for known in (states, started))
        assert now.bad_now <= set(then.invalidations), "a sound memory was called bad"
        missed = {then.invalidations[name].cause for name in set(then.invalidations) - now.bad_now}
        assert missed <= {"cycle"}, "a bad prerequisite was missed"
