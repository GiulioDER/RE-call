"""`reasoning_audit` reports one generation, read once for the whole audit."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from recall.application import graph_projection, reasoning_admin, reasoning_engine
from recall.application.reasoning_api import reasoning_audit, reasoning_query


class _PromotingStore:
    """A store whose active generation moves on right after the audit first reads it."""

    tenant = "acme"

    def __init__(self) -> None:
        self.active = "generation-a"
        self.pinned: str | None = None
        self.promoted = False
        self.seen: list[str] = []

    @contextmanager
    def snapshot(self):
        if self.pinned is not None:
            yield self.pinned
            return
        self.pinned = self.active
        try:
            yield self.pinned
        finally:
            self.pinned = None

    def read_generation(self) -> str:
        generation_id = self.pinned or self.active
        self.seen.append(generation_id)
        if not self.promoted:
            self.promoted = True
            self.active = "generation-b"
        return generation_id


def test_a_promotion_during_the_audit_does_not_split_its_generation(monkeypatch) -> None:
    """The projection, the proposals and the query of one audit read one generation.

    Red proof: red_proofs.toml#reasoning-audit-reads-three-generations.
    """
    store = _PromotingStore()

    def projection(store, **_kwargs):
        return SimpleNamespace(
            tenant_id=store.tenant, generation_id=store.read_generation(), diagnostic_count=0
        )

    def proposals(store, **_kwargs):
        store.read_generation()
        return SimpleNamespace(proposal_count=0, review_count=0)

    def execute(store, *_args, **_kwargs):
        with store.snapshot():
            generation_id = store.read_generation()
        return SimpleNamespace(
            refusal_reason=None,
            trusted_evidence=SimpleNamespace(failure_code=None),
            trust_state="trusted",
            calibration_status="calibrated",
            tenant_id=store.tenant,
            generation_id=generation_id,
            reasoning_trace=object(),
        )

    monkeypatch.setattr(graph_projection, "reasoning_projection", projection)
    monkeypatch.setattr(reasoning_admin, "reasoning_proposals", proposals)
    monkeypatch.setattr(reasoning_engine, "_execute_reasoning_query", execute)

    result = reasoning_audit(store, object())

    assert store.seen == ["generation-a", "generation-a", "generation-a"]
    assert result.generation_id == "generation-a"


def test_reasoning_query_refuses_an_invalid_expansion_before_reading_the_store() -> None:
    """red_proofs.toml#reasoning-query-pins-before-validating"""

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"store read {name}")

    try:
        reasoning_query(Untouched(), object(), "q", graph_expansion="sideways")  # type: ignore[arg-type]  # the store and embedder must never be touched
        outcome = "returned"
    except (ValueError, AssertionError) as exc:
        outcome = f"{type(exc).__name__}: {exc}"

    assert outcome == "ValueError: graph_expansion must be auto, off, or one_hop"
