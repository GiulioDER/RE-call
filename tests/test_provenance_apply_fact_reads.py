"""One `recall_apply_fact` call reads each cited card's chunk once.

Invariant: `recall_mcp.provenance.apply_fact_memory` hands the controller a card revalidator and a
digest check that both need the card's chunk; inside one call they share one read of it.

Failure mode caught: each built its own `store.chunk_by_id(card.chunk_id)`, so every cited card
cost two chunk reads on the same pinned generation (CCA deferred pass, PERF-002).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import recall_mcp.provenance as provenance
import recall_mcp.retrieval as retrieval
from recall.provenance_controller import EvidenceCardStore, InMemoryFactLedger, source_digest
from recall.types import AtomicFact, Chunk, EvidenceCard

CLAIM = {"subject": "service:api", "predicate": "port", "object": 8080}
TEXT = "The api service listens on port 8080."


class _CountingStore:
    """A legacy shaped store with no database that counts its chunk reads."""

    tenant = "acme"
    generation_id = "gen-A"

    def __init__(self) -> None:
        self.chunk_reads: list[str] = []

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        self.chunk_reads.append(chunk_id)
        return Chunk(
            id=chunk_id,
            source="owner.md",
            text=TEXT,
            metadata={"recall_graph": {"facts": [dict(CLAIM)]}},
        )


def _card() -> EvidenceCard:
    now = datetime.now(UTC)
    return EvidenceCard(
        card_id="",
        chunk_id="owner.md#0",
        source="owner.md",
        source_digest=source_digest(TEXT),
        valid_from=None,
        valid_until=None,
        first_indexed_at=now - timedelta(days=1),
        indexed_at=now - timedelta(hours=1),
        tenant_id="acme",
        generation_id="gen-A",
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
        calibration_id="cal-a",
        calibration_status="certified",
        trust_state="trusted",
        verdict="ok",
        confidence=0.99,
        rank=1,
        structured_facts=(AtomicFact.from_payload(dict(CLAIM)),),
    )


def test_each_cited_chunk_is_read_once_per_call(monkeypatch) -> None:
    """red_proofs.toml#apply-fact-reads-each-chunk-twice"""
    store = _CountingStore()
    cards = EvidenceCardStore()
    card = _card()
    cards.put((card,))
    monkeypatch.setattr(provenance, "_fact_backends", lambda _store: (InMemoryFactLedger(), cards, SimpleNamespace(rows=lambda key=None: ())))
    monkeypatch.setattr(provenance, "served_sources", lambda _store, **_kwargs: None)

    result = provenance.apply_fact_memory(
        store,  # type: ignore[arg-type]  # a double with only what the call reads
        embedder=object(),  # type: ignore[arg-type]  # the fresh search is never reached
        claim=CLAIM,
        evidence_card_ids=[card.card_id],
        request_id="request-1",
        writer="agent",
    )

    assert result["allowed"] is True, result
    assert result["retried"] is False, result
    assert store.chunk_reads == ["owner.md#0"], store.chunk_reads


class _ForgettingStore(_CountingStore):
    """A store whose memo is forgotten during the fresh search, between the controller's passes."""

    def __init__(self) -> None:
        super().__init__()
        self.forgotten = False

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        found = super().chunk_by_id(chunk_id)
        return None if self.forgotten else found


def test_a_memo_forgotten_between_the_passes_is_not_cited(monkeypatch) -> None:
    """red_proofs.toml#apply-fact-chunk-memo-spans-both-passes

    The first pass reads the cited card's chunk and then fails on a second, unknown card, so the
    controller runs the fresh search. A forget erases the memo during that search, and the search
    registers a fresh card for the same chunk. The second pass, under its own erasure lock, must
    read the chunk again and refuse the card, not revalidate it from the first pass's read.
    """
    store = _ForgettingStore()
    cards = EvidenceCardStore()
    cited = _card()
    fresh = replace(cited, card_id="", rank=2)
    cards.put((cited,))
    monkeypatch.setattr(provenance, "_fact_backends", lambda _store: (InMemoryFactLedger(), cards, SimpleNamespace(rows=lambda key=None: ())))
    monkeypatch.setattr(provenance, "served_sources", lambda _store, **_kwargs: None)
    monkeypatch.setattr(
        retrieval, "_retrieve_trusted", lambda *_args, **_kwargs: SimpleNamespace(result=None)
    )

    def search_during_forget(_result: object) -> tuple[EvidenceCard, ...]:
        store.forgotten = True
        return (fresh,)

    monkeypatch.setattr(provenance, "cards_from_trusted_result", search_during_forget)
    monkeypatch.setattr(
        provenance, "register_evidence_cards", lambda found, **_kwargs: cards.put(tuple(found))
    )

    result = provenance.apply_fact_memory(
        store,  # type: ignore[arg-type]  # a double with only what the call reads
        embedder=object(),  # type: ignore[arg-type]  # the retrieval is replaced
        claim=CLAIM,
        evidence_card_ids=[cited.card_id, "card-unknown"],
        request_id="request-2",
        writer="agent",
    )

    assert result["allowed"] is False, result
    assert result["decision_code"] == "SOURCE_CHANGED", result
