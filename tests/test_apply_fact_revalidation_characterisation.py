"""Characterisation of the card checks `apply_fact_memory` hands its controller.

`apply_fact_memory` was split into named steps with no change in behaviour. The controller is
replaced here by one that keeps the callables it is given, and each is then run on chunks that
reach the branches no other test reached: an unreadable validity window, a graph block that is not
a mapping, a fact that does not parse, links written as one string, a chunk with no source, and
the source policy's card filter. The values were observed on the unsplit function.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

import recall.application.provenance as provenance
from recall.provenance_controller import source_digest
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.types import Chunk, EvidenceCard

CLAIM = {"subject": "service:api", "predicate": "port", "object": 8080}


class _Stop(Exception):
    pass


class _Store:
    tenant = "acme"
    generation_id = "gen-A"

    def __init__(self, chunks: dict[str, Chunk]) -> None:
        self.chunks = chunks

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        return self.chunks.get(chunk_id)


def _card(chunk_id: str, source: str = "a.md") -> EvidenceCard:
    now = datetime.now(UTC)
    return EvidenceCard(
        card_id="",
        chunk_id=chunk_id,
        source=source,
        source_digest=source_digest("text"),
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
    )


def _controller_ports(monkeypatch, store: _Store, **kwargs: Any) -> dict[str, Any]:
    ports: dict[str, Any] = {}

    class _Controller:
        def __init__(self, **given: Any) -> None:
            ports.update(given)

        def apply_fact(self, _request: object) -> object:
            raise _Stop

    monkeypatch.setattr(provenance, "ProvenanceController", _Controller)
    monkeypatch.setattr(provenance, "_fact_backends", lambda _store: (object(), object(), SimpleNamespace(rows=lambda key=None: ())))
    monkeypatch.setattr(provenance, "served_sources", lambda _store, **_kw: None)
    with pytest.raises(_Stop):
        provenance.apply_fact_memory(
            store,  # type: ignore[arg-type]  # a chunk reader stands in for the store
            object(),  # type: ignore[arg-type]  # no search runs
            claim=CLAIM,
            evidence_card_ids=["card-1"],
            request_id="request-1",
            writer="agent",
            **kwargs,
        )
    return ports


def test_revalidation_refuses_unreadable_chunks_and_reads_links(monkeypatch) -> None:
    """Each chunk below reaches one revalidation branch, and the card it yields is pinned.

    red_proofs.toml#apply-fact-revalidation-string-link-dropped
    """
    store = _Store(
        {
            "window": Chunk("window", "a.md", "text", {"valid_from": "not a date"}),
            "graph": Chunk("graph", "b.md", "text", {"recall_graph": ["not", "a", "mapping"]}),
            "fact": Chunk("fact", "a.md", "text", {"recall_graph": {"facts": [{"subject": "x"}]}}),
            "links": Chunk(
                "links",
                "a.md",
                "text",
                {
                    "file": "c.md",
                    "recall_graph": {
                        "authored_supersedes": "old.md",
                        "support_refs": ["r1", "", 3, "r1"],
                    },
                    "supersedes": ["older.md", "old.md"],
                },
            ),
            "nosource": Chunk("nosource", "", "text", {}),
        }
    )
    revalidate = _controller_ports(monkeypatch, store)["card_revalidator"]
    outcomes = {chunk_id: revalidate(_card(chunk_id)) for chunk_id in store.chunks}
    assert outcomes["window"] is None
    assert outcomes["fact"] is None
    assert outcomes["nosource"] is None
    graph = outcomes["graph"]
    assert (graph.source, graph.structured_facts, graph.supersession_links) == ("b.md", (), ())
    links = outcomes["links"]
    assert links.source == "c.md"
    assert links.source_digest == source_digest("text")
    assert links.supersession_links == ("old.md", "older.md")
    assert links.contradiction_links == ()
    assert links.support_refs == ("r1",)


def test_policy_admits_only_cards_whose_memo_is_readable_whole(monkeypatch) -> None:
    """Under a source policy a card is the caller's only when its memo is readable, unredacted.

    red_proofs.toml#apply-fact-card-permitted-admits-every-card
    """
    policy = SourceSecurityPolicy(
        (
            SourceRule("open.md"),
            SourceRule("redacted.md", redactions=("secret",)),
        )
    )
    context = AccessContext("agent", "acme")
    ports = _controller_ports(
        monkeypatch, _Store({}), security_policy=policy, access_context=context
    )
    permitted = ports["card_permitted"]
    assert [permitted(_card("x", source)) for source in ("open.md", "redacted.md", "other.md")] == [
        True,
        False,
        False,
    ]


def test_no_policy_hands_the_controller_no_card_filter(monkeypatch) -> None:
    """Without a source policy every card is the caller's to cite.

    red_proofs.toml#apply-fact-unpoliced-call-filters-cards
    """
    assert _controller_ports(monkeypatch, _Store({}))["card_permitted"] is None
