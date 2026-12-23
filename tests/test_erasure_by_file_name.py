"""A bare file name decides a pruned memo only when no other memo ever carried it.

Two memos indexed from different roots share the name a search hit shows, `x.md`. Once both are pruned
no row tells them apart, so the indexer records each one's name with its chunk ids.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.memory_lifecycle import forget_memory, withdraw_memory
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import DIM, DOOR, GEN, Backend, backend as backend

ERASERS = pytest.mark.parametrize("erase", [forget_memory, withdraw_memory], ids=["forget", "withdraw"])
DECLARES = pytest.mark.parametrize("header", ["", "---\nsupersedes: old.md\n---\n"], ids=["plain", "declares"])


def _index(backend: Backend, root: Path) -> None:
    Indexer(
        backend.store, HashingEmbedder(dim=DIM), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"},
    ).index_path(root)


def _write(backend: Backend, root: Path, text: str) -> str:
    """`root`/x.md, indexed beside a memo that keeps the root from being empty; its stored source."""
    root.mkdir()
    (root / "x.md").write_text(text, encoding="utf-8")
    (root / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index(backend, root)
    return str(root / "x.md")


def _prune(backend: Backend, root: Path) -> None:
    (root / "x.md").unlink()
    _index(backend, root)
    assert backend.store.chunk_ids_for_sources([str(root / "x.md")]) == {}, "the memo was not pruned"


def _state_door(backend: Backend, source: str) -> None:
    """Apply DOOR on the evidence of the memo stored as `source`, cited as `x.md`."""
    chunk = next(iter(backend.store.chunk_ids_for_sources([source])[source]))
    card = evidence_card(DOOR, tenant=backend.tenant, generation=GEN, chunk=chunk, source="x.md")
    backend.cards.put((card,))
    decision = ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="file-name-test",
    ).apply_fact(FactApplicationRequest(DOOR, (card.card_id,), "r1"))
    assert decision.code == DecisionCode.APPLIED


def _values(backend: Backend) -> list[object]:
    return [event.fact.object for event in backend.ledger().events if event.fact]


@DECLARES
@ERASERS
def test_a_name_two_pruned_memos_carried_erases_neither(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], header: str
) -> None:
    """No fact cites a/x.md, so only the record its prune left says that `x.md` also named it. The
    fact of b/x.md is erased by its own path (`red_proofs.toml#prune-record-keeps-no-file-name`,
    `red_proofs.toml#bare-name-ignores-the-pruned-namesakes`)."""
    _write(backend, tmp_path / "a", f"{header}text of A\n")
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")

    erase(backend.store, ["x.md"])
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"

    erase(backend.store, [stated])
    assert _values(backend) == [], "the memo's own path no longer erases its fact"


@DECLARES
@ERASERS
def test_a_name_stays_ambiguous_after_its_first_memo_is_erased_by_path(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], header: str
) -> None:
    """a/x.md is pruned and erased by its path before b/x.md exists or anything cites `x.md`
    (`red_proofs.toml#prune-record-keeps-no-file-name`)."""
    first = _write(backend, tmp_path / "a", f"{header}text of A\n")
    _prune(backend, tmp_path / "a")
    erase(backend.store, [first])
    _state_door(backend, _write(backend, tmp_path / "b", "door_code: 4512\n"))
    _prune(backend, tmp_path / "b")

    erase(backend.store, ["x.md"])

    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"


@ERASERS
def test_a_name_one_pruned_memo_carried_erases_its_fact(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The memo pruned twice, with the same path each time, is still one memo
    (`red_proofs.toml#bare-name-decides-no-recorded-memo`)."""
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")
    (tmp_path / "b" / "x.md").write_text("door_code: 4512\n", encoding="utf-8")
    _index(backend, tmp_path / "b")
    _prune(backend, tmp_path / "b")

    erase(backend.store, ["x.md"])

    assert _values(backend) == [], "a name only one memo carried no longer erases its fact"


def test_a_withdrawal_that_traced_no_fact_says_so(backend: Backend, tmp_path: Path) -> None:
    """The rows went with no prune record, as an index before those records left them, so nothing ties
    the path to its card. A withdrawal that deleted the rows says nothing of it
    (`red_proofs.toml#withdrawal-that-traced-no-fact-reports-success`,
    `red_proofs.toml#withdrawal-that-deleted-rows-warns-of-its-facts`)."""
    stated = _write(backend, tmp_path / "b", "---\nsupersedes: old.md\n---\ndoor_code: 4512\n")
    other = str(tmp_path / "b" / "b-other.md")
    _state_door(backend, stated)
    backend.store.delete_sources([stated])

    traced = withdraw_memory(backend.store, [stated])
    deleted = withdraw_memory(backend.store, [other])

    assert _values(backend) == ["4512"]
    assert (traced.sources_withdrawn, traced.facts_withdrawn) == ([stated], 0)
    assert "could not be traced" in traced.message, traced.message
    assert deleted.chunks_removed == 1
    assert "could not be traced" not in deleted.message, deleted.message


def test_the_names_a_prune_recorded_are_read_by_name(backend: Backend) -> None:
    """A record with no names, as an older index wrote, answers nothing, and neither does a forget's
    (`red_proofs.toml#pruned-names-read-forget-records`,
    `red_proofs.toml#pruned-names-read-forget-records-postgres`)."""
    append = backend.store.append_audit_event
    append("prune_source_chunks", {"chunk_ids": ["c1"], "names": ["x.md", "n/x.md"]}, source_uri="/A/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c2"], "names": ["x.md"]}, source_uri="/B/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c3"]}, source_uri="/C/x.md")
    append("forget_source_chunks", {"chunk_ids": ["c4"], "names": ["x.md"]}, source_uri="/D/x.md")

    assert backend.store.sources_pruned_as(["x.md", "y.md"]) == {"x.md": {"/A/x.md", "/B/x.md"}}
    assert backend.store.sources_pruned_as([]) == {}
