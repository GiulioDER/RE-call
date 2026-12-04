"""Each search exit records what it retrieved, what it delivered, and why the rest stayed back.

The bundle tests call `build_evidence_bundle` directly. The MCP exits are driven through
`search_memory` and `evidence_memory`, with `retrieve` standing in for the trusted retrieval as in
`tests/test_image_delivery.py`, and the record is read from the `recall.delivery` log. The CLI
exit runs `recall search` against this checkout's own database. No provider and no network.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from recall.cli import main
from recall.embeddings import HashingEmbedder
from recall.evidence import AnswerSlot, EvidencePolicy, build_evidence_bundle
from recall.multimodal import MULTIMODAL_TENANT
from recall.retriever import HybridRetriever
from recall.types import TrustedHit, TrustedResult
from recall_mcp.retrieval import evidence_memory, search_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fakes import FakeEmbedder, FakeStore
from tests.test_image_delivery import MIB, _hit, _image_metadata, _result, _retrieval


def _excluded(result: TrustedResult, policy: EvidencePolicy) -> list[tuple[str, str]]:
    return [(item.chunk_id, item.reason) for item in build_evidence_bundle(result, policy).excluded]


def _demoted(hit: TrustedHit, verdict: str) -> TrustedHit:
    return replace(hit, verdict=verdict)


class _Kept(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def deliveries():
    """The delivery log's own records, kept on its logger: the CLI configures logging itself."""
    log = logging.getLogger("recall.delivery")
    kept, level = _Kept(), log.level
    log.addHandler(kept)
    log.setLevel(logging.INFO)
    yield kept.records
    log.removeHandler(kept)
    log.setLevel(level)


def _delivery(records: list[logging.LogRecord], surface: str) -> dict:
    found = [r.delivery for r in records if r.delivery["surface"] == surface]  # type: ignore[attr-defined]  # set by `extra`
    assert len(found) == 1, f"expected one {surface} delivery record, got {len(found)}"
    return found[0]


def test_the_bundle_names_why_it_left_out_each_hit() -> None:
    """A demoted hit is left out for its verdict, and an ok hit past the cap for `max_items`.

    Red proof: red_proofs.toml#bundle-exclusion-verdict-unnamed, red_proofs.toml#bundle-exclusion-max-items-unnamed.
    """
    hits = [_hit("a", "one"), _hit("b", "two"), _demoted(_hit("c", "three"), "low_confidence"), _hit("d", "four")]

    assert _excluded(_result("memory", hits), EvidencePolicy(max_items=2)) == [
        ("c", "verdict:low_confidence"),
        ("d", "max_items"),
    ]


def test_an_abstained_bundle_leaves_out_every_hit_as_abstained() -> None:
    """Red proof: red_proofs.toml#bundle-exclusion-abstained-unnamed."""
    result = replace(_result("memory", [_hit("a", "one"), _hit("b", "two")]), abstained=True)

    assert _excluded(result, EvidencePolicy()) == [("a", "abstained"), ("b", "abstained")]


def test_document_mode_names_the_hits_of_documents_it_did_not_keep() -> None:
    """Each hit is its own document here, so one kept document leaves out the other two.

    Red proof: red_proofs.toml#bundle-exclusion-document-unnamed.
    """
    hits = [_hit("a", "one"), _hit("b", "two"), _hit("c", "three")]
    policy = EvidencePolicy(bundle_mode="document", max_documents=1)

    assert _excluded(_result("memory", hits), policy) == [("b", "document_mode"), ("c", "document_mode")]


def test_an_uncovered_answer_slot_leaves_out_every_ok_hit() -> None:
    """Red proof: red_proofs.toml#bundle-exclusion-slot-gap-unnamed."""
    hits = [_hit("a", "one"), _demoted(_hit("b", "two"), "superseded")]
    policy = EvidencePolicy(answer_slots=(AnswerSlot(name="animal", terms=("zebra",)),))

    assert _excluded(_result("memory", hits), policy) == [("b", "verdict:superseded"), ("a", "answer_slot_gap")]


class _KeepOrder:
    def rerank(self, query, hits):
        return list(hits)


class _SecondPassageIsLong:
    def count_tokens(self, text: str) -> int:
        return 100 if "second passage" in text else 1


def test_a_passage_over_the_token_budget_and_those_after_it_are_named() -> None:
    """Red proof: red_proofs.toml#bundle-exclusion-token-budget-unnamed."""
    hits = [_hit("a", "first passage"), _hit("b", "second passage"), _hit("c", "third passage")]
    policy = EvidencePolicy(max_tokens=50, tokenizer=_SecondPassageIsLong())

    assert _excluded(_result("memory", hits), policy) == [("b", "token_budget"), ("c", "token_budget")]


def _image_search(deliveries: list[logging.LogRecord], tmp_path: Path) -> dict:
    root = tmp_path.as_uri()
    hits = [
        _hit("first-image", "the hallway sketch", _image_metadata(root, "c" * 64, byte_size=20 * MIB)),
        _hit("second-image", "the lobby sketch", _image_metadata(root, "d" * 64, byte_size=20 * MIB)),
        _hit("note", "the review moved to Thursday"),
    ]
    result = _result(MULTIMODAL_TENANT, hits)
    result = replace(result, diagnostics=replace(result.diagnostics, rank_cut_ids=("below-k", "note")))
    search_memory(
        "store:image", HashingEmbedder(dim=64), "where is the whiteboard photo", k=5,
        env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
        retrieve=lambda *_a, **_k: _retrieval(result),
    )
    return _delivery(deliveries, "mcp_search")


def test_recall_search_records_each_delivery_mode_and_why_an_original_stayed_back(deliveries, tmp_path) -> None:
    """The first original fits the budget, the second goes out as its caption; a cut id is recorded as cut.

    Red proof: red_proofs.toml#delivery-search-exit-unrecorded, red_proofs.toml#delivery-image-mode-unrecorded,
    red_proofs.toml#delivery-media-budget-unrecorded, red_proofs.toml#delivery-rank-cut-unrecorded.
    """
    record = _image_search(deliveries, tmp_path)

    assert [(d["id"], d["rank"], d["mode"], d["media_ids"]) for d in record["delivered"]] == [
        ("first-image", 1, "image", ["c" * 64]),
        ("second-image", 2, "caption", []),
        ("note", 3, "text", []),
    ]
    assert record["dropped"] == [
        {"id": "below-k", "reason": "rank_cut"},
        {"id": "second-image", "reason": "media_budget"},
    ]
    assert (record["candidate_count"], record["tenant"], record["abstained"]) == (4, MULTIMODAL_TENANT, False)


def test_the_record_holds_no_query_passage_or_caption_text(deliveries, tmp_path) -> None:
    """Red proof: red_proofs.toml#delivery-record-holds-query."""
    serialized = json.dumps(_image_search(deliveries, tmp_path))

    for text in ("whiteboard", "hallway", "lobby", "sketch", "Thursday", "base64"):
        assert text not in serialized


def test_recall_evidence_records_the_reason_the_bundle_left_out_each_hit(deliveries) -> None:
    """Red proof: red_proofs.toml#delivery-evidence-exit-unrecorded, red_proofs.toml#delivery-evidence-reasons-lost."""
    hits = [
        _hit("image", "a caption", _image_metadata("file:///objects", "e" * 64)),
        _hit("note", "the review moved"),
        _demoted(_hit("old", "an older note"), "low_confidence"),
    ]
    evidence_memory(
        "store:memory", HashingEmbedder(dim=64), "q", max_items=1, env={},
        retrieve=lambda *_a, **_k: _retrieval(_result("memory", hits)),
    )
    record = _delivery(deliveries, "mcp_evidence")

    assert [(d["id"], d["mode"]) for d in record["delivered"]] == [("image", "caption")]
    assert record["dropped"] == [
        {"id": "note", "reason": "max_items"},
        {"id": "old", "reason": "verdict:low_confidence"},
    ]


@requires_db
def test_recall_search_on_the_cli_records_what_it_listed_and_what_the_cut_left_out(
    tmp_path, cli_table, monkeypatch, deliveries,
) -> None:
    """Two notes and `-k 1`: one is listed, the other is recorded as cut below k.

    Red proof: red_proofs.toml#delivery-cli-exit-unrecorded, red_proofs.toml#retriever-rank-cut-unrecorded.
    """
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    (tmp_path / "cache.md").write_text("the caching layer decision was adopted", encoding="utf-8")
    (tmp_path / "deploy.md").write_text("the deploy window moved to Friday", encoding="utf-8")
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "index", str(tmp_path)])
    main(["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "search", "caching layer", "-k", "1"])
    record = _delivery(deliveries, "cli_search")

    assert len(record["delivered"]) == 1
    assert [d["reason"] for d in record["dropped"]] == ["rank_cut"]
    assert record["candidate_count"] == 2


@pytest.mark.parametrize("fused", [False, True], ids=["search", "search_fused"])
def test_the_retriever_records_the_ids_it_ranked_below_k(fused: bool) -> None:
    """Red proof: red_proofs.toml#retriever-rank-cut-unrecorded, red_proofs.toml#retriever-fused-rank-cut-unrecorded."""
    retriever = HybridRetriever(
        FakeStore(dense=[("a", 0.9), ("b", 0.8), ("c", 0.7)]), FakeEmbedder(),
        reranker=_KeepOrder(), sparse_backend="lexical",
    )
    result = retriever.search_fused("q", ["earlier turn"], k=1) if fused else retriever.search("q", k=1)

    kept = {hit.chunk.id for hit in result.hits}
    assert len(kept) == 1
    assert sorted(result.diagnostics.rank_cut_ids) == sorted({"a", "b", "c"} - kept)
