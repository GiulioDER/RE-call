"""Each search exit records what it retrieved, what it delivered, and why the rest stayed back.

The bundle tests call `build_evidence_bundle` directly. The MCP exits are driven through
`search_memory` and `evidence_memory`, with `retrieve` standing in for the trusted retrieval as in
`tests/test_image_delivery.py`, and the record is read from the `recall.delivery` log. The CLI
exit runs `recall search` against this checkout's own database. No provider and no network.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
import threading
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest

from recall.cli import main
from recall.delivery import delivered_hit, record_delivery
from recall.embeddings import HashingEmbedder
from recall.evidence import AnswerSlot, EvidencePolicy, build_evidence_bundle
from recall.federation import FederationConfig
from recall.manifest import local_path_for
from recall.multimodal import MULTIMODAL_TENANT
from recall.related import RelatedEvidenceResult
from recall.retriever import HybridRetriever
from recall.types import TrustedHit, TrustedResult
from recall_mcp.federation_adapter import prepare_federated_execution
from recall.application import retrieval
from recall.application.models import SearchResult
from recall.application.retrieval import _Retrieval, evidence_memory, search_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fakes import FakeEmbedder, FakeStore
from tests.test_image_delivery import MIB, _Registry, _hit, _image_metadata, _image_plan, _result, _retrieval


def _id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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
        (_id("first-image"), 1, "image", ["c" * 64]),
        (_id("second-image"), 2, "caption", []),
        (_id("note"), 3, "text", []),
    ]
    assert record["dropped"] == [
        {"tenant": MULTIMODAL_TENANT, "id": _id("below-k"), "reason": "rank_cut"},
        {"tenant": MULTIMODAL_TENANT, "id": _id("second-image"), "reason": "media_budget"},
    ]
    assert (record["candidate_count"], record["tenant"], record["abstained"]) == (4, MULTIMODAL_TENANT, False)


def test_an_image_whose_original_is_gone_goes_out_as_its_caption(deliveries, tmp_path) -> None:
    """A deleted original is not handed out by reference: its row goes out as caption, recorded media_missing.

    Red proof: red_proofs.toml#delivery-media-missing-unchecked.
    """
    root = tmp_path.as_uri()
    hit = _hit("photo", "the lobby sketch", _image_metadata(root, "e" * 64))

    def search() -> tuple[object, dict]:
        deliveries.clear()
        response = search_memory(
            "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
            retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [hit])),
        )
        return response.hits[0].image, _delivery(deliveries, "mcp_search")

    image, record = search()
    assert image is not None and record["delivered"][0]["mode"] == "image"

    (tmp_path / f"{'e' * 64}.png").unlink()
    image, record = search()

    assert image is None
    assert [(d["id"], d["mode"]) for d in record["delivered"]] == [(_id("photo"), "caption")]
    assert record["dropped"] == [{"tenant": MULTIMODAL_TENANT, "id": _id("photo"), "reason": "media_missing"}]


@pytest.mark.parametrize(
    ("probe", "reason"),
    [("unreadable", "media_missing"), ("outside-root", "media_denied"), ("unresolvable", "media_missing")],
)
def test_unavailable_local_image_keeps_caption_and_other_hits(deliveries, tmp_path, monkeypatch, probe, reason) -> None:
    """Red proof: red_proofs.toml#delivery-media-probe-crashes, red_proofs.toml#delivery-media-probe-outside-root,
    red_proofs.toml#delivery-media-unresolvable-denied."""
    root = tmp_path / "objects"
    root.mkdir()
    outside = tmp_path / "separate.png"
    outside.write_bytes(b"fixture")
    root_uri = root.as_uri()
    photo = _hit("photo", "the lobby sketch", _image_metadata(root_uri, "e" * 64))
    note = _hit("note", "the review moved to Thursday")

    def decode(uri, *, resolve=True):
        if uri == root_uri:
            return local_path_for(uri, resolve=resolve)
        if probe == "unreadable":
            raise PermissionError("fixture original is inaccessible")
        if probe == "unresolvable":
            return local_path_for(uri, resolve=resolve)
        return outside

    resolve_path = Path.resolve

    def resolve(path, strict=False):
        if probe == "unresolvable" and path.name == f"{'e' * 64}.png":
            raise OSError("fixture original cannot be resolved")
        return resolve_path(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr("recall.application.retrieval.local_path_for", decode)
    response = None
    try:
        response = search_memory(
            "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root_uri},
            retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [photo, note])),
        )
    except PermissionError:
        response = None

    assert response is not None
    assert [hit.text for hit in response.hits] == ["the lobby sketch", "the review moved to Thursday"]
    assert response.hits[0].image is None
    assert _delivery(deliveries, "mcp_search")["dropped"] == [
        {"tenant": MULTIMODAL_TENANT, "id": _id("photo"), "reason": reason}
    ]


def test_a_stalled_existence_probe_withholds_originals_within_one_deadline(deliveries, tmp_path, monkeypatch) -> None:
    """Red proof: red_proofs.toml#delivery-media-probe-unbounded."""
    root = tmp_path.as_uri()
    photo = _hit("photo", "the lobby sketch", _image_metadata(root, "e" * 64))
    plan = _hit("plan", "the floor plan", _image_metadata(root, "f" * 64))
    release = threading.Event()
    finished = threading.Event()
    probe = retrieval._probe_original

    def stalled(root_uri, object_uri):
        release.wait(3)
        result = probe(root_uri, object_uri)
        finished.set()
        return result

    monkeypatch.setattr(retrieval, "MEDIA_PROBE_SECONDS", 0.05)
    monkeypatch.setattr(retrieval, "_probe_original", stalled)
    try:
        response = search_memory(
            "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
            retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [photo, plan])),
        )
        assert not finished.is_set()
    finally:
        release.set()

    assert [hit.text for hit in response.hits] == ["the lobby sketch", "the floor plan"]
    assert [hit.image for hit in response.hits] == [None, None]
    assert _delivery(deliveries, "mcp_search")["dropped"] == [
        {"tenant": MULTIMODAL_TENANT, "id": _id(name), "reason": "media_unchecked"} for name in ("photo", "plan")
    ]


def test_slot_admission_spends_the_same_deadline_as_the_probe(deliveries, tmp_path, monkeypatch) -> None:
    """Red proof: red_proofs.toml#delivery-media-probe-admission-budget."""
    root = tmp_path.as_uri()
    photo = _hit("photo", "the lobby sketch", _image_metadata(root, "e" * 64))
    clock = Mock(wraps=retrieval.time)
    clock.monotonic.return_value = 10.0
    slots = Mock()

    def admit(*, timeout):
        clock.monotonic.return_value += 0.875
        return True

    def probe_result(_future, timeout=None):
        if timeout is None or timeout >= 0.25:
            return "present"
        raise TimeoutError

    slots.acquire.side_effect = admit
    monkeypatch.setattr(retrieval, "time", clock)
    monkeypatch.setattr(retrieval, "MEDIA_PROBE_SECONDS", 1.0)
    monkeypatch.setattr(retrieval, "_PROBE_SLOTS", slots)
    monkeypatch.setattr(Future, "result", probe_result)
    response = search_memory(
        "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
        retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [photo])),
    )

    assert response.hits[0].image is None
    assert _delivery(deliveries, "mcp_search")["dropped"] == [
        {"tenant": MULTIMODAL_TENANT, "id": _id("photo"), "reason": "media_unchecked"}
    ]


def test_a_stalled_existence_probe_does_not_hold_process_exit(tmp_path) -> None:
    """Red proof: red_proofs.toml#delivery-media-probe-shutdown."""
    program = """
import sys
from pathlib import Path
from threading import Event

from recall.embeddings import HashingEmbedder
from recall.multimodal import MULTIMODAL_TENANT
from recall.application import retrieval
from tests.test_image_delivery import _hit, _image_metadata, _result, _retrieval

started = Event()
blocked = Event()

def stalled(*_uris):
    started.set()
    blocked.wait(30)

root = Path(sys.argv[1]).as_uri()
hit = _hit("photo", "a caption", _image_metadata(root, "e" * 64))
retrieval.MEDIA_PROBE_SECONDS = 0.1
retrieval._probe_original = stalled
response = retrieval.search_memory(
    "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
    retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [hit])),
)
assert started.wait(2)
assert response.hits[0].image is None
print("caption returned", flush=True)
"""
    stderr_path = tmp_path / "stderr.txt"
    with stderr_path.open("wb") as stderr:
        child = subprocess.Popen(
            [sys.executable, "-c", program, str(tmp_path)], stdout=subprocess.PIPE, stderr=stderr
        )
        assert child.stdout is not None
        with child.stdout:
            returned = child.stdout.readline()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired as exc:
                child.kill()
                child.wait()
                raise AssertionError("the probe kept the process alive after search returned") from exc
            rest = child.stdout.read()
    assert child.returncode == 0, stderr_path.read_text(errors="replace")
    assert (returned + rest).splitlines() == [b"caption returned"]


def test_image_delivery_defers_local_path_resolution_to_confinement(tmp_path, monkeypatch) -> None:
    """Red proof: red_proofs.toml#delivery-media-resolves-before-confinement."""
    root = tmp_path.as_uri()
    photo = _hit("photo", "the lobby sketch", _image_metadata(root, "e" * 64))
    requested_resolution = []

    def decode(uri, *, resolve=True):
        requested_resolution.append(resolve)
        if resolve:
            return local_path_for(uri)
        return local_path_for(uri, resolve=False)

    monkeypatch.setattr("recall.application.retrieval.local_path_for", decode)
    response = search_memory(
        "store:image", HashingEmbedder(dim=64), "q", k=5, env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
        retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [photo])),
    )

    assert requested_resolution == [False, False]
    assert response.hits[0].image is not None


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

    assert [(d["id"], d["mode"]) for d in record["delivered"]] == [(_id("image"), "caption")]
    assert record["dropped"] == [
        {"tenant": "memory", "id": _id("note"), "reason": "max_items"},
        {"tenant": "memory", "id": _id("old"), "reason": "verdict:low_confidence"},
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


@pytest.mark.parametrize("surface", ["mcp_search", "mcp_evidence"])
def test_delivery_includes_separately_returned_related_captions(surface, monkeypatch, deliveries) -> None:
    """Red proof: red_proofs.toml#delivery-related-items-missing, red_proofs.toml#delivery-related-search-items-missing."""
    seed = _hit("seed", "the approved plan")
    related = _hit("related", "a plan sketch", _image_metadata("file:///objects", "a" * 64))
    monkeypatch.setattr(
        "recall.application.retrieval.trusted_related",
        lambda *_a, **_kw: RelatedEvidenceResult("seed", "source", (related,), 0, "memory-generation"),
    )
    kwargs = {
        "env": {"RECALL_MULTIMODAL_OBJECT_ROOT": "file:///objects"},
        "include_related": True,
        "retrieve": lambda *_a, **_kw: _retrieval(_result("memory", [seed])),
    }
    args = ("store:memory", HashingEmbedder(dim=64), "q")
    if surface == "mcp_evidence":
        response = evidence_memory(*args, max_items=1, **kwargs)
        assert [item.chunk_id for item in response.items] == ["seed"]
    else:
        response = search_memory(*args, **kwargs)
    assert [item.chunk_id for item in response.related_items] == ["related"]

    record = _delivery(deliveries, surface)
    assert record["candidate_count"] == 2
    assert [(row["mode"], row["score"]) for row in record["delivered"]] == [("text", 0.9), ("caption", 0.9)]
    expected_drops = ["media_denied"] if surface == "mcp_search" else []
    assert [row["reason"] for row in record["dropped"]] == expected_drops


def test_delivery_uses_the_evidence_response_abstention(deliveries) -> None:
    """Red proof: red_proofs.toml#delivery-evidence-abstention-from-retrieval."""
    result = replace(
        _result("memory", [_demoted(_hit("note", "an unverified fact"), "unverified")]),
        calibration_status="missing", trust_state="degraded",
    )
    assert not result.abstained
    response = evidence_memory(
        "store:memory", HashingEmbedder(dim=64), "q", env={},
        retrieve=lambda *_a, **_kw: _retrieval(result),
    )

    assert response.decision == "abstain"
    record = _delivery(deliveries, "mcp_evidence")
    assert record["abstained"] is True
    assert record["trust_verdict"] == response.trust_state


def test_delivery_hashes_each_custom_chunk_identifier(deliveries) -> None:
    """Red proof: red_proofs.toml#delivery-raw-custom-identifier."""
    kept = _hit("custom identifier for the sent row", "approved note")
    omitted = _hit("custom identifier for the omitted row", "unused note")
    cut = "custom identifier for the rank cut"
    record_delivery(
        surface="test", query="q", tenant="memory", candidates=[kept, omitted], rank_cut=[cut],
        delivered=[delivered_hit(kept)], reasons={}, otherwise="not_selected",
        abstained=False, trust_state="trusted",
    )

    record = _delivery(deliveries, "test")
    expected = {_id(value) for value in (kept.chunk.id, omitted.chunk.id, cut)}
    assert {row["id"] for row in record["candidate_ids"]} == expected
    assert [row["id"] for row in record["delivered"]] == [_id(kept.chunk.id)]
    assert {row["id"] for row in record["dropped"]} == expected - {_id(kept.chunk.id)}


def test_delivered_caption_ignores_bundle_selection_exclusions(deliveries) -> None:
    """Red proof: red_proofs.toml#delivery-caption-misuses-exclusion."""
    hit = _hit("caption", "a sketch", _image_metadata("file:///objects", "b" * 64))
    record_delivery(
        surface="test", query="q", tenant="memory", candidates=[hit], rank_cut=(),
        delivered=[delivered_hit(hit)], reasons={hit.chunk.id: "max_items"}, otherwise="not_selected",
        abstained=False, trust_state="trusted",
    )

    assert _delivery(deliveries, "test")["dropped"] == []


def _federated_search(
    by_tenant: dict[str, list[TrustedHit]], tmp_path: Path, *, mode: Literal["active", "shadow"] = "active",
) -> SearchResult:
    plan = _image_plan()
    primary, rescue = plan.selected_legs
    plan = replace(plan, rescue_limit=2, selected_legs=(primary, replace(rescue, limit=2)))
    env = {"RECALL_MULTIMODAL_OBJECT_ROOT": tmp_path.as_uri()}

    def retrieve(store: object, _embedder: object, _query: str, *_args: object, **_kwargs: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        result = _result(tenant, by_tenant[tenant])
        rank_cut_ids = ("secondary rank cut",) if tenant == MULTIMODAL_TENANT else ()
        return _retrieval(replace(result, diagnostics=replace(result.diagnostics, rank_cut_ids=rank_cut_ids)))

    execution = prepare_federated_execution(
        plan,
        config=FederationConfig(mode=mode, max_legs=2, result_k=2, primary_prefix=1, rescue_slots=1),
        registry=_Registry(),  # type: ignore[arg-type]  # the adapter reads only _get_federation_store
        current_store="store:memory", current_embedder=HashingEmbedder(dim=64), env=env,
        retrieve_trusted_fn=retrieve,
    )
    return search_memory(
        execution.store, execution.embedder, "q", k=2, env=env,
        retrieve=execution.retrieve_trusted, media_tenants=execution.tenants,
    )


def test_delivery_records_federation_and_retriever_cuts(deliveries, tmp_path) -> None:
    """Red proof: red_proofs.toml#delivery-federation-cuts-lost."""
    root = tmp_path.as_uri()
    by_tenant = {
        "memory": [_hit("primary", "the approved plan")],
        MULTIMODAL_TENANT: [
            _hit("served", "the chosen sketch", _image_metadata(root, "b" * 64)),
            _hit("omitted", "another sketch", _image_metadata(root, "c" * 64)),
        ],
    }
    response = _federated_search(by_tenant, tmp_path)
    assert [item.chunk_id for item in response.hits] == ["primary", "served"]
    record = _delivery(deliveries, "mcp_search")
    assert [(row["tenant"], row["reason"]) for row in record["dropped"]] == [
        (MULTIMODAL_TENANT, "federation_cut"),
        (MULTIMODAL_TENANT, "rank_cut"),
    ]
    assert record["candidate_count"] == 4

    deliveries.clear()
    response = _federated_search(by_tenant, tmp_path, mode="shadow")
    assert [item.chunk_id for item in response.hits] == ["primary"]
    record = _delivery(deliveries, "mcp_search")
    assert record["candidate_count"] == 1
    assert record["dropped"] == []


def test_delivery_keeps_same_chunk_ids_from_distinct_tenants(deliveries, tmp_path) -> None:
    """Red proof: red_proofs.toml#delivery-federation-identity-collapsed."""
    image = _hit("shared", "an independent sketch", _image_metadata(tmp_path.as_uri(), "d" * 64))
    response = _federated_search({
        "memory": [replace(_hit("shared", "the approved plan"), confidence=0.8)],
        MULTIMODAL_TENANT: [image],
    }, tmp_path)
    assert [item.chunk_id for item in response.hits] == ["shared", "shared"]

    record = _delivery(deliveries, "mcp_search")
    assert [row["score"] for row in record["delivered"]] == [0.8, 0.9]
    assert [row["tenant"] for row in record["delivered"]] == ["memory", MULTIMODAL_TENANT]
    assert record["candidate_count"] == 3


@pytest.mark.parametrize("surface", [search_memory, evidence_memory], ids=["mcp-search", "mcp-evidence"])
def test_mcp_skips_delivery_assembly_when_info_is_disabled(surface, monkeypatch, caplog) -> None:
    """Red proof: red_proofs.toml#delivery-disabled-mcp-search, red_proofs.toml#delivery-disabled-mcp-evidence."""
    caplog.set_level(logging.WARNING, logger="recall.delivery")
    recorder = Mock()
    monkeypatch.setattr("recall.application.retrieval.record_delivery", recorder)
    result = _result("memory", [_hit("note", "an approved note")])

    surface("store:memory", HashingEmbedder(dim=64), "q", env={}, retrieve=lambda *_a, **_kw: _retrieval(result))

    recorder.assert_not_called()


def test_cli_skips_delivery_assembly_when_info_is_disabled(tmp_path, monkeypatch, caplog, capsys) -> None:
    """Red proof: red_proofs.toml#delivery-disabled-cli."""
    caplog.set_level(logging.WARNING, logger="recall.delivery")
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    recorder = Mock()
    monkeypatch.setattr("recall.cli_commands.search_cmd.record_delivery", recorder)
    memos = tmp_path / "memos"
    memos.mkdir()
    (memos / "sample.md").write_text("The approved review is every Thursday.", encoding="utf-8")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    args = ["--embedder", "hashing", "--dsn", dsn]
    main([*args, "index", str(memos)])
    capsys.readouterr()

    main([*args, "search", "approved review", "-k", "1"])

    assert "sample.md" in capsys.readouterr().out
    recorder.assert_not_called()
