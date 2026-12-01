"""Exercise Textual admission through the hosted Add and Search API."""

import pytest
from starlette.testclient import TestClient

from recall.rerank import NoOpReranker
from recall_aml.app import create_app
from recall_aml.config import HostedSettings
from recall_aml.models import SearchItem
from recall_aml.retrieval import HostedRetriever
from recall_aml.service import HostedService
from recall_aml.textual_compact import TextualCompactor, evidence_body
from recall_aml.variants import variant
from tests.test_aml_hosted import FakeEmbedder, FakeRepository, FakeTenantStore


class _ExactStore(FakeTenantStore):
    query_dense_exact = FakeTenantStore.query_dense


class _Repository(FakeRepository):
    def tenant_store(self, tenant):
        return _ExactStore(self, tenant)


@pytest.mark.parametrize("failure", ["provider", "permutation", "deadline"])
def test_textual_http_admission_and_fallback(monkeypatch, failure):
    """Voyage selects membership, display follows retrieval. See red_proofs.toml#textual-admission."""
    monkeypatch.setenv("RECALL_AML_RERANKER", "1")
    monkeypatch.setenv("RECALL_AML_TEXTUAL_VOYAGE_RERANKER", "1")
    state = {"mode": "rank", "calls": 0}
    documents_seen = []

    def rank(query, documents):
        assert query == "Where did we go?"
        state["calls"] += 1
        documents_seen[:] = documents
        if state["mode"] == "provider":
            raise RuntimeError("unavailable")
        if state["mode"] == "permutation":
            return [(0, 0.1)] * len(documents)
        return [(index, float(index)) for index in range(len(documents))]

    name = "C10_textual_voyage_compact"
    repository = _Repository()
    retriever = HostedRetriever(FakeEmbedder(), NoOpReranker())
    compactor = TextualCompactor(rank, count_tokens=len)
    settings = HostedSettings(
        "postgresql://unused", "test-bearer", "test", variant_name=name,
        authorized_user_id="textual-test",
    )
    service = HostedService(
        repository, None, retriever, behavior=variant(name), textual_compactor=compactor,
    )
    headers = {"Authorization": "Bearer test-bearer"}
    with TestClient(create_app(settings, service)) as client:
        added = client.post("/v1/add", headers=headers, json={
            "user_id": "textual-test", "request_id": "add", "session_id": "session",
            "messages": [
                {"role": "user", "content": value * 3500, "timestamp": f"2026-01-0{i}T12:00:00Z"}
                for i, value in enumerate("abc", start=1)
            ],
        })
        assert added.status_code == 200, added.text
        search = {"user_id": "textual-test", "query": "Where did we go?", "top_k": 3}
        denied = client.post("/v1/search", headers=headers, json={**search, "user_id": "different"})
        assert denied.status_code == 403
        assert state["calls"] == 0
        ranked = client.post("/v1/search", headers=headers, json=search)
        assert ranked.status_code == 200, ranked.text
        assert len(documents_seen) == 3
        assert ranked.headers["X-Recall-Reranker-Attempted"] == "0"
        ranked_items = ranked.json()["data"]
        assert [row["content"] for row in ranked_items] == documents_seen[1:]

        state["mode"] = failure
        if failure == "deadline":
            monkeypatch.setattr("recall_aml.textual_compact.stage_budget", lambda _: 0.0)
        fallback = client.post("/v1/search", headers=headers, json=search)
        assert fallback.status_code == 200, fallback.text
        fallback_items = fallback.json()["data"]
        assert [row["content"] for row in fallback_items] == documents_seen[:2]
        assert ranked_items[0] == fallback_items[-1]
        assert state["calls"] == (1 if failure == "deadline" else 2)
        for items in (ranked_items, fallback_items):
            assert all(item["session_id"] == "session" and item["created_at"] for item in items)
            assert len(evidence_body([item["content"] for item in items])) <= 8000


def _text_items(count, width):
    return [
        SearchItem(id=f"i{index}", content=chr(97 + index % 26) * width, source="s",
                   session_id="session", kind="raw", score=1.0 - index / 1000)
        for index in range(count)
    ]


def test_pack_counts_each_item_once_when_the_cap_binds():
    """Invariant: packing tokenizes each candidate once plus the chosen body, not one body per
    candidate. Red proof: the pre-fix loop at recall_aml/textual_compact.py
    (TextualCompactor.pack re-counting `evidence_body` of every trial) counted 653,560
    characters here against the 60,000 bound; the fixed loop counts 28,116 and keeps the same
    39 items (measured 2026-12-01 by calling pack directly on both versions)."""
    counted = []

    def count(body):
        counted.append(len(body))
        return len(body)

    items = _text_items(100, 200)
    kept = TextualCompactor(lambda q, d: [], count_tokens=count).pack(
        "q", items, top_k=100, allow_rerank=False
    )
    assert len(evidence_body([item.content for item in kept])) <= 8000
    assert [item.id for item in kept] == [item.id for item in items[: len(kept)]]
    assert sum(counted) <= 3 * sum(len(item.content) for item in items)


def test_pack_holds_the_cap_when_joined_counts_exceed_the_estimate():
    """Invariant: the admitted body never exceeds the cap, even when joining bullets costs more
    tokens than the per-item estimate. Red proof: deleting the exact recount loop in
    recall.evidence.admit_whole_items, which pack calls, admits 39 items whose body counts 9,436
    and fails the cap assertion; the fixed pack trims to 33 items counting 7,978 (measured
    2026-12-01)."""

    def count(body):
        return len(body) + 40 * body.count("\n")

    kept = TextualCompactor(lambda q, d: [], count_tokens=count).pack(
        "q", _text_items(60, 200), top_k=60, allow_rerank=False
    )
    assert kept
    assert count(evidence_body([item.content for item in kept])) <= 8000


def test_admission_timeout_falls_back_to_original_rank(monkeypatch):
    """Invariant: the shared admission client passes the admission wait to the transport, mounts
    no connection retries, and a transport timeout leaves packing on original rank. Red proof:
    in recall/rerank.py voyage_admission_client, `timeout=VOYAGE_ADMISSION_SECONDS * 10` fails
    the `seen` assertion with [12.5], and `connection_retries=2` fails the retry assertion with
    2 (both measured 2026-12-01)."""
    import requests

    from recall.rerank import (
        VOYAGE_ADMISSION_SECONDS, voyage_admission_client, voyage_admission_scores,
    )

    seen = []

    def request(self, method, url, timeout=None, **_kwargs):
        seen.append(timeout)
        raise requests.exceptions.ReadTimeout("slow")

    monkeypatch.setattr(requests.Session, "request", request)
    client = voyage_admission_client("test-key")
    compactor = TextualCompactor(
        lambda query, documents: voyage_admission_scores(client, query, documents)[0],
        count_tokens=len,
    )
    items = _text_items(5, 100)
    kept = compactor.pack("q", items, top_k=3, allow_rerank=True)
    assert seen == [VOYAGE_ADMISSION_SECONDS]
    assert client._session().get_adapter("https://").max_retries.total == 0
    assert [item.id for item in kept] == [item.id for item in items[:3]]


def test_pack_trim_drops_the_lowest_priority_item_first():
    """Invariant: when the exact recount trims, it drops the lowest priority admitted items, so
    the survivors are the highest ranked ones, shown in retrieval order. Red proof: `kept.pop(0)`
    in recall.evidence.admit_whole_items, which pack calls, keeps i21..i53 instead of i27..i59
    and drops the top ranked i59 (measured 2026-12-01; the mutant fails the ids assertion)."""

    def count(body):
        return len(body) + 40 * body.count("\n")

    items = _text_items(60, 200)
    kept = TextualCompactor(
        lambda query, documents: [(index, float(index)) for index in range(len(documents))],
        count_tokens=count,
    ).pack("q", items, top_k=60, allow_rerank=True)
    ids = [item.id for item in kept]
    assert len(ids) < 39  # the recount trimmed below the estimate's admission
    assert ids == [item.id for item in items[len(items) - len(ids):]]
    assert count(evidence_body([item.content for item in kept])) <= 8000
