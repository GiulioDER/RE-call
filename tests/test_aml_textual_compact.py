"""Exercise Textual admission through the hosted Add and Search API."""

import pytest
from starlette.testclient import TestClient

from recall.rerank import NoOpReranker
from recall_aml.app import create_app
from recall_aml.config import HostedSettings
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
