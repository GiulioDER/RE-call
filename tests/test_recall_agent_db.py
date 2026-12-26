"""Database-backed behaviour of `recall_agent` on the sanctioned development path.

Uses the hashing embedder (dim 64, offline) on throwaway tables from `make_store`, with
`TrustPolicy.development()` plus an explicit `Calibration` so the verdict machinery runs instead
of collapsing to `unverified` (see `dev_search_memory` in conftest for why that pairing is the
convention).
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import pytest

from recall.calibration import Calibration
from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.memory_lifecycle import ErasurePreflightRefused
from recall.security_policy import SOURCE_POLICY_ENV
from recall.trust_policy import TrustPolicy
from recall_agent import RecallAgentMemory
from recall.model_factories import make_embedder
from recall_mcp.indexing import IndexPreflightError
from tests.conftest import requires_db

pytestmark = requires_db


def _dev_memory(store: Any, env: dict[str, str] | None = None) -> RecallAgentMemory:
    return RecallAgentMemory(
        store=store,
        env=env,
        embedder=make_embedder("hashing"),
        policy=TrustPolicy.development(),
        calibration=Calibration(embedder="test-development", threshold=DEFAULT_GAP_THRESHOLD),
    )


def _payload(result: dict[str, Any]) -> dict[str, Any]:
    return json.loads(result["content"][0]["text"])


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    (tmp_path / "deploy.md").write_text(
        "# Deploy pipeline\n\nThe deploy pipeline uses blue green switches for rollout.\n",
        encoding="utf-8",
    )
    (tmp_path / "billing.md").write_text(
        "# Billing\n\nInvoices are generated nightly by the billing batch job.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_index_search_and_forget_roundtrip_through_the_write_tools(make_store, corpus) -> None:
    memory = _dev_memory(make_store(64))

    indexed = _payload(asyncio.run(memory._recall_index({"path": str(corpus)})))
    assert indexed.get("files", indexed.get("indexed_files", 1))  # shape asserted loosely below

    found = _payload(
        asyncio.run(
            memory._recall_search(
                {"query": "the deploy pipeline uses blue green switches for rollout"}
            )
        )
    )
    assert found["trust_state"] == "degraded"  # development mode says so out loud
    assert found["hits"], "indexed text should be retrievable"
    top = found["hits"][0]
    assert top["verdict"] == "ok"  # the explicit calibration keeps verdicts running
    assert "deploy" in top["source"]

    gone = _payload(asyncio.run(memory._recall_forget({"sources": [top["source"]]})))
    assert gone
    after = _payload(
        asyncio.run(
            memory._recall_search(
                {"query": "the deploy pipeline uses blue green switches for rollout"}
            )
        )
    )
    assert all("deploy" not in hit["source"] for hit in after.get("hits", []))


def test_evidence_returns_a_decision_and_citable_items(make_store, corpus) -> None:
    memory = _dev_memory(make_store(64))
    asyncio.run(memory._recall_index({"path": str(corpus)}))
    payload = _payload(
        asyncio.run(
            memory._recall_evidence(
                {"query": "invoices are generated nightly by the billing batch job"}
            )
        )
    )
    assert payload["decision"] in {"answer", "abstain"}
    if payload["decision"] == "answer":
        assert payload["items"]
        assert payload["system_prompt"]


def test_session_start_digest_reflects_the_chunk_count_and_stays_silent_when_empty(
    make_store, corpus
) -> None:
    memory = _dev_memory(make_store(64))
    assert asyncio.run(memory._session_start({}, None, None)) == {}

    asyncio.run(memory._recall_index({"path": str(corpus)}))
    injected = asyncio.run(memory._session_start({}, None, None))
    context = injected["hookSpecificOutput"]["additionalContext"]
    assert "indexed chunks" in context
    assert "recall_search" in context


def test_concurrent_tool_calls_serialise_without_error(make_store, corpus) -> None:
    memory = _dev_memory(make_store(64))
    asyncio.run(memory._recall_index({"path": str(corpus)}))

    async def burst() -> list[dict[str, Any]]:
        return await asyncio.gather(
            *(
                memory._recall_search({"query": "deploy pipeline blue green rollout"})
                for _ in range(4)
            )
        )

    results = asyncio.run(burst())
    assert len(results) == 4
    assert all(_payload(r)["trust_state"] == "degraded" for r in results)


def _restricted(
    corpus: Path,
    purposes: tuple[str, ...] = ("retrieval", "indexing", "erasure"),
    **operator: str,
) -> dict[str, str]:
    """An environment whose source policy keeps `billing.md` for the principal `finance`."""
    everyone = {"principals": [], "purposes": purposes, "redactions": []}
    rules = [
        {**everyone, "prefix": "deploy.md"},
        {**everyone, "prefix": "billing.md", "principals": ["finance"]},
    ]
    path = corpus / "policy.json"
    path.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    return {SOURCE_POLICY_ENV: str(path), "RECALL_INDEX_ROOT": str(corpus), **operator}


def _refusal(call: Coroutine[Any, Any, Any]) -> str:
    """The policy refusal `call` ended in, or an empty string when it was served."""
    try:
        asyncio.run(call)
    except (IndexPreflightError, ErasurePreflightRefused) as exc:
        return str(exc)
    return ""


INVOICES = {"query": "invoices are generated nightly by the billing batch job"}
DEPLOY = {"query": "the deploy pipeline uses blue green switches for rollout"}


@pytest.mark.parametrize("tool", ["_recall_search", "_recall_evidence"])
def test_the_source_policy_hides_a_memo_from_the_agent(make_store, corpus, tool) -> None:
    """red_proofs.toml#recall-agent-search-ignores-source-policy and
    red_proofs.toml#recall-agent-search-ignores-the-operator-principal"""
    store = make_store(64)
    finance = _restricted(corpus, RECALL_PRINCIPAL="finance")
    assert _refusal(_dev_memory(store, finance)._recall_index({"path": str(corpus)})) == ""

    def found(env: dict[str, str], question: dict[str, str]) -> str:
        return json.dumps(_payload(asyncio.run(getattr(_dev_memory(store, env), tool)(question))))

    denied = found(_restricted(corpus), INVOICES)
    assert "Invoices are generated nightly" not in denied, "the agent read a memo its policy denies"
    assert "uses blue green switches" in found(_restricted(corpus), DEPLOY)
    assert "Invoices are generated nightly" in found(finance, INVOICES)


def test_the_source_policy_applies_when_the_agent_indexes(make_store, corpus) -> None:
    """red_proofs.toml#recall-agent-index-ignores-source-policy"""
    store = make_store(64)
    call = _dev_memory(store, _restricted(corpus))._recall_index({"path": str(corpus)})
    assert "'billing.md' denied" in _refusal(call)
    assert store.count() == 0


def test_the_source_policy_applies_when_the_agent_forgets(make_store, corpus) -> None:
    """red_proofs.toml#recall-agent-forget-ignores-source-policy"""
    store = make_store(64)
    finance = _dev_memory(store, _restricted(corpus, RECALL_PRINCIPAL="finance"))
    asyncio.run(finance._recall_index({"path": str(corpus)}))
    before = store.count()
    billing = {"sources": ["billing.md"]}
    call = _dev_memory(store, _restricted(corpus))._recall_forget(billing)
    assert "'billing.md' is not authorized for erasure" in _refusal(call)
    assert store.count() == before
    asyncio.run(finance._recall_forget(billing))
    assert store.count() < before


def test_the_agent_indexes_only_what_the_policy_grants_for_indexing(make_store, corpus) -> None:
    """red_proofs.toml#recall-agent-index-uses-the-retrieval-purpose"""
    store = make_store(64)

    def refusal(*purposes: str) -> str:
        memory = _dev_memory(store, _restricted(corpus, purposes, RECALL_PRINCIPAL="finance"))
        return _refusal(memory._recall_index({"path": str(corpus)}))

    assert "denied" in refusal("retrieval", "erasure"), "indexed without the indexing purpose"
    assert store.count() == 0
    assert refusal("retrieval", "indexing") == ""
    assert store.count() > 0


def test_the_agent_forgets_only_what_the_policy_grants_for_erasure(make_store, corpus) -> None:
    """red_proofs.toml#recall-agent-forget-uses-the-retrieval-purpose"""
    store = make_store(64)
    env = _restricted(corpus, ("retrieval", "indexing"), RECALL_PRINCIPAL="finance")
    memory = _dev_memory(store, env)
    assert _refusal(memory._recall_index({"path": str(corpus)})) == ""
    before = store.count()
    assert before > 0
    refused = _refusal(memory._recall_forget({"sources": ["deploy.md"]}))
    assert "'deploy.md' is not authorized for erasure" in refused
    assert store.count() == before
