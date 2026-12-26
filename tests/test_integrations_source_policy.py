"""The LangChain and LlamaIndex retrievers apply the source policy their caller passes.

Database-backed: one corpus is indexed under a policy that keeps `billing.md` for the principal
`finance`, then read through each adapter's documented factory. CI does not install LlamaIndex, so
its adapter runs there over a stand-in for the host classes it imports.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from recall.calibration import Calibration
from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.model_factories import make_embedder
from recall.security_policy import (
    SOURCE_POLICY_ENV,
    AccessContext,
    SourceRule,
    SourceSecurityPolicy,
    load_source_policy,
)
from recall.trust_policy import TrustPolicy
from recall_mcp.indexing import index_memory
from tests.conftest import requires_db

pytestmark = requires_db

INVOICES = "when are invoices generated nightly by the billing batch job"
DEPLOY = "how the deploy pipeline uses blue green switches for rollout"
PURPOSES = frozenset({"retrieval", "indexing"})
POLICY = SourceSecurityPolicy(
    (
        SourceRule("deploy.md", purposes=PURPOSES),
        SourceRule("billing.md", purposes=PURPOSES, principals=frozenset({"finance"})),
    )
)


class _HostRetriever:
    def __init__(self, callback_manager: Any = None) -> None:
        self.callback_manager = callback_manager

    def retrieve(self, query: str) -> list[Any]:
        return self._retrieve(SimpleNamespace(query_str=query))

    def _retrieve(self, query_bundle: Any) -> list[Any]:
        raise NotImplementedError


class _HostTextNode(SimpleNamespace):
    def get_content(self) -> str:
        return self.text


def _llamaindex_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    classes = {
        "llama_index": {},
        "llama_index.core": {},
        "llama_index.core.callbacks": {"CallbackManager": object},
        "llama_index.core.retrievers": {"BaseRetriever": _HostRetriever},
        "llama_index.core.schema": {
            "NodeWithScore": SimpleNamespace, "QueryBundle": object, "TextNode": _HostTextNode,
        },
    }
    for name, members in classes.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    name = "recall.integrations.llamaindex"
    # Register the absent entry with monkeypatch, so the adapter built on the stand-in is dropped.
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    del sys.modules[name]


@pytest.fixture(params=["langchain", "llamaindex"])
def adapter(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    if request.param == "langchain":
        pytest.importorskip("langchain_core")
    elif importlib.util.find_spec("llama_index") is None:
        _llamaindex_stand_in(monkeypatch)
    return importlib.import_module(f"recall.integrations.{request.param}").RecallRetriever


@pytest.fixture
def store(make_store: Any, tmp_path: Path) -> Any:
    (tmp_path / "deploy.md").write_text(
        "# Deploy pipeline\n\nThe deploy pipeline uses blue green switches for rollout.\n",
        encoding="utf-8",
    )
    (tmp_path / "billing.md").write_text(
        "# Billing\n\nInvoices are generated nightly by the billing batch job.\n",
        encoding="utf-8",
    )
    store = make_store(64)
    index_memory(
        store, make_embedder("hashing"), str(tmp_path), env={"RECALL_INDEX_ROOT": str(tmp_path)},
        security_policy=POLICY,
        security_context=AccessContext("finance", store.tenant, purpose="indexing"),
    )
    return store


def _found(adapter: Any, store: Any, query: str, **options: Any) -> tuple[str, str]:
    """The text the adapter returns for `query`, and the text its evidence bundle holds."""
    retriever = adapter.from_store(
        store,
        make_embedder("hashing"),
        policy=TrustPolicy.development(),
        calibration=Calibration(embedder="test-development", threshold=DEFAULT_GAP_THRESHOLD),
        include_untrusted=True,
        **options,
    )
    if hasattr(retriever, "retrieve"):
        returned = "\n".join(node.node.get_content() for node in retriever.retrieve(query))
    else:
        returned = "\n".join(document.page_content for document in retriever.invoke(query))
    return returned, "\n".join(item.text for item in retriever.evidence(query).items)


def test_a_denied_source_reaches_neither_results_nor_evidence(adapter, store) -> None:
    """red_proofs.toml#langchain-retriever-ignores-source-policy and
    red_proofs.toml#llamaindex-retriever-ignores-source-policy"""
    guest = {"security_policy": POLICY, "access_context": AccessContext("guest", store.tenant)}
    returned, evidence = _found(adapter, store, INVOICES, **guest)
    assert "Invoices are generated" not in returned, (
        "the retriever returned a source its policy denies"
    )
    assert "Invoices are generated" not in evidence, "the evidence holds a source its policy denies"
    for text in _found(adapter, store, DEPLOY, **guest):
        assert "blue green switches" in text


def test_the_principal_a_rule_names_still_reads_the_source(adapter, store) -> None:
    """red_proofs.toml#langchain-retriever-drops-the-caller and
    red_proofs.toml#llamaindex-retriever-drops-the-caller"""
    finance = AccessContext("finance", store.tenant)
    for text in _found(adapter, store, INVOICES, security_policy=POLICY, access_context=finance):
        assert "Invoices are generated" in text


def test_without_a_policy_every_source_is_searched(adapter, store) -> None:
    for text in _found(adapter, store, INVOICES):
        assert "Invoices are generated" in text


def test_the_policy_file_the_environment_names_is_not_applied(
    adapter, store, tmp_path, monkeypatch
) -> None:
    """red_proofs.toml#langchain-retriever-reads-the-environment-policy and
    red_proofs.toml#llamaindex-retriever-reads-the-environment-policy"""
    rule = {"purposes": sorted(PURPOSES), "redactions": []}
    rules = [
        {"prefix": "deploy.md", "principals": [], **rule},
        {"prefix": "billing.md", "principals": ["finance"], **rule},
    ]
    # The `store` fixture has already indexed this directory, so the file is not in the corpus.
    policy_file = tmp_path / "source-policy.json"
    policy_file.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    monkeypatch.setenv(SOURCE_POLICY_ENV, str(policy_file))
    guest = AccessContext("guest", store.tenant)
    assert not load_source_policy().decide("billing.md", guest).allowed
    for text in _found(adapter, store, INVOICES, access_context=guest):
        assert "Invoices are generated" in text


def test_a_retrieval_under_a_policy_needs_a_caller(adapter, store) -> None:
    """red_proofs.toml#langchain-retriever-skips-the-policy-without-a-caller and
    red_proofs.toml#llamaindex-retriever-skips-the-policy-without-a-caller"""
    with pytest.raises(ValueError, match="access_context is required"):
        _found(adapter, store, INVOICES, security_policy=POLICY)


def test_a_retrieval_for_a_caller_of_another_tenant_is_refused(adapter, store) -> None:
    """red_proofs.toml#langchain-retriever-admits-another-tenant and
    red_proofs.toml#llamaindex-retriever-admits-another-tenant"""
    foreign = AccessContext("finance", "another-tenant")
    with pytest.raises(PermissionError, match="does not match the serving store"):
        _found(adapter, store, INVOICES, security_policy=POLICY, access_context=foreign)
