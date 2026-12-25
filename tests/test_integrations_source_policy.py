"""The LangChain and LlamaIndex retrievers apply the source policy their caller passes.

Database-backed: one corpus is indexed under a policy that keeps `billing.md` for the principal
`finance`, then read through each adapter's documented factory. CI does not install LlamaIndex, so
its adapter runs there over a stand-in for the four host classes it uses.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from recall.calibration import Calibration
from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.model_factories import make_embedder
from recall.retriever import DocumentExpansionPolicy, StructuralExpansionPolicy
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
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
EXPANSION = {
    "document_expansion": DocumentExpansionPolicy(enabled=True),
    "structural_expansion": StructuralExpansionPolicy(enabled=True),
}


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


@pytest.mark.parametrize("expansion", [{}, EXPANSION], ids=["plain", "expanded"])
def test_a_denied_source_reaches_neither_results_nor_evidence(adapter, store, expansion) -> None:
    """red_proofs.toml#langchain-retriever-ignores-source-policy and
    red_proofs.toml#llamaindex-retriever-ignores-source-policy"""
    guest = {
        "security_policy": POLICY, "access_context": AccessContext("guest", store.tenant), **expansion,
    }
    returned, evidence = _found(adapter, store, INVOICES, **guest)
    assert "Invoices are generated" not in returned, "the retriever returned a source its policy denies"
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
