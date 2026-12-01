"""Prove the two MCP projections share selection and authorize Voyage before egress."""

from datetime import UTC, datetime, timedelta
from time import perf_counter
from types import SimpleNamespace

import pytest

from recall.profiles import resolve_retrieval_profile
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.timing import TimedEmbedder
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall_mcp import retrieval, textual_evidence


def _exercise(monkeypatch, *, mode="voyage", egress=True, classification="public"):
    policy = SourceSecurityPolicy([
        SourceRule("approved", classification=classification),
    ])
    access = AccessContext("reader", "textual-public", egress_allowed=egress)
    now = datetime.now(UTC)
    hits = [
        TrustedHit(
            Chunk(value, f"approved/{value}.md", value * 3100,
                  {"security_policy_digest": policy.digest}),
            0.9, 0.9, verdict, Provenance(f"approved/{value}.md", None, None, now),
            Validity(None, None, None),
        )
        for value, verdict in (("a", "ok"), ("b", "ok"), ("c", "ok"), ("x", "low_confidence"))
    ]
    trusted = TrustedResult(
        "question", hits, False, "", False, StalenessReport(False, now, timedelta(0), timedelta(days=2)),
        calibration_id="fixture", calibration_status="certified",
        tenant_id="textual-public", generation_id="fixture-generation",
    )
    store = SimpleNamespace(tenant="textual-public")
    profile = resolve_retrieval_profile({})
    calls = []

    def rank(query, documents, key):
        assert query == "question"
        calls.append([value[0] for value in documents])
        if mode == "provider-rejected":
            raise ValueError("provider rejected")
        return [2, 1, 0], 10

    monkeypatch.setattr(textual_evidence, "_rank", rank)
    monkeypatch.setattr(
        textual_evidence, "evidence_encoding", lambda: SimpleNamespace(encode_ordinary=lambda text: text)
    )
    env = {
        "RECALL_TEXTUAL_EVIDENCE_PACKING": mode if mode != "provider-rejected" else "voyage",
        "RECALL_TEXTUAL_EVIDENCE_TENANT": "textual-public",
        "VOYAGE_API_KEY": "test-key",
        "RECALL_SOURCE_POLICY_FILE": "test-policy",
    }

    def retrieve(*args, **kwargs):
        return retrieval._Retrieval(trusted, TimedEmbedder(object()), profile, perf_counter(), 0, 3)

    args = dict(
        store=store, embedder=object(), query="question", k=3, explain=True, env=env,
        security_policy=policy, access_context=access, _retrieve_trusted_fn=retrieve,
    )
    return (
        retrieval.search_memory(**args),
        retrieval.evidence_memory(**args, register_evidence_cards_fn=lambda *_, **kw: None),
        calls,
    )


@pytest.mark.parametrize("mode", ["voyage", "provider-rejected"])
def test_compact_evidence_uses_same_admission_in_both_tools(monkeypatch, mode):
    """See red_proofs.toml#core-voyage-admission and red_proofs.toml#core-voyage-fallback."""
    search, evidence, calls = _exercise(monkeypatch, mode=mode)
    ids = ["b", "c"] if mode == "voyage" else ["a", "b"]
    assert calls == [["a", "b", "c"]] * 2
    assert [item.chunk_id for item in evidence.items] == ids
    assert search.evidence is not None and search.evidence.citable == ids
    assert [hit.chunk_id for hit in search.hits] == ["a", "b", "c", "x"]
    assert len(evidence.user_message) <= 8_000


@pytest.mark.parametrize("egress,classification", [(False, "public"), (True, "internal")])
def test_compact_evidence_requires_egress_and_public_classification(monkeypatch, egress, classification):
    """A read permission cannot authorize provider egress. See red_proofs.toml#core-voyage-egress."""
    search, evidence, calls = _exercise(monkeypatch, egress=egress, classification=classification)
    assert calls == []
    assert search.evidence is not None and search.evidence.citable == ["a", "b"]
    assert [item.chunk_id for item in evidence.items] == ["a", "b"]
