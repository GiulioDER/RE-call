"""Prove the two MCP projections share selection and authorize Voyage before egress."""

from datetime import UTC, datetime, timedelta
from time import perf_counter
from types import SimpleNamespace

import pytest

from recall.evidence import (
    EvidencePolicy, admit_evidence, build_evidence_bundle, render_evidence_prompt,
)
from recall.profiles import resolve_retrieval_profile
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.timing import TimedEmbedder
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall.application import retrieval, textual_evidence


def _exercise(
    monkeypatch, *, mode="voyage", egress=True, classification="public", extra_env=None
):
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
    monkeypatch.setattr(retrieval, "register_evidence_cards", lambda *a, **kw: None)
    monkeypatch.setattr(
        textual_evidence, "evidence_encoding", lambda: SimpleNamespace(encode_ordinary=lambda text: text)
    )
    env = {
        "RECALL_TEXTUAL_EVIDENCE_PACKING": mode if mode != "provider-rejected" else "voyage",
        "RECALL_TEXTUAL_EVIDENCE_TENANT": "textual-public",
        "VOYAGE_API_KEY": "test-key",
        "RECALL_SOURCE_POLICY_FILE": "test-policy",
        **(extra_env or {}),
    }

    def retrieve(*args, **kwargs):
        return retrieval._Retrieval(trusted, TimedEmbedder(object()), profile, perf_counter(), 0, 3)

    args = dict(
        store=store, embedder=object(), query="question", k=3, explain=True, env=env,
        security_policy=policy, access_context=access, retrieve=retrieve,
    )
    return (
        retrieval.search_memory(**args),
        retrieval.evidence_memory(**args),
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


def test_compact_search_without_citations_has_no_answer_check(monkeypatch):
    """red_proofs.toml#mcp-answer-check-requires-citations"""
    monkeypatch.setattr(textual_evidence, "EVIDENCE_TOKEN_CAP", 1_000)
    search, evidence, _ = _exercise(monkeypatch, mode="original")

    assert search.hits[0].verdict == "ok"
    assert search.evidence is not None and search.evidence.citable == []
    assert search.evidence.reason_code == "evidence_budget_exhausted"
    assert search.answer_check == evidence.answer_check == "not_applicable"
    assert "UNCONFIRMED" not in search.advice


def _trusted(texts):
    now = datetime.now(UTC)
    hits = [
        TrustedHit(
            Chunk(f"c{index}", f"approved/{index}.md", text, {}), 0.9, 0.9, "ok",
            Provenance(f"approved/{index}.md", None, None, now), Validity(None, None, None),
        )
        for index, text in enumerate(texts)
    ]
    return TrustedResult(
        "question", hits, False, "", False,
        StalenessReport(False, now, timedelta(0), timedelta(days=2)),
        calibration_id="fixture", calibration_status="certified",
        tenant_id="textual-public", generation_id="fixture-generation",
    )


def _bundle(texts):
    return build_evidence_bundle(_trusted(texts), EvidencePolicy(max_items=len(texts)))


def test_admission_counts_each_item_once_when_the_cap_binds():
    """Invariant: admission serializes and counts each candidate once plus the chosen message,
    not one message per candidate. See
    red_proofs.toml#evidence-admission-prices-whole-message-per-item."""
    counted = []

    def count(text):
        counted.append(len(text))
        return len(text)

    bundle = _bundle([chr(97 + index % 26) * 400 for index in range(50)])
    selected = admit_evidence(bundle, max_items=50, max_tokens=8_000, count_tokens=count)
    assert 0 < len(selected.items) < 50
    assert len(render_evidence_prompt(selected)[1]) <= 8_000
    assert sum(counted) <= 3 * len(render_evidence_prompt(bundle)[1])


def test_admission_holds_the_cap_when_joined_counts_exceed_the_estimate():
    """Invariant: the admitted message never exceeds the cap when joining items costs more than
    the per-item estimate. See red_proofs.toml#admission-exact-trim-removed."""

    def count(text):
        return len(text) + 40 * text.count('},{')

    selected = admit_evidence(
        _bundle(["x" * 400 for _ in range(40)]), max_items=40, max_tokens=8_000, count_tokens=count
    )
    assert selected.items
    assert count(render_evidence_prompt(selected)[1]) <= 8_000


def test_single_oversized_candidate_reports_a_selection(monkeypatch):
    """Invariant: when the cap removes the only candidate, `textual_packing.status` does not say
    no selection was needed. See red_proofs.toml#compact-single-candidate-reports-no-selection."""
    monkeypatch.setattr(
        textual_evidence, "evidence_encoding",
        lambda: SimpleNamespace(encode_ordinary=lambda text: text),
    )
    env = {
        "RECALL_TEXTUAL_EVIDENCE_PACKING": "voyage",
        "RECALL_TEXTUAL_EVIDENCE_TENANT": "textual-public",
        "VOYAGE_API_KEY": "test-key",
        "RECALL_SOURCE_POLICY_FILE": "test-policy",
    }
    selected, packing = textual_evidence.compact_textual_evidence(
        _trusted(["y" * 9_000]), 3, env=env, store_tenant="textual-public",
        security=None, access=None, remaining_seconds=5.0,
    )
    assert selected is not None and selected.items == ()
    assert packing["status"] == "original"
    assert packing["item_count"] == 0


def test_startup_names_configurations_that_disable_compact_evidence():
    """Invariant: an unserved tenant or federation on is named at startup, not silently ignored.
    See red_proofs.toml#compact-startup-misses-unserved-tenant."""
    env = {
        "RECALL_TEXTUAL_EVIDENCE_PACKING": "original",
        "RECALL_TEXTUAL_EVIDENCE_TENANT": "Textual-Public",
    }
    assert textual_evidence.textual_packing_warnings(env, ("textual-public",)) == [
        "RECALL_TEXTUAL_EVIDENCE_TENANT names 'Textual-Public', which this server does not "
        "serve, so compact evidence never applies"
    ]
    env["RECALL_TEXTUAL_EVIDENCE_TENANT"] = "textual-public"
    assert textual_evidence.textual_packing_warnings(env, ("textual-public",)) == []
    env["RECALL_FEDERATION_MODE"] = "shadow"
    assert len(textual_evidence.textual_packing_warnings(env, ("textual-public",))) == 1
    off = {"RECALL_TEXTUAL_EVIDENCE_PACKING": "off", "RECALL_FEDERATION_MODE": "shadow"}
    assert textual_evidence.textual_packing_warnings(off, ()) == []


def test_the_admission_client_bounds_one_attempt_by_the_admission_wait(monkeypatch):
    """Invariant: the shared admission client passes the admission wait to the transport and
    mounts no connection retries, so a slow provider costs one bounded attempt. See
    red_proofs.toml#admission-client-timeout-unbounded and
    red_proofs.toml#admission-client-retries-connections."""
    import requests

    from recall._voyage_http import Timeout
    from recall.rerank import (
        VOYAGE_ADMISSION_SECONDS, voyage_admission_client, voyage_admission_scores,
    )

    seen = []

    def request(self, method, url, timeout=None, **_kwargs):
        seen.append(timeout)
        raise requests.exceptions.ReadTimeout("slow")

    monkeypatch.setattr(requests.Session, "request", request)
    client = voyage_admission_client("test-key")
    with pytest.raises(Timeout):
        voyage_admission_scores(client, "q", ["a", "b"])
    assert seen == [VOYAGE_ADMISSION_SECONDS]
    assert client._session().get_adapter("https://").max_retries.total == 0


def test_admission_trim_drops_the_lowest_priority_item_first():
    """Invariant: when the exact recount trims, it drops the lowest priority admitted items, so
    the survivors are the highest ranked ones, shown in retrieval order. See
    red_proofs.toml#admission-trim-drops-highest-priority and
    red_proofs.toml#admission-exact-trim-removed."""

    def count(text):
        return len(text) + 40 * text.count('},{')

    bundle = _bundle(["x" * 400 for _ in range(40)])
    selected = admit_evidence(
        bundle, max_items=40, max_tokens=8_000, count_tokens=count,
        priority=list(range(39, -1, -1)),
    )
    ids = [item.chunk_id for item in selected.items]
    assert 0 < len(ids) < 40
    assert ids == [item.chunk_id for item in bundle.items[len(bundle.items) - len(ids):]]
    assert count(render_evidence_prompt(selected)[1]) <= 8_000


def test_compact_evidence_takes_precedence_over_query_aware_packing(monkeypatch):
    """Invariant: with query-aware packing also on, the approved tenant's evidence items are the
    compact selection, so they still equal the search tool's citable ids. See
    red_proofs.toml#compact-yields-to-query-aware."""
    monkeypatch.setattr(
        retrieval, "_query_aware_tokenizer", lambda: SimpleNamespace(count_tokens=len)
    )
    search, evidence, calls = _exercise(
        monkeypatch, extra_env={"RECALL_QUERY_AWARE_EVIDENCE": "on"}
    )
    assert calls == [["a", "b", "c"]] * 2
    assert [item.chunk_id for item in evidence.items] == ["b", "c"]
    assert search.evidence is not None and search.evidence.citable == ["b", "c"]
