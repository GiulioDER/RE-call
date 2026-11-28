"""Native link expansion keeps ACL filtering before text hydration and Voyage."""
import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_gate import evaluate
from recall.types import Chunk, RetrievalResult, ScoredChunk, StalenessReport
from recall_mcp import jira_native
from recall_mcp.retrieval import _retrieve_trusted, evidence_memory, search_memory

BASE = "https://jira.example.org"


def test_native_jira_authorizes_before_voyage_and_preserves_primary_evidence(tmp_path, monkeypatch):
    import json

    policy = SourceSecurityPolicy([
        SourceRule("seed"), SourceRule("shared"),
        SourceRule("owner", principals=frozenset({"owner"})),
    ])

    def issue(key, path, text):
        return Chunk(key, f"{BASE}/browse/{key}", text,
                     {"file": path, "security_policy_digest": policy.digest})

    seed = issue("OPS-41", "seed", "OPS-41 Seed title\nTest")
    shared = issue("OPS-42", "shared", "Allowed text")
    owner_only = issue("OPS-43", "owner", "Restricted text")
    now = datetime.now(UTC)
    baseline = evaluate(
        RetrievalResult("test evidence", [ScoredChunk(seed, 1)], False,
                        StalenessReport(False, now, timedelta(0), timedelta(days=2))),
        {}, None, now,
    )
    baseline = replace(baseline, tenant_id="test", generation_id="pinned",
                       calibration_id="certified", calibration_status="certified")
    graph = {"site": BASE, "tenant_id": "test", "generation_id": "pinned",
             "links": {"OPS-41": ["OPS-42", "OPS-43", "OPS-9999"], "OPS-42": ["OPS-44"]}}
    export = tmp_path / "native.json"
    export.write_text(json.dumps(graph), encoding="utf-8")
    configured = {"VOYAGE_API_KEY": "synthetic", "RECALL_JIRA_NATIVE_LINKS_FILE": str(export),
                  "RECALL_JIRA_LINK_FOLLOW": "on"}

    class Store:
        tenant = "test"
        generation_id = "pinned"

        def __init__(self):
            self.hydrated = []

        def iter_scoped_chunks(self, scope, *, sources, include_text):
            assert not include_text and scope.security_policy_digest == policy.digest
            assert set(sources) == {shared.source, owner_only.source, f"{BASE}/browse/OPS-9999"}
            return (replace(chunk, text="") for chunk in (shared, owner_only))

        def chunk_by_id(self, chunk_id):
            self.hydrated.append(chunk_id)
            return {shared.id: shared, owner_only.id: owner_only}[chunk_id]

        def supersession_all(self):
            return {}, frozenset(), {}

    store = Store()
    requests = []

    def rank(query, docs, key):
        requests.append(docs)
        return list(reversed(range(len(docs)))), 10

    monkeypatch.setattr(jira_native, "rank_jira_documents", rank)

    def run(env=configured, principal="reader", query="test evidence", source=None, *, egress=True,
            native=True):
        return _retrieve_trusted(
            store, object(), query, source, 5, None, None,
            security_policy=policy, access_context=AccessContext(principal, "test", egress_allowed=egress),
            env=env, reranker_builder=lambda *a, **kw: None,
            admission_factory=lambda profile: nullcontext(),
            trusted_search_fn=lambda *a, **kw: baseline,
            native_jira=native,
        )

    assert run({}).native_jira_items == ()
    assert run(query="test OPS-9999").native_jira_items == ()
    assert run(source=seed.source).native_jira_items == ()
    assert run(egress=False).native_jira_items == ()
    # STAKES-003: a caller that does not consume native items (provenance, reasoning, graph-first)
    # does not ask for them, so it sends nothing to Voyage. Red proof, 2026-11-28: with the
    # `native_jira and` check removed from the gate in `_retrieve_trusted`, this failed with
    # `assert (TrustedHit(...),) == ()`.
    assert run(native=False).native_jira_items == ()
    assert not store.hydrated and not requests
    retrieved = run()
    assert [hit.chunk.id for hit in retrieved.native_jira_items] == [shared.id]
    assert store.hydrated == [shared.id]
    assert requests == [[seed.text, "Allowed text\nLinked from retrieved issue: Seed title"]]

    owner = run(principal="owner")
    assert [hit.chunk.id for hit in owner.native_jira_items] == [owner_only.id, shared.id]
    # BUG-002: a lowercase hyphenated token such as utf-8 no longer suppresses link following. An
    # uppercase one such as UTF-8 still does, because it is written as Jira writes an issue key.
    # Red proof, 2026-11-28: with the gate on the case-insensitive `_JIRA_ISSUE_KEY` again,
    # this failed with `assert [] == ['OPS-42']`.
    assert [hit.chunk.id for hit in run(query="why does utf-8 input fail").native_jira_items] == [shared.id]
    # STAKES-003: with the exact ID route configured, a query it serves (a lowercase key it
    # resolves) gets no link expansion; a query it only tried and fell back from still does.
    exact = {**configured, "RECALL_JIRA_EXACT_ID_BASE_URL": BASE}
    assert run(exact, query="why does ops-41 crash").native_jira_items == ()
    assert [hit.chunk.id for hit in run(exact, query="why does utf-8 input fail").native_jira_items] == [shared.id]
    search = search_memory(store, object(), "test evidence", env={},
                           _retrieve_trusted_fn=lambda *a, **kw: retrieved)
    evidence = evidence_memory(store, object(), "test evidence", env={},
                               _retrieve_trusted_fn=lambda *a, **kw: retrieved,
                               register_evidence_cards_fn=lambda *a, **kw: None)
    assert [hit.chunk_id for hit in search.hits] == [seed.id]
    assert [item.chunk_id for item in evidence.items] == [seed.id]
    assert [item.chunk_id for item in search.related_items] == [shared.id]
    assert [item.chunk_id for item in evidence.related_items] == [shared.id]

    # STAKES-002: when federation serves rank 1 from another tenant, native items, which were
    # linked from this store's candidates, are withheld exactly as trusted related evidence is.
    # Red proof, 2026-11-28: without the related_seed_in_store gate in search_memory, the
    # first assertion below failed, `[SearchHit(chunk_id='OPS-42', ...)] == []`; with only the
    # evidence_memory gate removed, the second failed, `[EvidenceItemModel(chunk_id='OPS-42', ...)] == []`.
    elsewhere = replace(retrieved, related_seed_in_store=False)
    assert search_memory(store, object(), "test evidence", env={},
                         _retrieve_trusted_fn=lambda *a, **kw: elsewhere).related_items == []
    assert evidence_memory(store, object(), "test evidence", env={},
                           _retrieve_trusted_fn=lambda *a, **kw: elsewhere,
                           register_evidence_cards_fn=lambda *a, **kw: None).related_items == []

    def unavailable(*args):
        raise ValueError("provider failed")

    monkeypatch.setattr(jira_native, "rank_jira_documents", unavailable)
    failed = run()
    assert failed.result is baseline and failed.native_jira_items == ()
    export.write_text(json.dumps({**graph, "generation_id": "retired"}), encoding="utf-8")
    count = len(store.hydrated)
    assert run().native_jira_items == ()
    assert len(store.hydrated) == count


RANKING = {"data": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
           "usage": {"total_tokens": 7}}


def _voyage_transports(monkeypatch, payload):
    """Answer every rerank request with `payload` on either HTTP stack, recording URL and client."""
    import httpx2
    import requests

    from recall import _voyage_http, embeddings

    calls = []

    def post(url, **kwargs):  # httpx2's module-level post builds a fresh client for each call
        calls.append((url, object()))
        body = {**payload, "model": "rerank-3"}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    def request(session, method, url, **kwargs):
        calls.append((url, session))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(httpx2, "post", post)
    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(embeddings, "_voyage_client_class", lambda owner: _voyage_http.Client)
    monkeypatch.setattr(jira_native, "_CLIENTS", {}, raising=False)
    return calls


def test_rerank_follows_the_voyage_host_rule_for_the_key(monkeypatch):
    """SEC-001: an Atlas `al-` key is sent to the Atlas host, as every other Voyage call sends it."""
    calls = _voyage_transports(monkeypatch, RANKING)
    assert jira_native.rank_jira_documents("q", ["seed", "target"], "al-synthetic") == ([1, 0], 7)
    jira_native.rank_jira_documents("q", ["seed", "target"], "pa-synthetic")
    assert [url for url, _ in calls] == [
        "https://ai.mongodb.com/v1/rerank", "https://api.voyageai.com/v1/rerank",
    ]


def test_rerank_reuses_one_http_session_per_key(monkeypatch):
    """PERF-003: repeated rankings with one key share one HTTP session instead of a client each."""
    calls = _voyage_transports(monkeypatch, RANKING)
    for _ in range(3):
        jira_native.rank_jira_documents("q", ["seed", "target"], "pa-synthetic")
    assert len(calls) == 3 and len({id(client) for _, client in calls}) == 1


def test_a_voyage_timeout_is_reported_as_unavailable(monkeypatch):
    """FIX-001 mechanism: the 0.9 s request bound fires and surfaces as the caller's ValueError."""
    import requests

    _voyage_transports(monkeypatch, RANKING)
    seen = []

    def timed_out(session, method, url, **kwargs):
        seen.append(kwargs["timeout"])
        raise requests.exceptions.ReadTimeout("synthetic")

    monkeypatch.setattr(requests.Session, "request", timed_out)
    with pytest.raises(ValueError, match="Voyage reranking unavailable"):
        jira_native.rank_jira_documents("q", ["seed", "target"], "pa-synthetic")
    assert seen == [0.9]


def test_concurrent_first_rankings_build_one_client(monkeypatch):
    """FIX-002 mechanism: threads that race for the first client of a key all receive the same one."""
    import threading
    import time

    from recall import _voyage_http, embeddings

    built = []
    gate = threading.Barrier(8)

    class Counted(_voyage_http.Client):
        def __init__(self, **kwargs):
            built.append(self)
            # Yield inside the check-then-build window: without it the first thread finishes
            # before any switch, and the race the lock prevents never happens.
            time.sleep(0.01)
            super().__init__(**kwargs)

    monkeypatch.setattr(embeddings, "_voyage_client_class", lambda owner: Counted)
    monkeypatch.setattr(jira_native, "_CLIENTS", {})
    clients = []

    def first():
        gate.wait()
        clients.append(jira_native._voyage_client("pa-synthetic"))

    threads = [threading.Thread(target=first) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(built) == 1 and len({id(client) for client in clients}) == 1


def test_a_stalled_connect_is_tried_once(monkeypatch):
    """FA-1-1: through the real HTTP adapter, a connect timeout costs one attempt, not three."""
    import urllib3.connection
    from urllib3.exceptions import ConnectTimeoutError

    from recall import _voyage_http, embeddings

    attempts = []

    def stalled(connection):
        attempts.append(connection.host)
        raise ConnectTimeoutError(connection, "synthetic connect timeout")

    monkeypatch.setattr(urllib3.connection.HTTPSConnection, "connect", stalled)
    monkeypatch.setattr(embeddings, "_voyage_client_class", lambda owner: _voyage_http.Client)
    monkeypatch.setattr(jira_native, "_CLIENTS", {})
    with pytest.raises(ValueError, match="Voyage reranking unavailable"):
        jira_native.rank_jira_documents("q", ["seed", "target"], "pa-synthetic")
    assert attempts == ["api.voyageai.com"]


def test_issue_sources_for_browse_and_export_forms():
    """CODE-002: one rule names an issue's stored source in both connector forms."""
    from recall_mcp.settings import jira_issue_source

    assert jira_issue_source(BASE, "", "OPS-41") == f"{BASE}/browse/OPS-41"
    assert jira_issue_source(BASE, "file:///exports/jira", "OPS-41") == "file:///exports/jira/OPS-41.md"


@pytest.mark.parametrize("payload", [
    {"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": 7}},
    {"data": [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}],
     "usage": {"total_tokens": 7}},
    {"data": [{"index": 2, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}],
     "usage": {"total_tokens": 7}},
    {"data": [{"index": 1, "relevance_score": float("nan")}, {"index": 0, "relevance_score": 0.4}],
     "usage": {"total_tokens": 7}},
    {**RANKING, "usage": {"total_tokens": 0}},
], ids=["missing", "duplicate", "out-of-range", "nan-score", "no-tokens"])
def test_rerank_refuses_a_ranking_that_is_not_a_valid_permutation(monkeypatch, payload):
    """CODE-008: a Voyage answer that is not a scored permutation of the documents is refused."""
    _voyage_transports(monkeypatch, payload)
    with pytest.raises(ValueError):
        jira_native.rank_jira_documents("q", ["seed", "target"], "pa-synthetic")


def test_link_follow_accepts_only_on_or_off():
    """ENV-002 and CODE-008: startup refuses a value other than on or off, and on without a file."""
    from recall_mcp.settings import _validate_runtime_options

    with pytest.raises(ValueError, match="RECALL_JIRA_LINK_FOLLOW must be off or on"):
        _validate_runtime_options({"RECALL_JIRA_LINK_FOLLOW": "true",
                                   "RECALL_JIRA_NATIVE_LINKS_FILE": "links.json"})
    with pytest.raises(ValueError, match="requires RECALL_JIRA_NATIVE_LINKS_FILE"):
        _validate_runtime_options({"RECALL_JIRA_LINK_FOLLOW": " ON "})
    _validate_runtime_options({"RECALL_JIRA_LINK_FOLLOW": "off"})


def test_the_service_adapter_forwards_the_native_jira_request(monkeypatch):
    """BUG-001: `recall_mcp.service` callers with link following on reach the retrieval owner
    with the request instead of failing on an unknown keyword."""
    from recall_mcp import service

    forwarded = {}
    monkeypatch.setattr(service._retrieval, "_retrieve_trusted",
                        lambda *args, **kwargs: forwarded.update(kwargs))
    service._retrieve_trusted(*([None] * 7), native_jira=True)
    assert forwarded["native_jira"] is True


def test_a_deeply_nested_export_is_refused_not_raised(tmp_path):
    """BUG-004: an export nested past the parser's recursion limit is refused like any bad export.

    Red proof, 2026-11-28: before RecursionError joined the reader's except tuple, this
    test failed with `RecursionError: maximum recursion depth exceeded while decoding a JSON array`.
    """
    export = tmp_path / "links.json"
    export.write_text("[" * 200_000, encoding="utf-8")
    assert jira_native._verified_export({"RECALL_JIRA_NATIVE_LINKS_FILE": str(export)}, "t", "g") is None


def test_a_padded_links_file_path_is_read_as_startup_validated_it(tmp_path):
    """ENV-006: startup strips the path, so the reader strips it too instead of failing silently.

    Red proof, 2026-11-28: with `.strip()` removed from the reader in `_verified_export`,
    this test failed at its assertion with `assert (None is not None)`.
    """
    export = tmp_path / "links.json"
    export.write_text(json.dumps({"site": BASE, "tenant_id": "t", "generation_id": "g",
                                  "links": {"OPS-1": ["OPS-2"]}}), encoding="utf-8")
    verified = jira_native._verified_export({"RECALL_JIRA_NATIVE_LINKS_FILE": f"  {export}\n"}, "t", "g")
    assert verified is not None and verified[2] == {"OPS-1": ["OPS-2"]}


def test_a_store_without_a_tenant_skips_the_expansion():
    """STAKES-001: a store that names no tenant is skipped, as the exact-ID gate skips it.

    Red proof, 2026-11-28: with `store.tenant` read directly in `native_jira_related`,
    this test failed with `AttributeError: 'object' object has no attribute 'tenant'`.
    """
    result = SimpleNamespace(abstained=False, calibrated=True, staleness=SimpleNamespace(stale=False),
                             tenant_id="test", generation_id="pinned")
    access = AccessContext("reader", "test", egress_allowed=True)
    assert jira_native.native_jira_related(object(), result, None, access, {"VOYAGE_API_KEY": "k"}) == ([], 0)


def test_the_links_export_is_parsed_once_until_the_file_changes(tmp_path, monkeypatch):
    """PERF-002: repeated requests reuse the verified export; a regenerated file applies at once.

    Measured before this cache (recall-lab research/preregistrations/
    2026-11-28-perf002-jira-native-export-parse-cost.md): 6.7 ms median per request for a 111 KB
    export and 51 ms at the 1 MiB cap, all of it repeated on every eligible request.

    Red proof, 2026-11-28: against `recall_mcp/jira_native.py` at 470d111ab (no cache in
    `_verified_export`), this test failed at `assert len(opened) == 1` with `assert 3 == 1`.
    """
    import os
    from pathlib import Path

    export = tmp_path / "links.json"
    graph = {"site": BASE, "tenant_id": "t", "generation_id": "g", "links": {"OPS-1": ["OPS-2"]}}
    export.write_text(json.dumps(graph), encoding="utf-8")
    env = {"RECALL_JIRA_NATIVE_LINKS_FILE": str(export)}
    opened = []
    real_open = Path.open

    def counting_open(path, *args, **kwargs):
        if path == export:
            opened.append(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    monkeypatch.setattr(jira_native, "_EXPORTS", {}, raising=False)
    for _ in range(3):
        assert jira_native._verified_export(env, "t", "g")[2] == {"OPS-1": ["OPS-2"]}
    assert len(opened) == 1

    export.write_text(json.dumps({**graph, "links": {"OPS-1": ["OPS-2", "OPS-3"]}}), encoding="utf-8")
    later = export.stat().st_mtime_ns + 1_000_000_000
    os.utime(export, ns=(later, later))
    opened.clear()  # write_text opens the file through Path.open too
    assert jira_native._verified_export(env, "t", "g")[2] == {"OPS-1": ["OPS-2", "OPS-3"]}
    assert jira_native._verified_export(env, "t", "retired") is None
    assert len(opened) == 2
