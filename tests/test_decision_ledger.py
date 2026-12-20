"""The decision ledger: search decisions outlive the stack frame, and never break the search.

Three properties are under test, in rising order of integration:

1. the payload builders are pure, bounded, and record losing evidence but never corpus text;
2. `DecisionLedger` is a witness — a failed write costs a counter, never an exception, and a
   malformed env flag disables it rather than refusing anything;
3. through `trusted_search`, one call appends exactly one row to `recall_audit_events` — the
   answered, abstained, and strict-refusal outcomes all leave a record, and the refusal still
   raises.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from recall import _env, decision_ledger
from recall.decision_ledger import (
    MAX_QUERY_CHARS_RECORDED,
    SEARCH_DECISION_EVENT,
    SEARCH_REFUSAL_EVENT,
    DecisionLedger,
    decision_payload,
    refusal_payload,
)
from recall.errors import IdempotencyConflict
from recall.observability import METRICS
from recall.trust_policy import TrustFailureCode, TrustRefusal
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from tests.conftest import requires_db

SECRET_TEXT = "the corpus text that must never reach the ledger"


def _hit(verdict: str, file: str, cosine: float, superseded_by: str | None = None) -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(id=f"{file}#0", source=file, text=SECRET_TEXT),
        cosine=cosine,
        confidence=cosine,
        verdict=verdict,
        provenance=Provenance(
            source=file, file=file, ord=0, indexed_at=datetime(2026, 1, 2, tzinfo=UTC)
        ),
        validity=Validity(valid_from=None, valid_until=None, superseded_by=superseded_by),
    )


def _result(hits: list[TrustedHit], abstained: bool = False, reason: str = "") -> TrustedResult:
    return TrustedResult(
        query="what did we decide about caching?",
        hits=hits,
        abstained=abstained,
        reason=reason,
        gap_warning=False,
        staleness=StalenessReport(
            stale=True,
            newest_indexed_at=datetime(2026, 1, 2, tzinfo=UTC),
            age=timedelta(days=3),
            max_age=timedelta(days=1),
        ),
        diagnostics=RetrievalDiagnostics(stage_ms={"dense": 1.5}),
        calibration_id="cal_abc",
        calibration_status="certified",
        generation_id="gen_1",
        trust_state="trusted",
    )


def test_decision_payload_records_losing_evidence_and_no_corpus_text():
    result = _result(
        [_hit("ok", "rate_v2.md", 0.71), _hit("superseded", "rate_v1.md", 0.80, "rate_v2.md")]
    )
    payload = decision_payload(result, k=5, known_as_of=None, valid_time=None)
    assert payload["outcome"] == "answered"
    assert payload["verdict_counts"] == {"ok": 1, "superseded": 1}
    # The demoted hit is the losing evidence and must be in the record, successor named.
    loser = next(h for h in payload["hits"] if h["verdict"] == "superseded")
    assert loser["superseded_by"] == "rate_v2.md"
    assert loser["cosine"] == 0.8
    # References only: the serialized record must not contain a byte of chunk text.
    assert SECRET_TEXT not in json.dumps(payload)
    # max_age_seconds is the bound the stale flag was computed against (NUM-003): without it,
    # identical ages carry opposite flags across tenants and nothing in the row explains why.
    assert payload["staleness"] == {
        "stale": True,
        "age_seconds": 3 * 86400.0,
        "max_age_seconds": 86400.0,
    }
    assert payload["calibration_id"] == "cal_abc"
    assert payload["generation_id"] == "gen_1"


def test_decision_payload_abstention_keeps_the_reason():
    result = _result(
        [_hit("expired", "freeze.md", 0.9)], abstained=True, reason="best candidate expired"
    )
    payload = decision_payload(result)
    assert payload["outcome"] == "abstained"
    assert payload["abstained"] is True
    assert payload["reason"] == "best candidate expired"
    assert payload["verdict_counts"] == {"expired": 1}


def test_decision_payload_bounds_the_query_and_says_so():
    result = _result([_hit("ok", "a.md", 0.7)])
    long_query = "q" * (MAX_QUERY_CHARS_RECORDED + 500)
    payload = decision_payload(
        TrustedResult(
            query=long_query,
            hits=result.hits,
            abstained=False,
            reason="",
            gap_warning=False,
            staleness=result.staleness,
        )
    )
    assert len(payload["query"]) == MAX_QUERY_CHARS_RECORDED
    assert payload["query_chars"] == MAX_QUERY_CHARS_RECORDED + 500
    assert payload["query_truncated"] is True


def test_jsonb_unstorable_characters_are_replaced_and_declared():
    """A NUL or lone surrogate would make the jsonb INSERT fail on EVERY attempt, letting a
    caller suppress their own refusal record deterministically (SEC-001). Replaced with U+FFFD
    and declared, so the record lands and says it was altered."""
    result = _result([_hit("ok", "a.md", 0.7)])
    hostile = TrustedResult(
        query="who\x00did\ud800this",
        hits=result.hits,
        abstained=False,
        reason="",
        gap_warning=False,
        staleness=result.staleness,
    )
    payload = decision_payload(hostile)
    assert "\x00" not in payload["query"] and "\ud800" not in payload["query"]
    assert payload["query_sanitized"] is True
    json.dumps(payload)  # must survive the exact serialization Jsonb applies
    # And an untouched query does not carry the flag at all.
    assert "query_sanitized" not in decision_payload(result)


def test_caller_instants_are_recorded_with_the_offset_enforcement_used():
    """evaluate() interprets a naive `now` as UTC before judging verdicts; the record must state
    that offset rather than storing an ambiguous local-looking string (NUM-001)."""
    naive = datetime(2026, 1, 1, 12, 0)
    payload = decision_payload(
        _result([_hit("ok", "a.md", 0.7)]), valid_time=naive, known_as_of=naive
    )
    assert payload["valid_time"] == "2026-01-01T12:00:00+00:00"
    assert payload["known_as_of"] == "2026-01-01T12:00:00+00:00"
    refusal = TrustRefusal(
        code=TrustFailureCode.INDEX_NOT_READY,
        calibration_status="missing",
        tenant_id="default",
        generation_id=None,
    )
    ref = refusal_payload(refusal, query="q", known_as_of=naive)
    assert ref["known_as_of"] == "2026-01-01T12:00:00+00:00"


def test_nonfinite_and_foreign_scores_become_null_not_poison():
    """A NaN cosine serialized raw would make jsonb reject EVERY decision containing that
    chunk; a numpy scalar would fail json.dumps. Both become null, and finite scores are
    recorded raw, unrounded, so the row can never sit on the other side of the calibration
    threshold from the verdict it explains."""

    class _FakeNumpyFloat:
        def __float__(self):
            return 0.6199999

    hits = [
        _hit("ok", "a.md", float("nan")),
        _hit("low_confidence", "b.md", 0.6199999),
    ]
    payload = decision_payload(
        TrustedResult(
            query="q",
            hits=[hits[0], TrustedHit(
                chunk=hits[1].chunk,
                cosine=_FakeNumpyFloat(),  # type: ignore[arg-type]
                confidence=0.5,
                verdict="low_confidence",
                provenance=hits[1].provenance,
                validity=hits[1].validity,
            )],
            abstained=False,
            reason="",
            gap_warning=False,
            staleness=_result([]).staleness,
        )
    )
    recorded = {h["file"]: h["cosine"] for h in payload["hits"]}
    assert recorded["a.md"] is None
    assert recorded["b.md"] == 0.6199999  # raw, not rounded to the threshold's side
    json.dumps(payload)


def test_corpus_identifiers_are_bounded_in_the_record():
    """One degenerate file name must not control the row size (SEC-003/STAKES-002)."""
    from recall.decision_ledger import MAX_REF_CHARS_RECORDED

    huge = "x" * (MAX_REF_CHARS_RECORDED + 1000) + ".md"
    payload = decision_payload(_result([_hit("ok", huge, 0.7)]))
    entry = payload["hits"][0]
    assert len(entry["file"]) == MAX_REF_CHARS_RECORDED + 1  # bound plus the ellipsis
    assert entry["file"].endswith("…")


def test_failure_log_carries_the_headline_not_the_payload(caplog):
    """Driver error text can quote the payload, and the payload holds the query — the one
    string the module keeps out of log lines (SEC-002). Only a bounded first line is logged."""
    import logging

    class _LeakyStore:
        def append_audit_event(self, *a, **k):
            raise RuntimeError("insert failed\nCONTEXT: JSON data: {\"query\": \"SECRETQ\"}")

    import recall.decision_ledger as dl

    monkey_warned = set(dl._WARNED)
    dl._WARNED.clear()
    try:
        with caplog.at_level(logging.WARNING, logger="recall.decision_ledger"):
            assert DecisionLedger(_LeakyStore()).record_decision(
                _result([_hit("ok", "a.md", 0.7)])
            ) is None
        assert "SECRETQ" not in caplog.text
        assert "insert failed" in caplog.text
    finally:
        dl._WARNED.clear()
        dl._WARNED.update(monkey_warned)


def test_refusal_payload_carries_code_and_query():
    refusal = TrustRefusal(
        code=TrustFailureCode.INDEX_NOT_READY,
        calibration_status="missing",
        tenant_id="default",
        generation_id=None,
    )
    payload = refusal_payload(refusal, query="who set the rate limit?", k=3)
    assert payload["outcome"] == "refused"
    assert payload["failure_code"] == "INDEX_NOT_READY"
    assert payload["query"] == "who set the rate limit?"
    assert payload["k"] == 3


class _FailingStore:
    def append_audit_event(self, *args, **kwargs):
        raise RuntimeError("relation recall_audit_events does not exist")


class _RecordingStore:
    def __init__(self):
        self.events: list[tuple[str, dict, dict]] = []

    def append_audit_event(self, event_type, payload, **kwargs):
        self.events.append((event_type, payload, kwargs))
        return "evt_test"


def test_write_failure_never_raises_and_is_counted():
    before = METRICS.snapshot()["counters"]
    ledger = DecisionLedger(_FailingStore())
    out = ledger.record_decision(_result([_hit("ok", "a.md", 0.7)]))
    assert out is None  # the search result was already correct; the witness just missed
    after = METRICS.snapshot()["counters"]
    failures = {k: v for k, v in after.items() if k.startswith("recall_ledger_write_failures")}
    assert sum(failures.values()) > sum(
        v for k, v in before.items() if k.startswith("recall_ledger_write_failures")
    )


def test_missing_audit_surface_is_a_write_failure_not_an_error():
    ledger = DecisionLedger(object())  # no append_audit_event at all
    assert ledger.record_decision(_result([_hit("ok", "a.md", 0.7)])) is None


def test_an_ill_formed_result_fails_the_write_not_the_caller():
    """Payload building happens under the same protective boundary as the insert.

    Adapters and tests duck-type results, so the builder can meet an object whose fields are
    broken. That must lose the audit row, never raise out of the witness: building the payload
    OUTSIDE the try was a real bug caught in review.
    """
    from dataclasses import replace

    ledger = DecisionLedger(_RecordingStore())
    broken = replace(_result([_hit("ok", "a.md", 0.7)]), staleness=object())
    assert ledger.record_decision(broken) is None


def test_from_env_defaults_off_and_rejects_gibberish():
    store = _RecordingStore()
    assert DecisionLedger.from_env(store, env={}) is None
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "0"}) is None
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "1"}) is not None
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "yes"}) is not None
    # A typo disables with a warning; raising here would refuse every search over an env var,
    # which is enforcement, and the one thing the witness must never do.
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "ture"}) is None


def test_from_env_reads_the_owner_set_of_true_values(monkeypatch, caplog):
    """red_proofs.toml#decision-ledger-env-true-values-follow-the-owner

    The values the warning names: red_proofs.toml#decision-ledger-env-warning-names-the-owner-values
    """
    monkeypatch.setattr(_env, "_TRUE_VALUES", frozenset({"1", "enabled"}))
    monkeypatch.setattr(decision_ledger, "_WARNED", set())
    store = _RecordingStore()
    with caplog.at_level("WARNING"):
        assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "ture"}) is None
    assert "Use one of ['1', 'enabled'] to enable it." in caplog.text
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "Enabled"}) is not None
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "yes"}) is None


def test_from_env_reads_the_owner_set_of_false_values(monkeypatch):
    """red_proofs.toml#decision-ledger-env-false-values-follow-the-owner"""
    monkeypatch.setattr(_env, "_FALSE_VALUES", frozenset({"", "disabled"}))
    warned: set[str] = set()
    monkeypatch.setattr(decision_ledger, "_WARNED", warned)
    store = _RecordingStore()
    assert DecisionLedger.from_env(store, env={"RECALL_DECISION_LEDGER": "disabled"}) is None
    assert warned == set()


def test_wrapper_records_the_final_result_once(monkeypatch):
    import recall.trust as trust

    canned = _result([_hit("ok", "a.md", 0.7)])
    monkeypatch.setattr(trust, "_trusted_search", lambda *a, **k: canned)
    store = _RecordingStore()
    out = trust.trusted_search(
        store, object(), "what did we decide about caching?", k=5, ledger=DecisionLedger(store)
    )
    assert out is canned
    assert [e[0] for e in store.events] == [SEARCH_DECISION_EVENT]
    assert store.events[0][1]["outcome"] == "answered"
    assert store.events[0][2]["generation_id"] == "gen_1"


def test_wrapper_witnesses_a_refusal_and_reraises_it(monkeypatch):
    import recall.trust as trust

    refusal = TrustRefusal(
        code=TrustFailureCode.CALIBRATION_MISSING,
        calibration_status="missing",
        tenant_id="default",
        generation_id="gen_1",
    )

    def _refuse(*a, **k):
        raise refusal

    monkeypatch.setattr(trust, "_trusted_search", _refuse)
    store = _RecordingStore()
    with pytest.raises(TrustRefusal):
        trust.trusted_search(
            store, object(), "who set the rate limit?", k=2, ledger=DecisionLedger(store)
        )
    assert [e[0] for e in store.events] == [SEARCH_REFUSAL_EVENT]
    assert store.events[0][1]["failure_code"] == "CALIBRATION_MISSING"
    assert store.events[0][1]["query"] == "who set the rate limit?"


def _refused_under_now(monkeypatch, ledger, now: datetime) -> None:
    """One search at the caller's `now`, without `known_as_of`, that the gate refuses."""
    import recall.trust as trust

    def _refuse(*a, **k):
        raise TrustRefusal(
            code=TrustFailureCode.CALIBRATION_MISSING,
            calibration_status="missing",
            tenant_id="default",
            generation_id="gen_1",
        )

    monkeypatch.setattr(trust, "_trusted_search", _refuse)
    with pytest.raises(TrustRefusal):
        trust.trusted_search(object(), object(), "who set the rate limit?", now=now, ledger=ledger)


def test_a_refusal_under_now_is_reviewed_as_a_historical_replay(monkeypatch):
    """A refused call is labelled as the same call answered would be.

    red_proofs.toml#refusal-record-passes-the-valid-time
    """
    store = _RecordingStore()
    _refused_under_now(
        monkeypatch, DecisionLedger(store, query_review=True), datetime(2026, 1, 1, 12, 0)
    )
    assert len(store.events) == 1
    row = store.events[0][1]
    assert row["query_origin"] == "historical_replay"
    assert (row["query"], row["query_status"]) == (None, "withheld")
    assert row.get("valid_time") == "2026-01-01T12:00:00+00:00"


def test_the_mcp_ledger_records_the_valid_time_of_a_refusal(monkeypatch):
    """red_proofs.toml#refusal-valid-time-reaches-the-mcp-ledger"""
    from recall.application.trusted_retrieval import _ServedDepthLedger

    store = _RecordingStore()
    _refused_under_now(
        monkeypatch,
        _ServedDepthLedger(store, actor="mcp-service", served_k=lambda: 5),
        datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert len(store.events) == 1
    assert store.events[0][1].get("valid_time") == "2026-01-01T00:00:00+00:00"


def test_no_ledger_means_no_record(monkeypatch):
    import recall.trust as trust

    canned = _result([_hit("ok", "a.md", 0.7)])
    monkeypatch.setattr(trust, "_trusted_search", lambda *a, **k: canned)
    # The default path must not construct, consult, or require anything ledger-shaped.
    assert trust.trusted_search(object(), object(), "q", k=1) is canned


# --------------------------------------------------------------------------------------------
# Against the real database: the row lands, is tenant-scoped, and holds no corpus bytes.
# --------------------------------------------------------------------------------------------

V1 = "The API rate limit is one hundred requests per second per client key.\n"
V2 = (
    "---\nsupersedes: rate_v1.md\n---\n"
    "Rate limiting update: twenty requests per second per client key.\n"
)


def _audit_rows(store, event_type: str, query_marker: str) -> list[tuple[str, str, dict]]:
    """(event_id, actor, payload) rows for this test's own records, via the store's tenant."""
    import psycopg

    from tests.conftest import TEST_DSN

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute(
            "SELECT set_config('recall.tenant_id', %s, false)", (store.tenant,)
        )
        rows = conn.execute(
            "SELECT event_id, actor, payload FROM recall_audit_events "
            "WHERE tenant_id = %s AND event_type = %s AND payload->>'query' LIKE %s",
            (store.tenant, event_type, f"%{query_marker}%"),
        ).fetchall()
    return rows


def _delete_events(store, event_ids: list[str]) -> None:
    import psycopg

    from tests.conftest import TEST_DSN

    if not event_ids:
        return
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute(
            "SELECT set_config('recall.tenant_id', %s, false)", (store.tenant,)
        )
        conn.execute(
            "DELETE FROM recall_audit_events WHERE tenant_id = %s AND event_id = ANY(%s)",
            (store.tenant, event_ids),
        )


@requires_db
def test_one_search_appends_one_decision_row(tmp_path, make_store):
    import uuid

    from recall.embeddings import HashingEmbedder
    from recall.index import Indexer
    from tests.conftest import dev_search

    store = make_store(64)
    for name, text in {"rate_v1.md": V1, "rate_v2.md": V2}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    Indexer(store, HashingEmbedder(dim=64)).index_path(tmp_path)

    marker = uuid.uuid4().hex
    event_ids: list[str] = []
    try:
        res = dev_search(
            store,
            HashingEmbedder(dim=64),
            f"API rate limit requests per second {marker}",
            k=5,
            ledger=DecisionLedger(store),
        )
        rows = _audit_rows(store, SEARCH_DECISION_EVENT, marker)
        event_ids = [r[0] for r in rows]
        assert len(rows) == 1, "one call, one record"
        _, actor, payload = rows[0]
        assert actor == "trust-layer"
        assert payload["outcome"] == ("abstained" if res.abstained else "answered")
        recorded = {h["file"]: h["verdict"] for h in payload["hits"]}
        assert recorded.get("rate_v1.md") == "superseded"  # the losing evidence is in the row
        assert "requests per second per client key" not in json.dumps(payload)
    finally:
        _delete_events(store, event_ids)


@requires_db
def test_strict_refusal_is_witnessed_and_still_raises(make_store):
    import uuid

    from recall.embeddings import HashingEmbedder
    from recall.trust import trusted_search

    store = make_store(64)
    marker = uuid.uuid4().hex
    event_ids: list[str] = []
    try:
        with pytest.raises(TrustRefusal):
            # Default policy is strict, and a throwaway table has no generation and no
            # calibration, so this refuses — and the refusal must leave a record behind.
            trusted_search(
                store,
                HashingEmbedder(dim=64),
                f"who set the rate limit? {marker}",
                k=3,
                ledger=DecisionLedger(store),
            )
        rows = _audit_rows(store, SEARCH_REFUSAL_EVENT, marker)
        event_ids = [r[0] for r in rows]
        assert len(rows) == 1
        payload = rows[0][2]
        assert payload["outcome"] == "refused"
        assert payload["failure_code"] in {"INDEX_NOT_READY", "CALIBRATION_MISSING"}
    finally:
        _delete_events(store, event_ids)


@requires_db
def test_a_nul_query_still_lands_a_refusal_row(make_store):
    """Red-to-green for SEC-001: before sanitisation this exact write failed on every attempt
    (Postgres jsonb rejects the escaped NUL), so the one caller most worth auditing was the one
    who could choose not to be."""
    store = make_store(64)
    refusal = TrustRefusal(
        code=TrustFailureCode.INDEX_NOT_READY,
        calibration_status="missing",
        tenant_id=store.tenant,
        generation_id=None,
    )
    event_id = DecisionLedger(store).record_refusal(refusal, query="who\x00did this?", k=3)
    try:
        assert event_id is not None, "the sanitized refusal record must land"
        rows = _audit_rows(store, SEARCH_REFUSAL_EVENT, "did this?")
        assert len(rows) == 1
        assert rows[0][2]["query_sanitized"] is True
    finally:
        _delete_events(store, [event_id] if event_id else [])


@requires_db
def test_mcp_service_honours_the_env_flag(tmp_path, make_store, monkeypatch):
    """RECALL_DECISION_LEDGER=1 makes the MCP service leave a record, with its own actor."""
    import uuid

    from recall.embeddings import HashingEmbedder
    from recall.index import Indexer
    from tests.conftest import dev_search_memory

    store = make_store(64)
    (tmp_path / "rate_v1.md").write_text(V1, encoding="utf-8")
    Indexer(store, HashingEmbedder(dim=64)).index_path(tmp_path)

    marker = uuid.uuid4().hex
    monkeypatch.setenv("RECALL_DECISION_LEDGER", "1")
    event_ids: list[str] = []
    try:
        dev_search_memory(store, HashingEmbedder(dim=64), f"API rate limit {marker}")
        rows = _audit_rows(store, SEARCH_DECISION_EVENT, marker)
        event_ids = [r[0] for r in rows]
        assert len(rows) == 1
        assert rows[0][1] == "mcp-service"
    finally:
        _delete_events(store, event_ids)


@requires_db
def test_append_audit_event_validates_and_returns_id(make_store):
    store = make_store(64)
    with pytest.raises(ValueError):
        store.append_audit_event("", {})
    event_id = store.append_audit_event(
        "test_event", {"probe": True, "query": "probe-row"}, actor="test", generation_id=None
    )
    try:
        assert event_id.startswith("evt_")
        # Idempotent per event id (BUG-001/DAT-002): the indeterminate-commit retry re-runs the
        # INSERT with the same pre-generated id, and that must read as success, not a failure
        # for a row that exists. ON CONFLICT DO NOTHING: one row, two successful returns.
        again = store.append_audit_event(
            "test_event", {"probe": True, "query": "probe-row"}, actor="test", event_id=event_id
        )
        assert again == event_id
        rows = _audit_rows(store, "test_event", "probe-row")
        assert [r[0] for r in rows] == [event_id]
    finally:
        _delete_events(store, [event_id])


@requires_db
def test_operation_receipt_survives_the_cache_write_boundary(make_store):
    store = make_store(64)
    key = "receipt-" + uuid.uuid4().hex
    result = '{"chunks_removed": 1}'
    operation = "recall_forget"
    fingerprint = "fingerprint-a"
    event_id = store._operation_receipt_event_id(key, operation)
    try:
        store.record_operation_receipt(
            key, result, operation=operation, request_fingerprint=fingerprint
        )
        assert (
            store.get_operation_receipt(
                key, operation=operation, request_fingerprint=fingerprint
            )
            == result
        )
        with pytest.raises(IdempotencyConflict):
            store.get_operation_receipt(
                key, operation=operation, request_fingerprint="fingerprint-b"
            )
    finally:
        _delete_events(store, [event_id])



def test_query_review_opt_in_records_margin_and_redacts():
    """red_proofs.toml#query-review-drops-credential-text"""
    store = _RecordingStore()
    store.tenant, store.dsn = "review-tenant", "postgresql://test"
    assert DecisionLedger.from_env(store, env={"RECALL_QUERY_REVIEW_TENANTS": "elsewhere"}) is None
    ledger = DecisionLedger.from_env(store, env={"RECALL_QUERY_REVIEW_TENANTS": "review-tenant"})
    assert ledger is not None
    dense = replace(_hit("low_confidence", "private.md", 0.4999), score_kind="dense_cosine")
    structural = replace(_hit("ok", "structural.md", 0.95), score_kind="structural")
    result = replace(
        _result([dense, structural]), score_threshold=0.5,
        query="compare my token is fixture-only", reason="fixture-only",
    )
    assert ledger.record_decision(result, k=3) == "evt_test"
    row = store.events[0][1]
    assert row["query"] is None
    assert row["query_status"] == "withheld"
    assert "fixture-only" not in json.dumps(row)
    assert row["answerability_label"] == "unreviewed"
    assert row["outcome"] == "answered"
    assert row["score_margin"] == pytest.approx(-0.0001)
    assert row["hits"][0]["chunk_id"] == dense.chunk.id
    assert "file" not in row["hits"][0] and "source" not in row["hits"][0]
    ledger.record_decision(replace(
        result, calibration_status="missing", query="Who wrote to fixture@example.invalid?",
    ))
    changed = store.events[1][1]
    assert changed["score_margin"] is None
    assert changed["query_status"] == "redacted"
    assert "fixture@example.invalid" not in changed["query"]


def _review_rows(query: str, valid_time: datetime | None = None) -> list[dict]:
    """The review payloads of an answered, an abstained and a refused call for `query`."""
    store = _RecordingStore()
    ledger = DecisionLedger(store, query_review=True)
    answered = replace(_result([_hit("ok", "a.md", 0.7)]), query=query)
    abstained = replace(answered, abstained=True, reason="no certified hit")
    refusal = TrustRefusal(
        code=TrustFailureCode.CALIBRATION_MISSING,
        calibration_status="missing",
        tenant_id="default",
        generation_id="gen_1",
    )
    ledger.record_decision(answered, valid_time=valid_time)
    ledger.record_decision(abstained, valid_time=valid_time)
    ledger.record_refusal(refusal, query=query, valid_time=valid_time)
    rows = [event[1] for event in store.events]
    assert [row["outcome"] for row in rows] == ["answered", "abstained", "refused"]
    return rows


@pytest.mark.parametrize(
    ("query", "valid_time"),
    [("password=hunter22", None), ("who set the rate limit?", datetime(2026, 1, 1, tzinfo=UTC))],
    ids=["credential", "replay"],
)
def test_a_withheld_review_row_holds_no_field_of_the_recorded_query(monkeypatch, query, valid_time):
    """red_proofs.toml#review-payload-strips-every-query-field"""
    bounded = decision_ledger._bounded_query
    monkeypatch.setattr(
        decision_ledger, "_bounded_query", lambda text: {**bounded(text), "query_tail": text[-8:]}
    )
    for row in _review_rows(query, valid_time):
        assert row["query_status"] == "withheld"
        assert "query_tail" not in row


def test_a_refusal_review_row_carries_every_review_score_field(monkeypatch):
    """red_proofs.toml#review-payload-refusal-scores-follow-the-owner"""
    nulls = {"score_kind": None, "score": None, "score_cutoff": None, "score_margin": None}
    review_fields = decision_ledger._review_fields
    monkeypatch.setattr(
        decision_ledger,
        "_review_fields",
        lambda result: {**(nulls if result is None else review_fields(result)), "score_rank": None},
    )
    for row in _review_rows("who set the rate limit?"):
        assert "score_rank" in row
        assert nulls.keys() <= row.keys()
