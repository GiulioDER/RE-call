"""Drive query capture, sampling, review, and historical intake through the CLI."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from recall import decision_ledger
from recall.cli import main
from recall.decision_ledger import (
    DecisionLedger,
    REVIEW_DECISION_EVENT,
    REVIEW_REFUSAL_EVENT,
    SEARCH_DECISION_EVENT,
    review_query,
)
from recall.store import PgVectorStore
from recall.trust_policy import TrustFailureCode, TrustRefusal
from tests.conftest import TEST_DSN, requires_db
from tests.secret_shapes import SHAPES

#: The shape kinds the source policy's `secret` rule hides, so review mode withholds them too.
_POLICY_KINDS = frozenset({"assignment", "header", "url"})


@pytest.mark.parametrize(
    "shape_name", [name for name, shape in SHAPES.items() if shape.kind in _POLICY_KINDS]
)
def test_review_query_withholds_every_credential_shape_the_policy_hides(shape_name):
    """red_proofs.toml#review-query-uses-policy-credential-detector"""
    assert review_query(f"why does {SHAPES[shape_name].text} fail")["query_status"] == "withheld"


@pytest.mark.parametrize("credential", [
    "DB_PASSWORD=hunter22", "AWS_SECRET_ACCESS_KEY=abc", "RECALL_API_KEY=abc",
    "client_secret: xyz", "DB_PASSWORD = x",
])
def test_review_query_withholds_a_prefixed_credential_name(credential):
    """red_proofs.toml#review-query-uses-policy-credential-detector"""
    assert review_query(f"why does {credential} fail")["query_status"] == "withheld"


@pytest.mark.parametrize("credential", [
    "password=hunter22", "Password: hunter22", "passwd=hunter22", "secret: xyz", "token=abc",
    "api key = abc", "api_key=abc", "API-KEY: abc",
    "-----BEGIN RSA " + "PRIVATE KEY-----", "sk-" + "a" * 20, "ghp_" + "a" * 20,
    "github_pat_" + "a" * 20, "xoxb-" + "a" * 12, "AKIA" + "A" * 16,
    "eyJhbGciOiJI.eyJzdWIiOiIx.c2lnbmF0dXJlMTIz", "Bearer abcdefgh",
    "https://alice:pw@db.example", "my password is hunter22",
])
def test_review_query_still_withholds_what_it_withheld_before(credential):
    """red_proofs.toml#review-query-uses-policy-credential-detector"""
    assert review_query(f"why does {credential} fail")["query_status"] == "withheld"


@pytest.mark.parametrize("credential", [
    "passwd=hunter22", "PASSWD: hunter22", "password=,hunter2", "token=;x", "secret: , x",
    "token=password=", "token=DB_PASSWORD=", "token=api key=", "token=password=secret=;x",
    pytest.param("token=" + "DB_PASSWORD=" * 13 + ",hunter2", id="13 links then comma"),
    pytest.param("token=" + "DB_PASSWORD=" * 13 + ";x", id="13 links then semicolon"),
    pytest.param("token=" + "DB_PASSWORD=" * 13, id="13 links then nothing"),
])
def test_review_query_withholds_what_the_policy_grammar_once_missed(credential):
    """red_proofs.toml#review-query-uses-policy-credential-detector"""
    assert review_query(f"why does {credential}")["query_status"] == "withheld"


@pytest.mark.parametrize(("query", "redacted"), [
    ("a@b.com-x@y.com", "[redacted][redacted]"),
    ("a@b.com.x+y@z.org", "[redacted][redacted]"),
    ("call (123) 456-7890-foo@x.com", "call [redacted][redacted]"),
    ("see +http://x/y now", "see +[redacted] now"),
    ("see 1-http://x/y now", "see 1-[redacted] now"),
    ("a@b.com-http://x/y", "[redacted]-[redacted]"),
], ids=["email-email", "email-plus-email", "phone-email", "plus-url", "digit-url", "email-url"])
def test_review_query_redacts_an_address_that_starts_inside_a_run(query, redacted):
    """red_proofs.toml#review-query-redacts-an-email-inside-a-run and
    red_proofs.toml#review-query-redacts-a-url-inside-a-run"""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (redacted, "redacted")


@pytest.mark.parametrize(("query", "redacted"), [
    ("open ~/notes/plan.md now", "open [redacted] now"),
    ("open ~\\notes\\plan.md now", "open [redacted] now"),
    ("read /root/file.txt now", "read [redacted] now"),
    ("see a~/b now", "see a[redacted] now"),
], ids=["tilde-slash", "tilde-backslash", "root", "tilde-in-word"])
def test_review_query_redacts_a_home_path(query, redacted):
    """red_proofs.toml#review-query-redacts-tilde-and-root-home-paths"""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (redacted, "redacted")


@pytest.mark.parametrize(("query", "redacted"), [
    ("notes in ~/calls/555 123.4567 today", "notes in [redacted] today"),
    ("see /root/555 123.4567", "see [redacted]"),
    ("log ~/runs/2026-12-12 10:30 failed", "log [redacted]:30 failed"),
], ids=["tilde-path-then-phone", "root-path-then-phone", "tilde-path-then-datetime"])
def test_review_query_hides_a_phone_that_starts_inside_a_home_path(query, redacted):
    """The phone `_PERSONAL` reads inside the path's run stays hidden with the path:
    red_proofs.toml#review-query-redacts-tilde-and-root-home-paths"""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (redacted, "redacted")


@pytest.mark.parametrize("run", ["a_" * 16384, "a." * 16384, "eyJ-" * 16384], ids=["word", "dotted", "jwt"])
def test_review_query_screens_a_long_run_in_linear_time(run):
    """red_proofs.toml#review-query-finds-emails-in-linear-time,
    red_proofs.toml#review-query-finds-urls-in-linear-time,
    red_proofs.toml#review-query-finds-url-credentials-in-linear-time and
    red_proofs.toml#review-query-finds-signed-tokens-in-linear-time"""
    start = time.process_time()
    result = review_query(run)
    elapsed = time.process_time() - start
    assert result["query_status"] == "incomplete"
    assert elapsed < 1.0, f"{elapsed:.1f} s for {len(run)} characters"


@pytest.mark.parametrize("query", [
    "why is token_count: 5 too low", "password_auth: enabled breaks login",
    "Is the sample memo current?",
])
def test_review_query_keeps_an_ordinary_query_complete(query):
    assert review_query(query) == {
        "query": query, "query_chars": len(query), "query_truncated": False,
        "query_status": "complete",
    }


@requires_db
def test_query_review_cli_roundtrip(tmp_path, capsys, monkeypatch, make_store):
    """red_proofs.toml#query-review-reads-human-label"""
    make_store(64)
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", "1")
    tenant = f"query-review-{uuid4().hex}"
    base = ["--dsn", TEST_DSN, "--tenant", tenant, "calibration", "query-review"]
    with PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        def decision(outcome, margin, *, event=REVIEW_DECISION_EVENT, version=decision_ledger.REVIEW_VERSION):
            return store.append_audit_event(event, {
                "query": "Is the sample memo current?", "query_status": "complete",
                "review_version": version, "answerability_label": "unreviewed",
                "outcome": outcome, "score_margin": margin, "calibration_id": "cal_run",
            })

        above = decision("answered", 0.005)
        below = decision("abstained", -0.003)
        refusal = decision("refused", None, event=REVIEW_REFUSAL_EVENT)
        legacy = decision("answered", 0.002, event=SEARCH_DECISION_EVENT, version=None)

        def run(*argv):
            main([*base, *argv])
            return json.loads(capsys.readouterr().out)

        cases = run("sample", "--band", "above", "--calibration", "cal_run")["cases"]
        assert [row["event_id"] for row in cases] == [above]
        assert "query" not in cases[0]
        cases = run("sample", "--band", "below", "--include-query")["cases"]
        assert [row["event_id"] for row in cases] == [below]
        assert cases[0]["query"] == "Is the sample memo current?"
        assert [row["event_id"] for row in run("sample", "--band", "unmeasured")["cases"]] == [refusal]

        path = tmp_path / "reviews.json"
        review = dict(event_id=below, label="answerable", review_ref="review-1",
                      call_ref="trace:21", corpus_ref="snapshot:1", evidence_refs=["chunk:1"])
        path.write_text(json.dumps([review, {**review, "event_id": legacy}]), encoding="utf-8")
        with pytest.raises(SystemExit, match="ineligible"):
            run("record", "--reviewer", "owner", "--human-reviewed", str(path))
        assert run("sample", "--reviewed")["cases"] == []
        path.write_text(json.dumps([review]), encoding="utf-8")
        run("record", "--reviewer", "owner", "--human-reviewed", str(path))
        run("record", "--reviewer", "owner", "--human-reviewed", str(path))
        cases = run("sample", "--reviewed", "--band", "below")["cases"]
        assert len(cases) == 1
        assert cases[0]["answerability_label"] == "answerable"
        assert cases[0]["observation"]["outcome"] == "abstained"
        assert cases[0]["review"]["evidence_refs"] == ["chunk:1"]
        assert run("sample", "--band", "below")["cases"] == []

        now = datetime.now(UTC)
        original_date = (now - timedelta(days=1)).date().isoformat()
        record = {"row_ref": "row-1", "observed_at": original_date,
                  "query": "Did the archive describe the cache?", "k": None, "client": "codex"}
        path.write_text(json.dumps([record, {**record, "row_ref": "expired",
                    "observed_at": (now - timedelta(days=31)).isoformat()}]), encoding="utf-8")
        args = ("import", "--archive-ref", "private-manifest", "--genuine-calls",
                "--retention-days", "30", str(path))
        assert run(*args)["inserted"] == 1
        assert run(*args)["inserted"] == 0
        cases = run("sample", "--band", "unmeasured")["cases"]
        archived = next(row for row in cases if row["event_id"].startswith("qa_"))
        assert archived["observation"]["query_origin"] == "archived_call"
        assert "outcome" not in archived["observation"]
        assert archived["observation"]["observed_at"] == original_date
        assert archived["observation"]["client"] == "codex"
        assert archived["answerability_label"] == "unreviewed"
        base[3] = tenant + "-other"
        assert run("sample")["cases"] == []


@requires_db
def test_query_review_reads_the_event_the_ledger_writes(capsys, monkeypatch, make_store):
    """red_proofs.toml#query-review-reads-ledger-event-names"""
    make_store(64)
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", "1")
    monkeypatch.setattr(decision_ledger, "REVIEW_REFUSAL_EVENT", "search_review_refusal_renamed")
    tenant = f"query-review-{uuid4().hex}"
    refusal = TrustRefusal(
        code=TrustFailureCode.INDEX_NOT_READY, calibration_status="missing",
        tenant_id=tenant, generation_id=None,
    )
    with PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        event_id = DecisionLedger(store, query_review=True).record_refusal(
            refusal, query="Is the sample memo current?",
        )
    assert event_id is not None
    main(["--dsn", TEST_DSN, "--tenant", tenant, "calibration", "query-review",
          "sample", "--band", "unmeasured"])
    cases = json.loads(capsys.readouterr().out)["cases"]
    assert [row["event_id"] for row in cases] == [event_id]
