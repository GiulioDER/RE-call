"""Drive query capture, sampling, review, and historical intake through the CLI."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from recall.cli import main
from recall.decision_ledger import REVIEW_DECISION_EVENT, REVIEW_REFUSAL_EVENT, SEARCH_DECISION_EVENT
from recall.store import PgVectorStore
from tests.conftest import TEST_DSN, requires_db


@requires_db
def test_query_review_cli_roundtrip(tmp_path, capsys, monkeypatch, make_store):
    """red_proofs.toml#query-review-reads-human-label"""
    make_store(64)
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", "1")
    tenant = f"query-review-{uuid4().hex}"
    base = ["--dsn", TEST_DSN, "--tenant", tenant, "calibration", "query-review"]
    with PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        def decision(outcome, margin, *, event=REVIEW_DECISION_EVENT, version=1):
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
