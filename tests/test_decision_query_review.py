"""Drive query capture, sampling, review, and historical intake through the CLI."""
from __future__ import annotations

import json
import random
import re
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
from recall.security_policy import personal_spans
from recall.store import PgVectorStore
from recall.trust_policy import TrustFailureCode, TrustRefusal
from tests.conftest import TEST_DSN, requires_db
from tests.secret_shapes import SHAPES
from tests.test_hosted_screening import LIVE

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
    ("a@b.com-x@y.com_z", "[redacted][redacted]_z"),
    ("call (123) 456-7890-foo@x.com", "call [redacted]"),
    ("see +http://x/y now", "see +[redacted] now"),
    ("see 1-http://x/y now", "see 1-[redacted] now"),
    ("a@b.com-http://x/y", "[redacted]-[redacted]"),
], ids=["email-email", "email-plus-email", "email-email-underscore", "phone-email", "plus-url", "digit-url", "email-url"])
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
], ids=["tilde-path-then-phone", "root-path-then-phone"])
def test_review_query_hides_a_phone_that_starts_inside_a_home_path(query, redacted):
    """The phone `_PERSONAL` reads inside the path's run stays hidden with the path:
    red_proofs.toml#review-query-redacts-tilde-and-root-home-paths"""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (redacted, "redacted")


@pytest.mark.parametrize("run", ["a_" * 16384, "a." * 32768, "eyJ-" * 40000, "2026-12-12 " * 16384],
                         ids=["word", "dotted", "jwt", "dates"])
def test_review_query_screens_a_long_run_in_linear_time(run):
    """red_proofs.toml#review-query-finds-emails-in-linear-time,
    red_proofs.toml#review-query-finds-urls-in-linear-time,
    red_proofs.toml#review-query-finds-url-credentials-in-linear-time and
    red_proofs.toml#review-query-finds-signed-tokens-in-linear-time.
    The `dates` case goes red only on the status assertion, under
    red_proofs.toml#review-query-reads-dates; no ledger row shows the time bound catching a slow
    date scan."""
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


@pytest.mark.parametrize("card", ["4111111111111111", "4111-1111-1111-1111", "4111 1111 1111 1111"])
def test_review_query_redacts_a_whole_card_number(card):
    """red_proofs.toml#review-query-uses-the-policy-personal-rules"""
    result = review_query(f"refund card {card} please")
    assert (result["query"], result["query_status"]) == ("refund card [redacted] please", "redacted")


@pytest.mark.parametrize("rule", sorted(LIVE))
def test_review_query_withholds_every_token_the_upload_screen_reads(rule):
    """red_proofs.toml#review-query-withholds-what-the-shared-rules-read"""
    assert review_query(f"why does {LIVE[rule]} fail")["query_status"] == "withheld"


@pytest.mark.parametrize("rule", sorted(LIVE))
def test_review_query_withholds_a_token_split_by_a_nul_byte(rule):
    """Only the shared token rules read past the NUL, and without them the ledger keeps both pieces:
    red_proofs.toml#review-query-uses-the-shared-token-rules"""
    token = LIVE[rule]
    result = review_query(f"why does {token[:6]}\x00{token[6:]} fail")
    assert (result["query"], result["query_status"]) == (None, "withheld")


@pytest.mark.parametrize(("query", "expected"), [
    ("mail john@example.com_backup now", "mail [redacted]_backup now"),
    ("mario@example.it\u00e8", "[redacted]\u00e8"),
    ("see ..a@b.com", "see [redacted]"),
    ("call 555.123.4567", "call [redacted]"),
    ("+33.1.23.45.67.89", "[redacted]"),
    ("see http://us<er:hunter2@host x", None),
    ("ftp://'u:p?q@h.org", None),
    ("SK-" + "A" * 40, None),
    ("ghp_Ov8GZ4fKq1_OKtbgZVaMWUFuXBVjdctBYVhnS", None),
], ids=[
    "email-then-underscore", "email-then-non-ascii", "email-after-dots", "dotted-phone",
    "dotted-pairs", "userinfo-angle", "userinfo-quote", "uppercase-openai",
    "github-underscore-in-body",
])
def test_review_query_hides_what_only_its_own_patterns_read(query, expected):
    """The shared rules read less than the ledger's own patterns here; None is a withheld query:
    red_proofs.toml#review-query-keeps-its-own-credential-pattern and
    red_proofs.toml#review-query-keeps-its-own-spans"""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (
        expected, "withheld" if expected is None else "redacted"
    )


#: Pieces of the shapes both pattern sets read, joined at random into short queries.
_FRAGMENTS = (
    "http://", "https://x.io/", "u:p@", "a@b.com", "@", ":", "/home/", "C:\\", "~/", "/root/",
    "1", "23", "456", "7890", "555", "-1234", "+1 ", "10.0.0.1", "192.168.", "2026-12-12",
    "4111111111111111", ".", "-", " ", "(", ")", "+", "_", "\u00e9", "x", "\n", '"', "<", "%", ".org",
)


def test_review_query_hides_every_character_any_of_its_sources_hides():
    """Over 4000 generated queries: red_proofs.toml#review-query-keeps-its-own-spans,
    red_proofs.toml#review-query-joins-the-home-path-spans and
    red_proofs.toml#review-query-uses-the-policy-personal-rules"""
    rng = random.Random(20261219)
    for _ in range(4000):
        text = "".join(rng.choice(_FRAGMENTS) for _ in range(rng.randint(2, 9)))
        hidden = {at for start, end in decision_ledger._hidden_spans(text) for at in range(start, end)}
        for source in (
            decision_ledger._ledger_spans(text),
            (match.span() for match in decision_ledger._HOME_PATH.finditer(text)),
            personal_spans(text),
        ):
            assert hidden.issuperset(at for start, end in source for at in range(start, end)), text


@pytest.mark.parametrize("query", [
    "what changed on 2026-12-12 10:30 in the scheduler", "at 2026-12-12 10:00:00 sharp",
    "from 2026-12-12 2026-12-15", "why did 2026-12-12 12 runs fail", "run (2026-12-12 10:30)",
    "at 2026-12-12 10:30:00-05:00", "at 2026-12-12T10:30:00.123Z", "in 2026-12-12/2026-12-15 10:30",
    "on 2026-12-12. 10 runs", "call +45 2012-12-12",
], ids=[
    "hour", "seconds", "two-dates", "count", "parenthesis", "offset", "instant", "interval", "sentence-end",
    "phone-form",
])
def test_review_query_keeps_a_dated_query_complete(query):
    """red_proofs.toml#review-query-reads-dates and
    red_proofs.toml#review-query-phone-starts-at-no-date.
    The `instant` case is a control, exempt from the ledger: its output is the same on the code
    before dates were read."""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (query, "complete")


@pytest.mark.parametrize(("query", "redacted"), [
    ("call 555 123 4567 2026-12-12T10:00", "call [redacted] 2026-12-12T10:00"),
    ("on 2026-12-12 555 123 4567 rang", "on 2026-12-12 [redacted] rang"),
    ("on 2026-13-12 10:30", "on [redacted]:30"),
    ("read /home/a/2026-12-12 now", "read [redacted] now"),
    ("log ~/runs/2026-12-12 10:30 failed", "log [redacted] 10:30 failed"),
], ids=["phone-then-date", "date-then-phone", "no-such-month", "date-in-a-path", "tilde-path-then-datetime"])
def test_review_query_hides_what_stands_beside_a_date(query, redacted):
    """red_proofs.toml#review-query-steps-over-a-date,
    red_proofs.toml#review-query-phone-ends-before-a-date,
    red_proofs.toml#review-query-reads-dates,
    red_proofs.toml#review-query-keeps-its-own-spans and
    red_proofs.toml#review-query-redacts-tilde-and-root-home-paths.
    The `no-such-month` case is a control, exempt from the ledger: its output is the same on the
    code before dates were read."""
    result = review_query(query)
    assert (result["query"], result["query_status"]) == (redacted, "redacted")


@pytest.mark.parametrize("joiner", ["-", ".", "(", ")", ")-", "--"])
def test_review_query_redacts_a_longer_number_that_holds_a_date(joiner):
    """red_proofs.toml#review-query-date-is-joined-to-nothing-after and
    red_proofs.toml#review-query-date-is-joined-to-nothing-before"""
    for number in (f"1985-03-12{joiner}1234", f"4567{joiner}1985-03-12"):
        result = review_query(f"find {number} now")
        assert (result["query"], result["query_status"]) == ("find [redacted] now", "redacted"), number


@pytest.mark.parametrize("separator", ["/", "_", "+", "\u2010", "\u2011", "\u2013", "\u2212"])
def test_review_query_reads_no_phone_across_a_character_that_joins_none(separator):
    """A control, exempt from the ledger: these characters never join a phone, with a date or without."""
    for number in (f"1985-03-12{separator}1234", f"4567{separator}1985-03-12", f"55512{separator}34567"):
        assert review_query(f"find {number} now")["query_status"] == "complete", number


def test_review_query_reads_each_side_of_a_date_as_if_no_date_stood_there():
    """A date hides and shows nothing around it: the spans equal those of the same text with each
    date replaced by a word of its length that no phone can hold.
    red_proofs.toml#review-query-steps-over-a-date,
    red_proofs.toml#review-query-phone-ends-before-a-date and
    red_proofs.toml#review-query-phone-starts-at-no-date"""
    rng = random.Random(20261219)
    fragments = (*_FRAGMENTS, "2024-01-31", "1999-12-01 10:30", "2026-02-28T09:00:01", " 555 123 4567 ")
    dated = 0
    for _ in range(4000):
        text = "".join(rng.choice(fragments) for _ in range(rng.randint(2, 9)))
        without = re.sub(decision_ledger._DATE, "\u00e9--------\u00e9", text)
        dated += text != without
        assert decision_ledger._hidden_spans(text) == decision_ledger._hidden_spans(without), text
    assert dated > 1000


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
