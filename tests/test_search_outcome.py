"""`recall search` tells an answer, an abstention and a refusal apart, and marks unconfirmed answers.

Invariants:

* the exit code is 0 when a hit is citable, 4 when the search abstained and 5 when strict trust
  refused. The refusal diagnostic starts with its failure code on stderr;
* an `ok` hit is marked unconfirmed, in the CLI listing and in the MCP `answer_check` field and
  advice, when the served calibration does not reject in-vocabulary near-misses and no judge said
  `stated`; verdicts and citable hits stay as they were.

The CLI cases run `recall.cli.main` against a real lite store built with the hashing embedder, with
`trusted_search` replaced so each outcome is produced on demand: no database, no network.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall.cli import main
from recall.cli_commands import search_cmd
from recall.cli_commands._shared import EXIT_REFUSED, _print_result
from recall.support import CalibrationCoverage, QuerySupport, answer_check, calibration_coverage
from recall.trust_policy import TrustFailureCode, TrustRefusal
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
    Verdict,
)

_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _report(rejected: int, n: int = 20) -> dict[str, object]:
    """A validated-shape coverage report whose in-vocabulary class rejected `rejected` of `n`."""
    entry = {"n": n, "rejected": rejected, "rate": round(rejected / n, 3), "state": "measured"}
    return {
        "calibration_id": "cal-x",
        "unknown_entity": dict(entry),
        "in_vocabulary": dict(entry),
        "provisional_in_vocabulary": rejected / n < 0.90,
        "unknown_term_gate": "checked",
    }


PROVISIONAL = CalibrationCoverage("cal-x", "measured", "synthetic_corpus_probes", _report(2))
COVERED = CalibrationCoverage("cal-x", "measured", "synthetic_corpus_probes", _report(19))
STATED = QuerySupport(status="stated", method="llm_judge", model="judge")
NOT_STATED = QuerySupport(status="not_stated", method="llm_judge", model="judge")


def _hit(verdict: Verdict = "ok") -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(id="alerts.md#0", source="memory", text="alerts page at 2 percent", metadata={}),
        cosine=0.71,
        confidence=0.88,
        verdict=verdict,
        provenance=Provenance(source="memory", file="alerts.md", ord=0, indexed_at=_AT),
        validity=Validity(valid_from=None, valid_until=None, superseded_by=None),
    )


def _result(*, abstained: bool = False, coverage: CalibrationCoverage = PROVISIONAL) -> TrustedResult:
    return TrustedResult(
        query="what is the Kafka consumer lag alert threshold?",
        hits=[_hit("low_confidence" if abstained else "ok")],
        abstained=abstained,
        reason="nothing trustworthy" if abstained else "",
        gap_warning=False,
        staleness=StalenessReport(False, None, None, timedelta(days=2)),
        diagnostics=RetrievalDiagnostics("bge", "fast", "gen-1", 20, False, {}),
        calibration_id="cal-x",
        calibration_status="certified",
        calibration_coverage=coverage,
    )


class TestAnswerCheck:
    def test_provisional_coverage_leaves_an_answer_unconfirmed(self) -> None:
        """red_proofs.toml#answer-check-unconfirmed"""
        assert answer_check(True, QuerySupport(), PROVISIONAL) == "unconfirmed"

    def test_unmeasured_coverage_is_not_a_successful_check(self) -> None:
        assert answer_check(True, QuerySupport(), CalibrationCoverage("cal-x")) == "unconfirmed"

    def test_a_judge_that_did_not_say_stated_confirms_nothing(self) -> None:
        assert answer_check(True, NOT_STATED, PROVISIONAL) == "unconfirmed"

    def test_measured_coverage_at_the_bar_confirms_by_calibration(self) -> None:
        """red_proofs.toml#answer-check-validates-exact-coverage-boundary"""
        store = SimpleNamespace(near_miss_coverage=lambda _: _report(18))
        coverage = calibration_coverage(store, "cal-x")
        assert answer_check(True, QuerySupport(), coverage) == "calibration_covered"

    def test_a_judge_that_said_stated_confirms_it(self) -> None:
        assert answer_check(True, STATED, PROVISIONAL) == "judge_stated"

    def test_nothing_citable_has_nothing_to_check(self) -> None:
        assert answer_check(False, STATED, PROVISIONAL) == "not_applicable"
        assert _result(abstained=True).answer_check == "not_applicable"


class TestCliListing:
    def test_an_unconfirmed_answer_is_flagged_and_its_ok_hits_marked(self, capsys) -> None:
        """red_proofs.toml#cli-unconfirmed-listing"""
        _print_result(_result())
        out = capsys.readouterr().out
        assert out.startswith("[UNCONFIRMED] query=")
        assert "  answer check: unconfirmed" in out
        assert "  ok?            conf=0.88" in out

    def test_a_covered_answer_prints_as_before(self, capsys) -> None:
        _print_result(_result(coverage=COVERED))
        out = capsys.readouterr().out
        assert out.startswith("[ok] query=")
        assert "answer check" not in out
        assert "  ok             conf=0.88" in out


def _lite_dsn(tmp_path: Path) -> str:
    folder = tmp_path / "mem"
    folder.mkdir()
    (folder / "alerts.md").write_text("Alerts page the on-call at a 2 percent error rate.\n", encoding="utf-8")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    main(["--embedder", "hashing", "--dsn", dsn, "index", str(folder)])
    return dsn


def _search(dsn: str, *extra: str) -> int:
    try:
        main(["--embedder", "hashing", "--dsn", dsn, "search", "kafka lag threshold", *extra])
    except SystemExit as exc:
        assert isinstance(exc.code, int), f"a search outcome exited with a message: {exc.code!r}"
        return exc.code
    return 0


class TestCliExitCodes:
    @pytest.fixture()
    def outcome(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
        dsn = _lite_dsn(tmp_path)
        capsys.readouterr()
        holder: dict[str, object] = {}

        def fake(*_args: object, **_kwargs: object) -> TrustedResult:
            value = holder["value"]
            if isinstance(value, BaseException):
                raise value
            assert isinstance(value, TrustedResult)
            return value

        monkeypatch.setattr(search_cmd, "trusted_search", fake)
        return dsn, holder

    def test_an_answer_exits_zero(self, outcome) -> None:
        dsn, holder = outcome
        holder["value"] = _result(coverage=COVERED)
        assert _search(dsn) == 0

    def test_an_unconfirmed_answer_still_exits_zero(self, outcome) -> None:
        dsn, holder = outcome
        holder["value"] = _result()
        assert _search(dsn) == 0

    def test_the_unconfirmed_hint_names_the_egress_setting(self, outcome, capsys) -> None:
        """red_proofs.toml#cli-unconfirmed-hint-names-egress"""
        dsn, holder = outcome
        holder["value"] = _result()
        assert _search(dsn) == 0
        hint = next(
            line for line in capsys.readouterr().out.splitlines()
            if line.startswith("  answer check: unconfirmed")
        )
        assert "RECALL_EGRESS_ALLOWED=1 when a source policy is configured" in hint

    @pytest.mark.parametrize("extra", [(), ("--evidence",)])
    def test_an_abstention_exits_with_its_own_code(self, outcome, extra) -> None:
        """red_proofs.toml#cli-search-exit-abstained and red_proofs.toml#cli-abstention-code-value"""
        dsn, holder = outcome
        holder["value"] = _result(abstained=True)
        assert _search(dsn, *extra) == 4

    def test_snapshot_without_verified_notes_exits_four(self, outcome, tmp_path, capsys) -> None:
        """red_proofs.toml#cli-snapshot-exit-matches-bundle"""
        dsn, holder = outcome
        holder["value"] = _result()
        snapshot = tmp_path / "snapshot.sqlite"
        sqlite3.connect(snapshot).close()

        status = _search(dsn, "--sqlite-snapshot", str(snapshot))
        bundle = json.loads(capsys.readouterr().out)["bundle"]
        assert bundle["decision"] == "abstain"
        assert bundle["reason_code"] == "no_verified_database_rules"
        assert status == 4

    def test_snapshot_unavailable_gate_preserves_degraded_status(
        self, outcome, tmp_path, capsys, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """red_proofs.toml#cli-snapshot-preserves-unavailable-gate"""
        dsn, holder = outcome
        monkeypatch.setenv("RECALL_TRUST_MODE", "development")
        holder["value"] = replace(
            _result(), hits=[_hit("unverified")], trust_state="degraded",
            failure_code=TrustFailureCode.LINEAGE_MISMATCH.value,
        )

        status = _search(dsn, "--sqlite-snapshot", str(tmp_path / "unused.sqlite"))
        output = capsys.readouterr().out
        bundle = json.loads(output[output.index("\n{") + 1:])["bundle"]
        assert bundle["items"] == []
        assert bundle["trust_state"] == "degraded"
        assert status == 0

    def test_help_names_dependency_refusal_in_development(self, capsys) -> None:
        """red_proofs.toml#cli-help-documents-development-refusal"""
        with pytest.raises(SystemExit) as exc:
            main(["search", "--help"])
        assert exc.value.code == 0
        help_text = " ".join(capsys.readouterr().out.split())
        assert "5 for a trust refusal (including dependency failures in development mode)" in help_text

    @pytest.mark.parametrize("code", [TrustFailureCode.CALIBRATION_MISSING, TrustFailureCode.CALIBRATION_STALE])
    def test_a_trust_refusal_exits_with_its_own_code_and_names_it_first(self, outcome, capsys, code) -> None:
        """red_proofs.toml#cli-search-exit-refused"""
        dsn, holder = outcome
        holder["value"] = TrustRefusal(code=code, calibration_status="stale", tenant_id="default", generation_id=None)
        assert _search(dsn) == EXIT_REFUSED
        assert capsys.readouterr().err.splitlines()[0] == f"{code.value}: refused in strict trust mode."

    def test_the_evidence_json_carries_the_answer_check(self, outcome, capsys) -> None:
        dsn, holder = outcome
        holder["value"] = _result()
        assert _search(dsn, "--evidence") == 0
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("\n{") + 1:])
        assert payload["answer_check"] == "unconfirmed"


class _Embedder:
    dim = 2
    name = "outcome-fixture"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _Store:
    generation_id = "gen-1"


class TestMcp:
    @pytest.fixture()
    def served(self, monkeypatch: pytest.MonkeyPatch):
        from recall_mcp import service

        holder: dict[str, TrustedResult] = {}
        monkeypatch.setattr(service, "trusted_search", lambda *_a, **_k: holder["result"])
        monkeypatch.setattr(service, "_build_reranker", lambda *_a, **_k: None)
        return holder

    def test_search_and_evidence_carry_the_check_and_say_so_in_advice(self, served) -> None:
        """red_proofs.toml#mcp-answer-check"""
        from recall_mcp.service import evidence_memory, search_memory

        served["result"] = _result()
        searched = search_memory(_Store(), _Embedder(), "kafka lag threshold")
        bundled = evidence_memory(_Store(), _Embedder(), "kafka lag threshold")
        for response in (searched, bundled):
            assert response.answer_check == "unconfirmed"
            assert "UNCONFIRMED" in response.advice
        assert searched.hits[0].verdict == "ok", "the mark must not change a verdict"
        assert [item.chunk_id for item in bundled.items] == ["alerts.md#0"]

    def test_a_covered_answer_adds_no_warning(self, served) -> None:
        from recall_mcp.service import search_memory

        served["result"] = replace(_result(), calibration_coverage=COVERED)
        searched = search_memory(_Store(), _Embedder(), "kafka lag threshold")
        assert searched.answer_check == "calibration_covered"
        assert "UNCONFIRMED" not in searched.advice

    def test_search_with_evidence_off_has_no_answer_check(self, served) -> None:
        """red_proofs.toml#mcp-answer-check-requires-citations"""
        from recall_mcp.service import search_memory

        served["result"] = _result()
        searched = search_memory(
            _Store(), _Embedder(), "kafka lag threshold", env={"RECALL_SEARCH_EVIDENCE": "off"},
        )
        assert searched.hits[0].verdict == "ok"
        assert searched.evidence is None
        assert searched.answer_check == "not_applicable"
        assert "UNCONFIRMED" not in searched.advice
