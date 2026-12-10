"""Characterisation of the trust gate, drift and calibration import branches the splits move.

`recall.trust_gate.evaluate`, `recall.drift.evaluate_drift` and
`CalibrationRepository.import_bundle` were split into named steps with no change in behaviour.
These tests pin the branches no earlier test exercised: the calibration status defaults and the
generation binding a result carries, a malformed authority, dependency enforcement by path and by
node, successor promotion and its threshold, every drift verdict a stub probe can reach (with the
exact reason text), and the import's lineage, embedder identity, lazy embedder and stored rows.
No PostgreSQL: the drift tests stub the published calibration and the probe, and the import tests
reuse the stubbed repository of `tests/test_calibration_import_rescore.py` with a connection that
records what it executes.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg

import recall.calibration_v2 as calibration_v2
import recall.drift as drift
from recall.calibration_v2 import CalibrationBindingError, CalibrationError
from recall.drift import DriftVerdict, evaluate_drift
from recall.supersession import as_supersession_graph
from recall.trust_gate import evaluate
from tests.test_calibration_import_rescore import (
    ANSWERABLE,
    CORPUS,
    DIGEST,
    IDENTITY,
    LABELS,
    PIPELINE,
    UNANSWERABLE,
    _bundle,
    _fitted,
    _repository,
)
from tests.test_trust import CAL, NOW, _hit, _result

# ------------------------------------------------------------------------------------ trust gate


def test_a_graph_with_caller_edge_candidates_is_refused() -> None:
    """Node tests/test_calibration_trust_split.py::test_a_graph_with_caller_edge_candidates_is_refused."""
    graph = as_supersession_graph({}, frozenset())
    try:
        evaluate(_result([_hit("a", "a.md", 0.9)]), graph, CAL, NOW, edge_candidates={})
    except ValueError as exc:
        message = str(exc)
    else:
        message = "no error"
    assert message == "edge_candidates goes with a plain edge map; a SupersessionGraph has its own"


def test_calibration_status_and_binding_defaults() -> None:
    """Node tests/test_calibration_trust_split.py::test_calibration_status_and_binding_defaults.

    Cites red_proofs.toml#trust-gate-legacy-unbound-reads-missing.
    """
    missing = evaluate(
        _result([_hit("a", "a.md", 0.9), _hit("b", "b.md", 0.45)]), {}, None, NOW,
        record_metrics=False,
    )
    assert missing.calibration_status == "missing"
    assert missing.score_threshold is None
    assert [h.verdict for h in missing.hits] == ["ok", "low_confidence"]
    assert missing.tenant_id is None and missing.generation_id is None

    bound = evaluate(
        _result([_hit("a", "a.md", 0.9)]),
        {},
        CAL,
        NOW,
        calibration_id="cal_1",
        generation_binding={
            "tenant_id": "t",
            "generation_id": "g",
            "pipeline_fingerprint": "p",
            "corpus_fingerprint": "c",
        },
        query_set_digest="d",
        record_metrics=False,
    )
    assert bound.calibration_status == "legacy_unbound"
    assert bound.score_threshold == 0.5
    assert bound.calibration_id == "cal_1"
    assert (bound.tenant_id, bound.generation_id) == ("t", "g")
    assert (bound.pipeline_fingerprint, bound.corpus_fingerprint) == ("p", "c")
    assert bound.query_set_digest == "d"

    explicit = evaluate(
        _result([_hit("a", "a.md", 0.9)]), {}, CAL, NOW, calibration_status="certified",
        record_metrics=False,
    )
    assert explicit.calibration_status == "certified"


def test_a_malformed_authority_is_invalid_metadata() -> None:
    """Node tests/test_calibration_trust_split.py::test_a_malformed_authority_is_invalid_metadata.

    Cites red_proofs.toml#trust-gate-malformed-authority-is-served.
    """
    hit = _hit("a", "a.md", 0.9, recall_graph={"authority": "bogus"})
    res = evaluate(_result([hit]), {}, CAL, NOW, record_metrics=False)
    assert res.hits[0].verdict == "invalid_metadata"
    assert res.hits[0].authority == "unknown"
    assert res.hits[0].dependencies == ()
    assert res.abstained is True


def test_dependency_enforcement_by_path_and_by_node() -> None:
    """Node tests/test_calibration_trust_split.py::test_dependency_enforcement_by_path_and_by_node.

    Cites red_proofs.toml#trust-gate-dependency-enforced-in-warn-mode.
    """
    reason = SimpleNamespace(cause="prerequisite_expired", path=("a.md", "p.md"))
    by_path = SimpleNamespace(reason_for=lambda node: reason if node == "a.md" else None)
    pool = _result([_hit("a", "a.md", 0.9), _hit("b", "b.md", 0.4), _hit("c", "c.md", 0.9)])

    enforced = evaluate(
        pool, {}, CAL, NOW, dependency_projection=by_path, dependency_mode="enforce",
        record_metrics=False,
    )
    verdicts = {h.provenance.file: (h.verdict, h.invalidation) for h in enforced.hits}
    assert verdicts == {
        "a.md": ("dependency_invalidated", reason),
        "b.md": ("low_confidence", None),
        "c.md": ("ok", None),
    }
    assert [h.provenance.file for h in enforced.hits] == ["c.md", "a.md", "b.md"]

    low = SimpleNamespace(reason_for=lambda node: reason if node == "b.md" else None)
    kept_low = evaluate(
        pool, {}, CAL, NOW, dependency_projection=low, dependency_mode="enforce",
        record_metrics=False,
    )
    b = next(h for h in kept_low.hits if h.provenance.file == "b.md")
    assert (b.verdict, b.invalidation) == ("low_confidence", reason)

    by_node = SimpleNamespace(
        key_for=lambda chunk: "node:" + chunk.id,
        reason_for=lambda node: reason if node == "node:c" else None,
    )
    keyed = evaluate(
        pool, {}, CAL, NOW, dependency_projection=by_node, dependency_mode="enforce",
        record_metrics=False,
    )
    assert {h.provenance.file: h.verdict for h in keyed.hits} == {
        "a.md": "ok",
        "b.md": "low_confidence",
        "c.md": "dependency_invalidated",
    }

    warned = evaluate(
        pool, {}, CAL, NOW, dependency_projection=by_path, dependency_mode="warn",
        record_metrics=False,
    )
    assert {h.provenance.file: (h.verdict, h.invalidation) for h in warned.hits} == {
        "a.md": ("ok", None),
        "b.md": ("low_confidence", None),
        "c.md": ("ok", None),
    }


def test_successor_promotion_follows_the_stale_hits_score() -> None:
    """Node tests/test_calibration_trust_split.py::test_successor_promotion_follows_the_stale_hits_score.

    Cites red_proofs.toml#trust-gate-successor-promoted-below-threshold.
    """
    confident = evaluate(
        _result([_hit("a", "A.md", 0.9), _hit("b", "B.md", 0.3)]),
        {"A.md": "B.md"},
        CAL,
        NOW,
        record_metrics=False,
    )
    assert [(h.provenance.file, h.verdict) for h in confident.hits] == [
        ("B.md", "ok"),
        ("A.md", "superseded"),
    ]
    assert confident.abstained is False
    assert confident.hits[1].validity.superseded_by == "B.md"

    weak = evaluate(
        _result([_hit("a", "A.md", 0.4), _hit("b", "B.md", 0.3)]),
        {"A.md": "B.md"},
        CAL,
        NOW,
        record_metrics=False,
    )
    assert [(h.provenance.file, h.verdict) for h in weak.hits] == [
        ("A.md", "superseded"),
        ("B.md", "low_confidence"),
    ]
    assert weak.abstained is True
    assert weak.reason != ""


# ------------------------------------------------------------------------------------------ drift

_ARTIFACT = SimpleNamespace(calibration_id="cal_1", generation_id="gen_base", threshold=0.5)


def _measured(*, within: bool, certified: bool) -> dict[str, Any]:
    return {
        "threshold": 0.5,
        "refit_threshold": 0.55,
        "threshold_drift": 0.05,
        "n_answerable": 20,
        "n_unanswerable": 30,
        "separability": 0.97,
        "separability_ci": [0.9, 1.0],
        "still_certified": certified,
        "max_error": 0.2,
        "within_error": within,
        "false_abstain_rate": 0.05,
        "false_confirm_rate": 0.2,
    }


def _drift_repository(monkeypatch, magnitude: float, probe: Any = None) -> list[Any]:
    """A tenant whose published calibration is `_ARTIFACT` and whose corpus moved `magnitude`.

    Returns the list each `_probe` call appends its embedder to; `probe` is the stub's answer, or
    an exception for it to raise.
    """
    calls: list[Any] = []
    monkeypatch.setattr(drift, "_published_calibration", lambda _repository: _ARTIFACT)
    monkeypatch.setattr(
        drift,
        "corpus_delta",
        lambda _baseline, _candidate: {"corpus_delta": magnitude, "sources_parent": 3},
    )

    def _probe(_repository: Any, _artifact: Any, _generation: Any, embedder: Any, *, max_error: float):
        calls.append(embedder)
        if isinstance(probe, Exception):
            raise probe
        return probe

    monkeypatch.setattr(drift, "_probe", _probe)
    return calls


_REPO: Any = SimpleNamespace(tenant_id="t", manifest_objects_for=lambda _gid: [])


def test_drift_refuses_a_screen_outside_the_unit_interval() -> None:
    """Node tests/test_calibration_trust_split.py::test_drift_refuses_a_screen_outside_the_unit_interval."""
    try:
        evaluate_drift(_REPO, generation_id="g", screen_delta=1.5)
    except ValueError as exc:
        message = str(exc)
    else:
        message = "no error"
    assert message == "screen_delta must be a finite fraction between 0 and 1"


def test_an_identical_corpus_at_a_zero_screen_is_stable_unprobed(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_an_identical_corpus_at_a_zero_screen_is_stable_unprobed.

    Cites red_proofs.toml#drift-identical-corpus-falls-through-a-zero-screen.
    """
    calls = _drift_repository(monkeypatch, 0.0, _measured(within=False, certified=True))
    report = evaluate_drift(
        _REPO, generation_id="gen_new", embedder=SimpleNamespace(embed=None), screen_delta=0.0
    )
    assert report.verdict is DriftVerdict.STABLE
    assert report.reason == (
        "the corpus is byte-identical to the 3 sources calibration cal_1 was fitted on"
    )
    assert calls == []
    assert report.probe is None


def test_no_embedder_is_a_recommendation_naming_it(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_no_embedder_is_a_recommendation_naming_it."""
    calls = _drift_repository(monkeypatch, 0.5)
    report = evaluate_drift(_REPO, generation_id="gen_new")
    assert report.verdict is DriftVerdict.RECALIBRATE_RECOMMENDED
    assert report.reason == (
        "corpus delta 0.500 is over the 0.050 screen and the decisive check was not made: "
        "no embedder was supplied. The screen bounds how much could have moved, so this is a "
        "reason to look, not a measurement that the threshold failed."
    )
    assert calls == []
    assert (report.calibration_id, report.baseline_generation_id, report.candidate) == (
        "cal_1",
        "gen_base",
        "gen_new",
    )


def test_a_probe_that_cannot_run_is_a_recommendation(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_a_probe_that_cannot_run_is_a_recommendation."""
    _drift_repository(monkeypatch, 0.5, CalibrationError("query set gone"))
    report = evaluate_drift(_REPO, generation_id="gen_new", embedder=SimpleNamespace(embed=None))
    assert report.verdict is DriftVerdict.RECALIBRATE_RECOMMENDED
    assert report.reason == (
        "corpus delta 0.500 is over the 0.050 screen and the probe could not run: query set gone"
    )
    assert report.probe is None


def test_an_embedder_factory_is_built_once_for_the_probe(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_an_embedder_factory_is_built_once_for_the_probe."""
    measured = _measured(within=True, certified=True)
    calls = _drift_repository(monkeypatch, 0.5, measured)
    built = SimpleNamespace(embed=None)
    factory_calls: list[int] = []

    def _factory() -> Any:
        factory_calls.append(1)
        return built

    report = evaluate_drift(_REPO, generation_id="gen_new", embedder=_factory)
    assert factory_calls == [1]
    assert calls == [built]
    assert report.verdict is DriftVerdict.STABLE
    assert report.reason == (
        "corpus delta 0.500 cleared the screen and the probe cleared the bound: false abstain "
        "5.0%, false confirm 20.0%, both at or under 10.0%. A refit would move the threshold by "
        "+0.0500."
    )
    assert report.probe == measured


def test_a_probe_over_the_bound_is_required(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_a_probe_over_the_bound_is_required."""
    measured = _measured(within=False, certified=True)
    _drift_repository(monkeypatch, 0.5, measured)
    report = evaluate_drift(
        _REPO, generation_id="gen_new", embedder=SimpleNamespace(embed=None), max_error=0.1
    )
    assert report.verdict is DriftVerdict.RECALIBRATE_REQUIRED
    assert report.reason == (
        "the threshold 0.5000 in force no longer decides this corpus: false abstain 5.0% of 20 "
        "answerable, false confirm 20.0% of 30 unanswerable, against a bound of 10.0%. A refit "
        "would place it at 0.5500."
    )
    assert report.probe == measured
    assert report.max_error == 0.1


def test_lost_separability_is_required(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_lost_separability_is_required.

    Cites red_proofs.toml#drift-lost-separability-reads-stable.
    """
    _drift_repository(monkeypatch, 0.5, _measured(within=True, certified=False))
    report = evaluate_drift(_REPO, generation_id="gen_new", embedder=SimpleNamespace(embed=None))
    assert report.verdict is DriftVerdict.RECALIBRATE_REQUIRED
    assert report.reason == (
        "the threshold still decides within the error bound, but the classes have stopped "
        "separating: the 95% lower bound on separability is below 0.9. No threshold separates "
        "them, so moving this one only trades one error for the other."
    )


# ------------------------------------------------------------------------------- calibration import


class _Recorded:
    def fetchone(self) -> None:
        return None


class _Recording:
    """A connection that records every statement, and can refuse the artifact INSERT."""

    def __init__(self, duplicate: bool = False) -> None:
        self.statements: list[tuple[str, Any]] = []
        self.duplicate = duplicate

    def execute(self, sql: str, params: Any = None) -> _Recorded:
        self.statements.append((sql, params))
        if self.duplicate and sql.startswith("INSERT INTO recall_calibrations "):
            raise psycopg.errors.UniqueViolation("duplicate key")
        return _Recorded()

    def transaction(self) -> AbstractContextManager[None]:
        return nullcontext()


def _recording_repository(monkeypatch, conn: _Recording, lineage: Any = None) -> Any:
    repository = _repository(monkeypatch, (ANSWERABLE, UNANSWERABLE))

    @contextmanager
    def _connect():
        yield conn

    repository._connect = _connect
    if lineage is not None:
        repository._generation = lambda _conn, _gid, lock=False: lineage
    return repository


def test_a_bundle_whose_lineage_moved_is_refused(monkeypatch, tmp_path: Path) -> None:
    """Node tests/test_calibration_trust_split.py::test_a_bundle_whose_lineage_moved_is_refused."""
    lineage = calibration_v2._GenerationLineage({"embedder": IDENTITY}, "c" * 64, CORPUS)
    conn = _Recording()
    repository = _recording_repository(monkeypatch, conn, lineage)
    path = _bundle(tmp_path / "b.json", _fitted(ANSWERABLE, UNANSWERABLE))
    try:
        repository.import_bundle(path, SimpleNamespace(), labels=LABELS)
    except CalibrationBindingError as exc:
        message = str(exc)
    else:
        message = "imported"
    assert message == "imported calibration does not match generation lineage"
    assert conn.statements == []


def test_another_embedder_identity_is_refused_before_any_embedder_is_built(
    monkeypatch, tmp_path: Path
) -> None:
    """Node tests/test_calibration_trust_split.py::test_another_embedder_identity_is_refused_before_any_embedder_is_built."""
    lineage = calibration_v2._GenerationLineage({"embedder": {"model": "other"}}, PIPELINE, CORPUS)
    conn = _Recording()
    repository = _recording_repository(monkeypatch, conn, lineage)
    path = _bundle(tmp_path / "b.json", _fitted(ANSWERABLE, UNANSWERABLE))
    built: list[int] = []
    try:
        repository.import_bundle(
            path, labels=LABELS, make_embedder=lambda: built.append(1) or SimpleNamespace()
        )
    except CalibrationBindingError as exc:
        message = str(exc)
    else:
        message = "imported"
    assert message == "imported calibration embedder identity does not match"
    assert built == []
    assert conn.statements == []


def test_an_import_builds_its_embedder_lazily_and_stores_three_rows(
    monkeypatch, tmp_path: Path
) -> None:
    """Node tests/test_calibration_trust_split.py::test_an_import_builds_its_embedder_lazily_and_stores_three_rows.

    Cites red_proofs.toml#calibration-import-stores-the-bundle-lifecycle.
    """
    conn = _Recording()
    repository = _recording_repository(monkeypatch, conn)
    artifact = _fitted(ANSWERABLE, UNANSWERABLE)
    path = _bundle(tmp_path / "b.json", artifact)
    built: list[int] = []
    imported = repository.import_bundle(
        path, labels=LABELS, make_embedder=lambda: built.append(1) or SimpleNamespace()
    )
    assert imported == "cal_rescore"
    assert built == [1]
    assert len(conn.statements) == 3
    (query_sql, query_params), (artifact_sql, artifact_params), (audit_sql, audit_params) = (
        conn.statements
    )
    assert query_sql.startswith("INSERT INTO recall_calibration_query_sets ")
    assert query_params[0] == "rescore-tenant"
    assert query_params[1] == DIGEST
    stored = query_params[2].obj
    assert stored[0] == {"query": "missing 0", "answerable": False}
    assert sorted(item["query"] for item in stored) == sorted(item["query"] for item in LABELS)
    assert query_params[3:] == (40, "pytest")
    assert artifact_sql == repository._INSERT_ARTIFACT
    assert artifact_params[:3] == ("rescore-tenant", "cal_rescore", "gen_rescore")
    assert artifact_params[3].obj == IDENTITY
    assert artifact_params[4:7] == (PIPELINE, CORPUS, DIGEST)
    assert artifact_params[7] == artifact.threshold
    assert artifact_params[16] == "draft"
    assert artifact_params[17].obj == {
        "answerable": tuple(ANSWERABLE),
        "unanswerable": tuple(UNANSWERABLE),
    }
    assert artifact_params[20] == artifact.checksum
    assert artifact_params[21] is None
    assert audit_sql.startswith("INSERT INTO recall_audit_events ")
    assert (audit_params[0], audit_params[2], audit_params[3], audit_params[4]) == (
        "rescore-tenant",
        "calibration_imported",
        "pytest",
        "gen_rescore",
    )
    assert audit_params[5].obj == {"calibration_id": "cal_rescore"}


def test_a_duplicate_import_is_named(monkeypatch, tmp_path: Path) -> None:
    """Node tests/test_calibration_trust_split.py::test_a_duplicate_import_is_named."""
    conn = _Recording(duplicate=True)
    repository = _recording_repository(monkeypatch, conn)
    path = _bundle(tmp_path / "b.json", _fitted(ANSWERABLE, UNANSWERABLE))
    try:
        repository.import_bundle(path, SimpleNamespace(), labels=LABELS)
    except CalibrationBindingError as exc:
        message = str(exc)
    else:
        message = "imported"
    assert message == "calibration already imported: cal_rescore"
    assert len(conn.statements) == 2


def test_drift_reports_carry_their_inputs(monkeypatch) -> None:
    """Node tests/test_calibration_trust_split.py::test_drift_reports_carry_their_inputs."""
    _drift_repository(monkeypatch, 0.02)
    report = evaluate_drift(_REPO, generation_id="gen_new", candidate_label="label")
    assert report.verdict is DriftVerdict.STABLE
    assert report.candidate == "label"
    assert report.delta == {"corpus_delta": 0.02, "sources_parent": 3}
    assert report.reason == (
        "corpus delta 0.020 is below the 0.050 screen, so the probe is not worth spending. This "
        "is a screen, not a clean bill of health: it bounds how much COULD have moved, never how "
        "much did."
    )
