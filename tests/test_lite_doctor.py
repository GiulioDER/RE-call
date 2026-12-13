"""`recall doctor` on a `sqlite:///` DSN: the file, the corpus and the calibration, writing nothing.

Invariants and the failure each one catches:
- D1 a lite DSN whose file does not exist is reported (with the command that creates it) and the
  file is NOT created: the doctor writes nothing.
- D2 an indexed, certified lite store reports its chunks and a certified calibration, and Docker as
  not needed.
- D3 a file holding another tenant is a blocking failure that names both tenants.
- D4 a calibration fitted to an earlier corpus whose threshold no longer re-verifies is reported
  stale, not certified.
- D5 a calibration carried forward to a changed corpus is reported as carried, with its delta,
  exactly as search serves it (the doctor and search must not disagree).

Red proof, 2026-10-07, each mutation alone, failing in its intended assertion (JUnit XML), then
restored byte for byte and green:
- Q1 (D1) `recall.doctor._lite_checks` opening the store through `LiteStore.from_dsn` first (the
  obvious way to read it, which creates the file and its schema): "the doctor created the store
  file". A first attempt, opening read-write in `inspect_lite_file`, SURVIVED: the existence check
  returns before any open, so it was the wrong mutation, not a passing guard.
- Q2 (D3) the tenant comparison in `recall.doctor._lite_checks` removed: "a file of another tenant
  was not refused".
- Q3 (D4) `inspect_lite_file` ignoring the corpus fingerprint: "a stale calibration was reported as
  certified".

Red proof, 2026-10-12, for the carry-forward changes (same method; JUnit XML on the test host):
- Q4 (D4) `judge_inherited_threshold` certifying on separability alone (M2 in
  `tests/test_lite_carry_forward.py`): "a stale calibration was reported as certified".
- Q5 (D5) `inspect_lite_file` without its carry (the pre-change rule, any change reads stale):
  "the doctor called a carried calibration stale".
"""

from __future__ import annotations

import sqlite3
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall.doctor import run_checks
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.calibration import auto_calibrate
from tests.test_lite_calibration import DIM, ContentWordEmbedder, _shift_gap_questions, _write_memos


def _checks(dsn: str, tenant: str = "default") -> dict[str, tuple[str, str]]:
    report = run_checks(dsn=dsn, embedder="hashing", tenant=tenant, project_root=None)
    return {c.name: (c.status, c.detail) for c in report.checks}


def _certified_store(tmp_path: Path, memos: int = 48) -> Path:
    db = tmp_path / "store" / "memory.db"
    with LiteStore(db, dim=DIM) as store:
        _write_memos(tmp_path / "m", memos)
        Indexer(store, ContentWordEmbedder(), env={}).index_path(tmp_path / "m")
        assert auto_calibrate(store, ContentWordEmbedder()).status.value == "certified"
    return db


def test_lite_metadata_preflight_supports_legacy_sqlite_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: red_proofs.toml#lite-metadata-preflight-legacy-catalog."""
    from recall.lite import inspect as lite_inspect

    class LegacyCatalogConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters: tuple[object, ...] = (), /) -> sqlite3.Cursor:
            if "sqlite_schema" in sql.lower():
                raise sqlite3.OperationalError("no such table: sqlite_schema")
            return super().execute(sql, parameters)

    db = tmp_path / "memory.db"
    with LiteStore(db, dim=DIM, tenant="legacy"):
        pass
    legacy_sqlite = SimpleNamespace(
        connect=partial(sqlite3.connect, factory=LegacyCatalogConnection), Error=sqlite3.Error
    )
    monkeypatch.setattr(lite_inspect, "sqlite3", legacy_sqlite)

    meta = lite_inspect.lite_file_meta(db, require_corpus=True)

    assert meta is not None, "a valid Lite store was refused on the supported SQLite catalog"
    assert (meta["tenant"], meta["dim"]) == ("legacy", str(DIM))


def test_a_missing_file_is_reported_and_not_created(tmp_path: Path) -> None:
    """D1."""
    db = tmp_path / "nothing" / "memory.db"
    checks = _checks("sqlite:///" + db.as_posix())
    assert not db.exists(), "the doctor created the store file"
    assert checks["database"][0] == "warn" and "no file yet" in checks["database"][1]


def test_a_certified_store_is_reported_healthy(tmp_path: Path) -> None:
    """D2."""
    db = _certified_store(tmp_path)
    checks = _checks("sqlite:///" + db.as_posix())
    assert checks["docker"][0] == "skip"
    assert checks["database"][0] == "ok"
    assert checks["corpus"] == ("ok", f"48 chunk(s) from 48 source(s), {DIM}-wide embeddings")
    assert checks["calibration"][0] == "ok" and "certified" in checks["calibration"][1]


def test_another_tenants_file_is_refused(tmp_path: Path) -> None:
    """D3."""
    db = _certified_store(tmp_path)
    status, detail = _checks("sqlite:///" + db.as_posix(), tenant="acme")["corpus"]
    assert status == "fail" and "'default'" in detail and "'acme'" in detail, "a file of another tenant was not refused"


def test_a_calibration_for_an_earlier_corpus_is_stale(tmp_path: Path) -> None:
    """D4."""
    db = _certified_store(tmp_path)
    with LiteStore(db, dim=DIM) as store:
        _shift_gap_questions(store, tmp_path / "m", 6)
        Indexer(store, ContentWordEmbedder(), env={}).index_path(tmp_path / "m")
    status, detail = _checks("sqlite:///" + db.as_posix())["calibration"]
    assert status == "warn" and "earlier version" in detail, f"a stale calibration was reported as certified: {detail}"


def test_a_carried_calibration_is_reported_as_carried(tmp_path: Path) -> None:
    """D5."""
    db = _certified_store(tmp_path)
    with LiteStore(db, dim=DIM) as store:
        _write_memos(tmp_path / "m", 2, start=48)
        Indexer(store, ContentWordEmbedder(), env={}).index_path(tmp_path / "m")
        assert store.resolve_calibration().status.value == "certified"
    status, detail = _checks("sqlite:///" + db.as_posix())["calibration"]
    assert status == "ok", f"the doctor called a carried calibration stale: {detail}"
    assert "carried forward" in detail and "4%" in detail, detail


def _set_meta(db: Path, key: str, value: str) -> None:
    import sqlite3

    conn = sqlite3.connect(db)
    with conn:
        conn.execute("UPDATE meta SET value = ? WHERE key = ?", (value, key))
    conn.close()


def test_a_fit_for_another_model_names_that_model(tmp_path: Path) -> None:
    """CCA DOC-001 (run 20261107T115351Z). Invariant: when the doctor reports a calibration stale
    because the store is bound to another model than the fit was made for, it says so and names
    both models. Failure caught: it printed the only STALE message it had, which blames a changed
    corpus that never changed.

    Red proof, 2026-11-07 on the remote test host: with `and found.stale_for_model is not None`
    replaced by `and False` in `recall.doctor._lite_checks`, this failed at the detail assertion
    ("fitted to an earlier version ..."); restored, it passed."""
    db = _certified_store(tmp_path)
    with LiteStore(db, dim=DIM) as store:
        store.record_embedder_spec("another", model="another-model", dimension=DIM)
    status, detail = _checks("sqlite:///" + db.as_posix())["calibration"]
    assert status == "warn", detail
    assert "fitted for the model test-content-words" in detail and "another-model" in detail, detail


def test_the_doctor_reads_the_binding_as_search_does(tmp_path: Path) -> None:
    """CCA CODE-001 (run 20261107T115351Z). Invariant: the doctor and search read a store's bound
    width through one parser, so a width `int()` accepts (" 64") is current for both, and one it
    rejects ("--64") makes the doctor report STALE instead of raising. Failure caught: the doctor's
    own guard read " 64" as unknown (STALE while search answered) and let "--64" through to an
    `int()` that raised out of `inspect_lite_file`.

    Red proof, 2026-11-07 on the remote test host: with `bound_from_meta(meta)` in
    `recall.lite.inspect.inspect_lite_file` replaced by the earlier inline guard
    (`int(width) if width.lstrip("-").isdigit() else -1`), this failed at the first assertion
    (`STALE`); restored, it passed."""
    from recall.calibration_v2 import CalibrationStatus
    from recall.lite.inspect import inspect_lite_file

    db = _certified_store(tmp_path)
    _set_meta(db, "embedder_dimension", f" {DIM}")
    with LiteStore(db, dim=DIM) as store:
        assert store.resolve_calibration().status is CalibrationStatus.CERTIFIED
    assert inspect_lite_file(db).calibration is CalibrationStatus.CERTIFIED, "the report and search disagree"
    _set_meta(db, "embedder_dimension", f"--{DIM}")
    assert inspect_lite_file(db).calibration is CalibrationStatus.STALE


def test_a_fit_for_the_bound_model_with_another_width_does_not_name_it_twice(tmp_path: Path) -> None:
    """CCA DOC-001 (run 20261107T122657Z). Invariant: when the stale fit names the store's own
    model and only its width differs, the doctor says the width does not match. Failure caught: it
    printed "fitted for the model m, but the store is bound to m", which contradicts itself.

    Red proof, 2026-11-07 on the remote test host: with the same-model branch of the detail in
    `recall.doctor._lite_checks` removed (always the two-model wording), this failed at the
    assertion; restored, it passed."""
    db = _certified_store(tmp_path)
    _set_meta(db, "embedder_dimension", str(DIM + 1))
    status, detail = _checks("sqlite:///" + db.as_posix())["calibration"]
    assert status == "warn", detail
    assert "does not match the store's" in detail and "bound to test-content-words" not in detail, detail


def test_the_doctor_hashes_the_corpus_as_the_store_does(tmp_path: Path, monkeypatch) -> None:
    """Invariant: `inspect_lite_file` computes the corpus fingerprint through
    `recall.lite.store.corpus_fingerprint_of`, the store's own definition.

    Failure mode: the doctor kept its own `corpus_digest` call, so a change to what the store
    hashes would leave `recall doctor` comparing every calibration against a fingerprint search
    never computes (CCA CODE-002, run 20261115T155439Z).

    Red proof: this node against `recall/lite/inspect.py` as of 98ae7efba (`corpus_digest([...])`
    inline) fails its "the doctor hashes the corpus its own way" assertion; green with the fix.
    """
    import recall.lite.store as lite_store
    from recall.lite.calibration import corpus_digest
    from recall.lite.inspect import inspect_lite_file

    db = tmp_path / "store" / "memory.db"
    with LiteStore(db, dim=DIM) as store:
        _write_memos(tmp_path / "m", 3)
        Indexer(store, ContentWordEmbedder(), env={}).index_path(tmp_path / "m")
    monkeypatch.setattr(lite_store, "corpus_fingerprint_of", lambda rows: "changed-" + corpus_digest(list(rows)))
    with LiteStore(db, dim=DIM) as store:
        expected = store.corpus_fingerprint()
    assert expected.startswith("changed-"), "the store does not hash through corpus_fingerprint_of"
    assert inspect_lite_file(db).fingerprint == expected, "the doctor hashes the corpus its own way"



def test_doctor_preserves_a_multiword_tenant_in_the_remediation(tmp_path):
    """red_proofs.toml#doctor-remediation-keeps-argument-boundaries"""
    db = tmp_path / "memory.db"
    with LiteStore(db, dim=DIM, tenant="team alpha"):
        pass
    report = run_checks(dsn="sqlite:///" + db.as_posix(), embedder="hashing")
    check = next(check for check in report.checks if check.name == "corpus")
    assert check.status == "fail"
    assert "'team alpha'" in check.detail
    assert check.fix and "as one argument" in check.fix


def test_doctor_resolves_mcp_tenant_default_independently(tmp_path, monkeypatch):
    """red_proofs.toml#doctor-mcp-pair-independent-defaults"""
    monkeypatch.setenv("RECALL_TABLE", "chunks")
    monkeypatch.delenv("RECALL_TENANT", raising=False)
    report = run_checks(
        dsn="sqlite:///" + (tmp_path / "missing.db").as_posix(),
        embedder="hashing", tenant="another", project_root=tmp_path,
    )
    warnings = [check for check in report.checks if check.name == "server config"]
    assert warnings and "'chunks'/'default'" in warnings[0].detail


def test_doctor_reports_malformed_mcp_arguments_without_aborting(tmp_path, monkeypatch):
    """red_proofs.toml#doctor-mcp-args-shape"""
    import json

    from recall import claude_code

    config = tmp_path / "client.json"
    config.write_text(json.dumps({
        "projects": {str(tmp_path): {"mcpServers": {"recall": {"command": "python", "args": 17}}}}
    }), encoding="utf-8")
    monkeypatch.setattr(claude_code, "claude_code_detected", lambda: True)
    monkeypatch.setattr(claude_code, "client_config_path", lambda: config)

    try:
        report = run_checks(
            dsn="sqlite:///" + (tmp_path / "missing.db").as_posix(),
            embedder="hashing", project_root=tmp_path,
        )
    except TypeError:
        report = None

    assert report is not None, "malformed MCP args prevented a doctor report"
    assert any(
        check.name == "claude code" and check.status == "warn" and "args" in check.detail
        for check in report.checks
    )


def test_doctor_reports_an_invalid_postgres_route(monkeypatch, tmp_path):
    """red_proofs.toml#doctor-invalid-postgres-route"""
    from recall.runtime_route import RouteConfigurationError

    monkeypatch.setenv("RECALL_INDEX_MODE", "invalid-mode")
    try:
        report = run_checks(
            dsn="postgresql://localhost:1/example", embedder="hashing", project_root=tmp_path
        )
    except RouteConfigurationError:
        report = None

    assert report is not None, "invalid routing prevented a doctor report"
    assert any(check.name == "index route" and check.status == "fail" for check in report.checks)


def test_doctor_refuses_a_python_patch_below_the_package_floor(monkeypatch):
    """red_proofs.toml#doctor-python-patch-floor"""
    from types import SimpleNamespace

    from recall import doctor

    monkeypatch.setattr(doctor, "sys", SimpleNamespace(version_info=(3, 11, 4), executable="python"))
    check = doctor._python_check()
    assert check.status == "fail"
    assert check.fix and "3.11.5" in check.fix


def test_doctor_only_snapshots_watched_folders_after_a_failed_refresh(monkeypatch, tmp_path):
    """red_proofs.toml#doctor-refresh-snapshot-only-on-failure"""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from recall.doctor import _lite_refresh_check
    from recall.lite import refresh

    last = {"outcome": "refreshed"}
    state = {"last": last, "last_success": {"fingerprint": "current"}, "roots": [str(tmp_path)]}
    snapshot = Mock(return_value=SimpleNamespace(fingerprint="current"))
    monkeypatch.setattr(refresh, "read_state", lambda path: state)
    monkeypatch.setattr(refresh, "snapshot", snapshot)

    assert _lite_refresh_check(tmp_path / "memory.db").status == "ok"
    snapshot.assert_not_called()

    last["outcome"] = "failed"
    assert _lite_refresh_check(tmp_path / "memory.db").status == "ok"
    snapshot.assert_called_once_with(state["roots"])
    snapshot.return_value.fingerprint = "different"
    assert _lite_refresh_check(tmp_path / "memory.db").status == "warn"
