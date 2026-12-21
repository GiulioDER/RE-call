"""Characterisation of the calibration branches the lite-calibration splits move.

`recall.lite.calibration.carry_forward`, `CalibrationRepository.carry_forward` and
`recall.drift.auto_recalibrate`, `recall.lite.memo_requests.write_memo`, `recall.lite.refresh.refresh`
and `recall.lite.setup.run_lite_setup` were split into named steps with no change in behaviour.
These tests pin, with the exact reason text, the branches no earlier test reached: every refusal of
the lite carry before its threshold is judged, the bounds and the missing query set of the
PostgreSQL carry, the failed and unpublished outcomes of automatic recalibration, the malformed and
journalled retries of a memo write, a refresh with a policy and no context, and setup's failed
refresh and ignore advice. No PostgreSQL: the lite tests use a SQLite store, the repository tests
stub its connection and the drift tests stub the repository.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import recall.drift as drift
import recall.lite.refresh as refresh_module
from recall.lite import memo_requests
from recall.calibration_v2 import CalibrationBindingError, CalibrationError, CalibrationRepository
from recall.lite import LiteStore
from recall.lineage import canonical_sha256
from recall.lite import calibration as cal
from recall.lite.memo_requests import load_ledger, write_memo
from recall.lite.refresh import refresh
from recall.lite.setup import run_lite_setup
from tests.test_lite_calibration import ContentWordEmbedder, _store, _write_memos
from tests.test_lite_carry_forward import _add, _fitted

# ------------------------------------------------------------------------------- lite carry


class _Evidence:
    """The store, with the fit's stored evidence replaced by `evidence(stored)`."""

    def __init__(self, store: LiteStore, evidence: Any) -> None:
        self._store = store
        self._evidence = evidence

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def calibration_evidence(self, calibration_id: str) -> tuple[str, bytes, str] | None:
        return cast("Any", self._evidence(self._store.calibration_evidence(calibration_id)))


class _MovingCorpus:
    """The store, whose corpus fingerprint changes after it is first read: a write mid re-verify."""

    def __init__(self, store: LiteStore) -> None:
        self._store = store
        self._reads = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def corpus_fingerprint(self) -> str:
        self._reads += 1
        return self._store.corpus_fingerprint() + ("" if self._reads == 1 else "-moved")


def _fit(store: LiteStore) -> Any:
    return cal.artifact_from_json(str(store.latest_calibration_json()))


def _carried(tmp_path: Path) -> LiteStore:
    store = _fitted(tmp_path)
    _add(store, tmp_path, 2)
    return store


def test_a_store_with_no_fit_is_due_a_refit(tmp_path: Path) -> None:
    """Cites red_proofs.toml#lite-carry-forward-no-fit-reason."""
    attempt = cal.carry_forward(_store(tmp_path, 6))
    assert (attempt.artifact, attempt.reason, attempt.refit_due) == (
        None, "no calibration has been fitted yet", True,
    )
    assert attempt.origin is None and attempt.provenance == {}


def test_a_fit_that_cannot_be_carried_is_refused_before_its_evidence(tmp_path: Path) -> None:
    """Cites red_proofs.toml#lite-carry-forward-fit-refusals."""
    store = _carried(tmp_path)
    fit = _fit(store)
    cases = {
        "carried": cal.carry_forward(store).artifact,
        "uncertified": dataclasses.replace(fit, certified=False, lifecycle_state="rejected"),
        "no width": dataclasses.replace(fit, embedder_identity={**fit.embedder_identity, "dimension": None}),
    }
    reasons = {name: cal.carry_forward(store, case) for name, case in cases.items()}
    assert {name: (a.artifact, a.reason, a.refit_due) for name, a in reasons.items()} == {
        "carried": (None, "a carried calibration is not carried again; it is refitted", True),
        "uncertified": (None, "the last fit did not certify, so it has no threshold to carry", True),
        "no width": (
            None, "the fit records no usable embedding width, so it cannot be shown to be any model's", True,
        ),
    }
    assert all(a.origin is cases[name] for name, a in reasons.items())
    other = cal.carry_forward(store, embedder=ContentWordEmbedder(name="another-model"))
    assert other.reason == "the embedder is not the one the fit used, and a threshold binds to one model"


def test_stored_evidence_that_does_not_read_is_refused(tmp_path: Path) -> None:
    """Cites red_proofs.toml#lite-carry-forward-evidence-refusals."""
    store = _carried(tmp_path)

    def attempt(evidence: Any) -> str:
        return cal.carry_forward(cast("Any", _Evidence(store, evidence))).reason

    assert attempt(lambda _stored: None) == (
        "this calibration was fitted before its test questions were kept, so it is refitted"
    )
    assert attempt(lambda stored: (stored[0], stored[1][:-4], stored[2])) == (
        "the stored test-question vectors do not match the questions"
    )
    assert attempt(lambda stored: (stored[0], stored[1], "[]")) == "the stored source manifest does not read"
    assert attempt(lambda stored: ("{", stored[1], stored[2])) == (
        "the stored evidence does not read: Expecting property name enclosed in double quotes: "
        "line 1 column 2 (char 1)"
    )


def test_a_corpus_that_moves_during_the_re_verify_is_refused(tmp_path: Path) -> None:
    """Cites red_proofs.toml#lite-carry-forward-moving-corpus."""
    store = _carried(tmp_path)
    attempt = cal.carry_forward(cast("Any", _MovingCorpus(store)))
    assert (attempt.artifact, attempt.reason) == (
        None, "the memory changed while its calibration was being re-verified",
    )
    assert attempt.provenance["sources_added"] == 2


def test_a_threshold_that_cannot_be_judged_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#lite-carry-forward-unjudged-threshold."""
    store = _carried(tmp_path)

    def unjudged(*_args: Any, **_kwargs: Any) -> Any:
        raise CalibrationError("too few scores")

    monkeypatch.setattr("recall.lite.calibration_serving.judge_inherited_threshold", unjudged)
    attempt = cal.carry_forward(store)
    assert (attempt.artifact, attempt.reason) == (
        None, "the fit's threshold cannot be judged on the memory as it is now: too few scores",
    )


def test_a_carried_artifact_is_bound_to_the_corpus_it_measured(tmp_path: Path) -> None:
    """Cites red_proofs.toml#lite-carry-forward-artifact-fields."""
    store = _carried(tmp_path)
    fit = _fit(store)
    now = datetime(2026, 12, 10, tzinfo=UTC)
    attempt = cal.carry_forward(store, now=now)
    artifact = attempt.artifact
    assert artifact is not None
    assert artifact.calibration_id == "cal_" + canonical_sha256(
        {"carried_from": fit.calibration_id, "corpus": store.corpus_fingerprint()}
    )[:32]
    assert (artifact.tenant_id, artifact.generation_id) == (store.tenant, store.lite_generation_id())
    assert (artifact.lifecycle_state, artifact.created_at, artifact.created_by) == (
        "published", "2026-12-10T00:00:00+00:00", "recall-lite",
    )
    assert (artifact.query_set_digest, artifact.pipeline_fingerprint) == (
        fit.query_set_digest, fit.pipeline_fingerprint,
    )
    assert artifact.n_answerable == len(artifact.scores["answerable"])
    assert artifact.n_unanswerable == len(artifact.scores["unanswerable"])
    artifact.verify_checksum()
    assert json.loads(cal.artifact_to_json(artifact))["checksum"] == artifact.checksum


# ------------------------------------------------------------------------- PostgreSQL carry


def test_the_postgres_carry_refuses_bounds_outside_the_unit_interval() -> None:
    """Cites red_proofs.toml#postgres-carry-forward-bounds."""
    repository = CalibrationRepository("postgresql://unused.invalid/none", "t", actor="pytest")

    def parent(_generation_id: str, _parent_id: str | None) -> Any:
        raise CalibrationBindingError("the parent was read")

    cast("Any", repository)._carry_parent = parent
    messages = []
    for bounds in ({"max_corpus_delta": 1.5}, {"max_error": -0.1}):
        try:
            repository.carry_forward("gen_new", cast("Any", None), **bounds)
        except CalibrationBindingError as exc:
            messages.append(str(exc))
    assert messages == [
        "max_corpus_delta must be a fraction in [0, 1]",
        "max_error must be a fraction in [0, 1]",
    ]


class _ReadOnly:
    """A connection that records what it executes and opens a transaction that does nothing."""

    def __init__(self, executed: list[str]) -> None:
        self._executed = executed

    def execute(self, sql: str, *_params: Any) -> None:
        self._executed.append(sql)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self._executed.append("transaction")
        yield


def test_the_postgres_carry_refuses_a_missing_query_set() -> None:
    """Cites red_proofs.toml#postgres-carry-forward-missing-query-set."""
    repository = CalibrationRepository("postgresql://unused.invalid/none", "t", actor="pytest")
    executed: list[str] = []
    parent = SimpleNamespace(
        calibration_id="cal_parent", generation_id="gen_old", pipeline_fingerprint="pipe",
        corpus_fingerprint="corpus-old", query_set_digest="digest", carry_forward=None,
    )

    @contextmanager
    def _connect() -> Iterator[_ReadOnly]:
        yield _ReadOnly(executed)

    stub = cast("Any", repository)
    stub._connect = _connect
    stub._carry_parent = lambda _gid, _parent_id: parent
    stub._generation = lambda _conn, _gid: SimpleNamespace(pipeline_fingerprint="pipe", corpus_fingerprint="corpus-new")
    stub._manifest_objects = lambda _conn, gid: [{"uri": "a.md", "sha256": gid}]
    stub._query_set_rows = lambda _conn, digest: executed.append(f"query set {digest}")
    try:
        repository.carry_forward("gen_new", cast("Any", None), max_corpus_delta=1.0)
    except CalibrationBindingError as exc:
        message = str(exc)
    else:
        message = "no error"
    assert message == (
        "the labelled query set digest behind calibration 'cal_parent' is missing, so its "
        "threshold cannot be re-verified"
    )
    assert executed == [
        "transaction", "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY", "query set digest",
    ]


# ------------------------------------------------------------------------- auto recalibrate

_PARENT = SimpleNamespace(
    calibration_id="cal_parent", generation_id="gen_old", threshold=0.5, query_set_digest="digest",
)


_NOT_ASKED = CalibrationError("not asked")


class _Repository:
    """The calls `auto_recalibrate` makes, each recorded; an exception given as an answer is raised."""

    def __init__(
        self, *, carried: Any = _NOT_ASKED, fitted: Any = _NOT_ASKED,
        records: tuple[dict[str, str], ...] = (),
    ) -> None:
        self.carried, self.fitted, self.records = carried, fitted, records
        self.calls: list[tuple[Any, ...]] = []

    def list_records(self, generation_id: str) -> list[dict[str, str]]:
        self.calls.append(("list_records", generation_id))
        return list(self.records)

    def carry_forward(self, generation_id: str, _embedder: Any, *, parent_calibration_id: str,
                      max_corpus_delta: float) -> Any:
        self.calls.append(("carry_forward", generation_id, parent_calibration_id, max_corpus_delta))
        if isinstance(self.carried, Exception):
            raise self.carried
        return self.carried

    def stored_query_set(self, digest: str) -> tuple[list[str], str]:
        self.calls.append(("stored_query_set", digest))
        return ["label"], digest

    def calibrate(self, generation_id: str, labels: list[str], _embedder: Any) -> Any:
        self.calls.append(("calibrate", generation_id, labels))
        if isinstance(self.fitted, Exception):
            raise self.fitted
        return self.fitted

    def publish(self, calibration_id: str) -> Any:
        self.calls.append(("publish", calibration_id))
        return SimpleNamespace(calibration_id=f"{calibration_id}-published", threshold=0.6)


def _auto(monkeypatch: pytest.MonkeyPatch, repository: _Repository, parent: Any = _PARENT, **kwargs: Any) -> Any:
    monkeypatch.setattr(drift, "_published_calibration", lambda _repository: parent)
    return drift.auto_recalibrate(cast("Any", repository), "gen_new", cast("Any", None), **kwargs).to_dict()


def test_auto_without_a_parent_skips_and_names_a_superseded_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#auto-recalibrate-without-parent."""
    none = _Repository(records=({"lifecycle_state": "published", "calibration_id": "cal_live"},))
    assert _auto(monkeypatch, none, None) == {
        "action": "skipped",
        "calibration_id": None,
        "reason": (
            "no certified published calibration to carry forward from; the first calibration on a "
            "corpus is a human decision about what the labelled questions should be"
        ),
        "published": False,
    }
    superseded = _Repository(records=({"lifecycle_state": "superseded", "calibration_id": "cal_gone"},))
    assert _auto(monkeypatch, superseded, None) == {
        "action": "skipped",
        "calibration_id": "cal_gone",
        "reason": (
            "calibration cal_gone was superseded on gen_new itself (a forget changes a generation's "
            "corpus in place), and auto only carries a calibration forward to a new generation; "
            "refit it on your labelled queries: recall calibration calibrate --generation gen_new "
            "--queries <labelled queries.json> --publish"
        ),
        "published": False,
    }
    assert none.calls == [("list_records", "gen_new")] and superseded.calls == none.calls


def test_auto_skips_a_parent_already_on_the_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#auto-recalibrate-already-bound."""
    repository = _Repository()
    bound = SimpleNamespace(
        calibration_id="cal_parent", generation_id="gen_new", threshold=0.5, query_set_digest="digest",
    )
    assert _auto(monkeypatch, repository, bound) == {
        "action": "skipped",
        "calibration_id": "cal_parent",
        "reason": "calibration cal_parent is already bound to gen_new",
        "published": False,
    }
    assert repository.calls == []


def test_auto_carries_without_publishing_when_asked_not_to(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#auto-recalibrate-carry-unpublished."""
    repository = _Repository(carried=SimpleNamespace(certified=True, calibration_id="cal_carried"))
    assert _auto(monkeypatch, repository, publish=False, max_corpus_delta=0.3) == {
        "action": "carried_forward",
        "calibration_id": "cal_carried",
        "reason": (
            "the threshold 0.5000 still holds on this generation's fresh scores, so it was "
            "inherited rather than refitted"
        ),
        "published": False,
    }
    assert repository.calls == [("carry_forward", "gen_new", "cal_parent", 0.3)]


def test_auto_fails_when_neither_path_certifies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#auto-recalibrate-failures."""
    unmade = _Repository(carried=CalibrationError("no parent evidence"), fitted=CalibrationError("no labels"))
    assert _auto(monkeypatch, unmade) == {
        "action": "failed",
        "calibration_id": None,
        "reason": (
            "carry-forward was refused (no parent evidence) and the refit could not be made "
            "either: no labels"
        ),
        "published": False,
    }
    silent = _Repository(carried=CalibrationError(""), fitted=CalibrationError("no labels"))
    assert _auto(monkeypatch, silent)["reason"] == (
        "carry-forward was refused (see log) and the refit could not be made either: no labels"
    )
    uncertified = _Repository(
        carried=SimpleNamespace(certified=False, certification_reason="the cut moved"),
        fitted=SimpleNamespace(certified=False, calibration_id="cal_fit", certification_reason="too few"),
    )
    assert _auto(monkeypatch, uncertified) == {
        "action": "failed",
        "calibration_id": "cal_fit",
        "reason": (
            "a fresh fit on the stored labelled set does not certify either: too few. The corpus "
            "needs labelled questions drawn from what it is now, which is not a decision this "
            "should make unattended."
        ),
        "published": False,
    }
    assert uncertified.calls == [
        ("carry_forward", "gen_new", "cal_parent", drift.DEFAULT_MAX_CORPUS_DELTA),
        ("stored_query_set", "digest"),
        ("calibrate", "gen_new", ["label"]),
    ]


def test_auto_refits_and_reports_the_threshold_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#auto-recalibrate-refit-reason."""
    fitted = SimpleNamespace(certified=True, calibration_id="cal_fit", threshold=0.6)
    published = _Repository(carried=SimpleNamespace(certified=False, certification_reason=""), fitted=fitted)
    assert _auto(monkeypatch, published) == {
        "action": "recalibrated",
        "calibration_id": "cal_fit-published",
        "reason": (
            "carry-forward was refused (threshold no longer held), so the threshold was refitted on "
            "the same labelled evidence and moved from 0.5000 to 0.6000"
        ),
        "published": True,
    }
    assert published.calls[-1] == ("publish", "cal_fit")
    kept = _Repository(carried=CalibrationError("refused"), fitted=fitted)
    assert _auto(monkeypatch, kept, publish=False) == {
        "action": "recalibrated",
        "calibration_id": "cal_fit",
        "reason": (
            "carry-forward was refused (refused), so the threshold was refitted on the same "
            "labelled evidence and moved from 0.5000 to 0.6000"
        ),
        "published": False,
    }
    assert ("publish", "cal_fit") not in kept.calls


# --------------------------------------------------------------------------------- memo writes


def _memo(tmp_path: Path, body: str = "The workshop meets on Monday.\n", **kwargs: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "kind": "note", "author": "agent", "supersedes": None, "request_id": "r1",
        "expected_revision": None, "include_receipt": False,
    }
    arguments.update(kwargs)
    return write_memo(tmp_path / "memos", tmp_path / "ledger.json", body, **arguments)


def _journal(tmp_path: Path, **changes: Any) -> None:
    ledger = load_ledger(tmp_path / "ledger.json")
    ledger["requests"]["r1"].update(changes)
    memo_requests._save(tmp_path / "ledger.json", ledger)


def test_a_malformed_request_id_or_revision_is_refused(tmp_path: Path) -> None:
    """Cites red_proofs.toml#write-memo-malformed-preconditions."""
    refused = "request_id must be a nonempty string of at most 128 characters"
    assert [_memo(tmp_path, request_id=rid) for rid in ("", "  ", "r" * 129)] == [{"refused": refused}] * 3
    assert _memo(tmp_path, expected_revision="ABC") == {
        "refused": "expected_revision must be a lowercase SHA-256 digest",
    }
    assert not (tmp_path / "ledger.json").exists()


def test_a_retry_of_a_journalled_request_that_cannot_complete_is_refused(tmp_path: Path) -> None:
    """Cites red_proofs.toml#write-memo-journalled-retries."""
    assert _memo(tmp_path)["memo_id"] == "note-0001"
    _journal(tmp_path, state="cancelled")
    assert _memo(tmp_path) == {
        "refused": "the request's memo was explicitly forgotten; retry cannot recreate it",
        "conflict": "memo_missing",
    }
    _journal(tmp_path, state="written")
    (tmp_path / "memos" / "note-0001.md").unlink()
    assert _memo(tmp_path) == {
        "refused": "the request's memo was removed; retry cannot recreate it",
        "conflict": "memo_missing",
    }
    _journal(tmp_path, state="prepared")
    assert _memo(tmp_path, validity_error="the memo's validity window is empty") == {
        "refused": "the memo's validity window is empty",
    }
    assert not (tmp_path / "memos" / "note-0001.md").exists()
    _journal(tmp_path, state="unknown")
    try:
        _memo(tmp_path)
    except ValueError as exc:
        message = str(exc)
    else:
        message = "no error"
    assert message == "invalid memo request reservation"


# ------------------------------------------------------------------------------ refresh, setup


def test_a_refresh_with_a_policy_and_no_context_is_refused() -> None:
    """Cites red_proofs.toml#lite-refresh-policy-without-context."""
    try:
        refresh(cast("Any", None), [], cast("Any", None), security_policy=cast("Any", object()))
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
    else:
        message = "no error"
    assert message == "ValueError: security_context is required when security_policy is configured"


def test_setup_refuses_a_refresh_that_did_not_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#lite-setup-failed-refresh."""
    _write_memos(tmp_path / "notes", 6)
    monkeypatch.setattr(
        refresh_module, "refresh",
        lambda *_args, **_kwargs: SimpleNamespace(
            outcome=refresh_module.Outcome.FAILED, reason="the disk is full", indexed_files=0, chunks_written=0,
            skipped=0, calibration="", calibration_reason="", atomic="",
        ),
    )
    model = ContentWordEmbedder()
    try:
        run_lite_setup(
            project_root=tmp_path, memory=tmp_path / "notes", embedder=cast("Any", model),
            embedder_name=model.name, register=False,
        )
    except ValueError as exc:
        message = str(exc)
    else:
        message = "no error"
    assert message == f"indexing {(tmp_path / 'notes').resolve()} failed: the disk is full"


def test_setup_gives_no_ignore_advice_it_does_not_need(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#lite-setup-ignore-advice."""
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    model = ContentWordEmbedder()
    project = tmp_path / "project"
    project.mkdir()
    _write_memos(project / "notes", 6)
    outside = run_lite_setup(
        project_root=project, memory=project / "notes", embedder=cast("Any", model),
        embedder_name=model.name, store_path=tmp_path / "elsewhere" / "memory.db", register=False,
    )
    assert outside.notes == []
    store = project / "data" / "memory.db"
    state = refresh_module.state_path(store.resolve()).relative_to(project.resolve()).as_posix()
    (project / ".gitignore").write_text(f"data/memory.db*\n{state}\n", encoding="utf-8")
    inside = run_lite_setup(
        project_root=project, memory=project / "notes", embedder=cast("Any", model),
        embedder_name=model.name, store_path=store, register=False,
    )
    assert inside.notes == []
    (project / ".gitignore").write_text("data/memory.db*\n", encoding="utf-8")
    again = run_lite_setup(
        project_root=project, memory=project / "notes", embedder=cast("Any", model),
        embedder_name=model.name, store_path=store, register=False,
    )
    assert again.notes == [f"also add `{state}` to .gitignore: it is the store's refresh state"]
