"""The lite store's adapter at the calibration admin seam (`recall.calibration_admin`).

A lite store keeps every calibration it fitted as a row of its own file and serves only the newest,
so its admin differs from PostgreSQL's where `recall.calibration_admin` says: `show` prints the
artifact, `export` ships the artifact alone, and a stored row that does not verify is reported in
`problems` rather than failing the listing.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recall.calibration_admin import CalibrationAdminRefused, CalibrationExport, CalibrationListing
from recall.calibration_v2 import CalibrationArtifactV2, CalibrationNotFound, write_calibration_bundle
from recall.db_constants import DEFAULT_TABLE
from recall.lite.calibration import ARTIFACT_READ_ERRORS, artifact_from_json, status_report

if TYPE_CHECKING:
    from recall.lite import LiteStore
    from recall.runtime_route import RuntimeRoute

#: Printed beside a lite export, which no `recall calibration import` accepts.
EXPORT_NOTE = (
    "the artifact alone: a lite store keeps no labelled query set, so no "
    "`recall calibration import` accepts this bundle"
)


class LiteCalibrationAdmin:
    """`recall.calibration_admin.CalibrationAdmin` over an open `LiteStore`."""

    def __init__(self, store: LiteStore) -> None:
        self._store = store

    def list_records(self) -> CalibrationListing:
        """Every calibration that verifies, with `CalibrationRepository.list_records`' keys."""
        problems: list[str] = []
        artifacts, served_verifies = _stored_artifacts(self._store, problems)
        states = _lifecycle_states(artifacts, served_verifies)
        records: list[dict[str, Any]] = []
        for artifact in artifacts:
            carry = artifact.carry_forward if isinstance(artifact.carry_forward, Mapping) else None
            records.append(
                {
                    "calibration_id": artifact.calibration_id,
                    "generation_id": artifact.generation_id,
                    "lifecycle_state": states[artifact.calibration_id],
                    "certified": bool(artifact.certified),
                    "pipeline_fingerprint": artifact.pipeline_fingerprint,
                    "corpus_fingerprint": artifact.corpus_fingerprint,
                    "query_set_digest": artifact.query_set_digest,
                    "created_at": artifact.created_at,
                    "threshold_was_measured_here": carry is None,
                    "carried_forward_from": carry.get("parent_calibration_id") if carry else None,
                    "corpus_delta": carry.get("corpus_delta") if carry else None,
                }
            )
        return CalibrationListing(records, problems)

    def show_record(self, calibration_id: str) -> dict[str, Any]:
        """The stored artifact, with its state now.

        PostgreSQL prints its `recall_calibrations` row; a lite store has no such table, so this is the
        artifact itself (the same facts, in the artifact's own field names).
        """
        artifact, state = _one_artifact(self._store, calibration_id)
        return {**artifact.to_dict(), "lifecycle_state": state}

    def export(self, calibration_id: str, path: str | Path) -> CalibrationExport:
        """The artifact alone, flagged as such.

        A PostgreSQL bundle carries the labelled query set. A lite store keeps the questions it
        generates as evidence for `carry_forward` (a fit made before that table existed has none, and a
        forget, or a re-index that drops a source, deletes them with it), and its export still ships
        the artifact only, flagged `artifact_only`, rather than a `query_set`. The artifact carries its state now, as
        PostgreSQL's export does: a replaced calibration exports `superseded`, not the `published` it
        was saved with (the state is outside the artifact's checksum).
        """
        artifact, state = _one_artifact(self._store, calibration_id)
        target = write_calibration_bundle(
            {"artifact": {**artifact.to_dict(), "lifecycle_state": state}, "artifact_only": True}, path
        )
        return CalibrationExport(target, EXPORT_NOTE)

    def status(self) -> dict[str, object]:
        return status_report(self._store)


class _AbsentLiteCalibrations:
    """A lite DSN whose file does not exist: nothing calibrated yet, as an empty PostgreSQL table reads.

    Reading must not create the file, so no store is opened.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def list_records(self) -> CalibrationListing:
        return CalibrationListing([])

    def show_record(self, calibration_id: str) -> dict[str, Any]:
        raise self._missing(calibration_id)

    def export(self, calibration_id: str, path: str | Path) -> CalibrationExport:
        raise self._missing(calibration_id)

    def status(self) -> dict[str, object]:
        raise CalibrationNotFound(f"{self._path} does not exist")

    def _missing(self, calibration_id: str) -> CalibrationNotFound:
        return CalibrationNotFound(f"calibration {calibration_id} not found: {self._path} does not exist")


@contextmanager
def open_lite_calibration_admin(
    dsn: str, tenant: str, *, table: str | None, route: RuntimeRoute | None = None
) -> Iterator[LiteCalibrationAdmin | _AbsentLiteCalibrations]:
    """The lite adapter for `dsn`, read without writing; see `recall.calibration_admin.open_calibration_admin`."""
    from recall.backends import lite_route_refusal, open_legacy_store
    from recall.lite import lite_dsn_path
    from recall.runtime_route import resolve_runtime_route

    if (refusal := lite_route_refusal(dsn, route or resolve_runtime_route())) is not None:
        raise CalibrationAdminRefused(refusal)
    path = lite_dsn_path(dsn)
    if not path.exists():
        yield _AbsentLiteCalibrations(path)
        return
    # The width and tenant the file records, read without writing: opening a store at a guessed
    # width stamped a file that is not a lite store with one, and broke every later `recall index`.
    meta = _lite_meta(path)
    if meta is None or "dim" not in meta:
        raise CalibrationAdminRefused(
            f"{path} is not a lite store (it has no RE-call meta table); nothing was read or written"
        )
    if meta.get("tenant") != tenant:
        raise CalibrationAdminRefused(
            f"{path} holds tenant {meta.get('tenant')!r}, not {tenant!r}; pass --tenant {meta.get('tenant')} to read it"
        )
    with open_legacy_store(
        dsn, dim=int(meta["dim"]), table=DEFAULT_TABLE if table is None else table, tenant=tenant
    ) as opened:
        yield LiteCalibrationAdmin(cast("LiteStore", opened))


def _lite_meta(path: Path) -> dict[str, str] | None:
    """A lite file's `meta` table, read over a read-only connection; None when it has none."""
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        return {str(key): str(value) for key, value in conn.execute("SELECT key, value FROM meta").fetchall()}
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _stored_artifacts(
    store: LiteStore, problems: list[str] | None = None
) -> tuple[list[CalibrationArtifactV2], bool]:
    """Every stored calibration that verifies, in the order the store serves them, and whether the
    row the store serves is among them.

    The order is `LiteStore.calibration_rows`', so the first calibration listed is the one search
    uses, even when two share a `created_at`. A row that does not parse or verify is left out and
    described in `problems`, so one bad old row cannot hide the others. When the bad row is the one
    the store serves, search refuses until the store is recalibrated, and the caller must not
    report any other calibration as in force.
    """
    rows = store.calibration_rows()
    served_rowid = rows[0][0] if rows else None
    served_verifies = True
    artifacts: list[CalibrationArtifactV2] = []
    for rowid, payload in rows:
        try:
            artifacts.append(artifact_from_json(str(payload)))
        except ARTIFACT_READ_ERRORS as exc:
            if rowid == served_rowid:
                served_verifies = False
            if problems is not None:
                what = "the calibration this store serves" if rowid == served_rowid else "an older calibration"
                problems.append(
                    f"calibration row {rowid} ({what}) does not verify and was skipped: {type(exc).__name__}: {exc}"
                    + ("; searches refuse until the store is recalibrated (recall index)" if rowid == served_rowid else "")
                )
    return artifacts, served_verifies


def _one_artifact(store: LiteStore, calibration_id: str) -> tuple[CalibrationArtifactV2, str]:
    """The stored calibration `calibration_id` and its state now, without parsing the others.

    It is in force when it is the row the store serves; a `published` one that is not has been
    replaced, so it reads `superseded`, as in the listing.
    """
    served = store.calibration_rows(limit=1)
    for rowid, payload in store.calibration_rows(calibration_id=calibration_id):
        try:
            artifact = artifact_from_json(payload)
        except ARTIFACT_READ_ERRORS:
            continue
        if artifact.calibration_id != calibration_id:
            continue
        in_force = bool(served) and served[0][0] == rowid
        state = artifact.lifecycle_state
        return artifact, "superseded" if state == "published" and not in_force else state
    problems: list[str] = []
    _stored_artifacts(store, problems)  # only to say which rows did not verify
    raise _not_found(calibration_id, problems)


def _lifecycle_states(artifacts: Sequence[CalibrationArtifactV2], served_verifies: bool = True) -> dict[str, str]:
    """The state each calibration is in now: a lite store serves only its newest one.

    The stored artifact says `published` for every certified calibration a lite store saved (and
    `rejected` for one that did not certify), because it was in force when it was saved. A later
    one replaced it, so it is reported `superseded`, which is what PostgreSQL's
    `recall_calibrations.lifecycle_state` says of a replaced calibration. When the row the store
    serves does not verify, none of these is in force, so none is reported `published`.
    """
    states: dict[str, str] = {}
    for index, artifact in enumerate(artifacts):
        state = artifact.lifecycle_state
        replaced = index > 0 or not served_verifies
        states[artifact.calibration_id] = "superseded" if replaced and state == "published" else state
    return states


def _not_found(calibration_id: str, problems: Sequence[str]) -> Exception:
    """`CalibrationNotFound`, saying when stored rows that do not verify may hold the id."""
    if not problems:
        return CalibrationNotFound(calibration_id)
    return CalibrationNotFound(
        f"calibration {calibration_id} is not among the calibrations that verify; "
        f"{len(problems)} stored row(s) do not verify: " + "; ".join(problems)
    )
