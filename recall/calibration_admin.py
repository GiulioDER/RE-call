"""Calibration admin on either store behind one seam: list, show, export and status.

`open_calibration_admin` selects an adapter from a DSN for the CLI. `calibration_admin_for`
wraps an open store for the MCP server. `PostgresCalibrationAdmin` and
`recall.lite.calibration_admin.LiteCalibrationAdmin` satisfy `CalibrationAdmin`.

Where the adapters differ they differ on purpose (`docs/CALIBRATION.md`, "Inspect and transfer"):
PostgreSQL shows its `recall_calibrations` row and exports the labelled query set with the
artifact; a lite store shows the artifact, exports it alone with a `note` saying so, and lists a
stored row that does not verify in `problems` instead of failing the listing.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from recall.calibration_v2 import CalibrationError
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationRepository
    from recall.lite import LiteStore
    from recall.runtime_route import RuntimeRoute
    from recall.store import PgVectorStore

_log = get_logger("calibration_admin")


class CalibrationAdminRefused(CalibrationError):
    """The store selection was refused before reading any calibration records."""


@dataclass(frozen=True)
class CalibrationListing:
    """Every calibration of the tenant, newest first, with `CalibrationRepository.list_records`' keys."""

    records: list[dict[str, Any]]
    #: Stored rows that do not verify and were left out, one sentence each.
    problems: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CalibrationExport:
    path: Path
    #: What an operator must know about this bundle when it is not a full one.
    note: str | None = None


class CalibrationAdmin(Protocol):
    def list_records(self) -> CalibrationListing: ...

    def show_record(self, calibration_id: str) -> dict[str, Any]: ...

    def export(self, calibration_id: str, path: str | Path) -> CalibrationExport: ...

    def status(self) -> dict[str, object]:
        """The calibration bound to what the tenant serves now, as `recall_calibration_status` reports it."""
        ...


class PostgresCalibrationAdmin:
    """`CalibrationAdmin` over a tenant's `recall_calibrations` rows."""

    def __init__(self, dsn: str, tenant: str, *, actor: str = "recall-cli") -> None:
        from recall import calibration_v2

        self._dsn, self._tenant, self._actor = dsn, tenant, actor
        self._repository = calibration_v2.CalibrationRepository(dsn, tenant, actor=actor)

    def list_records(self) -> CalibrationListing:
        return CalibrationListing(self._repository.list_records())

    def show_record(self, calibration_id: str) -> dict[str, Any]:
        return self._repository.show_record(calibration_id)

    def export(self, calibration_id: str, path: str | Path) -> CalibrationExport:
        return CalibrationExport(self._repository.export_bundle(calibration_id, path))

    def status(self) -> dict[str, object]:
        from recall.generation_repository import GenerationRepository
        from recall.generation_types import NoActiveGeneration

        repository = self._repository
        manager = GenerationRepository(self._dsn, self._tenant, actor=self._actor)
        try:
            generation_id = manager.active_generation_id()
        except NoActiveGeneration:
            return {
                "tenant": self._tenant,
                "status": "missing",
                "message": "No active generation exists for this tenant.",
            }
        # Only the active generation's rows: the tenant's full history grows with every fit.
        records = repository.list_records(generation_id)
        resolution = manager.calibration_status_for(generation_id)
        matching = [item for item in records if item.get("lifecycle_state") == "published"] or records
        record = repository.show_record(str(matching[0]["calibration_id"])) if matching else {}
        message = str(record.get("certification_reason", ""))
        coverage: dict[str, object] = {}
        if record:
            from recall.calibration_near_miss import coverage_summary

            # The same report, key and message as lite status (`recall.lite.calibration.status_report`);
            # a calibration measured at no fit (a carried one) reads as unavailable and provisional.
            report, summary = coverage_summary(repository.near_miss_coverage, str(record["calibration_id"]))
            coverage = {"near_miss_coverage": report}
            message += "; " + summary
        return {
            "tenant": self._tenant,
            "generation_id": generation_id,
            "status": resolution,
            "message": message,
            **record,
            **coverage,
            **(_near_miss_status(repository, str(record["calibration_id"])) if record else {}),
        }


def _near_miss_status(repository: CalibrationRepository, calibration_id: str) -> dict[str, object]:
    """The calibration's near-miss certificate, reported beside it. Read only, fail-open.

    `resolution` above is computed before this runs and nothing here can change it: the
    certificate is a report about the threshold, never a gate on it (`recall.near_miss_certificate`).
    """
    from recall.calibration_near_miss_certificate import CERTIFICATE_POPULATION, describe

    try:
        report = repository.near_miss_report(calibration_id)
        summary = describe(report)
    except Exception as exc:  # BROAD-CATCH: fail-open, an optional report never fails status
        _log.warning("Near-miss certificate unavailable (%s)", type(exc).__name__)
        report = None
        summary = "near-miss certificate unavailable; provisional for in-vocabulary near-misses"
    return {
        "certificate_population": CERTIFICATE_POPULATION,
        "near_miss_certificate": report,
        "near_miss_certificate_summary": summary,
    }


def calibration_admin_for(store: PgVectorStore | LiteStore, *, actor: str) -> CalibrationAdmin:
    """The adapter for a store that is already open: the one place that asks which store it is."""
    from recall.lite import LiteStore

    if isinstance(store, LiteStore):
        from recall.lite.calibration_admin import LiteCalibrationAdmin

        return LiteCalibrationAdmin(store)
    return PostgresCalibrationAdmin(store._dsn, store.tenant, actor=actor)


@contextmanager
def open_calibration_admin(
    dsn: str, tenant: str, *, table: str | None, route: RuntimeRoute | None = None
) -> Iterator[CalibrationAdmin]:
    """Open the calibration adapter selected by `dsn`.

    Lite honours `table` and refuses the generation `route`. The metadata probe is read-only,
    and opening an existing store can initialize its SQLite schema. A missing Lite file lists
    nothing and stays absent. PostgreSQL keeps calibrations per tenant and refuses a non-default
    `table` (#1421).
    """
    from recall.lite import is_lite_dsn

    if is_lite_dsn(dsn):
        from recall.lite.calibration_admin import open_lite_calibration_admin

        with open_lite_calibration_admin(dsn, tenant, table=table, route=route) as admin:
            yield admin
        return
    from recall.runtime_route import generations_table_refusal

    if (refusal := generations_table_refusal(table, "recall calibration")) is not None:
        raise CalibrationAdminRefused(refusal)
    yield PostgresCalibrationAdmin(dsn, tenant)
