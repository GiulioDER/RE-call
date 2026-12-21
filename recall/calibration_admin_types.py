"""Records and interface shared by the PostgreSQL and Lite calibration adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from recall.calibration_v2_artifact import CalibrationError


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
