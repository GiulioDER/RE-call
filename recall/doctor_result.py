"""Individual check results shared by doctor and its diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Status = Literal["ok", "warn", "fail", "skip"]

#: Printed beside each status. ASCII, because this runs in whatever terminal the person has, and a
#: box-drawing character that renders as a replacement glyph in a Windows console makes a
#: diagnostic look broken at the exact moment its credibility matters.
MARKERS: dict[Status, str] = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "skip": "----"}


@dataclass(frozen=True)
class Check:
    """One question, its answer, and the command that repairs it.

    `fix` is not optional decoration. A diagnostic that reports a problem it cannot tell you how to
    resolve has moved the work rather than done it, and every `fail` here has been through the
    question "what would I type next?".
    """

    name: str
    status: Status
    detail: str
    fix: str | None = None

    def render(self) -> str:
        line = f"{MARKERS[self.status]}  {self.name:22} {self.detail}"
        if self.fix and self.status in ("fail", "warn"):
            line += f"\n      -> {self.fix}"
        return line

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail, "fix": self.fix}
