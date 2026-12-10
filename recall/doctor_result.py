"""Individual check results shared by doctor and its diagnostics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

Status = Literal["ok", "warn", "fail", "skip"]

#: Printed beside each status. ASCII, because this runs in whatever terminal the person has, and a
#: box-drawing character that renders as a replacement glyph in a Windows console makes a
#: diagnostic look broken at the exact moment its credibility matters.
MARKERS: dict[Status, str] = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "skip": "----"}


def repair_command(
    command: str, *, before: tuple[tuple[str, str], ...] = (), after: tuple[tuple[str, str], ...] = ()
) -> str:
    """Display a portable command when every dynamic argument has a safe literal form."""
    arguments = (*before, *after)
    if all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value) for _, value in arguments):
        return " ".join(("recall", *(part for pair in before for part in pair),
                         command, *(part for pair in after for part in pair)))
    values = ", ".join(f"{flag} set to {value!r}" for flag, value in arguments)
    return f"Run recall {command} with {values}, passing each value as one argument."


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
