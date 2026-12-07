"""The response value every dashboard page returns, and the escape every page writes through.

Split out of `recall.dashboard.server` as a pure move, so the page mixins can import them without
importing the server.
"""

from __future__ import annotations

import html
from dataclasses import dataclass


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: tuple[tuple[str, str], ...] = ()


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)
