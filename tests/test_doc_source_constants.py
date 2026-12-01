"""Numbers that docs/PRODUCTION.md marks as source constants equal the constants they name."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

DOC = Path(__file__).parents[1] / "docs" / "PRODUCTION.md"
MARKER = re.compile(
    r"(?P<number>[0-9][0-9,]*(?:\.[0-9]+)?)"
    r"<!--@ citation-pending: source constant(?:, not a measurement)?[:\s]+"
    r"(?P<name>[A-Z_][A-Z0-9_]*) in (?P<path>[\w/]+\.py) -->"
    r"(?P<unit>\s*MiB)?"
)
QUERY_AWARE_BUDGETS = {"_ANCHOR_TOKENS", "_PROTECTED_TOKENS", "_NEIGHBOUR_TOKENS", "_EVIDENCE_TOKENS"}


def _documented_constants() -> list[tuple[str, str, float, object]]:
    found = []
    for match in MARKER.finditer(DOC.read_text(encoding="utf-8")):
        module = importlib.import_module(match["path"].removesuffix(".py").replace("/", "."))
        value = getattr(module, match["name"])
        number = float(match["number"].replace(",", ""))
        if match["unit"]:
            number *= 1024 * 1024
        found.append((match["name"], match["path"], number, value))
    return found


def test_documented_source_constants_equal_the_code() -> None:
    """CODE-005: each marked number in PRODUCTION.md is the value of the constant it names."""
    found = _documented_constants()
    assert QUERY_AWARE_BUDGETS <= {name for name, *_ in found}
    for name, path, number, value in found:
        assert isinstance(value, (int, float)), f"{name} in {path} is not a number"
        assert number == value, f"PRODUCTION.md says {number:g} for {name} in {path}, code has {value}"
