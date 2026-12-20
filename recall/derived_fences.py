"""Locate machine-owned fences without parsing the derived data they delimit."""
from __future__ import annotations

from dataclasses import dataclass


#: Alone on a line. `.strip()` is used for the comparison, so an indented fence still counts —
#: the read path errs toward stripping MORE, never less.
OPEN_FENCE = "<!-- recall:derived v1 -->"
CLOSE_FENCE = "<!-- /recall:derived -->"
LEGACY_OPEN_FENCE = "<!-- recall:derived -->"


@dataclass(frozen=True)
class DerivedSplit:
    """A body cut into the part humans wrote and the part the machine owns."""

    human: str
    block_text: str
    fence_start: int | None


def _first_fence_offset(body: str) -> int | None:
    cursor = 0
    for line in body.splitlines(keepends=True):
        if line.strip() in (OPEN_FENCE, LEGACY_OPEN_FENCE):
            return cursor
        cursor += len(line)
    return None


def has_legacy_derived_block(body: str) -> bool:
    """Whether an existing rewrite block needs its evidence re-derived once."""
    return LEGACY_OPEN_FENCE in body and any(
        line.strip() == LEGACY_OPEN_FENCE for line in body.splitlines()
    )


def split_derived_block(body: str) -> DerivedSplit:
    """Cut a body at its first derived-block fence. Total: never raises, on any input.

    `.human` is ALWAYS a prefix of `body` — block or not, well-formed or not — because the rule
    is one rule: strip from the first open fence to EOF. Two blocks, an unclosed fence, a human's
    prose appended after the close fence: all the same. A rejoin around each block would preserve
    that appended prose but would stop `.human` being a prefix, and then the offset invariance
    holds only on well-formed files. A qualified guarantee is one that stops being checked.

    The cost is real and is reported, not hidden: prose after a close fence is excluded from
    retrieval, and `derived-block-not-last` names the byte count it costs.

    **The `rstrip()` is on BOTH branches, and the no-fence branch is the load-bearing one.**
    Pre-write a body ends ``"...adopted.\\n"``. Post-write the block sits after one blank line, so
    ``body[:fence_start]`` ends ``"...adopted.\\n\\n"``. Both rstrip to ``"...adopted."``. Strip
    only when a fence is present and the two differ, the extraction cache key changes on the
    first write, and the fixed point fails on iteration one — indistinguishable, from the outside,
    from model nondeterminism. ``s[:n].rstrip()`` is still a prefix of ``s``, so this costs
    nothing.
    """
    start = _first_fence_offset(body)
    if start is None:
        return DerivedSplit(body.rstrip(), "", None)
    return DerivedSplit(body[:start].rstrip(), body[start:], start)
