"""Turn RE-call's compact `recall_search` answer into the block Hermes injects before a turn.

Four outcomes, and the model must be able to tell them apart:

- citable hits: the ones RE-call says a present-state answer may cite (`evidence.citable`);
- retired hits: superseded or expired memories the server returned, flagged so the model does not
  state them as current;
- upcoming hits: memories whose period has not started, sent unless the server runs with
  RECALL_UPCOMING_EVIDENCE=off (`upcoming.candidates`);
- abstention: nothing cleared RE-call's calibrated threshold for this message.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HEADER = "## RE-call memory"
RETIRED_VERDICTS = frozenset({"superseded", "expired"})
MAX_HIT_CHARS = 600

ABSTAIN_LINE = (
    "RE-call abstained: nothing in memory passed its calibrated trust check for this message. "
    "Do not answer questions about the present from memory."
)
CITABLE_LEAD = (
    "These memories passed RE-call's calibrated trust check for this message. "
    "Name the memo id when you rely on one."
)
RETIRED_LEAD = "Retired memories (superseded or expired): do not state these as current."
UPCOMING_LEAD = (
    "Upcoming memories (their period has not started): use one only for a date inside its period, "
    "never for the present or another date."
)


@dataclass(frozen=True)
class Rendered:
    """The injected text and how many citable memories it holds (for Hermes's indicator)."""

    text: str
    citable: int


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split())


def _clip(text: str) -> str:
    flat = _one_line(text)
    return flat if len(flat) <= MAX_HIT_CHARS else flat[: MAX_HIT_CHARS - 3] + "..."


def _validity(hit: Mapping[str, Any]) -> str:
    parts = []
    if hit.get("valid_from"):
        parts.append(f"valid from {hit['valid_from']}")
    if hit.get("valid_until"):
        parts.append(f"valid until {hit['valid_until']}")
    return f" ({', '.join(parts)})" if parts else ""


def _scope_lines(hit: Mapping[str, Any]) -> list[str]:
    """The author's statement of where the memory applies, whole: half of one can say the opposite."""
    scope = hit.get("rule_scope")
    stated = _one_line(scope) if isinstance(scope, str) else ""
    return [f"  Scope: {stated}"] if stated else []


def _citable_ids(answer: Mapping[str, Any]) -> set[str] | None:
    evidence = answer.get("evidence")
    if not isinstance(evidence, Mapping):
        return None  # a server run with RECALL_SEARCH_EVIDENCE=off sends none
    return {str(c) for c in evidence.get("citable") or []}


def _upcoming_ids(answer: Mapping[str, Any]) -> set[str]:
    upcoming = answer.get("upcoming")
    return {str(c) for c in upcoming.get("candidates") or []} if isinstance(upcoming, Mapping) else set()


def render_search(answer: Mapping[str, Any]) -> Rendered:
    """The prefetch block for one compact `recall_search` answer."""
    hits = [h for h in answer.get("hits") or [] if isinstance(h, Mapping)]
    citable_ids = _citable_ids(answer)
    upcoming_ids = _upcoming_ids(answer)
    abstained = bool(answer.get("abstained"))

    citable: list[Mapping[str, Any]] = []
    retired: list[Mapping[str, Any]] = []
    upcoming: list[Mapping[str, Any]] = []
    for hit in hits:
        verdict = str(hit.get("verdict") or "")
        if verdict in RETIRED_VERDICTS:
            retired.append(hit)
        elif verdict == "not_yet_valid" and str(hit.get("chunk_id")) in upcoming_ids:
            upcoming.append(hit)
        elif not abstained and verdict == "ok" and (
            citable_ids is None or str(hit.get("chunk_id")) in citable_ids
        ):
            citable.append(hit)

    lines = [HEADER]
    if citable:
        lines.append(CITABLE_LEAD)
        for h in citable:
            lines.append(f"- [ok] memo {_one_line(str(h.get('memo_id')))}{_validity(h)}: {_clip(h.get('text', ''))}")
            lines += _scope_lines(h)
    else:
        lines.append(ABSTAIN_LINE)
    if retired:
        lines.append(RETIRED_LEAD)
        for h in retired:
            replaced = f", replaced by {_one_line(h['superseded_by'])}" if h.get("superseded_by") else ""
            lines.append(
                f"- [{h.get('verdict')}{replaced}] memo {_one_line(str(h.get('memo_id')))}{_validity(h)}: "
                f"{_clip(h.get('text', ''))}"
            )
            lines += _scope_lines(h)
    if upcoming:
        lines.append(UPCOMING_LEAD)
        for h in upcoming:
            lines.append(
                f"- [not_yet_valid] memo {_one_line(str(h.get('memo_id')))}{_validity(h)}: "
                f"{_clip(h.get('text', ''))}"
            )
            lines += _scope_lines(h)
    return Rendered(text="\n".join(lines), citable=len(citable))


def render_unavailable(reason: str) -> Rendered:
    """One line when the server refused the search (for example, a store not yet calibrated)."""
    return Rendered(text=f"{HEADER}\nRE-call memory could not answer this turn: {_clip(reason)}", citable=0)
