"""The MCP side of agent use reports: what memory did for one task, in the agent's own words.

`recall_report_use` appends one `use_report` row to the tenant's audit ledger
(`recall_audit_events`), the same append-only table the decision ledger writes each search to, so
a reader sees what was retrieved and what the agent said about it side by side. It changes no
memo, no verdict and no ranking: a report is testimony, counted on the dashboard's Control page
and labelled there as agent-reported.

Every memory named must exist in the tenant's served generation. A report about a source the
corpus does not hold is refused rather than stored, so a mistyped or invented name cannot inflate
a memory's counts. Reports accept an exact stored source or an unambiguous bare filename.
The MCP tool also accepts names shown by search, including qualified display paths and assistant
memo IDs, when they resolve to a unique eligible served source.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from recall.errors import RecallError
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import Chunk

#: The `event_type` of a report in `recall_audit_events`; the dashboard reads it by this name.
USE_REPORT_EVENT = "use_report"
#: What the memory did for the task, as the agent judges it.
EFFECTS = ("helped", "no_difference", "misled")
MAX_SOURCES = 20
#: Context for a reader, not evidence; bounded so a report cannot store arbitrary text.
MAX_TASK_CHARS = 2000
MAX_NOTE_CHARS = 1000
MAX_QUERY_CHARS = 1000
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def _context(text: str | None, limit: int) -> str:
    """Bound report context and replace code points PostgreSQL JSONB cannot store."""
    return _UNSTORABLE.sub("\ufffd", (text or "").strip())[:limit]


class UseReportRefused(ValueError, RecallError):
    """The report was not recorded; the message says what to change."""


def _basename(source: str) -> str:
    return source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def resolve_sources(
    names: Sequence[str], known: set[str], field: str, aliases: Mapping[str, str] | None = None,
) -> list[str]:
    """Each name's stored source. `aliases` maps a name the caller's view showed (the assistant
    surface's memo id) to its source; a refusal still names what the caller wrote, so a source
    the caller may not read is as absent as one that does not exist."""
    aliases = aliases or {}
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise UseReportRefused(f"{field} must be a list of source names")
    if len(names) > MAX_SOURCES:
        raise UseReportRefused(f"{field} names {len(names)} memories; report at most {MAX_SOURCES}")
    by_name: dict[str, list[str]] = {}
    for source in known:
        by_name.setdefault(_basename(source), []).append(source)
    resolved: list[str] = []
    for raw in names:
        name = str(raw).strip()
        if not name:
            raise UseReportRefused(f"{field} contains an empty name")
        target = aliases.get(name, name)
        if target in known:
            source = target
        else:
            # A filename alias must be bare; an unknown path is a different source.
            matches = by_name.get(target, []) if target == _basename(target) else []
            if not matches:
                raise UseReportRefused(f"{name!r} in {field} is not a memory in this corpus; name it as search returned it")
            if len(matches) > 1:
                raise UseReportRefused(f"{name!r} in {field} matches {len(matches)} memories; give the full source")
            source = matches[0]
        if source not in resolved:
            resolved.append(source)
    return resolved


def _authorized_report_chunks(
    store: Any,
    wanted: set[str],
    basenames: set[str],
    policy: SourceSecurityPolicy,
    context: AccessContext,
    *,
    include_text: bool,
) -> Iterator[Chunk]:
    if store.tenant != context.tenant:
        raise PermissionError("access context tenant does not match the serving store")
    scope = policy.scope_for(context)
    if not wanted or not scope.source_prefixes:
        return
    snapshot = getattr(store, "snapshot", None)
    with snapshot() if callable(snapshot) else nullcontext():
        scoped_reader = getattr(store, "iter_scoped_chunks", None)
        chunks = (
            scoped_reader(scope, sources=sorted(wanted), basenames=sorted(basenames), include_text=include_text)
            if callable(scoped_reader) else store.iter_chunks()
        )
        for chunk in chunks:
            if chunk.source not in wanted and _basename(chunk.source) not in basenames:
                continue
            file = chunk.metadata.get("file")
            if not scope.matches_source_policy(
                file if isinstance(file, str) and file else chunk.source,
                chunk.metadata.get("security_policy_digest"),
            ):
                continue
            yield chunk


def authorized_report_rows(
    store: Any,
    names: Sequence[str],
    policy: SourceSecurityPolicy,
    context: AccessContext,
    *,
    include_text: bool,
    exact: bool = False,
) -> dict[str, list[Chunk]]:
    if len(names) > 2 * MAX_SOURCES:
        raise UseReportRefused("too many report sources")
    wanted = {name.strip() for name in names}
    basenames = {name for name in wanted if not exact and name == _basename(name)}
    result: dict[str, list[Chunk]] = {}
    for chunk in _authorized_report_chunks(store, wanted, basenames, policy, context, include_text=include_text):
        matches = result.setdefault(chunk.source, [])
        if include_text:
            matches.append(chunk)
    return result


def authorized_report_aliases(
    store: Any,
    candidates: Mapping[str, Sequence[str]],
    policy: SourceSecurityPolicy,
    context: AccessContext,
) -> dict[str, str]:
    """Count only associations made by eligible rows, including the row that supplied a file alias."""
    candidates_by_name = {name: set(sources) for name, sources in candidates.items()}
    wanted = {source for sources in candidates_by_name.values() for source in sources}
    eligible: dict[str, set[str]] = {}
    for chunk in _authorized_report_chunks(store, wanted, set(), policy, context, include_text=False):
        for name in (chunk.source, chunk.metadata.get("file")):
            if isinstance(name, str) and name in candidates_by_name and chunk.source in candidates_by_name[name]:
                eligible.setdefault(name, set()).add(chunk.source)
    return {name: next(iter(sources)) for name, sources in eligible.items() if len(sources) == 1}


def _authorized_report_sources(
    store: Any,
    names: tuple[str, ...],
    policy: SourceSecurityPolicy,
    context: AccessContext,
    aliases: Mapping[str, str],
) -> tuple[set[str], dict[str, str]]:
    """Retain readable original names when an alias target is unavailable."""
    named = tuple(aliases.get(str(name).strip(), name) for name in names)
    known = set(authorized_report_rows(store, names, policy, context, include_text=False))
    if named != names:
        known.update(authorized_report_rows(store, named, policy, context, include_text=False))
    return known, {name: source for name, source in aliases.items() if source in known}


def report_use(
    store: Any,
    *,
    task: str,
    effect: str,
    used: Sequence[str] = (),
    wrong: Sequence[str] = (),
    task_succeeded: bool | None = None,
    query: str | None = None,
    note: str | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    aliases: Mapping[str, str] | None = None,
    before_write: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Record one report, or raise `UseReportRefused` with the reason. `aliases` as in `resolve_sources`."""
    aliases = aliases or {}
    task = _context(task, MAX_TASK_CHARS)
    if not task:
        raise UseReportRefused("task is required: say in a sentence what you were doing")
    if effect not in EFFECTS:
        raise UseReportRefused(f"effect must be one of {', '.join(EFFECTS)}")
    if security_policy is None:
        known = set(store.source_content_hashes()) if used or wrong else set()
    elif access_context is None:
        raise UseReportRefused("source policy requires an access context")
    else:
        known, aliases = _authorized_report_sources(store, (*used, *wrong), security_policy, access_context, aliases)
    used_sources = resolve_sources(used, known, "used", aliases)
    wrong_sources = resolve_sources(wrong, known, "wrong", aliases)
    both = sorted(set(used_sources) & set(wrong_sources))
    if both:
        raise UseReportRefused(f"{both[0]!r} is listed as both used and wrong; pick one")
    if effect == "helped" and not used_sources:
        raise UseReportRefused("effect 'helped' needs at least one memory in used: which one helped?")
    if effect == "misled" and not wrong_sources:
        raise UseReportRefused("effect 'misled' needs at least one memory in wrong: which one misled?")
    payload = {
        "task": task[:MAX_TASK_CHARS],
        "effect": effect,
        "used": used_sources,
        "wrong": wrong_sources,
        "task_succeeded": task_succeeded if isinstance(task_succeeded, bool) else None,
        "query": _context(query, MAX_QUERY_CHARS) or None,
        "note": _context(note, MAX_NOTE_CHARS) or None,
    }
    if before_write is not None:
        before_write()
    event_id = store.append_audit_event(USE_REPORT_EVENT, payload, actor="agent-report")
    return {
        "recorded": True,
        "event_id": event_id,
        "effect": effect,
        "used": used_sources,
        "wrong": wrong_sources,
        "message": "Recorded. It changes no memory and no search result.",
    }
