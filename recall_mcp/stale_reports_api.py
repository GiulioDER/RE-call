"""The MCP side of agent stale reports: record one report, change nothing else.

`recall_report_stale` records a report in up to two places, and never writes a memo, never
declares `supersedes:`, and never changes what search returns; a person accepts or rejects the
report later (`recall rewrite`, or the dashboard). That keeps the rule
`tests/test_mcp_rewrite_plan.py` states for this package, that the MCP client, being the model,
cannot be the one who edits a document.

* **The sidecar queue** (`recall.stale_reports`, `<RECALL_INDEX_ROOT>/.recall/reports.sqlite3`),
  when both memos are files under `RECALL_INDEX_ROOT` (default: the server's working directory),
  and only on an unauthenticated (stdio or lite) server: an authenticated server shares that root
  across tenants, so it passes `sidecar=False` and uses the ledger alone.
  The quotes are checked against those files. This is the local-only path, and it works with no
  database.
* **The tenant's audit ledger**, as one `stale_report` row in `recall_audit_events`, when the
  store is database-backed and both memos are in its served generation. The quotes are checked
  against the text search served where the store can show it. This is the row a dashboard on
  another machine reads over its read-only connection, which the sidecar cannot reach when the
  server runs on a remote host.

The row keeps each quote's fingerprint (`recall.stale_reports.quote_fingerprint`), never the
quote: `forget` does not reach the audit ledger, so memo text written there would outlive the
memo's erasure. Its event id is derived from the tenant's claim and the day, so an agent repeating
a report adds nothing until the next day. The row is testimony, like `recall_report_use`'s: the
dashboard maps its names to the memo files it has and recovers both quotes from those files before
a person sees the claim.

When both memos are files under the root, the sidecar decides: its refusal is final, because it
includes the claims a person already rejected or reviewed and the queue's bound. Otherwise the
report is refused when the ledger refuses it or the store has none. Once the sidecar holds a
report, a ledger that cannot take it is reported in the result (`audit_ledger`) rather than
failing a report that was recorded.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recall.rewrite import claim_key
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import Chunk
from recall.stale_reports import (
    MAX_QUOTE_CHARS,
    MIN_QUOTE_CHARS,
    STALE_REPORT_EVENT,
    StaleReport,
    StaleReportQueue,
    StaleReportRefused,
    default_queue_path,
    grounded,
    quote_fingerprint,
    resolve_memo,
)
from recall_mcp.use_reports_api import UseReportRefused, _authorized_report_sources, authorized_report_rows, resolve_sources

logger = logging.getLogger(__name__)

#: Task text is context for the reviewer, not evidence; it is bounded so a report cannot become a
#: channel for storing arbitrary amounts of text in the sidecar or the ledger.
MAX_TASK_CHARS = 2000
#: What jsonb refuses to store (NUL, lone surrogates), as `recall.decision_ledger` replaces them.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def _database_backed(store: Any) -> bool:
    return callable(getattr(store, "append_audit_event", None)) and callable(getattr(store, "source_content_hashes", None))


def served_text(store: Any, source: str) -> str | None:
    """The text search serves for one source, or None when this store cannot say."""
    reader = getattr(store, "source_chunk_texts", None)
    try:
        if callable(reader):
            texts = list(reader(source))
        else:
            texts = [chunk.text for chunk in store.chunks_for_source(source)]
    except (NotImplementedError, AttributeError):
        return None
    return "\n".join(texts)


def _record_served(
    store: Any,
    *,
    stale_source: str,
    replacing_source: str,
    stale_quote: str,
    current_quote: str,
    client: str,
    task: str | None,
    checked_locally: bool,
    day: str,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    aliases: Mapping[str, str] | None = None,
    before_write: Callable[[], None] | None = None,
) -> tuple[str, str, str]:
    """Append one `stale_report` row, or refuse; returns the event id and the two served names.
    `aliases` as in `recall_mcp.use_reports_api.resolve_sources`."""
    aliases = aliases or {}
    rows = None
    snapshot = getattr(store, "snapshot", None)
    with snapshot() if security_policy is not None and callable(snapshot) else nullcontext():
        try:
            if security_policy is None:
                known = set(store.source_content_hashes())
            elif access_context is None:
                raise StaleReportRefused("source policy requires an access context")
            else:
                known, aliases = _authorized_report_sources(
                    store, (stale_source, replacing_source), security_policy, access_context, aliases,
                )
            stale = resolve_sources([stale_source], known, "stale_source", aliases)[0]
            replacing = resolve_sources([replacing_source], known, "replacing_source", aliases)[0]
            if security_policy is not None:
                assert access_context is not None
                rows = authorized_report_rows(
                    store, (stale, replacing), security_policy, access_context, include_text=True, exact=True,
                )
                if stale not in rows or replacing not in rows:
                    raise StaleReportRefused("reported sources are unavailable")
        except UseReportRefused as exc:
            raise StaleReportRefused(str(exc)) from exc
    if stale == replacing:
        raise StaleReportRefused("a memo cannot supersede itself")
    # A refusal names what the caller wrote (`resolve_sources`): no receipt check sees a source in its text.
    for field, quote, source, named in (
        ("stale_quote", stale_quote, stale, stale_source), ("current_quote", current_quote, replacing, replacing_source),
    ):
        text = served_text(store, source) if rows is None else "\n".join(
            chunk.text for chunk in sorted(
                rows[source], key=_chunk_order
            )
        )
        if text is None:
            if checked_locally:
                continue
            raise StaleReportRefused(f"{field} cannot be checked against the served text of {named} on this server")
        if not grounded(quote, text):
            raise StaleReportRefused(
                f"{field} is not verbatim in {named} as search served it "
                f"(at least {MIN_QUOTE_CHARS} characters, copied exactly)"
            )
    key = claim_key("supersedes", stale, replacing)
    stale_sha256, stale_chars = quote_fingerprint(stale_quote)
    current_sha256, current_chars = quote_fingerprint(current_quote)
    payload = {
        "stale_source": stale,
        "replacing_source": replacing,
        "stale_quote_sha256": stale_sha256,
        "stale_quote_chars": stale_chars,
        "current_quote_sha256": current_sha256,
        "current_quote_chars": current_chars,
        "claim_key": key,
        "client": client,
        "task": task,
    }
    # One row per claim per day in this tenant: the append is ON CONFLICT DO NOTHING on the id.
    event_id = "evt_stale_" + hashlib.sha256(f"{key}|{day}".encode()).hexdigest()[:32]
    if before_write is not None:
        before_write()
    store.append_audit_event(STALE_REPORT_EVENT, payload, actor="agent-report", source_uri=stale, event_id=event_id)
    return event_id, stale, replacing


def _chunk_order(chunk: Chunk) -> tuple[int, str]:
    ordinal = chunk.metadata.get("ord")
    return (ordinal if isinstance(ordinal, int) else 0, chunk.id)


def _sidecar_refusal(
    root: Path,
    stale_source: str,
    replacing_source: str,
    sidecar: bool,
    security_policy: SourceSecurityPolicy | None,
) -> StaleReportRefused | None:
    """Why the local queue cannot take this report, or None when both memos are files under root."""
    if not sidecar or security_policy is not None:
        return StaleReportRefused("this server records stale reports only in the tenant's audit ledger")
    try:
        resolve_memo(root, stale_source)
        resolve_memo(root, replacing_source)
    except StaleReportRefused as exc:
        return exc
    return None


def _report_result(
    report: StaleReport | None,
    served: tuple[str, str] | None,
    event_id: str | None,
    ledger_refusal: str | None,
) -> dict[str, Any]:
    """The reply for a report recorded in the sidecar, the ledger, or both."""
    recorded = (["sidecar"] if report is not None else []) + (["audit_ledger"] if served is not None else [])
    if report is not None:
        stale_name, replacing_name, key, count = report.stale_source, report.replacing_source, report.claim_key, report.report_count
    else:
        assert served is not None
        stale_name, replacing_name = served
        key, count = claim_key("supersedes", stale_name, replacing_name), None
    result: dict[str, Any] = {
        "queued": True,
        "recorded_in": recorded,
        "claim_key": key,
        "stale_source": stale_name,
        "replacing_source": replacing_name,
        "report_count": count,
        "status": "pending",
        "message": "Queued for a person to review. Nothing in memory changed.",
    }
    if report is not None and served is not None:
        # The queue names a memo by its file; a forget deletes the answer's receipt by stored source.
        result["stored_sources"] = list(served)
    if event_id is not None:
        result["event_id"] = event_id
    if ledger_refusal is not None:
        result["audit_ledger"] = f"not recorded: {ledger_refusal}"
    return result


def report_stale(
    store: Any,
    *,
    stale_source: str,
    replacing_source: str,
    stale_quote: str,
    current_quote: str,
    task: str | None,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    sidecar: bool = True,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    aliases: Mapping[str, str] | None = None,
    before_write: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Record one report, or raise `StaleReportRefused` with the reason. `aliases` maps a name to
    the stored source the ledger records it under (`_record_served`); the queue reads the name.

    `store` is the one `_require` authorised. It names the reporting tenant, and when it is
    database-backed it is also where the ledger row goes.

    `sidecar=False` skips the local queue. An authenticated multi-tenant server passes it: the
    root is the process's, shared by every tenant and not held to the corpus glob, so reading
    named files there would let any writer test quotes against `.env` or a token file.
    """
    for field, quote in (("stale_quote", stale_quote), ("current_quote", current_quote)):
        if isinstance(quote, str) and len(quote) > MAX_QUOTE_CHARS:
            raise StaleReportRefused(f"{field} is {len(quote)} characters; quote at most {MAX_QUOTE_CHARS}")
    values = os.environ if env is None else env
    root = Path(values.get("RECALL_INDEX_ROOT", ".")).resolve()
    client = "mcp:" + str(getattr(store, "tenant", None) or "local")
    task = _UNSTORABLE.sub("\ufffd", task[:MAX_TASK_CHARS]) if task else None
    reported_at = now or datetime.now(UTC)
    if reported_at.tzinfo is None:
        reported_at = reported_at.replace(tzinfo=UTC)  # a naive instant is UTC, as everywhere in RE-call

    # Resolve before opening the queue: opening it creates `.recall/` under the root, and on a
    # server whose root holds no memos (a serving checkout) that would only leave litter behind.
    local_refusal = _sidecar_refusal(root, stale_source, replacing_source, sidecar, security_policy)
    report = None
    if local_refusal is None:
        with StaleReportQueue(default_queue_path(root)) as queue:
            if before_write is not None:
                before_write()
            report = queue.submit(
                root,
                stale_source=stale_source,
                replacing_source=replacing_source,
                stale_quote=stale_quote,
                current_quote=current_quote,
                client=client,
                task=task,
                reported_at=reported_at,
            )

    event_id: str | None = None
    served: tuple[str, str] | None = None
    ledger_refusal: str | None = None
    if _database_backed(store):
        try:
            event_id, served_stale, served_replacing = _record_served(
                store,
                stale_source=stale_source,
                replacing_source=replacing_source,
                stale_quote=stale_quote,
                current_quote=current_quote,
                client=client,
                task=task,
                checked_locally=report is not None,
                day=reported_at.astimezone(UTC).date().isoformat(),
                security_policy=security_policy,
                access_context=access_context,
                aliases=aliases,
                before_write=before_write,
            )
            served = (served_stale, served_replacing)
        except Exception as exc:  # BROAD-CATCH: fail-open
            # The sidecar has committed the report; a ledger that cannot take it must not turn a
            # recorded report into a failed call, which an agent would retry and count twice.
            if report is None:
                raise
            if isinstance(exc, StaleReportRefused):
                ledger_refusal = str(exc)
            else:
                # The error text can carry a database address; the client gets its type only.
                logger.warning("stale report kept in the sidecar; the audit ledger refused it", exc_info=exc)
                ledger_refusal = f"the audit ledger could not be written ({type(exc).__name__})"
    if report is None and served is None:
        assert local_refusal is not None
        raise local_refusal
    return _report_result(report, served, event_id, ledger_refusal)
