"""The review queue behind `recall dashboard`: what is pending, and the two decisions a person makes.

Three sources feed it. The first two are filesystem only, so the page works on a corpus with no
database behind it:

* agent reports from `recall_report_stale`, read from `<root>/.recall/reports.sqlite3`;
* supersession proposals from the model arbiter, read CACHE-ONLY (`corpus_proposals(cache_only=True)`),
  so opening the page never spends anything;
* when a read-only corpus database is connected, the same agent reports as `stale_report` rows in
  `recall_audit_events`. A server on another host writes its sidecar where this machine cannot
  read it, so these rows are how its agents' reports reach the page.

A database row names memos as search served them (`recall/x.md`), so each name is mapped to the
one memo in this folder whose path it ends with. The row carries each quote's fingerprint, not its
text, and the quote is recovered from THIS folder's file (`stale_reports.find_quote`), which is the
verbatim check: the person decides on the text in front of them, and a row whose memo is not here,
or whose quote is not in it, is counted in the notes and not shown. Only the tenants this folder is
bound to are read (`recall dashboard --reports-tenant`; default: a SQLite store's own tenant,
else `default`). The rows are
append-only and the connection is read-only, so a database report is closed the way an arbiter
proposal is: a rejection goes to the rejection ledger, and an accept writes the declaration, after
which `already_declared` hides it.

All are keyed by `rewrite.claim_key` over the names in this folder, so one claim reported by an
agent, recorded in the database and proposed by the arbiter is one row. A claim a person rejected,
or one the newer memo already declares, is not shown.

Accepting runs the same chain as `recall rewrite apply`: `review_proposal`,
`accept_reviewed_proposal`, `promote_accepted_proposal`, then `apply_rewrite`, which writes
`supersedes:` into the newer memo. The page shows the planned edit first and sends back a hash of
the memo it showed; if the file changed in between, the accept is refused with a 409 page, and
reopening the claim shows the new plan. Rejecting records the claim in the rejection ledger, which
every source honours.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recall.confinement import anchored as anchored
from recall.confinement import confined, within
from recall.dashboard.db import MAX_STALE_REPORTS, DatabaseUnavailable
from recall.document import parse_document
from recall.errors import RecallError
from recall.frontmatter import (
    SupersedesDeclaresNothing,
    add_supersedes_target,
    encodable_name,
    supersedes_targets,
)
from recall.promotion import (
    PromotedFact,
    accept_reviewed_proposal,
    promote_accepted_proposal,
    review_proposal,
)
from recall.reasoning_proposals.types import InferenceProposal
from recall.rewrite import (
    RejectionLedger,
    RewritePlan,
    RewriteRefused,
    apply_rewrite,
    claim_key,
    corpus_proposals,
    default_ledger_path,
    plan_rewrite,
    shared_stems,
)
from recall.supersession import reference_path_key, reference_stem_key, resolve_reference
from recall.stale_reports import StaleReport, StaleReportQueue, StaleReportRefused, default_queue_path, find_quote

AGENT_RULE_ID = "agent_stale_report"
AGENT_PROVIDER_ID = "recall_report_stale"
AGENT_PROVIDER_REVISION = "stale_reports.v1"

#: One decision at a time per process. `apply_rewrite` takes no lock, and two writes to one memo are
#: last writer wins; across processes the edit ledger's reservation (`_edit_reservation`) serializes
#: an accept with every dashboard edit, and the memo hash below catches a writer that is not a dashboard.
DECISION_LOCK = threading.Lock()
_LITE_DECISION_WRITE_TIMEOUT = 0.1


class ReviewRefused(ValueError, RecallError):
    """A decision that was not carried out, with the reason to show the reviewer."""


class DecisionRecorded(RecallError):
    """The decision was written, and a step after it failed: never shown as "nothing was written"."""


class ReportCloseFailed(DecisionRecorded):
    """The decision committed before updating the report queue failed."""

    def __init__(self, message: str, plan: RewritePlan | None = None) -> None:
        super().__init__(message)
        self.plan = plan


@contextmanager
def _edit_reservation(root: Path, *, write_timeout: float = 30.0) -> Iterator[Any]:
    """The edit ledger, open: its cross-process reservation, and interrupted edits reconciled.

    The same reservation every dashboard edit and undo holds, taken by opening the ledger itself so
    there is one lock and one recovery: a decision that wrote a memo with an interrupted edit still
    pending would leave that edit unreconcilable for good.
    """
    from recall.dashboard.edit import EditLedger, EditRefused

    try:
        ledger = EditLedger(root, write_timeout=write_timeout)
    except (sqlite3.Error, OSError) as exc:
        raise ReviewRefused(f"the memo write lock cannot be taken; try again: {exc}") from exc
    except EditRefused as exc:
        raise ReviewRefused(str(exc)) from exc
    with ledger:
        yield ledger


def _require_person(reviewer: str, note: str) -> None:
    if not reviewer.strip() or not note.strip():
        raise ReviewRefused("a decision needs your name and a note")


@dataclass(frozen=True)
class QueueItem:
    """One pending claim that `replacing` supersedes `stale`."""

    claim: str
    stale: str
    replacing: str
    stale_quote: str
    current_quote: str
    proposal: InferenceProposal
    origins: tuple[str, ...]
    details: tuple[str, ...] = field(default_factory=tuple)
    report_key: str | None = None


@dataclass(frozen=True)
class Queue:
    items: tuple[QueueItem, ...]
    notes: tuple[str, ...]


def agent_proposal(report: StaleReport) -> InferenceProposal:
    """The proposal an agent report stands for, so it goes through the same review chain."""
    return InferenceProposal(
        id=f"agent:{report.claim_key}",
        source_evidence_ids=(report.stale_source, report.replacing_source),
        proposed_relation="supersedes",
        subject_id=report.stale_source,
        object_id=report.replacing_source,
        explanation=f"reported by {report.client} ({report.report_count} report(s)) while using both memos",
        model_id=report.client,
        pipeline_id=AGENT_PROVIDER_ID,
        provider_id=AGENT_PROVIDER_ID,
        provider_revision=AGENT_PROVIDER_REVISION,
        confidence=None,
        uncertainty=("an agent's reading of two memos for one task; a person decides",),
        generation_id="filesystem",
        status="requires_review",
        rule_id=AGENT_RULE_ID,
        metadata={"quote_older": report.stale_quote, "quote_newer": report.current_quote},
    )


def rejected_claims(root: Path) -> frozenset[str]:
    """Claims in the ledger, read without creating it."""
    path = default_ledger_path(root)
    if not path.exists():
        return frozenset()
    with RejectionLedger(path) as ledger:
        return ledger.claims()


def is_memo_name(root: Path, path: Path) -> bool:
    """Whether resolved `path`, inside resolved `root`, is a name `memo_files` would list.

    A `.md` file outside every dot directory: never `.git/config`, an `.obsidian` settings file,
    the `.recall` sidecar or a text file that a typed URL names.
    """
    return path.suffix.lower() == ".md" and not any(part.startswith(".") for part in path.relative_to(root).parts)


def memo_path(root: Path, name: str) -> Path | None:
    """The memo `name` names inside `root`, or None: the one rule the dashboard's readers share.

    An anchored name (absolute, drive, UNC) is refused before any filesystem call, then the
    resolved path must stay inside the root, be a file, and be a name `memo_files` lists.
    """
    path = confined(root, name)  # anchored names refused before any filesystem call
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        return path if is_memo_name(root.resolve(), path) else None
    except (OSError, ValueError):  # ValueError: a NUL in a name stand-in
        return None


def already_declared(root: Path, stale: str, replacing: str) -> bool:
    """Whether the newer memo already declares the stale one, by the rule search resolves it with.

    Each declaration is resolved by `recall.supersession.resolve_reference`, search's own rule: a
    reference that names a folder matches by path, a bare name only when no other memo shares it.
    By file name alone, a declaration of `a/notes.md` hid a claim about `b/notes.md` from the
    queue, as "already decided", while search left `b/notes.md` live (DAT-005).
    """
    path = memo_path(root, replacing)
    if path is None:
        return False
    try:
        meta = parse_document(path.read_text(encoding="utf-8-sig")).meta
    except (OSError, ValueError):  # ValueError: a decode failure, or a NUL in a name stand-in
        return False
    wanted = reference_path_key(stale)
    stem = reference_stem_key(stale)
    targets = [t for t in supersedes_targets(meta.get("supersedes")) if reference_stem_key(t) == stem]
    if not targets:
        return False
    names = [encodable_name(p.relative_to(root).as_posix()) for p in memo_files(root)]
    claimant = reference_path_key(replacing)
    # The claimant spelled as the folder lists it, so the resolver leaves it out by name.
    own = next((name for name in names if reference_path_key(name) == claimant), encodable_name(replacing))
    if not any(reference_stem_key(name) == stem and reference_path_key(name) != claimant for name in names):
        return True  # the stale memo is not in this folder: no other memo the name could mean
    for target in targets:
        status, found = resolve_reference(target, names, own)
        if status == "resolved" and [reference_path_key(name) for name in found] == [wanted]:
            return True
    return False


def _paths_by_stem(root: Path) -> dict[str, list[str]]:
    """Every memo's folded path, by its folded stem, as search indexes them."""
    by_stem: dict[str, list[str]] = {}
    for path in memo_files(root):
        name = encodable_name(path.relative_to(root).as_posix())
        by_stem.setdefault(reference_stem_key(name), []).append(reference_path_key(name))
    return by_stem


def memo_files(root: Path) -> list[Path]:
    """Every memo under the root, skipping dot directories such as the `.recall` sidecar."""
    return sorted(
        path
        for path in root.rglob("*.md")
        if path.is_file()
        and within(root, path) is not None
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def local_memo(source: str, names: Sequence[str]) -> str | None:
    """The memo in this folder that a served source names, by its trailing path components.

    `recall/x.md` and `file:///srv/memory/recall/x.md` both name `x.md`; with `x.md` and
    `recall/x.md` both here, the longer match wins, and two different names cannot match at the
    same length, so the longest match is the one memo. No match is None.

    What this cannot tell apart is the other direction: a served corpus that holds two stores'
    memos under one file name (`recall/x.md`, `other/x.md`) maps both to `x.md` here. The verbatim
    quote check against this folder's file is what keeps a report about the other one off the page,
    and the review page names the served source beside the local one.
    """
    return _local_in(source, _name_index(names))


def _name_index(names: Sequence[str]) -> dict[tuple[str, ...], str]:
    """Each memo name by its path components, so a source is matched in one lookup per suffix."""
    return {tuple(name.split("/")): name for name in names}


def _local_in(source: str, index: Mapping[tuple[str, ...], str]) -> str | None:
    """`local_memo` over a prebuilt index: the longest trailing run of components that is a memo."""
    parts = tuple(part for part in source.replace("\\", "/").split("/") if part)
    for start in range(len(parts)):
        found = index.get(parts[start:])
        if found is not None:
            return found
    return None


def _stamp(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value or "")


def _instant(value: object) -> datetime:
    """A row's time as an aware instant, so rows written under different offsets order correctly."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


@functools.lru_cache(maxsize=4 * MAX_STALE_REPORTS)  # two quotes a row, with room for a second folder version
def _quote_in(path: str, _mtime_ns: int, _size: int, sha256: str, chars: int) -> str | None:
    """`find_quote` over one version of one memo, remembered across requests.

    `_mtime_ns` and `_size` are never read: they are in the signature only to key the cache on the
    file's version, so an edited memo is searched again. The search hashes every window of the
    memo, which is too slow to repeat on every page. A failed
    read raises rather than returning None, because `lru_cache` keeps a result but never an
    exception: a file locked for a moment must not read as "quote not found" until it changes.
    """
    return find_quote(Path(path).read_text(encoding="utf-8", errors="replace"), sha256, chars)


def _quote(path: Path, sha256: object, chars: object) -> str | None:
    if not isinstance(sha256, str) or not isinstance(chars, int) or isinstance(chars, bool):
        return None
    try:
        stat = path.stat()
        return _quote_in(str(path), stat.st_mtime_ns, stat.st_size, sha256, chars)
    except (OSError, ValueError):
        return None  # gone or unreadable right now (or a NUL stand-in name): asked again next time


def _rejected(rejected: frozenset[str], key: str, stale: str, replacing: str) -> bool:
    """Whether the claim was rejected under its key, or under the key it had before folders counted."""
    return key in rejected or claim_key("supersedes", stale, replacing) in rejected


def database_items(
    root: Path,
    rows: Sequence[Mapping[str, object]],
    closed: Callable[[str, str, str], bool] | None = None,
) -> tuple[dict[str, QueueItem], list[str]]:
    """Queue items for the `stale_report` rows that name memos here and whose quotes are found in them.

    `closed(claim, stale, replacing)` names the claims already decided (rejected, or declared in
    the newer memo); their rows are counted and skipped before any quote is searched for.
    """
    index = _name_index([encodable_name(path.relative_to(root).as_posix()) for path in memo_files(root)])

    # Each kept row with the local pair and the two quotes found for IT, so an item never shows
    # one row's quote under another row's memo.
    groups: dict[str, list[tuple[Mapping[str, object], str, str, str, str]]] = {}
    elsewhere = same = unquoted = decided = 0
    verdicts: dict[str, bool] = {}  # one `closed` read per claim, not per row: rows repeat daily
    shared = shared_stems(root)
    for row in rows:
        stale = _local_in(str(row.get("stale_source") or ""), index)
        replacing = _local_in(str(row.get("replacing_source") or ""), index)
        if stale is None or replacing is None:
            elsewhere += 1
            continue
        if stale == replacing:
            same += 1
            continue
        key = claim_key("supersedes", stale, replacing, shared=shared)
        if closed is not None:
            if key not in verdicts:
                verdicts[key] = closed(key, stale, replacing)
            if verdicts[key]:
                decided += 1
                continue
        stale_quote = _quote(root / stale, row.get("stale_quote_sha256"), row.get("stale_quote_chars"))
        current_quote = _quote(root / replacing, row.get("current_quote_sha256"), row.get("current_quote_chars"))
        if stale_quote is None or current_quote is None:
            unquoted += 1
            continue
        groups.setdefault(key, []).append((row, stale, replacing, stale_quote, current_quote))

    items: dict[str, QueueItem] = {}
    for key, kept in groups.items():
        newest, stale, replacing, stale_quote, current_quote = max(kept, key=lambda k: _instant(k[0].get("created_at")))
        reports = [k[0] for k in kept]
        stamps = sorted((r.get("created_at") for r in reports), key=_instant)
        clients = ", ".join(sorted({str(r.get("client") or "unknown") for r in reports}))
        tenants = ", ".join(sorted({str(r.get("tenant") or "?") for r in reports}))
        task = next((str(r["task"]) for r in reports if r.get("task")), None)
        report = StaleReport(
            claim_key=key, stale_source=stale, replacing_source=replacing,
            stale_quote=stale_quote, current_quote=current_quote,
            client=clients, task=task, first_reported_at=_stamp(stamps[0]), last_reported_at=_stamp(stamps[-1]),
            report_count=len(reports), status="pending", reviewer_id=None, review_note=None, reviewed_at=None,
        )
        items[key] = QueueItem(
            claim=key, stale=stale, replacing=replacing,
            stale_quote=stale_quote, current_quote=current_quote,
            proposal=agent_proposal(report), origins=("agent",),
            details=(
                f"reported {len(reports)} time(s) by {clients}, recorded in the corpus database (tenant {tenants})",
                f"served as {newest.get('stale_source')} and {newest.get('replacing_source')}",
            )
            + ((f"task: {task}",) if task else ()),
        )
    notes = [
        f"corpus database: {len(rows)} agent report(s) read, {len(rows) - elsewhere} about memos here, "
        f"{sum(len(k) for k in groups.values())} shown"
    ]
    if len(rows) >= MAX_STALE_REPORTS:
        notes.append(f"corpus database: only the newest {MAX_STALE_REPORTS} reports were read; older ones are not shown")
    if decided:
        notes.append(f"corpus database: {decided} report(s) about claims already decided")
    if elsewhere:
        notes.append(f"corpus database: {elsewhere} report(s) name a memo this folder does not hold")
    if same:
        notes.append(f"corpus database: {same} report(s) name the same memo here on both sides")
    if unquoted:
        notes.append(f"corpus database: {unquoted} report(s) quote text that is not verbatim in this folder's memos")
    return items, notes


def pending_reports(root: Path) -> list[StaleReport]:
    path = default_queue_path(root)
    if not path.exists():
        return []
    from recall.stale_reports import PROPOSAL_CLIENT, resolve_proposal_report

    with StaleReportQueue(path) as queue:
        reports = queue.list("pending")
    allow_automatic = not os.environ.get("RECALL_SOURCE_POLICY_FILE", "").strip()
    result = []
    for report in reports:
        if report.client != PROPOSAL_CLIENT:
            result.append(report)
        elif allow_automatic and memo_path(root, report.stale_source) and memo_path(root, report.replacing_source):
            if (resolved := resolve_proposal_report(root, report)) is not None:
                result.append(resolved)
    return result


def build_queue(
    root: Path,
    *,
    arbiter_proposals: Callable[[Path], tuple[InferenceProposal, ...]] | None = None,
    database_reports: Callable[[], Sequence[Mapping[str, object]]] | None = None,
) -> Queue:
    """Every pending claim, from every source, minus rejected and already declared ones.

    `database_reports` returns the `stale_report` rows of a connected corpus database
    (`recall.dashboard.db.stale_reports`); without it the queue is this folder's alone.
    """
    root = root.resolve()
    notes: list[str] = []
    by_claim: dict[str, QueueItem] = {}

    unsafe = 0
    shared = shared_stems(root)
    for report in pending_reports(root):
        if anchored(report.stale_source) or anchored(report.replacing_source):
            # Names are checked when a report is written, but a sidecar synced from another system
            # is read back as is; an absolute or UNC name is never a memo of this folder.
            unsafe += 1
            continue
        # Keyed by the claim's current key, as the database and arbiter items are, so the three
        # sources merge into one item even for a row stored before folders counted.
        key_now = claim_key("supersedes", report.stale_source, report.replacing_source, shared=shared)
        by_claim[key_now] = QueueItem(
            claim=key_now,
            stale=report.stale_source,
            replacing=report.replacing_source,
            stale_quote=report.stale_quote,
            current_quote=report.current_quote,
            proposal=agent_proposal(report),
            origins=("agent",),
            report_key=report.claim_key,
            details=(f"reported {report.report_count} time(s) by {report.client}",)
            + ((f"task: {report.task}",) if report.task else ()),
        )
    if unsafe:
        notes.append(f"report queue: {unsafe} report(s) name an absolute path, not a memo of this folder")

    rejected = rejected_claims(root)  # read once, so both filters below see the same ledger
    if database_reports is not None:
        try:
            rows = database_reports()
        except DatabaseUnavailable as exc:
            notes.append(f"corpus database: unreachable, so only this folder's reports are shown ({exc})")
        else:
            found, found_notes = database_items(
                root, rows, closed=lambda key, stale, replacing: _rejected(rejected, key, stale, replacing)
                or already_declared(root, stale, replacing)
            )
            notes.extend(found_notes)
            for key, item in found.items():
                current = by_claim.get(key)
                if current is None:
                    by_claim[key] = item
                    continue
                # The same reports may be in both, when the server that took them could also read
                # this folder; the item keeps the sidecar's identity so a decision closes that row.
                by_claim[key] = dataclasses.replace(current, details=current.details + item.details[:1])

    summaries: list[str] = []
    fetch = arbiter_proposals or (
        lambda r: corpus_proposals(r, on_arbiter_run=lambda run: summaries.append(run.summary()), cache_only=True)
    )
    try:
        proposals = fetch(root)
    except RewriteRefused as exc:
        notes.append(f"arbiter: {exc}")
        proposals = ()
    notes.extend(summaries)
    for proposal in proposals:
        if proposal.proposed_relation != "supersedes":
            continue
        key = claim_key("supersedes", proposal.subject_id, proposal.object_id, shared=shared)
        detail = proposal.explanation
        if key in by_claim:
            current = by_claim[key]
            by_claim[key] = dataclasses.replace(current, origins=current.origins + ("arbiter",), details=current.details + (detail,))
            continue
        by_claim[key] = QueueItem(
            claim=key,
            stale=proposal.subject_id,
            replacing=proposal.object_id,
            stale_quote=str(proposal.metadata.get("quote_older", "")),
            current_quote=str(proposal.metadata.get("quote_newer", "")),
            proposal=proposal,
            origins=("arbiter",),
            details=(detail,),
        )

    items = tuple(
        item
        for key, item in sorted(by_claim.items())
        if not _rejected(rejected, key, item.stale, item.replacing) and not already_declared(root, item.stale, item.replacing)
    )
    if items:
        by_stem = _paths_by_stem(root)
        items = tuple(_with_shared_name(item, by_stem) for item in items)
    return Queue(items=items, notes=tuple(notes))


def _with_shared_name(item: QueueItem, by_stem: Mapping[str, list[str]]) -> QueueItem:
    """The item, with a line saying so when its stale memo's name is shared by other memos."""
    sharing = by_stem.get(reference_stem_key(item.stale), [])
    if len(sharing) < 2:
        return item
    # A memo in a folder is named by its path, so accepting writes that path. One at the top
    # level has no folder to add, and `rewrite` refuses its bare name as ambiguous.
    advice = (
        "accepting writes `supersedes:` with this one's folder"
        if "/" in reference_path_key(item.stale)
        else "it is at the top level, so it cannot be named apart from the others: reject it, or rename it"
    )
    line = f"ambiguous name: {len(sharing)} memos are called {item.stale.rsplit('/', 1)[-1]}; {advice}"
    return dataclasses.replace(item, details=item.details + (line,))


def memo_digest(root: Path, name: str) -> str:
    """The hash of the memo a decision would edit, as the page showed it."""
    path = memo_path(root, name)
    if path is None:
        raise ReviewRefused(f"{name!r} is not a memo in the corpus")
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ReviewRefused(f"{name!r} cannot be read: {exc}") from exc


def _promoted(item: QueueItem, reviewer: str, note: str, now: datetime) -> PromotedFact:
    _require_person(reviewer, note)
    try:
        reviewed = review_proposal(item.proposal, reviewer_id=reviewer, reviewed_at=now, audit_note=note)
        return promote_accepted_proposal(accept_reviewed_proposal(reviewed), promoted_at=now)
    except ValueError as exc:
        raise ReviewRefused(str(exc)) from exc


def preview(root: Path, item: QueueItem, now: datetime) -> RewritePlan:
    """The edit an accept would make. Writes nothing; the identity used here is never recorded."""
    fact = _promoted(item, "preview", "preview only, never written", now)
    try:
        return plan_rewrite(root, fact)
    except RewriteRefused as exc:
        raise ReviewRefused(str(exc)) from exc


def _verify_reviewed_version(root: Path, name: str, shown_digest: str | None) -> None:
    if shown_digest is not None and memo_digest(root, name) != shown_digest:
        raise ReviewRefused(f"{name} changed since you reviewed it; review the new version")


def accept(
    root: Path, item: QueueItem, *, reviewer: str, note: str, shown_digest: str, now: datetime,
    shown_stale_digest: str | None = None, commit_guard: AbstractContextManager[None] | None = None,
) -> RewritePlan:
    """Write the declaration, if the memo is still the one the reviewer saw."""
    root = root.resolve()
    fact = _promoted(item, reviewer, note, now)
    write_timeout = _LITE_DECISION_WRITE_TIMEOUT if commit_guard is not None else 30.0
    with DECISION_LOCK, _edit_reservation(root, write_timeout=write_timeout) as edits:
        # Planned once, for the fact being written, and handed to `apply_rewrite`: planning reads
        # the whole corpus, and this lock holds every other decision while it does.
        try:
            plan = plan_rewrite(root, fact)
        except RewriteRefused as exc:
            raise ReviewRefused(str(exc)) from exc
        stuck = edits.refusal(encodable_name(plan.edit_file))
        if stuck is not None:
            raise ReviewRefused(stuck)
        if memo_digest(root, plan.edit_file) != shown_digest:
            raise ReviewRefused(f"{plan.edit_file} changed since you reviewed it; review the new version")
        if plan.key != "supersedes" or plan.block != "frontmatter":
            raise ReviewRefused(f"the queue only declares supersedes, not {plan.key} in the {plan.block}")
        try:
            with RejectionLedger(default_ledger_path(root)) as ledger:
                # A dry run: every refusal `apply_rewrite` knows (a rejected claim, a declaration
                # already there) is still judged by it, but the write goes through the edit ledger.
                result = apply_rewrite(root, fact, ledger=ledger, apply=False, plan=plan)
        except RewriteRefused as exc:
            raise ReviewRefused(str(exc)) from exc
        if result.refusal is not None:
            raise ReviewRefused(f"not written: {result.refusal}")
        with commit_guard or nullcontext():
            _verify_reviewed_version(root, item.stale, shown_stale_digest)
            _record_accept(root, edits, plan, reviewer=reviewer, note=note, now=now, shown_digest=shown_digest)
        _close_report(root, item, "accepted", reviewer, note, now, plan=plan)
        return plan


def _record_accept(
    root: Path, edits: Any, plan: RewritePlan, *, reviewer: str, note: str, now: datetime, shown_digest: str
) -> None:
    """Write the accepted declaration as a dashboard edit: recovery bytes first, then history.

    So an accept keeps who decided and why, the bytes before it, a line on the Activity page and
    an undo on the memo's page, as an edit made in the memo editor does. The bytes are the ones
    `apply_rewrite` writes for a supersedes declaration (`add_supersedes_target`).
    """
    from recall.dashboard.edit import EditOutcomeUnknown, EditPlan, EditRefused

    path = memo_path(root, plan.edit_file)
    if path is None:
        raise ReviewRefused(f"{plan.edit_file!r} is not a memo in the corpus")
    before = path.read_bytes()
    # The digest was compared before the plan and the dry run; a writer outside the dashboard
    # could land in between, and these bytes are the ones the write builds on and records.
    if hashlib.sha256(before).hexdigest() != shown_digest:
        raise ReviewRefused(f"{plan.edit_file} changed since you reviewed it; review the new version")
    try:
        after = add_supersedes_target(before, plan.value)
    except (SupersedesDeclaresNothing, ValueError) as exc:
        raise ReviewRefused(f"not written: {exc}") from exc
    if after is None:
        raise ReviewRefused(f"not written: {plan.edit_file} already declares supersedes: {plan.value!r}")
    summary = (f"supersedes {plan.value} (accepted from the review queue)",)
    try:
        edits.replace(
            EditPlan(name=encodable_name(plan.edit_file), before=before, after=after, summary=summary, diff=()),
            editor=reviewer, note=note, at=now,
        )
    except EditOutcomeUnknown as exc:
        raise DecisionRecorded(str(exc)) from exc
    except EditRefused as exc:
        raise ReviewRefused(str(exc)) from exc


def reject(
    root: Path, item: QueueItem, *, reviewer: str, note: str, now: datetime,
    shown_digest: str | None = None, shown_stale_digest: str | None = None,
    commit_guard: AbstractContextManager[None] | None = None,
) -> None:
    """Record the claim as declined, so no source shows it again."""
    root = root.resolve()
    _require_person(reviewer, note)
    with DECISION_LOCK, _edit_reservation(root):
        _verify_reviewed_version(root, item.stale, shown_stale_digest)
        _verify_reviewed_version(root, item.replacing, shown_digest)
        # Checked again under the reservation an accept holds, so a reject racing an accept of the
        # same claim (two tabs, two dashboards) cannot record a decline beside a written declaration.
        if _rejected(rejected_claims(root), item.claim, item.stale, item.replacing) or already_declared(root, item.stale, item.replacing):
            raise ReviewRefused("that claim was decided meanwhile; reload the queue")
        try:
            write_timeout = _LITE_DECISION_WRITE_TIMEOUT if commit_guard is not None else 30.0
            with RejectionLedger(default_ledger_path(root), timeout=write_timeout) as ledger:
                with commit_guard or nullcontext():
                    if commit_guard is not None:
                        _verify_reviewed_version(root, item.stale, shown_stale_digest)
                        _verify_reviewed_version(root, item.replacing, shown_digest)
                    ledger.reject(item.claim, reviewer_id=reviewer, reason=note, rejected_at=now)
        except RewriteRefused as exc:
            raise ReviewRefused(str(exc)) from exc
        _close_report(root, item, "rejected", reviewer, note, now)


def _close_report(
    root: Path, item: QueueItem, status: str, reviewer: str, note: str, now: datetime,
    *, plan: RewritePlan | None = None,
) -> None:
    """Close the item's sidecar row, under its current key or the one it had before folders counted."""
    path = default_queue_path(root)
    if not path.exists():
        return
    try:
        with StaleReportQueue(path) as queue:
            for claim in dict.fromkeys((item.report_key or item.claim, item.claim, claim_key("supersedes", item.stale, item.replacing))):
                report = queue.get(claim)
                if report is not None and report.status == "pending":
                    queue.mark_reviewed(claim, status=status, reviewer_id=reviewer, note=note, reviewed_at=now)
    except (sqlite3.Error, StaleReportRefused) as exc:
        # The memo or the rejection ledger is already written, so this is not a refusal.
        raise ReportCloseFailed(f"the decision was recorded but the report queue could not be updated: {exc}", plan) from exc
