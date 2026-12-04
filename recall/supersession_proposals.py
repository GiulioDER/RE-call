"""Write-time supersession proposals: a new memo that restates an older one's subject is put to a person.

Supersession is what lets RE-call hide a fact that a later memo changed, and it only works when the
newer memo declares `supersedes:`. Writers rarely do: the author's own corpus declared it in 2 of
792 memos while about 60 closed a decision in prose (`docs/EVIDENCE.md`). So when a refresh
indexes a memo that is new to the store, this module looks for the one older memo it most likely
replaces and queues the claim for review, in the same queue `recall_report_stale` and the dashboard
use (`recall.stale_reports`). Nothing here writes `supersedes:`: a person accepts or rejects the
claim (`decide`), and only an accept writes it, through the dashboard's own review chain.

A candidate predecessor is found two ways, and at most one is proposed per new memo:

- **a stated fact key**: the new memo states a single-valued fact (`recall_graph` frontmatter) that
  an older memo also states, and rule R(a') (`recall.declared_keys.successor_pairs`) orders the
  older one directly before it;
- **the same subject**: the older memo ranks highest by dense similarity to the new memo's text
  among memos that share its subject words (`subject_terms`): at least two, and at least half of
  the shorter subject. Retrieval cannot tell "changes the fact" from "adds detail", so each
  proposal carries one verbatim line of each memo and the person decides on those lines.

The precision of the subject rule is not measured. A rejected claim is recorded in the rejection
ledger and never proposed again. `RECALL_SUPERSESSION_PROPOSALS` turns proposals off.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall._env import strict_bool
from recall.document import parse_document
from recall.errors import RecallError
from recall.frontmatter import GRAPH_KEY, frontmatter_span, supersedes_key
from recall.rewrite import claim_key, default_ledger_path, shared_stems
from recall.source_identity import source_identity
from recall.types import Chunk
from recall.stale_reports import (
    DEFAULT_MAX_PENDING,
    MAX_QUOTE_CHARS,
    MIN_QUOTE_CHARS,
    PROPOSAL_CLIENT as CLIENT,
    StaleReport,
    StaleReportQueue,
    StaleReportRefused,
    default_queue_path,
    normalise,
    pending_proposal_reports,
    resolve_memo,
    resolve_quote,
)

if TYPE_CHECKING:
    from recall.lite.store import LiteStore

_log = logging.getLogger(__name__)

#: The switch: on unless it reads false (`strict_bool`'s false values).
ENV = "RECALL_SUPERSESSION_PROPOSALS"
#: The number of distinct eligible older sources considered by the subject rule.
NEIGHBOURS = 8
#: The fewest subject words a new memo and its candidate must share.
MIN_SHARED_TERMS = 2
#: How many pending proposals a search answer or a hook lists.
LISTED = 3

_WORD = re.compile(r"[a-z0-9][a-z0-9_]*")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")


@dataclass(frozen=True)
class SupersessionProposal:
    """One queued claim that `replacing` supersedes `stale`, with a verbatim line of each."""

    claim: str
    stale: str
    replacing: str
    stale_quote: str
    current_quote: str
    rule: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def proposals_enabled(env: Mapping[str, str]) -> bool:
    """Whether write-time proposals are on: unset or empty means on; a typo raises `ValueError`."""
    raw = env.get(ENV)
    if raw is None or not raw.strip():
        return True
    return strict_bool(raw, name=ENV)


def subject_terms(text: str) -> frozenset[str]:
    """The words a memo's subject is named by: its `name`, `description` and first heading.

    Without a heading, the first line of the body stands in. Words of three or more characters
    that are not stop words or bare numbers, so "pool size 20" and "pool size 50" share the
    subject and differ in the value.
    """
    from recall.lite.store import ENGLISH_STOP_WORDS

    document = parse_document(text)
    parts = [str(document.meta.get(key) or "") for key in ("name", "description", "title")]
    lines = [line for line in document.human_body.splitlines() if line.strip()]
    heading = next((m.group(1) for line in lines if (m := _HEADING.match(line))), None)
    parts.append(heading if heading is not None else (lines[0] if lines else ""))
    words = _WORD.findall(" ".join(parts).lower().replace("-", " "))
    return frozenset(w for w in words if len(w) >= 3 and not w.isdigit() and w not in ENGLISH_STOP_WORDS)


def same_subject(new: frozenset[str], old: frozenset[str]) -> bool:
    """At least `MIN_SHARED_TERMS` shared subject words, and at least half of the shorter subject."""
    shared = len(new & old)
    return shared >= MIN_SHARED_TERMS and 2 * shared >= min(len(new), len(old))


def quote_line(text: str, terms: Iterable[str]) -> str | None:
    """The body line naming most of `terms`, verbatim and quotable, or None.

    A heading is used only when no other line qualifies, since the fact is usually stated below it.
    """
    wanted = set(terms)
    document = parse_document(text)
    best: tuple[int, int, str] | None = None
    for position, raw in enumerate(document.human_body.splitlines()):
        line = normalise(raw)
        if len(line) < MIN_QUOTE_CHARS:
            continue
        line = line[:MAX_QUOTE_CHARS]
        heading = _HEADING.match(raw) is not None
        hits = len(wanted & set(_WORD.findall(line.lower())))
        rank = (hits - (1000 if heading else 0), -position, line)
        if best is None or rank[:2] > best[:2]:
            best = rank
    return None if best is None else best[2]


def _when(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if isinstance(value, str) and value.strip():
        try:
            return _when(datetime.fromisoformat(value.strip()))
        except ValueError:
            return None
    return None


def _file(chunk: Chunk) -> str | None:
    value = chunk.metadata.get("file")
    return value if isinstance(value, str) and value else None


def _fact_predecessor(stated: Sequence[Any], new_file: str, older_files: Set[str]) -> str | None:
    """The older memo rule R(a') says `new_file` supersedes, when exactly one does."""
    from recall.declared_keys import successor_pairs

    keyed = [memo for memo in stated if memo.name == new_file or memo.name in older_files]
    older = {old.name for old, new in successor_pairs(keyed, incident_to=new_file) if new.name == new_file}
    return next(iter(older)) if len(older) == 1 else None


def _subject_predecessor(
    store: LiteStore, new: Chunk, new_text: str, older: Mapping[str, Chunk], read: Callable[[str], str | None]
) -> str | None:
    subject = subject_terms(new_text)
    if len(subject) < MIN_SHARED_TERMS:
        return None
    names = {chunk.source: name for name, chunk in older.items()}
    for source in store.similar_sources(new.id, names.keys(), NEIGHBOURS):
        name = names[source]
        old_text = read(name)
        if old_text is not None and same_subject(subject, subject_terms(old_text)):
            return name
    return None


def _stated_excerpt(text: str) -> str | None:
    span = frontmatter_span(text)
    if span is None:
        return None
    # The parser takes the last authored graph declaration in the frontmatter.
    for line in reversed(text.splitlines()[1:span]):
        key, separator, _ = line.partition(":")
        if separator and key.strip() == GRAPH_KEY:
            excerpt = normalise(line)
            return excerpt if MIN_QUOTE_CHARS <= len(excerpt) <= MAX_QUOTE_CHARS else None
    return None


def _root_memos(store: LiteStore, root: Path) -> dict[str, Chunk]:
    """The first indexed passage for each memo whose stored identity belongs to this root."""
    from recall.scope import Scope

    memos: dict[str, Chunk] = {}
    for chunk in store.iter_scoped_chunks(Scope(), include_text=False):
        file = _file(chunk)
        if file is None:
            continue
        identity = source_identity(chunk.source, file)
        if identity.root is None or Path(identity.root) != root:
            continue
        if identity.file not in memos or chunk.metadata.get("ord") == 0:
            memos[identity.file] = chunk
    return memos


def propose(
    store: LiteStore,
    root: Path,
    new_sources: Iterable[str],
    *,
    now: datetime | None = None,
) -> list[SupersessionProposal]:
    """Queue at most one suitable predecessor per new memo in this indexing root."""
    from recall.dashboard.review import memo_path
    from recall.declared_keys import KeyedMemo
    from recall.reasoning_graph import structured_facts_of
    from recall.supersession import store_supersession_graph

    root = root.resolve()
    added = set(new_sources)
    if not added:
        return []
    memos = _root_memos(store, root)
    new_files = {file for file, chunk in memos.items() if chunk.source in added}
    if not new_files:
        return []
    graph = store_supersession_graph(store)
    older = {
        file: chunk for file, chunk in memos.items()
        if file not in new_files and graph.successor(key := graph.key(file, chunk.source)) is None
        and not graph.candidates.get(key)
    }
    if not older:
        return []
    stated: list[KeyedMemo] = []
    for file in sorted(new_files | older.keys()):
        chunk = memos[file]
        start = _when(chunk.metadata.get("valid_from"))
        stated.extend(KeyedMemo(file, fact, _when(fact.valid_from) or start) for fact in structured_facts_of(chunk))

    def read(name: str) -> str | None:
        path = memo_path(root, name)
        if path is None:
            return None
        try:
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None

    candidates = older.keys()
    matches: list[tuple[str, str, str, str, str]] = []
    for new_file in sorted(new_files):
        new_text = read(new_file)
        if new_text is None or "supersedes" in parse_document(new_text).meta:
            continue
        rule, stale = "stated_key", _fact_predecessor(stated, new_file, candidates)
        if stale is None:
            rule, stale = "same_subject", _subject_predecessor(store, memos[new_file], new_text, older, read)
        stale_text = read(stale) if stale is not None else None
        if stale is None or stale_text is None:
            continue
        if rule == "stated_key":
            stale_quote, current_quote = _stated_excerpt(stale_text), _stated_excerpt(new_text)
        else:
            terms = subject_terms(new_text) | subject_terms(stale_text)
            stale_quote, current_quote = quote_line(stale_text, terms), quote_line(new_text, terms)
        if stale_quote is not None and current_quote is not None:
            matches.append((stale, new_file, stale_quote, current_quote, rule))

    if not matches:
        return []
    when = now or datetime.now(UTC)
    shared = shared_stems(root)
    queued: list[SupersessionProposal] = []
    with StaleReportQueue(default_queue_path(root)) as queue:
        for stale, new_file, stale_quote, current_quote, rule in matches:
            try:
                report = queue.submit(
                    root, stale_source=stale, replacing_source=new_file,
                    stale_quote=stale_quote, current_quote=current_quote, client=CLIENT,
                    task=f"rule: {rule}", reported_at=when, shared_names=shared,
                )
            except StaleReportRefused as exc:
                _log.info("supersession proposal %s -> %s not queued: %s", new_file, stale, exc)
                continue
            if report.client == CLIENT and (reviewed := _reviewed(root, report, store)) is not None:
                queued.append(reviewed.proposal)
    return queued


@dataclass(frozen=True)
class ReviewedSupersession:
    proposal: SupersessionProposal
    stale_digest: str
    replacing_digest: str
    indexed_memos: tuple[tuple[str, str], tuple[str, str]]


def _indexed_memo_hash(store: LiteStore | sqlite3.Connection, source: str) -> str | None:
    from recall.lite.store import source_review_hash

    return (source_review_hash(store, source) if isinstance(store, sqlite3.Connection)
            else store.source_review_hash(source))


def _memo_index_version(path: Path, text: str) -> tuple[str, str]:
    return str(path), hashlib.sha256(text.replace("\x00", "").encode("utf-8")).hexdigest()


def _reviewed(
    root: Path, report: StaleReport, store: LiteStore | sqlite3.Connection | None,
) -> ReviewedSupersession | None:
    from recall.dashboard.review import already_declared, is_memo_name

    try:
        _, stale = resolve_memo(root, report.stale_source)
        _, replacing = resolve_memo(root, report.replacing_source)
        if not is_memo_name(root, stale) or not is_memo_name(root, replacing):
            return None
        stale_bytes, replacing_bytes = stale.read_bytes(), replacing.read_bytes()
        stale_text = io.StringIO(stale_bytes.decode("utf-8-sig"), newline=None).read()
        replacing_text = io.StringIO(replacing_bytes.decode("utf-8-sig"), newline=None).read()
        indexed_memos = _memo_index_version(stale, stale_text), _memo_index_version(replacing, replacing_text)
        if store is not None and any(_indexed_memo_hash(store, source) != digest for source, digest in indexed_memos):
            return None
        if already_declared(root, report.stale_source, report.replacing_source):
            return None
        older = resolve_quote(stale_text, report.stale_quote, hashed=report.quotes_hashed)
        newer = resolve_quote(replacing_text, report.current_quote, hashed=report.quotes_hashed)
    except (OSError, UnicodeError, StaleReportRefused):
        return None
    if older is None or newer is None:
        return None
    stale_digest = hashlib.sha256(stale_bytes).hexdigest()
    replacing_digest = hashlib.sha256(replacing_bytes).hexdigest()
    return ReviewedSupersession(
        SupersessionProposal(
            claim=report.claim_key, stale=report.stale_source, replacing=report.replacing_source,
            stale_quote=older, current_quote=newer, rule=(report.task or "").removeprefix("rule: "),
        ),
        stale_digest, replacing_digest, indexed_memos,
    )


@contextmanager
def _rejection_check(root: Path) -> Iterator[Callable[[StaleReport], bool]]:
    """Match stored and historical claim keys without scanning unrelated ledger rows or memos."""
    path = default_ledger_path(root)
    if not path.is_file():
        yield lambda report: False
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as conn:
        shared: frozenset[str] | None = None

        def rejected(report: StaleReport) -> bool:
            nonlocal shared
            stale, replacing = report.stale_source, report.replacing_source
            legacy = claim_key("supersedes", stale, replacing)
            stale_stem, replacing_stem = supersedes_key(stale), supersedes_key(replacing)
            candidates = {report.claim_key, legacy}
            candidates.update(claim_key("supersedes", stale, replacing, shared=qualified) for qualified in (
                {stale_stem}, {replacing_stem}, {stale_stem, replacing_stem},
            ))
            found = {key for (key,) in conn.execute(
                "SELECT claim_key FROM rejected_claims WHERE claim_key IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(candidates)),),
            )}
            if report.claim_key in found or legacy in found:
                return True
            if not found:
                return False
            # A folder-qualified alias needs the existing corpus resolution only when the ledger has it.
            if shared is None:
                shared = shared_stems(root)
            return claim_key("supersedes", stale, replacing, shared=shared) in found

        yield rejected


def pending(
    root: Path, limit: int | None = LISTED, *, store: LiteStore | sqlite3.Connection | None = None,
    candidate_limit: int = DEFAULT_MAX_PENDING,
) -> list[SupersessionProposal]:
    """Read pending automatic proposals whose live memos still substantiate both excerpts."""
    found: list[SupersessionProposal] = []
    root = root.resolve()
    reports = pending_proposal_reports(default_queue_path(root), limit=candidate_limit)
    with closing(reports), _rejection_check(root) as rejected:
        for report in reports:
            if limit is not None and len(found) >= limit:
                break
            if not rejected(report) and (reviewed := _reviewed(root, report, store)) is not None:
                found.append(reviewed.proposal)
    return found


def prepare(
    root: Path, claim: str, *, store: LiteStore | sqlite3.Connection | None = None,
) -> ReviewedSupersession | None:
    """Capture both reviewed versions together with the excerpts shown to the person."""
    root = root.resolve()
    with closing(pending_proposal_reports(default_queue_path(root), claim=claim)) as reports:
        report = next(reports, None)
    if report is None:
        return None
    with _rejection_check(root) as rejected:
        return None if rejected(report) else _reviewed(root, report, store)

class DecisionRefused(ValueError, RecallError):
    """A decision that was not carried out, with the reason to show the person."""


def decide(
    root: Path, claim: str, *, accept: bool, decided_by: str, note: str,
    reviewed: ReviewedSupersession | None = None, store: LiteStore | sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Keep the indexed evidence current through the actual decision, after the dialog."""
    return _apply_decision(root, claim, accept=accept, decided_by=decided_by, note=note,
                           reviewed=reviewed, store=store)


@contextmanager
def _decision_guard(root: Path, store: LiteStore | sqlite3.Connection, reviewed: ReviewedSupersession) -> Iterator[None]:
    from recall.lite.writer_lock import LiteWriterBusy, lite_lane

    path: str | Path
    if isinstance(store, sqlite3.Connection):
        path = next((name for _, database, name in store.execute("PRAGMA database_list") if database == "main"), "")
        if not path:
            raise DecisionRefused("review requires an indexed Lite store file")
    else:
        path = store.path
    try:
        with lite_lane(path, purpose="supersession decision", wait_s=0):
            names = (reviewed.proposal.stale, reviewed.proposal.replacing)
            for name, (source, digest) in zip(names, reviewed.indexed_memos, strict=True):
                _, current = resolve_memo(root, name)
                if str(current) != source or _indexed_memo_hash(store, source) != digest:
                    raise DecisionRefused("a memo's indexed version changed; review the current queue")
            yield
    except (LiteWriterBusy, StaleReportRefused) as exc:
        raise DecisionRefused(str(exc)) from exc


def _apply_decision(
    root: Path, claim: str, *, accept: bool, decided_by: str, note: str,
    reviewed: ReviewedSupersession | None, store: LiteStore | sqlite3.Connection | None,
) -> dict[str, Any]:
    from recall.dashboard.review import DecisionRecorded, ReportCloseFailed, ReviewRefused
    from recall.dashboard.review import accept as accept_item
    from recall.dashboard.review import build_queue
    from recall.dashboard.review import reject as reject_item

    root = root.resolve()
    if not note.strip():
        raise DecisionRefused("a decision needs the person's own words as its note")
    latest = prepare(root, claim, store=store)
    if latest is None:
        raise DecisionRefused(f"no pending supersession claim {claim!r}; review the current queue")
    if reviewed is not None and latest != reviewed:
        raise DecisionRefused("a memo changed since you reviewed it; review the new version")
    reviewed = latest if reviewed is None else reviewed
    found = reviewed.proposal
    items = build_queue(root, arbiter_proposals=lambda _root: ()).items
    item = next((i for i in items if i.stale == found.stale and i.replacing == found.replacing), None)
    if item is None:
        raise DecisionRefused(f"no pending supersession claim {claim!r}; it may have been decided already")
    now = datetime.now(UTC)
    guard = _decision_guard(root, store, reviewed) if store is not None else None
    versions = {"shown_stale_digest": reviewed.stale_digest, "shown_digest": reviewed.replacing_digest}
    result = {"decision": "accepted" if accept else "rejected", "claim": claim}
    try:
        if accept:
            plan = accept_item(root, item, reviewer=decided_by, note=note, now=now, commit_guard=guard, **versions)
            result.update(edited=plan.edit_file, supersedes=plan.value)
        else:
            reject_item(root, item, reviewer=decided_by, note=note, now=now, commit_guard=guard, **versions)
    except ReviewRefused as exc:
        raise DecisionRefused(str(exc)) from exc
    except ReportCloseFailed as exc:
        result["warning"] = str(exc)
        if exc.plan is not None:
            result.update(edited=exc.plan.edit_file, supersedes=exc.plan.value)
    except DecisionRecorded as exc:
        return {"decision": "reconciliation_required", "claim": claim, "warning": str(exc)}
    return result


def render(proposals: Sequence[SupersessionProposal]) -> list[str]:
    """Render proposals at the terminal boundary."""
    from recall.trust_verdicts import terminal_safe

    return [
        f"{terminal_safe(p.claim)}: {terminal_safe(p.replacing)} may replace {terminal_safe(p.stale)}\n"
        f"    older: {terminal_safe(p.stale_quote)}\n    newer: {terminal_safe(p.current_quote)}"
        for p in proposals
    ]
