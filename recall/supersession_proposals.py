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

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from recall._env import strict_bool
from recall.document import parse_document
from recall.errors import RecallError
from recall.stale_reports import (
    MAX_QUOTE_CHARS,
    MIN_QUOTE_CHARS,
    StaleReportQueue,
    StaleReportRefused,
    default_queue_path,
    normalise,
)

_log = logging.getLogger(__name__)

#: The switch: on unless it reads false (`strict_bool`'s false values).
ENV = "RECALL_SUPERSESSION_PROPOSALS"
#: The `client` a write-time proposal is queued under, which tells it from an agent's report.
CLIENT = "write-time proposal"
#: How many dense neighbours of a new memo are considered for the subject rule.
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


def _file(chunk: Any) -> str | None:
    value = chunk.metadata.get("file")
    return value if isinstance(value, str) and value else None


def _fact_predecessor(stated: Sequence[Any], new_file: str, older_files: set[str]) -> str | None:
    """The older memo rule R(a') says `new_file` supersedes, when exactly one does."""
    from recall.declared_keys import successor_pairs

    keyed = [memo for memo in stated if memo.name == new_file or memo.name in older_files]
    older = {old.name for old, new in successor_pairs(keyed, incident_to=new_file) if new.name == new_file}
    return next(iter(older)) if len(older) == 1 else None


def _subject_predecessor(
    store: Any, embedder: Any, new_text: str, new_file: str, older_files: set[str], read: Any
) -> str | None:
    """The best-ranked older memo sharing the new memo's subject, or None."""
    from recall.embedding_core import embed_passages

    subject = subject_terms(new_text)
    if len(subject) < MIN_SHARED_TERMS:
        return None
    body = parse_document(new_text).human_body.strip()
    if not body:
        return None
    vector = embed_passages(embedder, [body])[0]
    seen: set[str] = set()
    for hit in store.query_dense(vector, NEIGHBOURS):
        file = _file(hit.chunk)
        if file is None or file == new_file or file in seen or file not in older_files:
            continue
        seen.add(file)
        text = read(file)
        if text is not None and same_subject(subject, subject_terms(text)):
            return file
    return None


def propose(
    store: Any,
    embedder: Any,
    root: Path,
    new_sources: Iterable[str],
    *,
    now: datetime | None = None,
) -> list[SupersessionProposal]:
    """Queue one proposal per new memo that has a likely predecessor, and return what was queued.

    `new_sources` are the sources this refresh added to the store; every other memo of the store
    is older. Memos are named as the store files them (`file`, relative to `root`). A new memo that
    already declares `supersedes:` is left alone, and so is a candidate that already has a
    successor. A claim a person rejected is refused by the queue and skipped.
    """
    from recall.dashboard.review import memo_path
    from recall.declared_keys import KeyedMemo
    from recall.reasoning_graph import structured_facts_of
    from recall.supersession import store_supersession_graph

    root = root.resolve()
    added = set(new_sources)
    if not added:
        return []
    new_files: set[str] = set()
    older: set[str] = set()
    stated: list[KeyedMemo] = []
    for chunk in store.iter_chunks():
        file = _file(chunk)
        if file is None:
            continue
        (new_files if chunk.source in added else older).add(file)
        start = _when(chunk.metadata.get("valid_from"))
        stated.extend(KeyedMemo(file, fact, _when(fact.valid_from) or start) for fact in structured_facts_of(chunk))
    if not new_files or not older:
        return []
    when = now or datetime.now(UTC)

    def read(name: str) -> str | None:
        path = memo_path(root, name)
        if path is None:
            return None
        try:
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None

    graph = store_supersession_graph(store)

    def superseded(name: str) -> bool:
        return graph.successor(name) is not None or bool(graph.candidates.get(name))

    queued: list[SupersessionProposal] = []
    for new_file in sorted(new_files):
        new_text = read(new_file)
        if new_text is None or parse_document(new_text).meta.get("supersedes"):
            continue
        candidates = {name for name in older if not superseded(name)}
        rule, stale = "stated_key", _fact_predecessor(stated, new_file, candidates)
        if stale is None:
            rule, stale = "same_subject", _subject_predecessor(store, embedder, new_text, new_file, candidates, read)
        stale_text = read(stale) if stale is not None else None
        if stale is None or stale_text is None:
            continue
        terms = subject_terms(new_text) | subject_terms(stale_text)
        stale_quote, current_quote = quote_line(stale_text, terms), quote_line(new_text, terms)
        if stale_quote is None or current_quote is None:
            continue
        try:
            with StaleReportQueue(default_queue_path(root)) as queue:
                report = queue.submit(
                    root,
                    stale_source=stale,
                    replacing_source=new_file,
                    stale_quote=stale_quote,
                    current_quote=current_quote,
                    client=CLIENT,
                    task=f"rule: {rule}",
                    reported_at=when,
                )
        except StaleReportRefused as exc:
            _log.info("supersession proposal %s -> %s not queued: %s", new_file, stale, exc)
            continue
        queued.append(
            SupersessionProposal(
                claim=report.claim_key,
                stale=report.stale_source,
                replacing=report.replacing_source,
                stale_quote=stale_quote,
                current_quote=current_quote,
                rule=rule,
            )
        )
    return queued


def pending(root: Path, limit: int | None = LISTED) -> list[SupersessionProposal]:
    """The write-time proposals still waiting for a decision, oldest first. Reads only the queue."""
    path = default_queue_path(root.resolve())
    if not path.exists():
        return []
    with StaleReportQueue(path) as queue:
        reports = [r for r in queue.list("pending") if r.client == CLIENT]
    found = [
        SupersessionProposal(
            claim=r.claim_key,
            stale=r.stale_source,
            replacing=r.replacing_source,
            stale_quote=r.stale_quote,
            current_quote=r.current_quote,
            rule=(r.task or "").removeprefix("rule: "),
        )
        for r in reports
    ]
    return found if limit is None else found[:limit]


class DecisionRefused(ValueError, RecallError):
    """A decision that was not carried out, with the reason to show the person."""


def decide(root: Path, claim: str, *, accept: bool, decided_by: str, note: str) -> dict[str, Any]:
    """Accept or reject one pending claim, through the dashboard's review chain.

    Accept writes `supersedes:` into the newer memo (with its undo in the edit ledger); reject
    records the claim in the rejection ledger. `note` is the person's own words, required.
    """
    from recall.dashboard.review import ReviewRefused, accept as accept_item, build_queue, memo_digest
    from recall.dashboard.review import reject as reject_item

    root = root.resolve()
    if not note.strip():
        raise DecisionRefused("a decision needs the person's own words as its note")
    items = build_queue(root, arbiter_proposals=lambda _root: ()).items
    item = next((i for i in items if i.claim == claim), None)
    if item is None:
        raise DecisionRefused(f"no pending supersession claim {claim!r}; it may have been decided already")
    now = datetime.now(UTC)
    try:
        if accept:
            plan = accept_item(
                root, item, reviewer=decided_by, note=note, shown_digest=memo_digest(root, item.replacing), now=now
            )
            return {"decision": "accepted", "claim": claim, "edited": plan.edit_file, "supersedes": plan.value}
        reject_item(root, item, reviewer=decided_by, note=note, now=now)
    except ReviewRefused as exc:
        raise DecisionRefused(str(exc)) from exc
    return {"decision": "rejected", "claim": claim}


def render(proposals: Sequence[SupersessionProposal]) -> list[str]:
    """One line per proposal, as a CLI or a hook shows it."""
    return [
        f"{p.claim}: {p.replacing} may replace {p.stale}\n    older: {p.stale_quote}\n    newer: {p.current_quote}"
        for p in proposals
    ]
