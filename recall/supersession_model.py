"""Removed source records and reference resolution for the supersession graph."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from recall.frontmatter import reference_path_key as reference_path_key
from recall.source_identity import source_identity


#: The audit-ledger event types a supersession record is kept under (`SupersessionRecord`).
FORGOTTEN_RECORD = "supersession_forgotten"
WITHDRAWN_RECORD = "supersession_withdrawn"
SUPERSESSION_RECORD_TYPES = (FORGOTTEN_RECORD, WITHDRAWN_RECORD)
SUPERSEDES_APPROVED_AT_KEY = "supersedes_approved_at"


def supersession_approval_time(metadata: Mapping[str, object], target: str) -> datetime | None:
    stamps = metadata.get(SUPERSEDES_APPROVED_AT_KEY)
    return _approval_time(stamps.get(target)) if isinstance(stamps, Mapping) else None


def _approval_time(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) != 32 or not value.endswith("+00:00"):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None

#: One claim a removed memo declared: ``(supersedes, first_indexed, valid_from, valid_until)``,
#: the four values its scan row carried beside its file and source.
RecordClaim = tuple[str, "datetime | None", object, object]


@dataclass(frozen=True)
class SupersessionRecord:
    """What a removed memo's ``supersedes:`` claims were, kept so removing it decides their fate.

    Two decisions remove a memo, and they differ only here (owner decision, 2026-10-22):

    - **Forget** (`FORGOTTEN_RECORD`; also the indexer's prune and a source a promoted generation
      left out) keeps retired what the memo retired. Its claims stand in for it as a GHOST: the
      predecessor stays hidden inside the same window as before, and a successor that named the
      forgotten memo still hides the predecessor through it (A -> B -> C, forget B: C hides A).
    - **Withdraw** (`WITHDRAWN_RECORD`, "this memo was a mistake") voids its claims and splices:
      whatever superseded it supersedes what it superseded instead (A -> B -> C, withdraw B: C
      hides A; A -> B, withdraw B: A is current again). Never two current versions in one line.

    A record stands in for its memo only while no memo by that name is indexed: its `source` has
    no live rows, nor does its root-relative `file` under the record's own root. Under ANOTHER
    root the file counts only once the record's own root holds no rows at all (the corpus was
    re-indexed somewhere else), and never under an upload staging root: `recall_ingest` needs
    only write scope and its caller picks every name, so an upload named like a forgotten memo
    must not undo a forget (security review of PR 950, 2026-10-24). A restored file, a re-indexed
    memo or a rollback brings the live claims back, and they decide again.

    Names and dates only, never memo text: a record is the memo's own scan rows (`claims`), which
    the resolver matches again on every read by the one rule (`_resolve_rows`).
    """

    kind: str
    file: str
    source: str
    claims: tuple[RecordClaim, ...] = ()
    approved_at: tuple[tuple[str, datetime], ...] = ()

    def payload(self, scope: str) -> dict[str, object]:
        """The audit event payload; `scope` is the chunk table the memo was removed from."""
        result: dict[str, object] = {
            "scope": scope,
            "file": self.file,
            "claims": [
                [target, None if first is None else first.isoformat(), valid_from, valid_until]
                for target, first, valid_from, valid_until in self.claims
            ],
        }
        if self.approved_at:
            result[SUPERSEDES_APPROVED_AT_KEY] = {
                target: _aware(when).astimezone(UTC).isoformat(timespec="microseconds")
                for target, when in self.approved_at
            }
        return result

    @classmethod
    def from_event(cls, kind: str, source: object, payload: object) -> SupersessionRecord | None:
        """A record from its event, or None for another event type; malformed claims raise."""
        if kind not in SUPERSESSION_RECORD_TYPES or not isinstance(source, str) or not source:
            return None
        if not isinstance(payload, Mapping) or not isinstance(payload.get("file"), str):
            return None
        raw_claims = payload.get("claims")
        if raw_claims is not None and not isinstance(raw_claims, list):
            raise TypeError("supersession record claims must be a list")
        claims: list[RecordClaim] = []
        for item in raw_claims or ():
            if not isinstance(item, list) or len(item) != 4:
                raise TypeError("supersession record claim must be a four-item list")
            target, first, valid_from, valid_until = item
            if not isinstance(target, str) or not target:
                raise TypeError("supersession record claim target must be a non-empty string")
            when = None
            if isinstance(first, str):
                try:
                    when = _aware(datetime.fromisoformat(first))
                except ValueError:
                    when = None
            claims.append((target, when, valid_from, valid_until))
        approved_at = tuple(
            (target, when) for target in dict.fromkeys(claim[0] for claim in claims)
            if (when := supersession_approval_time(payload, target)) is not None
        )
        return cls(kind, str(payload["file"]), source, tuple(claims), approved_at)


def records_from_rows(kind: str, rows: Sequence[SupersessionRow]) -> list[SupersessionRecord]:
    """One record per source among `rows` that declares a claim, in source order.

    `rows` are the scan rows (`supersession_rows_sql`'s shape) of the memos being removed, read
    before their chunks go. A memo that claims nothing retired nothing, so it gets no record.
    """
    files: dict[str, str] = {}
    claims: dict[str, list[RecordClaim]] = {}
    approved: dict[str, dict[str, datetime | None]] = {}
    for row in rows:
        file, supersedes, first_indexed, source, valid_from, valid_until, _has = _row_parts(row)
        if not file or not source:
            continue
        files.setdefault(source, file)
        if supersedes:
            claims.setdefault(source, []).append((supersedes, first_indexed, valid_from, valid_until))
            stamps = approved.setdefault(source, {})
            when = row[6] if len(row) > 6 else None
            when = when if isinstance(when, datetime) else None
            prior = stamps.get(supersedes, when)
            stamps[supersedes] = min(prior, when) if prior is not None and when is not None else None
    return [
        SupersessionRecord(kind, files[source], source, tuple(found), tuple(
            (target, when) for target, when in approved[source].items() if when is not None
        ))
        for source, found in sorted(claims.items())
    ]


def latest_records(
    events: Iterable[tuple[object, object, object]], scope: str
) -> dict[str, SupersessionRecord]:
    """Per source, the last record among ``(event_type, source_uri, payload)`` events for `scope`.

    `events` in the order they were written: the last decision about a memo is the one that
    stands, so withdrawing a memo forgotten earlier replaces the forget.
    """
    latest: dict[str, SupersessionRecord] = {}
    for kind, source, payload in events:
        if not isinstance(payload, Mapping) or payload.get("scope") != scope:
            continue
        record = SupersessionRecord.from_event(str(kind), source, payload)
        if record is not None:
            latest[record.source] = record
    return latest


#: One scan row: ``(file, supersedes, first_indexed)`` and, from a store that reads them, the
#: chunk's absolute ``source`` and its raw ``valid_from`` and ``valid_until``. A three-element row
#: (a hand-built test, an older caller) has no root and no window.
SupersessionRow = Sequence[object]


def _aware(value: datetime) -> datetime:
    """`value` read as UTC when naive, as the trust gate reads both sides of a replay comparison."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _row_parts(
    row: SupersessionRow,
) -> tuple[str | None, str | None, datetime | None, str | None, object, object, bool]:
    """``(file, supersedes, first_indexed, source, valid_from, valid_until, has_window)``."""
    file, supersedes, first_indexed = row[0], row[1], row[2]
    source = row[3] if len(row) > 3 else None
    has_window = len(row) > 5
    valid_from = row[4] if has_window else None
    valid_until = row[5] if has_window else None
    return (
        file if isinstance(file, str) else None,
        supersedes if isinstance(supersedes, str) else None,
        first_indexed if isinstance(first_indexed, datetime) else None,
        source if isinstance(source, str) else None,
        valid_from,
        valid_until,
        has_window,
    )


def reference_stem_key(value: str) -> str:
    """The folded stem of a reference or file: its last path segment without the extension."""
    return reference_path_key(value).rsplit("/", 1)[-1]


class ReferenceIndex:
    """The matching half of the resolver: every file keyed by root and path, and the rule that
    finds the file a `supersedes:` reference names (`_resolve_rows` states it).

    Built from ``(file, source)`` pairs. A root-relative `file` that two roots hold is in
    `collided`, and each of those is keyed by its `source`; every other file by its path.

    `ghosts` are pairs of memos that are no longer indexed and stand in through a
    `SupersessionRecord`. A reference that matches an indexed document and a ghost names the
    indexed one: a memo moved to another folder leaves a ghost under its old path, and its stem
    must keep naming the moved file rather than turn ambiguous. An upload (`staged`, pairs under
    an upload staging root) never displaces a ghost, for the reason a record ignores one.
    """

    def __init__(
        self,
        files: Iterable[tuple[str, str | None]],
        ghosts: Iterable[tuple[str, str | None]] = (),
        staged: Iterable[tuple[str, str | None]] = (),
    ) -> None:
        ghost_pairs = set(ghosts)
        files = [*files, *ghost_pairs]
        # Each distinct pair is rooted once and each file folded once: a store's scan has a row
        # per chunk, and doing both per row made a cache miss several times slower (2026-10-21
        # audit, PERF-004).
        pairs = {(file, source): source_identity(source, file).root for file, source in files}
        roots: dict[str, set[str]] = {}
        for (file, _source), root in pairs.items():
            members = roots.setdefault(file, set())
            if root is not None:
                members.add(root)
        self.collided = frozenset(f for f, members in roots.items() if len(members) > 1)
        #: key -> (root-relative file, root, first source seen)
        self.nodes: dict[str, tuple[str, str | None, str | None]] = {}
        for (file, source), root in pairs.items():
            self.nodes.setdefault(self.key(file, source), (file, root, source))
        #: The keys that stand for a removed memo (`ghosts`) rather than an indexed one.
        self.ghosts = frozenset(self.key(file, source) for file, source in ghost_pairs)
        #: The keys of uploads, which never displace a ghost (`_indexed_first`).
        self.staged = frozenset(self.key(file, source) for file, source in staged)
        self._by_path: dict[str, list[str]] = {}
        self._by_stem: dict[str, list[str]] = {}
        folded: dict[str, str] = {}
        for key, (file, _root, _source) in self.nodes.items():
            path = folded.get(file)
            if path is None:
                path = folded[file] = reference_path_key(file)
            self._by_path.setdefault(path, []).append(key)
            self._by_stem.setdefault(path.rsplit("/", 1)[-1], []).append(key)

    def key(self, file: str, source: str | None) -> str:
        return source if file in self.collided and source else file

    def match(self, reference: str, claimant: str) -> tuple[str, list[str]]:
        """``("resolved" | "ambiguous" | "dangling" | "self", candidate keys)``."""
        claimant_file, claimant_root, _source = self.nodes.get(claimant, (None, None, None))
        path = reference_path_key(reference)
        # Only a reference that names a folder is matched by path. A bare name matched by path
        # let a planted root-level `notes.md` capture `supersedes: notes` meant for
        # `archive/notes.md`, which then read `ok` (2026-10-21 supersession audit, SEC-001).
        if "/" in path:
            found = self._by_path.get(path, [])
            others = self._indexed_first([key for key in found if key != claimant])
            if others:
                return self._pick(others, claimant_root)
            if found:
                return "self", []
        stem = path.rsplit("/", 1)[-1]
        if not stem:
            return "dangling", []
        found = self._by_stem.get(stem, [])
        others = self._indexed_first([key for key in found if key != claimant])
        if others:
            return self._pick(others, claimant_root)
        if found and claimant_file is not None and path == reference_path_key(claimant_file):
            return "self", []
        return "dangling", []

    def _indexed_first(self, keys: list[str]) -> list[str]:
        """Keep same-path ghosts for root selection; prefer indexed copies of moved files."""
        if not self.ghosts:
            return keys
        indexed = [key for key in keys if key not in self.ghosts]
        if len(indexed) == len(keys):
            return keys
        honest = [key for key in indexed if key not in self.staged]
        ghosts = [key for key in keys if key in self.ghosts]
        if not honest:
            return ghosts
        files = {self.nodes[key][0] for key in honest}
        return honest + [key for key in ghosts if self.nodes[key][0] in files]

    def _pick(self, others: list[str], claimant_root: str | None) -> tuple[str, list[str]]:
        """One candidate, or the claimant's own root's copy of one path; else ambiguous."""
        if len(others) == 1:
            return "resolved", others
        if len({self.nodes[key][0] for key in others}) == 1:
            same_root = [key for key in others if self.nodes[key][1] == claimant_root]
            if len(same_root) == 1:
                return "resolved", same_root
        return "ambiguous", others
