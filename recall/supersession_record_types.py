"""Encode and reconstruct supersession records for removed memos."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

#: The audit-ledger event types a supersession record is kept under (`SupersessionRecord`).
FORGOTTEN_RECORD = "supersession_forgotten"
WITHDRAWN_RECORD = "supersession_withdrawn"
SUPERSESSION_RECORD_TYPES = (FORGOTTEN_RECORD, WITHDRAWN_RECORD)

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

    def payload(self, scope: str) -> dict[str, object]:
        """The audit event payload; `scope` is the chunk table the memo was removed from."""
        return {
            "scope": scope,
            "file": self.file,
            "claims": [
                [target, None if first is None else first.isoformat(), valid_from, valid_until]
                for target, first, valid_from, valid_until in self.claims
            ],
        }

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
        return cls(kind, str(payload["file"]), source, tuple(claims))


def records_from_rows(kind: str, rows: Sequence[SupersessionRow]) -> list[SupersessionRecord]:
    """One record per source among `rows` that declares a claim, in source order.

    `rows` are the scan rows (`supersession_rows_sql`'s shape) of the memos being removed, read
    before their chunks go. A memo that claims nothing retired nothing, so it gets no record.
    """
    files: dict[str, str] = {}
    claims: dict[str, list[RecordClaim]] = {}
    for row in rows:
        file, supersedes, first_indexed, source, valid_from, valid_until, _has = _row_parts(row)
        if not file or not source:
            continue
        files.setdefault(source, file)
        if supersedes:
            claims.setdefault(source, []).append((supersedes, first_indexed, valid_from, valid_until))
    return [
        SupersessionRecord(kind, files[source], source, tuple(found))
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
