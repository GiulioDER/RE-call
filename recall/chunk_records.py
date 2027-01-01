"""The rule that tells a memo the indexer pruned from one a forget erased, by chunk id."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

#: The audit record the indexer and generation gc leave: the chunk ids of a memo gone from disk, or lost
#: when it was re-indexed or a generation was collected, and the file names it was stored under (`names`).
#: RE-call 0.19.2 kept those as `aliases` alone, without saying who verified them, and reads no other field,
#: so the indexer still writes them beside `names`, for a store it opens again; an earlier release kept none.
#: Gc writes no `aliases`: on a generation store 0.19.2 reads only the kind and source of these records.
PRUNE_SOURCE_CHUNKS = "prune_source_chunks"
#: The audit record a forget leaves: the chunk ids of a memo it erased, and the file names it was
#: indexed under (absent from a record written before they were kept).
FORGET_SOURCE_CHUNKS = "forget_source_chunks"
#: The audit record the indexer and generation gc leave for a memo now stored under another file name: the
#: names it no longer has. It removes no chunk, so it is never a memo's latest prune or forget record.
RENAME_SOURCE = "rename_source"
#: The records that say which file names a source once had (`sources_once_named`). Their `names` hold
#: the source itself when no source policy's index gave one (`names_to_record` of each store).
NAME_RECORDS = (PRUNE_SOURCE_CHUNKS, FORGET_SOURCE_CHUNKS, RENAME_SOURCE)
#: The audit record a forget leaves: the card names that stood for a memo it erased.
FORGET_SOURCE_ALIASES = "forget_source_aliases"


class ChunkRecord(NamedTuple):
    """The latest prune or forget record of one chunk: which it was, and the absolute source."""

    kind: str
    source: str


def latest_chunk_records(rows: Iterable[Sequence[Any]]) -> dict[str, ChunkRecord]:
    """`{chunk_id: ChunkRecord}` from `(chunk_id, event_type, source)` rows of
    `prune_source_chunks` and `forget_source_chunks` records, in the order they were appended:
    the last record of a chunk decides whether a forget erased it or the indexer only removed it.

    The one rule both stores apply (`LiteStore.latest_chunk_records` and
    `recall.store_receipts.ReceiptsAuditMixin.latest_chunk_records`, CCA CODE-001 of run
    20261106T212835Z); each orders its rows by append, never by a clock an eval run sets.
    Its own module, importing nothing of recall: the stores import it, and the AML service,
    which imports a store, must not reach `recall.eval` through `recall.fact_retraction`.
    """
    latest: dict[str, ChunkRecord] = {}
    for chunk_id, kind, source in rows:
        latest[str(chunk_id)] = ChunkRecord(str(kind), str(source or ""))
    return latest


def sources_by_name(rows: Iterable[Sequence[Any]]) -> dict[str, set[str]]:
    """`{name: {source, ...}}` from `(name, source)` rows of `forget_source_aliases` or
    `NAME_RECORDS` records, skipping a row with no source: the fold both stores'
    `sources_forgotten_as` and `sources_once_named` apply (CCA CODE-002 of run 20261107T124651Z)."""
    found: dict[str, set[str]] = {}
    for name, source in rows:
        if source:
            found.setdefault(str(name), set()).add(str(source))
    return found


def names_by_source(rows: Iterable[Sequence[Any]]) -> dict[str, set[str]]:
    """`{source: {name, ...}}`: the names that decide a memo with no row, from `(source, event_type,
    names, aliases)` rows of its `NAME_RECORDS` records in the order they were appended. The one rule,
    which both stores' `names_once_recorded` apply.

    When the last record is a forget that kept names, they decide alone: they are the ones that erasure
    was decided by, so who could make it can repeat it. Otherwise every name of every record counts, so
    a prune or a rename after a forget brings them all back. A record that kept no name gives the source
    itself, the name a policy decides a row with no `file` by, and so does one with `aliases` alone, beside
    them: it does not say whether a source policy's index gave them. Beside `names`, `aliases` is not read."""
    found: dict[str, set[str]] = {}
    last_forget: dict[str, set[str]] = {}
    for source, kind, names, aliases in rows:
        found.setdefault(str(source), set()).update(map(str, names or (source, *(aliases or ()))))
        last_forget.pop(str(source), None)
        if kind == FORGET_SOURCE_CHUNKS and names:
            last_forget[str(source)] = set(map(str, names))
    return found | last_forget
