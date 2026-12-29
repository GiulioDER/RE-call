"""Apply indexing prunes without changing their fact-erasure or journal guarantees."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.index_pruning import prunable_sources
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.index import ShadowIndexTarget
    from recall.store import PgVectorStore
    from recall.types import Chunk

_log = get_logger("index")


def _joined(answers: Iterable[Mapping[str, Iterable[str]]]) -> dict[str, set[str]]:
    """The values each source has in any of `answers`, one per store."""
    found: dict[str, set[str]] = {}
    for answer in answers:
        for source, values in answer.items():
            found.setdefault(source, set()).update(values)
    return found


class _IndexPruning:
    """Pruning operations over an Indexer's source inventory and store."""

    if TYPE_CHECKING:
        _store: PgVectorStore
        _shadow: ShadowIndexTarget | None
        _allow_prune: bool
        _max_prune_fraction: float
        _env: dict[str, str]

    def _record_pruned_chunks(self, vanished: list[str]) -> None:
        """Record, before the rows go, the chunk ids each vanished source loses.

        A forget decides which facts it may retract for good; a memo merely pruned is a state, so
        a card of its chunk survives a later forget of another memo, and that is told from a memo
        forgotten earlier only by this positive record (owner decision 2026-11-06, CCA STAKES-001
        of run 20261105T225204Z). Ids and file names only, never text. A generation store keeps the
        name rule. The names are read before the ids, so a memo deleted between the two leaves no
        record instead of one without its names.
        """
        names = self._read_by_source("names_to_record", vanished)
        self._append_chunk_records(self._held_chunk_ids(vanished), names)

    def _held_chunk_ids(self, sources: list[str]) -> dict[str, set[str]]:
        """The chunk ids each source holds in the store and the shadow."""
        return self._read_by_source("chunk_ids_for_sources", sources)

    def _read_by_source(self, method: str, sources: list[str]) -> dict[str, set[str]]:
        """What `method` answers for each source in the store and the shadow, joined."""
        return _joined(self._read_each(method, sources))

    def _read_each(self, method: str, sources: list[str]) -> list[Any]:
        """What `method` answers for `sources` in the store, then in the shadow; nothing where the
        stores cannot read or record it (`_record_pruned_chunks`)."""
        from recall.fact_retraction import chunk_targets

        if not callable(getattr(self._store, "append_audit_event", None)):
            return []
        targets = chunk_targets(self._store, self._shadow.store if self._shadow is not None else None)
        reads = [getattr(target, method, None) for target in targets]
        return [read(sorted(sources)) for read in reads if callable(read)]

    def _append_chunk_records(self, removed: dict[str, set[str]], names: dict[str, set[str]]) -> None:
        """Record the chunk ids each source loses, and the file `names` its rows carry: once they are
        gone, only this tells that a bare name also stood for this memo (`sources_once_named`), and
        whether a source policy's index gave them (`names_to_record`).

        `names` were read before the ids in `removed`, and are read again here: a memo another writer
        renamed in between is recorded under both names, and one it deleted keeps the first. A source
        written since the first read and deleted before this one is named by itself, as one of unknown
        name."""
        from recall.chunk_records import PRUNE_SOURCE_CHUNKS

        if not removed:
            return
        names = _joined([names, self._read_by_source("names_to_record", list(removed))])
        for source in sorted(removed):
            self._store.append_audit_event(
                PRUNE_SOURCE_CHUNKS,
                {
                    "chunk_ids": sorted(removed[source]),
                    "names": sorted(names.get(source, {source})),
                    "aliases": sorted(names.get(source, set()) - {source}),
                },
                source_uri=source,
            )

    @contextmanager
    def _recording_lost_chunks(self, sources: list[str], chunks: list[Chunk]) -> Iterator[None]:
        """Replace the rows of `sources` with `chunks` inside this block.

        A memo indexed again with fewer chunks loses the ids of the others, and a card citing one
        would read as forgotten once the memo is pruned (CCA STAKES-002 of run 20261222T093725Z).
        They are recorded as a prune records a memo's, under the same shared erasure lock, read
        again inside it; a record that fails fails the write, with the rows kept. The lock comes
        before the migration outbox's, as a forget takes them. Only ids lost under the same
        absolute source: rows another root held for the same project file are not recorded.

        A memo indexed again from another root gets another file name in the same chunk ids, so the
        names it loses are recorded too, or the old one would later seem to stand for another memo
        only (CCA BUG-002 of run 20261223T123329Z). Knowing it costs an index that loses nothing
        one more read of each store, for the whole batch. Under the lock one read of the rows gives
        the renamed memos and every name recorded, so no other writer comes between the two (CCA
        FA-2-4 of the same run).
        """
        from recall.supersession_records import erasure_subjects, names_to_record

        kept = {chunk.id for chunk in chunks}
        given = erasure_subjects([(chunk.source, chunk.metadata.get("file")) for chunk in chunks])

        def lost() -> dict[str, set[str]]:
            held = self._held_chunk_ids(sources)
            return {source: ids - kept for source, ids in held.items() if ids - kept}

        def renamed(held: dict[str, set[str]]) -> dict[str, set[str]]:
            # A source given no chunk loses them all, so the record of its lost chunks has its names.
            return {source: names - given[source] for source, names in held.items()
                    if source in given and names - given[source]}

        if not (lost() or renamed(self._read_by_source("erasure_subjects", sources))):
            yield
            return
        from recall.chunk_records import RENAME_SOURCE
        from recall.fact_retraction import fact_ledger_for
        from recall.provenance_controller import erasure_lock_for

        with erasure_lock_for(fact_ledger_for(self._store, self._env), shared=True):
            rows = self._read_each("_erasure_subject_rows", sources)
            names = _joined(map(names_to_record, rows))
            for source in sorted(renamed(erasure_subjects([row[:2] for held in rows for row in held]))):
                leaving = names[source] - given[source]
                self._store.append_audit_event(RENAME_SOURCE, {"names": sorted(leaving)}, source_uri=source)
            self._append_chunk_records(lost(), names)
            yield

    def _prune_vanished(
        self, root: Path, files: list[Path], known: dict[str, str], *, key_root: Path | str | None = None
    ) -> int:
        """Delete rows for files that are gone from disk, scoped to `root`.

        A deleted file is never replaced and never removed: its chunks stay indexed forever. That
        is not a performance bug — the trust layer goes on serving a deleted memory with verdict
        `ok`.

        Scoped to the indexed root, because `source` is an absolute path and a corpus may be
        indexed in several roots; pruning everything absent from THIS glob would delete the
        others' rows on every run.

        A pruned memo counts as forgotten for supersession (owner decision, 2026-10-23): the
        delete leaves its `SupersessionRecord`, so what it superseded stays retired while its file
        is gone, and a restored file decides again with its own claims. For facts it is a state:
        its chunk ids are recorded (`_record_pruned_chunks`) under the fact ledger's erasure lock,
        shared, before the delete, so a later forget of another memo keeps its cards as evidence;
        a record that fails fails the prune, with the rows kept.

        "Gone from disk" is checked against the disk, not inferred from absence from `files`.
        Those are different questions: `files` is what THIS run's glob matched, and the glob
        varies between runs on one root (`--glob '**/*.py'` for code, the default for markdown,
        sharing a table because `--table` defaults to the same name). Inferring deletion from a
        set difference deletes the other glob's rows, and the fraction guard below does not catch
        it whenever those rows are a minority of the corpus. A file the scan merely could not
        reach — an unreadable directory, a symlink outside the root — is likewise not a deletion.
        """
        vanished = prunable_sources(
            root, files, known, allow_prune=self._allow_prune, max_prune_fraction=self._max_prune_fraction,
        )
        if not vanished:
            return 0

        _log.info("pruning %d file(s) no longer on disk under %s", len(vanished), root)
        # An assistant memo deleted by hand is forgotten here: its request journal hashes go
        # before its rows, so a journal that cannot be rewritten fails this index with the rows
        # still in place and the next one tries again.
        from recall.fact_retraction import fact_ledger_for
        from recall.lite.memo_requests import forget_memo_requests
        from recall.provenance_controller import erasure_lock_for
        from recall.store import PgVectorStore

        postgres = isinstance(self._store, PgVectorStore)
        ledger = fact_ledger_for(self._store, self._env) if postgres else None
        journal_root = Path(key_root).resolve() if key_root is not None else root
        forget_memo_requests(vanished, index_roots={source: [str(journal_root)] for source in vanished})

        # Held shared from the chunks it records to the delete, as a forget holds it exclusively
        # from its plan to its delete: a prune that read a memo's chunks while a forget erased
        # them would record a prune after that forget, and its card would then outlive every
        # later forget (CCA STAKES-001 of run 20261106T212835Z). Read again under the lock, a
        # memo a forget took first has no chunks left to record.
        # The Indexer's own environment, as the forget passes its runtime one: a controller DSN
        # resolved from a secret is not in os.environ, and a lock taken on another database would
        # exclude nothing (owner decision 2026-11-07).
        if not postgres:
            ledger = fact_ledger_for(self._store, self._env)
        with erasure_lock_for(ledger, shared=True):
            self._record_pruned_chunks(vanished)
            if self._shadow is not None:
                self._store.delete_sources_across(
                    [self._store.table, self._shadow.store.table], vanished
                )
            else:
                self._store.delete_sources(vanished)
        return len(vanished)
