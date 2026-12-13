"""Prune vanished sources and record the facts needed for later erasure."""

from __future__ import annotations

import os
import stat as stat_module
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from recall.errors import RecallError
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.index import ShadowIndexTarget
    from recall.store import PgVectorStore

_log = get_logger("index")


#: Refuse to prune when a single run would delete at least this fraction of the sources already
#: indexed under the root. Re-indexing deletes rows for files that are gone from disk, which is
#: correct when a memo was really deleted and catastrophic when the corpus merely wasn't there:
#: an unmounted volume, a half-finished sync, a path that still resolves. Those cases are
#: indistinguishable from "the author deleted everything" at the filesystem level, so the only
#: safe reading of a mass disappearance is that something is wrong. Overridable per-run.
DEFAULT_MAX_PRUNE_FRACTION = 0.5
#: ...but only once the corpus is big enough for a fraction to mean anything. Deleting one of two
#: memos is 50% and entirely routine; the guard must not make small corpora unusable. Below this
#: many known sources, pruning proceeds unguarded — the blast radius is a handful of files that a
#: re-index restores.
PRUNE_GUARD_MIN_SOURCES = 5


def _prune_fraction_from_env(env: Mapping[str, str] | None = None) -> float:
    """`RECALL_MAX_PRUNE_FRACTION`, bounded to (0, 1]; anything malformed falls back to default.

    Read per-Indexer rather than at import so a test (or a long-lived process) can change it
    without reloading the module. Values outside the range are ignored rather than clamped: a
    caller who wrote `50` meant 50 percent, and silently treating it as "never guard" would
    disable the protection at exactly the moment someone was trying to configure it.
    """
    source = os.environ if env is None else env
    raw = source.get("RECALL_MAX_PRUNE_FRACTION")
    if raw is None:
        return DEFAULT_MAX_PRUNE_FRACTION
    try:
        value = float(raw)
    except ValueError:
        _log.warning("ignoring malformed RECALL_MAX_PRUNE_FRACTION=%r", raw)
        return DEFAULT_MAX_PRUNE_FRACTION
    if not (0.0 < value <= 1.0) or value != value:  # NaN fails the range test too, explicitly
        _log.warning(
            "ignoring out-of-range RECALL_MAX_PRUNE_FRACTION=%r (expected 0 < f <= 1)", raw
        )
        return DEFAULT_MAX_PRUNE_FRACTION
    return value


class PruneGuardTripped(RuntimeError, RecallError):
    """A re-index would have deleted most of the corpus, so nothing was deleted.

    Deliberately NOT a ValueError: the caller passed a perfectly valid path. What is wrong is the
    state of the filesystem it points at, and the two deserve different handling.
    """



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
        of run 20261105T225204Z). Ids only, never text, read in one query per store. A generation
        store keeps the name rule.
        """
        from recall.chunk_records import PRUNE_SOURCE_CHUNKS
        from recall.fact_retraction import chunk_targets

        targets = [
            target for target in chunk_targets(self._store, self._shadow.store if self._shadow is not None else None)
            if callable(getattr(target, "chunk_ids_for_sources", None))
        ]
        append = getattr(self._store, "append_audit_event", None)
        if not targets or not callable(append):
            return
        found: dict[str, set[str]] = {}
        for target in targets:
            for source, ids in target.chunk_ids_for_sources(sorted(vanished)).items():
                found.setdefault(source, set()).update(ids)
        for source in sorted(found):
            append(PRUNE_SOURCE_CHUNKS, {"chunk_ids": sorted(found[source])}, source_uri=source)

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
        def under_root(source: str) -> bool:
            try:
                # Selects the stored sources a prune may remove; no file is read.
                # ast-grep-ignore: containment-via-confined
                return Path(source).is_relative_to(root)
            except (OSError, ValueError):  # pragma: no cover - unparsable stored path
                return False

        def gone_from_disk(source: str) -> bool:
            # `os.stat` directly, classified by errno — NOT `Path.exists()`. On Python >= 3.12
            # `Path.exists()` delegates to `os.path.exists`, which swallows every OSError and
            # ValueError and returns False, so "I could not stat this" and "this file is gone"
            # become the same answer and an `except OSError` around it can never fire. That
            # collapses the distinction this function exists to draw: an unreadable parent
            # directory (EACCES), a dropped network mount (EIO/ESTALE) or a symlink loop
            # (ELOOP) would be read as a deletion and the rows would go. Only ENOENT and
            # ENOTDIR mean the file is actually gone; every other error means unreachable,
            # which is not a deletion. A successful stat of a non-regular path also proves
            # that the previously indexed file is gone, even though its name still exists.
            try:
                found = os.stat(source)
            except (FileNotFoundError, NotADirectoryError):
                return True
            except (OSError, ValueError):
                return False
            if stat_module.S_ISREG(found.st_mode):
                return False
            try:
                # Selects the stored sources a prune may remove; no file is read.
                # ast-grep-ignore: containment-via-confined
                return Path(source).resolve().is_relative_to(root)
            except (OSError, ValueError, RuntimeError):
                return False

        present = {str(f) for f in files}
        # One pass, one definition of "under this root". The guard below divides by this set, so
        # computing it a second way is how the numerator and denominator drift apart.
        indexed_here = [s for s in known if under_root(s)]
        vanished = [s for s in indexed_here if s not in present and gone_from_disk(s)]
        if not vanished:
            return 0

        # Guard BEFORE the delete, against the set scoped to this root — not the whole table, or a
        # second corpus indexed elsewhere would dilute the fraction and mask a total wipe of this
        # one.
        if len(indexed_here) >= PRUNE_GUARD_MIN_SOURCES and not self._allow_prune:
            fraction = len(vanished) / len(indexed_here)
            if fraction >= self._max_prune_fraction:
                raise PruneGuardTripped(
                    f"refusing to prune {len(vanished)} of {len(indexed_here)} indexed source(s) "
                    f"({fraction:.0%}) under {str(root)!r} — nothing was deleted. Files that are "
                    f"gone from disk are normally removed from the index, but a disappearance "
                    f"this large usually means the corpus is missing rather than deleted "
                    f"(unmounted volume, interrupted sync, wrong path). Confirm the files are "
                    f"really gone, then re-run with allow_prune=True (CLI: --allow-prune). "
                    f"RECALL_MAX_PRUNE_FRACTION (currently {self._max_prune_fraction:g}) tunes "
                    f"how large a disappearance is tolerated, but cannot disable the guard."
                )

        _log.info("pruning %d file(s) no longer on disk under %s", len(vanished), root)
        # An assistant memo deleted by hand is forgotten here: its request journal hashes go
        # before its rows, so a journal that cannot be rewritten fails this index with the rows
        # still in place and the next one tries again.
        from recall.fact_retraction import fact_ledger_for
        from recall.lite.assistant_memos import forget_memo_requests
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
