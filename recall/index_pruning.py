"""Find vanished sources and enforce the mass-deletion guard before pruning."""

from __future__ import annotations

import os
import stat as stat_module
from collections.abc import Mapping
from pathlib import Path

from recall.errors import RecallError
from recall.observability import get_logger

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


def prunable_sources(
    root: Path, files: list[Path], known: dict[str, str], *, allow_prune: bool, max_prune_fraction: float,
) -> list[str]:
    """Find absent or non-file sources under this root, refusing suspicious mass deletions."""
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
        return []

    # Guard BEFORE the delete, against the set scoped to this root — not the whole table, or a
    # second corpus indexed elsewhere would dilute the fraction and mask a total wipe of this
    # one.
    if len(indexed_here) >= PRUNE_GUARD_MIN_SOURCES and not allow_prune:
        fraction = len(vanished) / len(indexed_here)
        if fraction >= max_prune_fraction:
            raise PruneGuardTripped(
                f"refusing to prune {len(vanished)} of {len(indexed_here)} indexed source(s) "
                f"({fraction:.0%}) under {str(root)!r} — nothing was deleted. Files that are "
                f"gone from disk are normally removed from the index, but a disappearance "
                f"this large usually means the corpus is missing rather than deleted "
                f"(unmounted volume, interrupted sync, wrong path). Confirm the files are "
                f"really gone, then re-run with allow_prune=True (CLI: --allow-prune). "
                f"RECALL_MAX_PRUNE_FRACTION (currently {max_prune_fraction:g}) tunes "
                f"how large a disappearance is tolerated, but cannot disable the guard."
            )
    return vanished
