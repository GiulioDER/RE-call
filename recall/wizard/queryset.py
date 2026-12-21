"""Read the wizard's corpus and expose the shared calibration query-set operations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from recall.calibration_queryset import (
    DEFAULT_PER_CLASS as DEFAULT_PER_CLASS,
    MIN_PER_CLASS as MIN_PER_CLASS,
    QuerySetError as QuerySetError,
    canonicalize as canonicalize,
    generate_offline as generate_offline,
    offtopic_subjects_absent_from as offtopic_subjects_absent_from,
    prepare_for_calibration as prepare_for_calibration,
    require_balance as require_balance,
)
from recall.chunking import chunk_text
from recall.lint import DEFAULT_GLOB
from recall.observability import get_logger
from recall.query_text import (
    ANSWERABLE_TEMPLATES as ANSWERABLE_TEMPLATES,
    STOPWORDS as STOPWORDS,
    distinctive_terms as distinctive_terms,
    document_frequency as document_frequency,
    heading_of as heading_of,
    is_prose as is_prose,
    word_tokens as word_tokens,
)

_log = get_logger("wizard.queryset")


def chunks_from_directory(
    root: str | Path,
    glob: str = DEFAULT_GLOB,
    chunker: "Callable[[str], list[str]] | None" = None,
) -> list[str]:
    """Every chunk of the corpus at `root`, chunked exactly as indexing will chunk it.

    `chunker` defaults to `chunk_text` and MUST be the callable the generation will actually be
    built with. A caller indexing code with `chunk_code` while generating queries from `chunk_text`
    breaks the invariant this docstring states two paragraphs down, and it breaks it invisibly:
    measured on this repository's own `pipeline.py`, the two produce 20 chunks against 8 with no
    exact string in common, so every "answerable" query would be generated from text that is not in
    the index it is about to be measured against.

    `chunk_text` rather than a local splitter: a query generated from text that was never a chunk
    cannot retrieve that chunk, so the two must be the same function and not merely similar ones.
    """
    from recall.index_discovery import candidate_files

    root_path = Path(root)
    if not root_path.exists():
        # Checked first so the message names the real problem. `candidate_files` reaches its
        # non-directory branch for any path that fails `is_dir()`, including one that does not
        # exist, and then blames the glob for a missing directory.
        raise QuerySetError(f"{str(root_path)!r} does not exist")
    try:
        files = candidate_files(root_path, glob)
    except ValueError as exc:
        raise QuerySetError(str(exc)) from exc

    chunks: list[str] = []
    split = chunker if chunker is not None else chunk_text
    unreadable: list[str] = []
    vanished = 0
    for file in files:
        try:
            body = file.read_text(encoding="utf-8", errors="replace")
        except (FileNotFoundError, NotADirectoryError) as exc:
            # Raced away between the walk and the read, so it is not part of the corpus. Skipped
            # rather than fatal, matching `recall.index.Indexer.index_path`, because a wizard
            # is pointed at a live user directory where an editor swap file or a cloud-sync
            # placeholder can vanish mid-run, and aborting the whole install over one is worse
            # than generating questions from the rest.
            #
            # Logged AND counted, which is the rest of what `index_path` does and what a bare
            # `continue` here dropped. A half-vanished corpus that generated questions from the
            # remainder with no signal is the same silence this function refuses elsewhere.
            _log.warning("skipping %s: it vanished before it could be read (%s)", file, exc)
            vanished += 1
            continue
        except OSError as exc:
            # Everything else IS collected. A permission error or an I/O error means the file is
            # still there and still part of the corpus, so skipping it would let a partly
            # unreadable corpus shrink in silence and the sampling below would run on a corpus the
            # caller never learned was truncated.
            unreadable.append(f"{file} ({type(exc).__name__})")
            continue
        anchored = getattr(split, "pieces", None)
        if callable(anchored):
            # The code chunker splits a `.py` file on its symbols only when it is told the file,
            # as the generation build tells it. Only the texts are kept: the anchor is index
            # metadata, and the suffix is all the name decides about the text.
            chunks.extend(piece for piece, _ in anchored(body, file=file.name, repo=None))
        else:
            chunks.extend(split(body))

    if unreadable:
        shown = ", ".join(unreadable[:3])
        more = f" and {len(unreadable) - 3} more" if len(unreadable) > 3 else ""
        raise QuerySetError(
            f"{len(unreadable)} of {len(files)} file(s) under {str(root_path)!r} could not be "
            f"read: {shown}{more}. A corpus that is partly unreadable would silently generate "
            "questions about only the readable part."
        )
    if not chunks:
        # The vanished count is named here, because without it an unmounted share or an offline
        # cloud-sync folder — where every file is found by the walk and gone by the read — reports
        # as a glob mismatch and sends the reader to fix a pattern that was correct.
        raced = (
            f" ({vanished} of {len(files)} file(s) disappeared while being read)" if vanished else ""
        )
        raise QuerySetError(
            f"no chunks under {str(root_path.resolve())!r} matching {glob!r}{raced}, so there is "
            "nothing to build answerable questions from."
        )
    return chunks
