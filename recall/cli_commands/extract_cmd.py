"""Parser and handlers for filesystem-only claim extraction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from recall.lint import DEFAULT_GLOB

from recall.cli_commands._shared import _positive_int

if TYPE_CHECKING:
    from recall.truth_extraction._engine import ExtractionEngine
    from recall.truth_extraction._sqlite_cache import SqliteExtractionCache

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_extract(sub)


def _register_extract(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # No `_opens_db`: extraction is an ingest-side filesystem concern and never connects. The
    # set of DB-opening commands is derived from these declarations, so leaving it off IS the
    # answer to the question that guard asks, not an omission.
    p_extract = sub.add_parser(
        "extract",
        help="extract structured truth claims from memo prose (no DB needed; writes nothing)",
    )
    p_extract.set_defaults(func=_run_extract)
    extract_sub = p_extract.add_subparsers(dest="extract_cmd", required=True)
    # `description` as well as `help`: `help` shows in the PARENT's listing, `description` in
    # this subparser's own `--help`, which is where someone checks what it will do to their
    # files. Stating "writes nothing" only in the parent listing leaves that question
    # unanswered exactly where it gets asked.
    _extract_run_blurb = (
        "Extract claims from a corpus. This writes nothing: it has no --apply, because "
        "declaring a claim needs a named human at `recall rewrite apply`. Review with "
        "`recall rewrite plan`."
    )
    p_extract_run = extract_sub.add_parser(
        "run", help=_extract_run_blurb, description=_extract_run_blurb
    )
    p_extract_run.add_argument("path")
    p_extract_run.add_argument("--glob", default=DEFAULT_GLOB)
    p_extract_run.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="read at most this many files. Targets still resolve against the WHOLE corpus, "
        "so sampling does not change the answers.",
    )
    p_extract_run.add_argument(
        "--recheck",
        action="store_true",
        help="re-call the engine on cached keys and report the mismatch rate, to MEASURE "
        "whether determinism holds rather than assume it (needs --cache)",
    )
    # A PATH again, now that there is a store behind it. It was briefly a boolean, because an
    # earlier version accepted a path, ignored it entirely and built a process-local cache, so
    # nothing was written to PATH and a second run hit nothing. Advertising a persistence that
    # does not exist is worse than not offering it; the flag came back when the persistence did.
    p_extract_run.add_argument(
        "--cache",
        default=None,
        metavar="PATH",
        help="persist extraction results at PATH, so re-ingesting an unchanged memo does not "
        "re-pay for it. Also what makes --recheck possible.",
    )
    _status_vocabulary_help = (
        "comma-separated lifecycle words this corpus uses, e.g. Final,Rejected,Deferred. "
        "Defaults to the memo set. Matching is case-insensitive and the spelling given here "
        "is what is stored. This does NOT widen what `recall rewrite` may write."
    )
    p_extract_run.add_argument(
        "--status-vocabulary", default=None, metavar="W,X,Y", help=_status_vocabulary_help
    )
    _extract_show_blurb = (
        "Show the claims and refusals for a single file. Targets are resolved against the "
        "file's own directory, not against the file alone. This writes nothing."
    )
    p_extract_show = extract_sub.add_parser(
        "show", help=_extract_show_blurb, description=_extract_show_blurb
    )
    p_extract_show.add_argument("file")
    p_extract_show.add_argument("--glob", default=DEFAULT_GLOB)
    p_extract_show.add_argument(
        "--status-vocabulary", default=None, metavar="W,X,Y", help=_status_vocabulary_help
    )


def _parse_status_vocabulary(raw: str | None) -> tuple[str, ...] | None:
    """Parse `--status-vocabulary`. `None` means the shipped memo set.

    The split is the flag's SHAPE; every judgement about the result belongs to
    `coerce_status_vocabulary`, which already refuses an empty list, a bare string, blank and
    non-str entries and casefold collisions, and which strips. Deliberately NOT the labelling
    runner's `tuple(v.strip() for v in raw.split(",") if v.strip())`: that comprehension swallows
    exactly the blanks the coercion exists to refuse, so `Final,,Rejected` would pass quietly and
    `,` would collapse to an empty vocabulary — which refuses every status claim at a BATCH rung,
    the original defect re-entered through the flag added to remove it.
    """
    if raw is None:
        return None
    from recall.truth_extraction.types import coerce_status_vocabulary

    try:
        return coerce_status_vocabulary(raw.split(","))
    except ValueError as exc:
        print(f"recall extract: --status-vocabulary: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _run_extract(args: argparse.Namespace) -> None:
    """`recall extract run|show`. Reads the corpus, writes nothing, never opens the database.

    Extraction is OFF unless `RECALL_TRUTH_EXTRACTION` is set, like every optional model stage, and an
    unknown engine name is refused rather than downgraded to the deterministic one: silently
    running a different engine than the one named would make the audit record wrong about how a
    claim was produced.
    """
    engine = _extraction_engine()

    # Parsed BEFORE the path check and before the glob, because it depends on nothing about the
    # corpus. The sibling `--recheck` check below carries the same reasoning from the other
    # direction: a flag error knowable at parse time must not arrive after a corpus of model
    # calls has been paid for, under a complete-looking report.
    status_vocabulary = _parse_status_vocabulary(args.status_vocabulary)

    # Validate flag combinations before globbing or reading the corpus. This error is known
    # from the parsed arguments alone, so reading every selected memo first only wastes I/O.
    if getattr(args, "recheck", False) and getattr(args, "cache", None) is None:
        print(
            "recall extract: --recheck needs --cache PATH; there is nothing to re-check "
            "against an empty cache",
            file=sys.stderr,
        )
        raise SystemExit(2)

    root = _extract_root(args)
    paths, corpus_paths = _extract_paths(args, root)
    corpus_root = root if root.is_dir() else root.parent
    documents, unreadable = _read_documents(paths, corpus_root)
    corpus_names = tuple(sorted(_corpus_key(p, corpus_root) for p in corpus_paths if p.is_file()))

    cache = _open_extraction_cache(args)
    try:
        _extract_and_print(engine, documents, unreadable, corpus_names, cache, status_vocabulary)
        if cache is not None and getattr(args, "recheck", False):
            _print_recheck(engine, documents, corpus_names, cache, status_vocabulary)

        # Dry run is the ONLY run. This command has no --apply, because declaring a claim needs a
        # named human at `recall rewrite apply`, not a flag here.
        print("nothing written — review with `recall rewrite plan`")
    finally:
        if cache is not None:
            _close_extraction_cache(cache)


def _extraction_engine() -> ExtractionEngine:
    """The configured extraction engine; exit 2 when extraction is off or the name is unknown."""
    from recall.truth_extraction import resolve_extraction_engine

    try:
        engine = resolve_extraction_engine()
    except (ValueError, ImportError) as exc:
        print(f"recall extract: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if engine is None:
        print(
            "recall extract: extraction is off. Set RECALL_TRUTH_EXTRACTION=1 to enable it. "
            "See docs/TRUTH_EXTRACTION_DESIGN.md for what it does and what it refuses.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return engine


def _extract_root(args: argparse.Namespace) -> Path:
    """The path `run` or `show` names, refused when it does not exist or `show` names no file."""
    root = Path(args.path if args.extract_cmd == "run" else args.file)
    if not root.exists():
        # Refused, not reported as an empty corpus. `0 claim(s) for review` on a typo reads as
        # "this corpus states nothing", which is the opposite of "I never looked". `lint` and
        # `check` both exit 2 here; this matches them.
        print(f"recall extract: no such path: {root}", file=sys.stderr)
        raise SystemExit(2)
    if args.extract_cmd == "show" and not root.is_file():
        print(f"recall extract show: not a file: {root}", file=sys.stderr)
        raise SystemExit(2)
    return root


def _glob_corpus(directory: Path, pattern: str) -> list[Path]:
    """`directory.glob(pattern)` sorted, with a bad pattern refused as exit 2."""
    # `Path.glob` raises ValueError on an empty pattern and NotImplementedError on an
    # absolute one. Neither is an OSError, so both escaped as a traceback.
    try:
        return sorted(directory.glob(pattern))
    except (ValueError, NotImplementedError, OSError) as exc:
        print(f"recall extract: --glob {pattern!r}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _extract_paths(args: argparse.Namespace, root: Path) -> tuple[list[Path], list[Path]]:
    """`(paths to read, the whole corpus targets resolve against)` for `run` or `show`."""
    if args.extract_cmd == "run":
        # The CORPUS is always the full glob. Slicing it with `--limit` shrinks the set a
        # supersession target resolves against, so a memo naming a real neighbour is refused
        # with "which is not a file in the corpus" about a file sitting right beside it. That
        # fabricated refusal reads exactly like a real one, and `--limit` is a sampling flag
        # whose entire purpose is to look at part of a corpus without changing the answers.
        corpus_paths = (
            _glob_corpus(root, args.glob) if root.is_dir() else _glob_corpus(root.parent, args.glob)
        )
        paths = corpus_paths if root.is_dir() else [root]
        if args.limit is not None:
            paths = paths[: args.limit]
    else:
        # `show` REPORTS one file but resolves targets against the corpus that file lives in,
        # for the same reason.
        paths = [root]
        corpus_paths = _glob_corpus(root.parent, args.glob)
    return paths, corpus_paths


def _corpus_key(path: Path, corpus_root: Path) -> str:
    """The name a file is known by in the extraction: its path relative to the corpus root."""
    from recall.frontmatter import encodable_name

    # Keyed by path relative to the corpus root, not by bare basename. The default glob is
    # recursive, so `legal/policy.md` and `eng/policy.md` collapsed onto one dict key: one
    # file was silently dropped, and the ladder's "matches N files in the corpus" refusal
    # could never fire, because the index had deduplicated the ambiguity away.
    #
    # `encodable_name` for the same reason it is in `rewrite._key`: a filename that is not
    # valid UTF-8 is a lone surrogate here, and it flows into the prompt, the cache key and
    # the report. Each of those was hardened separately; the boundary is one place.
    try:
        return encodable_name(path.relative_to(corpus_root).as_posix())
    except ValueError:
        return encodable_name(path.name)


def _read_documents(
    paths: list[Path], corpus_root: Path
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The text of every readable file, and `(name, reason)` for each one that is not."""
    documents: dict[str, str] = {}
    unreadable: list[tuple[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            documents[_corpus_key(path, corpus_root)] = path.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError) as exc:
            # Per file, and note `UnicodeDecodeError` is a ValueError, NOT an OSError. One memo
            # that is not UTF-8 aborted the whole run and discarded every file already decoded.
            # `lint.py` and `fix.py` both catch the pair and keep going.
            unreadable.append((_corpus_key(path, corpus_root), str(exc)))
    return documents, unreadable


def _open_extraction_cache(args: argparse.Namespace) -> SqliteExtractionCache | None:
    """The `--cache` store, or None; a path that is not an extraction cache exits 2."""
    if getattr(args, "cache", None) is None:
        return None
    from recall.truth_extraction._sqlite_cache import (
        ExtractionCacheRefused,
        SqliteExtractionCache,
    )

    try:
        return SqliteExtractionCache(args.cache)
    except ExtractionCacheRefused as exc:
        # Refused at OPEN, before a single memo is read, because the alternative is
        # discovering halfway through a corpus that the path was somebody else's database.
        print(f"recall extract: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _extract_and_print(
    engine: ExtractionEngine,
    documents: dict[str, str],
    unreadable: list[tuple[str, str]],
    corpus_names: tuple[str, ...],
    cache: SqliteExtractionCache | None,
    status_vocabulary: tuple[str, ...] | None,
) -> None:
    """Run the extraction and print every claim, refusal and unreadable file, then the totals."""
    from recall.truth_extraction.extract import extract_corpus_claims_for_report

    extractions = extract_corpus_claims_for_report(
        documents,
        engine=engine,
        corpus_names=corpus_names,
        cache=cache,
        status_vocabulary=status_vocabulary,
    )
    for name, reason in unreadable:
        print(f"  UNREADABLE {name}: {reason}")
    for item in extractions:
        for claim in item.claims:
            print(f"  {item.file}: {claim.kind}")
            print(f"      quote {claim.quote!r}")
        for refusal in item.rejections:
            print(f"  SKIP {item.file}: {refusal.rung}: {refusal.reason}")
        if item.batch_rejection is not None:
            print(
                f"  REFUSED {item.file}: {item.batch_rejection.rung}: "
                f"{item.batch_rejection.reason}"
            )
    total = sum(len(item.claims) for item in extractions)
    print(f"\n{len(documents)} file(s) read, {total} claim(s) for review")
    if status_vocabulary is not None:
        # Named only when it is not the default: two runs whose outputs differ have nothing
        # on screen saying why otherwise. The parenthetical is why: this report is the ONLY
        # place a custom vocabulary is honoured. `recall rewrite` extracts under the shipped
        # set regardless, so a status claim printed above can vanish from `rewrite plan`
        # with nothing else on screen to explain it, right after this command's own closing
        # line says "review with `recall rewrite plan`".
        print(
            f"status vocabulary: {', '.join(status_vocabulary)} "
            "(measurement only; recall rewrite still writes the shipped set)"
        )


def _print_recheck(
    engine: ExtractionEngine,
    documents: dict[str, str],
    corpus_names: tuple[str, ...],
    cache: SqliteExtractionCache,
    status_vocabulary: tuple[str, ...] | None,
) -> None:
    """`--recheck`: re-call the engine on every cached key and print the mismatch rate."""
    from recall.truth_extraction._cache import recheck_cached_extractions

    # The SAME `corpus_names` the extraction ran with. `extraction_cache_key` hashes them,
    # so passing the document keys instead produced a different key for every file, every
    # lookup missed, and the report read "0 checked, rate not measured" without saying why.
    report = recheck_cached_extractions(
        documents,
        engine=engine,
        corpus_names=corpus_names,
        cache=cache,
        # The SAME vocabulary the extraction ran with, for the same reason as
        # `corpus_names`: it is in the cache key AND the prompt. Omitted, every lookup
        # misses and the report reads `checked=0` — a determinism measurement that
        # silently became a non-measurement.
        status_vocabulary=status_vocabulary,
    )
    rate = "not measured" if report.mismatch_rate is None else f"{report.mismatch_rate:.3f}"
    print(
        f"recheck: {report.checked} checked, {report.mismatched} mismatched, "
        f"{report.errored} errored, rate {rate}"
    )


def _close_extraction_cache(cache: SqliteExtractionCache) -> None:
    """Report a degraded cache's counters and close it; runs on every exit path of a run."""
    # try/finally in the caller, so the counters are REPORTED and the sqlite connection closed
    # on every exit path. Doing it only after the last print meant any exception in
    # extraction, printing or recheck leaked the connection and, worse, skipped the
    # one line that makes a silently degraded cache visible.
    if cache.write_failures or cache.corrupt or cache.stale:
        # Read directly, not through getattr with a default: a renamed counter must
        # break a test, not quietly report a degraded run as clean.
        print(
            f"cache: {cache.write_failures} write failure(s), "
            f"{cache.corrupt} unusable, {cache.stale} from an older cache version"
        )
    cache.close()
