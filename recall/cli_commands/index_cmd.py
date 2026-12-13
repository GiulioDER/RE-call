from __future__ import annotations

import argparse
from typing import TYPE_CHECKING
from recall.cache import default_cache
from recall.context import context_policy_for_profile
from recall.embeddings import Embedder, embedding_profile_id
from recall.index import (
    DEFAULT_INDEX_GLOB,
    IndexStats,
    Indexer,
    MAX_BATCH_CHUNKS,
    PruneGuardTripped,
    head_commit,
)
from recall.index_lock import ConcurrentIndex
from recall.backends import open_legacy_store, write_session
from recall.lite import LiteStore, LiteWriterBusy, is_lite_dsn, lite_dsn_path
from recall.lite.writer_lock import queued_notice
from recall.security_policy import access_context_from_environment, load_source_policy
from recall.cli_commands._shared import (
    _lite_embedder_spec,
    _make_embedder,
    _refuse_unbound_embedder,
    _positive_int,
    _runtime_route,
)

if TYPE_CHECKING:
    from recall.store import PgVectorStore

def _batch_chunks(value: str) -> int:
    number = _positive_int(value)
    if number > MAX_BATCH_CHUNKS:
        raise argparse.ArgumentTypeError(
            f"must be at most {MAX_BATCH_CHUNKS}, got {number}"
        )
    return number

def _index_summary(stats: IndexStats) -> str:
    """Format indexing counts, including files refused before they were stored."""
    summary = f"indexed {stats.chunks} chunks from {stats.files} files"
    if stats.skipped:
        summary += f", {stats.skipped} unchanged"
    if stats.deleted:
        summary += f", pruned {stats.deleted} source(s) no longer on disk"
    if stats.undecodable:
        summary += f", skipped {stats.undecodable} file(s) whose contents are not UTF-8"
    if stats.unrepresentable:
        summary += f", skipped {stats.unrepresentable} file(s) whose NAME is not UTF-8"
    if stats.forgotten:
        summary += f", left out {stats.forgotten} file(s) you forgot (index one by name to bring it back)"
    return summary

def _register_index(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_index = sub.add_parser(
        "index",
        help="index a folder of supported documents or code",
        description=(
            "Read a folder, chunk and embed what is in it, and write the chunks into --table for "
            "--tenant. Incremental: a file whose content hash is unchanged is skipped, and a file "
            "under the indexed folder that has vanished from disk is PRUNED; rows indexed from "
            "other folders are left alone. The embedder must be the same one the table was built with; a mismatch in "
            "width is refused, and a mismatch in model at the same width is not detectable here. "
            "Against a sqlite:/// Lite store the default is the embedder it recorded: a different "
            "RECALL_EMBEDDER is refused, and a different --embedder is used with a warning and "
            "becomes the store's recorded embedder."
        ),
    )

    p_index.set_defaults(_opens_db=True, func=_cmd_index)
    p_index.add_argument("path")
    p_index.add_argument(
        "--glob",
        default=DEFAULT_INDEX_GLOB,
        help="file glob to index, for example '**/*.md'. Default: supported documents and code. "
             "Code is chunked as plain text here; `recall generation build --chunker code` "
             "chunks Python by symbol.",
    )
    p_index.add_argument(
        "--project",
        default=None,
        help="stamp every chunk with the project that produced it. Not inferred from the path: a "
             "directory name is not a project, and a guessed value reads as authoritative while "
             "being wrong in every worktree.",
    )
    p_index.add_argument(
        "--no-commit-stamp",
        action="store_true",
        help="do not record the repository's HEAD on each chunk. The commit is what makes a stale "
             "chunk DETECTABLE rather than merely suspected, and it cannot be reconstructed later.",
    )
    p_index.add_argument(
        "--batch-chunks",
        type=_batch_chunks,
        default=None,
        help="chunks to embed per batch. Bounds the embedder's peak allocation: fastembed pads a "
             "batch to its longest member, so a large batch of long chunks asks onnxruntime for "
             "gigabytes and fails PARTWAY THROUGH a run. Defaults to RECALL_INDEX_BATCH_CHUNKS if "
             "the host sets one, else 64.",
    )
    p_index.add_argument(
        "--allow-prune",
        action="store_true",
        help="override this run's prune guard after confirming the files are gone. For a folder "
        "with at least five previously indexed files, the guard refuses to prune at or above "
        "RECALL_MAX_PRUNE_FRACTION (default 0.5) of those files.",
    )

def _cmd_index(args: argparse.Namespace) -> None:
    route = _runtime_route(args)
    name, profile, switched = args.embedder, "", False
    binding = None
    if is_lite_dsn(args.dsn):
        # A lite file records the embedder it was built with; the global default (RECALL_EMBEDDER,
        # else fastembed) knows nothing of it (CCA DAT-007).
        from recall.lite.inspect import lite_file_meta
        from recall.lite.refresh import RecordedEmbedderBinding

        db = lite_dsn_path(args.dsn)
        meta = lite_file_meta(db) or {}
        binding = RecordedEmbedderBinding.from_meta(meta)
        recorded = binding.spec
        choice = _lite_embedder_spec(
            args, recorded, db, force=False,
            how_to_switch="re-embed it with `recall lite refresh --force`",
            recorded_profile=binding.profile,
        )
        name, profile, switched = choice.spec, choice.profile, choice.switched
        name = name or args.embedder
        bound = binding.model
    embedder = _make_embedder(name)
    if is_lite_dsn(args.dsn):
        _refuse_unbound_embedder(embedder, bound, db, args, switched=switched)
    if route.uses_generation:
        raise SystemExit(
            f"{route.describe()}: local filesystem indexing is unavailable on the generation "
            "route; build from an immutable manifest"
        )
    security_policy = load_source_policy()
    security_context = (
        access_context_from_environment(args.tenant, purpose="indexing")
        if security_policy is not None
        else None
    )
    with open_legacy_store(
        args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
    ) as store:
        store.check_schema()
        # Stamped by default, opt OUT rather than opt in. A corpus indexed without a commit
        # cannot have one added afterwards, and the run that skips it is always the run nobody
        # was watching.
        commit = None if args.no_commit_stamp else head_commit(args.path)
        # Cached by default: re-indexing a corpus is the common case, most of a corpus is
        # unchanged between runs, and an unchanged chunk has one right vector. `RECALL_EMBED_CACHE`
        # names another path or switches it off; see `recall.cache.default_cache_path`.
        # A lite file's write lane is held for the whole run, calibration included, so two
        # sessions indexing one file take turns (`recall.lite.writer_lock`); Postgres has its own.
        try:
            with write_session(store, "index", on_queued=queued_notice("recall index")):
                if binding is not None and (refusal := binding.refusal_if_changed(db)) is not None:
                    raise SystemExit(f"recall index: {refusal}")
                with default_cache() as cache:
                    indexer = Indexer(
                        store,
                        embedder,
                        cache=cache,
                        context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
                        allow_prune=args.allow_prune,
                        project=args.project,
                        indexed_commit=commit,
                        batch_chunks=args.batch_chunks,
                        security_policy=security_policy,
                        security_context=security_context,
                        indexed_via="cli_index",
                    )
                    try:
                        stats = indexer.index_path(args.path, glob=args.glob)
                    except PruneGuardTripped as exc:
                        # The message carries the recovery instructions; a traceback would bury them.
                        raise SystemExit(str(exc)) from exc
                    except ConcurrentIndex as exc:
                        # Same reasoning: this is an expected outcome of two sessions closing at once,
                        # not a defect, and its message names the holder and what to do about it.
                        raise SystemExit(str(exc)) from exc
                    except (ValueError, PermissionError) as exc:
                        # A missing path, a file outside the scan or a source the policy denies:
                        # each message was written for the person running the command (it names
                        # `--glob` or the policy), so it is printed rather than buried in a
                        # traceback.
                        raise SystemExit(f"recall index: {exc}") from exc
                # Also on a store this command built, so the next plain index or refresh
                # resolves this embedder and refuses a different one (CCA ENV-003).
                record_spec = None
                if binding is not None and (switched or binding.spec is None or binding.profile is None):
                    record_spec = name
                _finish_index(store, embedder, stats, record_spec, profile)
        except LiteWriterBusy as exc:
            raise SystemExit(str(exc)) from exc

def _finish_index(
    store: PgVectorStore | LiteStore, embedder: Embedder, stats: IndexStats,
    record_spec: str | None, profile: str,
) -> None:
    """Report the committed index and finish upkeep even if output fails."""
    # `files` counts what was RE-indexed, not what is in the index, so an unchanged
    # re-run reports 0/0 — which reads as "the index is empty" unless `skipped` is shown
    # beside it. `deleted` matters more: pruning is the destructive half of `index`, and
    # reporting it only through a log record meant a deletion could happen in silence.
    summary = _index_summary(stats)
    summary_error: Exception | None = None
    try:
        print(summary)
    except Exception as exc:  # BROAD-CATCH: error-translation  # re-raise after upkeep
        summary_error = exc
    if isinstance(store, LiteStore):
        _lite_index_upkeep(store, embedder, record_spec, profile, summary_error)
        return

    from recall.stated_facts import reconcile_stated_facts

    # The legacy table says only once the operator turned stating on.
    stated = reconcile_stated_facts(store)
    if summary_error is not None:
        raise summary_error
    if stated.enabled:
        print(stated.render())

def _lite_index_upkeep(
    store: LiteStore, embedder: Embedder, record_spec: str | None, profile: str,
    progress_error: Exception | None,
) -> None:
    """Fit a lite store after `recall index` wrote to it, printing each stage as it lands."""
    # A lite install has nobody to run a calibration by hand, so indexing fits one
    # whenever the corpus changed, and says whether strict search can now answer.
    from recall.lite.upkeep import ATOMIC_RESCUE, Upkeep, after_write

    def show_progress(results: Upkeep) -> None:
        nonlocal progress_error
        if progress_error is not None:
            return
        try:
            if results.stated is not None:
                print(results.stated.render())
            elif results.calibration is not None:
                calibration = results.calibration
                print(f"calibration: {calibration.status.value}: {calibration.reason}")
        except Exception as exc:  # BROAD-CATCH: error-translation  # re-raise the output error after upkeep
            progress_error = exc

    upkeep = after_write(
        store,
        embedder,
        record_spec=record_spec,
        record_profile=profile,
        progress=show_progress,
    )
    if progress_error is not None:
        raise progress_error
    if upkeep.failure is not None:
        stage, error = upkeep.failure
        if stage != ATOMIC_RESCUE:
            raise error
        # Refused with a message, since the index has committed.
        raise SystemExit(
            f"recall index: the index committed, but its atomic rescue artifact was not built "
            f"({type(error).__name__}: {error}); active searches refuse until `recall index` builds it"
        ) from error
    if upkeep.atomic is not None:
        print(upkeep.atomic.render())



def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_index(sub)
