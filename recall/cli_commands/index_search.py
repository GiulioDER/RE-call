"""`recall index`, `forget`, `search`, and the `demo`/`code` sample commands."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

from recall.answerability import (
    Transport,
    admitted,
    answerability_mode,
    judged,
    judged_bundle,
    resolve_answerability_judge,
)
from recall.cache import default_cache
from recall.context import context_policy_for_profile
from recall.delivery import delivered_hit, delivery_logging_enabled, record_delivery
from recall.embeddings import embedding_profile_id
from recall.index import (
    DEFAULT_INDEX_GLOB,
    IndexStats,
    Indexer,
    MAX_BATCH_CHUNKS,
    PruneGuardTripped,
    chunk_code,
    head_commit,
)
from recall.index_lock import ConcurrentIndex
from recall.retriever import DocumentExpansionPolicy
from recall.scope import Scope
from recall.backends import lite_route_refusal, open_legacy_store, write_session
from recall.lite import LiteStore, LiteStoreError, LiteWriterBusy, is_lite_dsn, lite_dsn_path
from recall.lite.writer_lock import queued_notice
from recall.store import DEFAULT_TABLE, PgVectorStore
from recall.support import answer_check
from recall.trust import terminal_safe, trusted_search
from recall.trust_policy import TrustRefusal
from recall.types import TrustedResult
from recall_mcp.translation import provider_from_env, translate_for_display
from recall.security_policy import access_context_from_environment, load_source_policy
from recall.control_plane import ControlPlane

from recall.cli_commands._shared import (
    EXIT_ABSTAINED,
    EXIT_OUT_OF_SCOPE,
    EXIT_REFUSED,
    CALIBRATION_DOC_URL,
    _cli_trust,
    _lite_embedder_spec,
    _lite_read_embedder,
    _make_embedder,
    _print_result,
    _refuse_unbound_embedder,
    _refuse_removed_entailment,
    _run_queries,
    _positive_int,
)
from recall.runtime_route import RuntimeRoute, resolve_runtime_route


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


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
        help="permit this run to drop most of the indexed corpus. Re-indexing removes files that "
        "are gone from disk; when most of them vanish at once that is refused, because it "
        "usually means the corpus is missing rather than deleted. Pass this once you have "
        "confirmed the files really are gone.",
    )

    p_forget = sub.add_parser(
        "forget",
        description=(
            "Permanently delete every chunk belonging to the named source(s). This is the "
            "right-to-erasure path and it is IRREVERSIBLE in both stores. On the legacy table the "
            "rows are deleted, and only re-indexing a file still on disk restores them. On the "
            "generation route (RECALL_INDEX_MODE=generation, the default under RECALL_ENV="
            "production) a PERMANENT TOMBSTONE is also written, and no future generation "
            "build will re-admit that URI even if the file is there; nothing deletes a tombstone "
            "and there is no `unforget`. Name a source exactly as stored, which is the `source` "
            "field printed by `recall search`; a name matching more than one stored source (a `recall index` path and a generation's file:// URI for one memo) is refused as ambiguous, and the refusal lists the exact names to pass. A source this store has never seen is reported as NOT "
            "erased and NOT tombstoned rather than acted on, though the facts it supplied are still "
            "erased, which is how a forget whose fact erasure failed is completed. The fact values "
            "these sources supplied are erased with them: a fact whose only evidence they were is "
            "retracted, so it is no longer listed, and its value and every evidence card citing these "
            "sources are rewritten in place under fresh ids, and the replay receipts naming them are "
            "deleted, so the fact ledger keeps the shape of its history and not the value. A value another "
            "surviving memo also states stays. On a lite store or the legacy table a memo whose "
            "file was deleted from disk, and pruned by the next index, counts as surviving: its "
            "fact is hidden until the file comes back, unless this forget names that memo too "
            "(a memo pruned before 0.15.0 left no record and counts as forgotten). On a lite store the freed bytes are zeroed in the "
            "file and its write-ahead log; PostgreSQL keeps dead row versions until VACUUM, and its "
            "WAL, replicas and backups are the operator's to manage. Whatever a forgotten memo "
            "superseded stays retired: to give it back, because the memo was a mistake, use "
            "`recall withdraw`."
        ),
        help="permanently delete indexed memory for the given source(s) — irreversible",
    )

    p_forget.set_defaults(_opens_db=True, func=_cmd_forget)
    p_forget.add_argument(
        "sources",
        nargs="+",
        help="source value(s) to forget, exactly as stored (see the `source` field in "
        "`recall search` output)",
    )
    p_forget.add_argument(
        "--yes",
        action="store_true",
        help="actually delete. Without this flag, forget only PREVIEWS what would be removed "
        "and changes nothing — this command is the right-to-erasure path, it is "
        "irreversible, and it is also invoked from scripts, so a typo or an unattended "
        "run must not silently wipe a corpus. Re-run with --yes once the preview looks right.",
    )
    p_forget.add_argument(
        "--vacuum",
        action="store_true",
        help="lite store only: VACUUM the file after the forget, which rewrites it without its "
        "free pages. The bytes the forget freed are already zeroed without it; VACUUM also "
        "compacts the file and needs about its size again in free disk.",
    )

    p_withdraw = sub.add_parser(
        "withdraw",
        description=(
            "Withdraw memory that was a MISTAKE: erase the named source(s) exactly as `recall "
            "forget` does (IRREVERSIBLE, and tombstoned on the generation route, "
            "RECALL_INDEX_MODE=generation, the default under RECALL_ENV=production), and give back "
            "what they superseded. `forget` keeps retired whatever a memo superseded; `withdraw` "
            "voids its `supersedes:` claims, so what it replaced is current again, and whatever "
            "superseded it now supersedes what it replaced (in a -> b -> c, withdrawing b leaves a "
            "retired by c). In the fact ledger each fact it alone supported is withdrawn, which "
            "also undoes the supersession that fact made, and the fact values these sources "
            "supplied are erased as `recall forget` erases them. A memo forgotten or pruned "
            "earlier can be withdrawn by the name it had."
        ),
        help="erase memory that was a mistake and bring back what it replaced — irreversible",
    )
    p_withdraw.set_defaults(_opens_db=True, func=_cmd_withdraw)
    p_withdraw.add_argument(
        "sources",
        nargs="+",
        help="source value(s) to withdraw, exactly as stored (see the `source` field in "
        "`recall search` output)",
    )
    p_withdraw.add_argument(
        "--yes",
        action="store_true",
        help="actually withdraw. Without this flag, withdraw only PREVIEWS what it would do and "
        "changes nothing, for the reason `recall forget --yes` gives.",
    )
    p_withdraw.add_argument(
        "--vacuum",
        action="store_true",
        help="lite store only: VACUUM the file after the withdrawal, as `recall forget --vacuum` does.",
    )

    p_search = sub.add_parser(
        "search",
        help="search the index",
        description=(
            "Query --table/--tenant through the trust layer, printing a verdict, confidence, "
            "cosine and provenance for every hit rather than a ranked list. A hit whose memo was "
            "retracted comes back marked `superseded`, and a query nothing answers well enough is "
            "ABSTAINed on with a reason. DEGRADED:INDEX_NOT_READY means this corpus has no "
            "calibration fitted to it, which is a statement about the corpus and not an error. "
            "UNCONFIRMED, with ok hits printed as ok?, means no positive judge verdict or qualifying "
            "near-miss coverage applies. Read the hit before relying on it. "
            "Exit 0 for an answer or a development diagnostic without abstention, 4 for abstention, "
            "5 for a trust refusal (including dependency failures in development mode), 1 for other errors, "
            "and 2 for usage. The refusal diagnostic starts with its code on stderr."
        ),
    )

    p_search.set_defaults(_opens_db=True, func=_cmd_search)
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument(
        "--evidence",
        action="store_true",
        help="also print the generator-neutral evidence bundle and the exact prompt it renders "
        "to, as JSON. Only verdict-ok hits enter the bundle; document expansion groups them "
        "in document order. An abstention produces an empty bundle. Additive: the normal "
        "listing is printed either way.",
    )
    p_search.add_argument(
        "--expand-documents",
        action="store_true",
        help="for relational queries, rerun calibrated retrieval inside the top source documents "
        "and assemble evidence in document order",
    )
    p_search.add_argument(
        "--sqlite-snapshot",
        type=Path,
        metavar="FILE",
        help="emit only a snapshot-checked evidence bundle and prompt for SQLite field notes",
    )
    p_search.add_argument(
        "--folder",
        help="restrict the search to one folder of the corpus and everything beneath it, named "
        "as it appears in a hit's `file` provenance (`python`, `python/lib`). `/` means the "
        "corpus root only. ⚠️ This is a HARD filter: a memo outside it is not ranked low, it is "
        "absent, so an over-narrow folder looks exactly like a corpus with no answer.",
    )
    p_search.add_argument(
        "--facet",
        help="restrict the search to documents declaring this `type:` in their frontmatter "
        "(feedback, project, reference, user). Case-insensitive. ⚠️ The facet is read at INDEX "
        "time, so a corpus indexed before this existed carries none and every facet filter "
        "returns nothing until it is rebuilt.",
    )
    p_search.add_argument(
        "--locale",
        help="optional presentation language for an additive localized display; canonical text "
        "and evidence remain unchanged",
    )
    p_scopes = sub.add_parser(
        "scopes",
        help="list the folders or facets you can filter a search by",
        description=(
            "Print what --folder and --facet can be given for this corpus, with the number of "
            "chunks and documents behind each. Cheap and changes no memory: no embedder, no "
            "query, no vectors (opening a lite file still sets its journal mode and records its "
            "identity, as every lite command does). Run it before guessing a scope, because a scope that does not exist "
            "returns an empty result and an empty result is also what a corpus with no answer "
            "returns."
        ),
    )
    p_scopes.set_defaults(_opens_db=True, func=_cmd_scopes)
    p_scopes.add_argument(
        "--dimension",
        choices=("folder", "facet"),
        default="folder",
        help="folder = where the file sits (from its `file` provenance); facet = the `type:` its "
        "frontmatter declares. Default: folder.",
    )


def register_demo_code(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser(
        "demo",
        help="index corpus/ and run sample memory queries",
        description=(
            "Index the relative path `corpus` and run sample queries against it. ⚠️ That path "
            "exists in a git clone and NOT in a `pip install`, so from an installed package this "
            "indexes an absent directory. It refuses the default table `chunks`, where real "
            "memory lives: pass --table with a scratch table. `recall quickstart` is the "
            "pip-install equivalent: it carries its corpus inside the wheel and provisions its "
            "own database."
        ),
    ).set_defaults(
        _opens_db=True, func=_cmd_demo
    )
    sub.add_parser(
        "code",
        help="index recall's own source and run sample code queries",
        description=(
            "Index recall's own Python source and run sample code-retrieval queries against "
            "it. Unlike `demo`, this resolves the installed package directory, so it works from a "
            "wheel as well as a clone. It writes to the fixed table `recall_code` and ignores "
            "--table. Useful for seeing what code chunking does before pointing `recall index "
            "--glob` at a repository of your own."
        ),
    ).set_defaults(_opens_db=True, func=_cmd_code)


def _print_localized_result(result: TrustedResult, locale: str) -> None:
    """Print optional display translations without changing the canonical CLI result."""

    from recall_mcp.translation import normalize_locale

    try:
        normalized = normalize_locale(locale)
        if normalized is None:
            return
        provider = provider_from_env()
        values, translated, warning = translate_for_display(
            [hit.chunk.text for hit in result.hits], normalized, provider
        )
    except ValueError as exc:
        raise SystemExit(f"translation: {exc}") from exc
    print(f"[localized:{normalized} provider={provider.name} translated={translated}]")
    if warning:
        print(f"  warning: {warning}")
    for hit, value in zip(result.hits, values, strict=True):
        print(f"  chunk_id={terminal_safe(hit.chunk.id)!r}  {terminal_safe(value)!r}")


def _print_evidence(
    result: TrustedResult, max_items: int, *, document_mode: bool = False,
    sqlite_snapshot: Path | None = None, judge: Transport | None = None,
) -> bool:
    """Print the evidence bundle and its exact prompt, then report CLI abstention.

    JSON, not prose, and that is a safety property rather than a formatting preference. Every
    string here is corpus-controlled, and `json.dumps` escapes control characters — so the ANSI
    payload `terminal_safe` strips from the human-readable listing above arrives as a literal
    `\\u001b` here instead of driving the terminal. The operator sees the byte that is actually in
    their corpus, which is what a debugging surface owes them.

    This is the CLI's whole exposure of `recall.evidence`: the bundle a generator would be given,
    plus `system` and `user` exactly as `render_evidence_prompt` produces them, so an operator can
    inspect the boundary without writing a program against the library.

    With a SQLite snapshot it emits only eligible field notes, with physical format corrections
    identified as observations from that snapshot.
    """
    from recall.evidence import (
        EvidencePolicy,
        build_evidence_bundle,
        render_evidence_prompt,
        render_snapshot_evidence_prompt,
    )

    # `max(1, ...)`: `-k` has no lower bound, and `EvidencePolicy` refuses `max_items < 1`, so
    # `recall search q -k 0 --evidence` raised an uncaught ValueError out of a dataclass
    # constructor. A CLI flag combination must not produce a traceback.
    bundle = build_evidence_bundle(
        result,
        EvidencePolicy(
            max_items=max(1, max_items),
            bundle_mode="document" if document_mode else "retrieval",
        ),
    )
    initial_decision = bundle.decision
    payload: dict[str, object] = {}
    if sqlite_snapshot is not None:
        from sqlite3 import Error as SQLiteError

        from recall.sqlite_rules import verify_sqlite_rules

        try:
            bundle, checks = verify_sqlite_rules(bundle, sqlite_snapshot)
        except (OSError, SQLiteError) as exc:
            raise SystemExit(f"recall search: SQLite snapshot verification could not complete: {exc}") from exc
        payload["snapshot_rule_checks"] = [asdict(check) for check in checks]
    # Judged last, on exactly the items printed: the cap, document selection and snapshot rule
    # checks all change which passages the bundle holds.
    bundle = judged_bundle(bundle, result.query, judge)
    render = render_evidence_prompt if sqlite_snapshot is None else render_snapshot_evidence_prompt
    system, user = render(bundle)
    payload.update(
        bundle=asdict(bundle),
        answer_check=answer_check(
            bundle.decision == "answer", bundle.query_support, bundle.calibration_coverage
        ),
        prompt={"system": system, "user": user},
    )
    print(json.dumps(payload, indent=2, default=str))
    return result.abstained or (initial_decision == "answer" and bundle.decision == "abstain")


def _cmd_index(args: argparse.Namespace) -> None:
    route = _runtime_route(args)
    name, profile, switched = args.embedder, "", False
    if is_lite_dsn(args.dsn):
        # A lite file records the embedder it was built with; the global default (RECALL_EMBEDDER,
        # else fastembed) knows nothing of it (CCA DAT-007).
        from recall.lite.inspect import lite_file_meta

        db = lite_dsn_path(args.dsn)
        meta = lite_file_meta(db) or {}
        recorded = meta.get("embedder_spec")
        choice = _lite_embedder_spec(
            args, recorded, db, force=False,
            how_to_switch="re-embed it with `recall lite refresh --force`",
            recorded_profile=meta.get("embedder_profile"),
        )
        name, profile, switched = choice.spec, choice.profile, choice.switched
        name = name or args.embedder
        bound = meta.get("embedder_model")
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
                # `files` counts what was RE-indexed, not what is in the index, so an unchanged
                # re-run reports 0/0 — which reads as "the index is empty" unless `skipped` is shown
                # beside it. `deleted` matters more: pruning is the destructive half of `index`, and
                # reporting it only through a log record meant a deletion could happen in silence.
                print(_index_summary(stats))
                if not isinstance(store, LiteStore):
                    from recall.stated_facts import reconcile_stated_facts

                    # The legacy table says only once the operator turned stating on.
                    stated = reconcile_stated_facts(store)
                    if stated.enabled:
                        print(stated.render())
                    return
                # A lite install has nobody to run a calibration by hand, so indexing fits one
                # whenever the corpus changed, and says whether strict search can now answer.
                from recall.lite.upkeep import ATOMIC_RESCUE, Upkeep, after_write

                progress_error: Exception | None = None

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
                    # Also on a store this command built, so the next plain index or refresh
                    # resolves this embedder and refuses a different one (CCA ENV-003).
                    record_spec=name if switched or recorded is None or meta.get("embedder_profile") is None else None,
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
        except LiteWriterBusy as exc:
            raise SystemExit(str(exc)) from exc


def _check_lite_forget_target(dsn: str, tenant: str, command: str = "forget") -> None:
    """Refuse a lite file forget must not open, checked without writing to it.

    Opening a `LiteStore` creates the file, its directories and its schema, and stamps a tenant and
    a width into it, so a dry run on a mistyped path built a store there and called the source a
    typo. A missing file, a file that is not a lite store, or another tenant's file is refused
    untouched instead.
    """
    from recall.lite.inspect import lite_file_meta

    try:
        path = lite_dsn_path(dsn)
    except LiteStoreError as exc:
        raise SystemExit(f"{command}: {exc}; nothing deleted or created") from None
    if not path.exists():
        raise SystemExit(f"{command}: {path} does not exist; nothing deleted or created")
    meta = lite_file_meta(path)
    if meta is None or "dim" not in meta:
        raise SystemExit(f"{command}: {path} is not a lite store (it has no RE-call meta table); nothing deleted or written")
    if meta.get("tenant") != tenant:
        raise SystemExit(
            f"{command}: {path} holds tenant {meta.get('tenant')!r}, not {tenant!r}; pass --tenant "
            f"{meta.get('tenant')}; nothing deleted"
        )


def _cmd_forget(args: argparse.Namespace) -> None:
    _cmd_remove(args, withdraw=False)


def _cmd_withdraw(args: argparse.Namespace) -> None:
    _cmd_remove(args, withdraw=True)


def _cmd_remove(args: argparse.Namespace, *, withdraw: bool) -> None:
    """`recall forget`, or with `withdraw`, `recall withdraw`: one preview-then-erase flow."""
    from recall.generation_store import GenerationStore
    from recall_mcp.lifecycle import (
        ErasureNotAuthorized,
        ErasurePreflightRefused,
        ErasureRequestInvalid,
        authorize_erasure_sources,
        refuse_ambiguous_names,
        resolve_erasure_sources,
    )

    command = "withdraw" if withdraw else "forget"
    route = _runtime_route(args)
    security_policy = load_source_policy()
    security_context = (
        access_context_from_environment(args.tenant, purpose="erasure")
        if security_policy is not None
        else None
    )
    generation_mode = route.uses_generation
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    if (refusal := route.table_refusal(args.table, f"recall {command}")) is not None:
        raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        _check_lite_forget_target(args.dsn, args.tenant, command)
    elif getattr(args, "vacuum", False):
        raise SystemExit(
            f"{command}: --vacuum applies to a lite store; on PostgreSQL, VACUUM the fact tables "
            "yourself (dead row versions stay until it runs); nothing deleted"
        )
    # After the refusals: building an embedder loads a model or sends a billed probe, and erasure
    # embeds nothing; a refused command must not pay for it.
    embedder = _make_embedder(_lite_read_embedder(args, command, erasure=True))
    # Keep a GenerationStore-typed handle alongside the widened one: the corpus probe below
    # exists only on the subclass, and narrowing here is what lets the type checker see it.
    gen_store: GenerationStore | None = (
        GenerationStore(args.dsn, embedder.dim, tenant=args.tenant) if generation_mode else None
    )
    forget_store: PgVectorStore = (
        gen_store
        if gen_store is not None
        else open_legacy_store(args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant)
    )
    with forget_store as store:
        store.check_schema()
        requested = list(dict.fromkeys(args.sources))
        # Reject a blank argument before anything commits. `recall forget "$A" "$B" --yes`
        # with one variable unset otherwise erased the first source, raised out of the
        # per-source loop, and printed nothing at all.
        if any(not source.strip() for source in requested):
            raise SystemExit(
                f"{command}: empty source argument (an unset shell variable?); nothing deleted"
            )
        if security_policy is not None:
            assert security_context is not None
            denied = [
                source
                for source in requested
                if not security_policy.decide(source, security_context).allowed
            ]
            if denied:
                raise SystemExit(f"{command}: source authorization denied for " + ", ".join(denied))
        if gen_store is not None:
            # Widen the existence check, do not drop it, and ask the right question.
            # `source_content_hashes()` is scoped to ONE generation, so FILTERING on it
            # called a source that had left the active generation "not found" and left it
            # with its rows and no tombstone. But no check at all is not the answer either:
            # forgetting a never-indexed URI writes a permanent tombstone (nothing deletes
            # one, and `build()` skips every manifest entry it matches), so a typo would
            # irreversibly bar that URI. The question is "does the corpus contain this",
            # which the MANIFEST answers and chunk rows do not: an object that chunks to
            # nothing is built as `empty_objects` and writes no row, yet is unquestionably
            # part of the corpus and must be erasable.
            # Scoped to `requested`, and the SAME call the MCP surface makes. Asking the
            # wholesale question here instead put the two surfaces on separate copies of
            # the live-state list, and only this one was pinned by a test.
            known = (
                gen_store.sources_in_any_generation(requested)
                | gen_store.manifest_uris_matching(list(requested))
                | gen_store.sources_in_legacy_table(requested)
            )
            if withdraw:
                # A memo every generation lost (forgotten, or left out of a promotion) is still
                # withdrawable by the name its record keeps.
                known |= set(gen_store.recorded_sources_for_identifiers(list(requested)))
            targets = [s for s in requested if s in known]
            resolved = {s: [s] for s in targets}
            unseen = [s for s in requested if s not in known]
            unseen_note = (
                "not present in any generation, manifest, or the adopted v0.8 table, so "
                f"NOT erased and NOT tombstoned (check for typos): {', '.join(unseen)}"
            )
        else:
            # The v0.8 table has no generations, so the probe covers everything the tenant owns
            # and an absent name really is a typo. The preview asks the resolution the erasure
            # below acts on, so a name a search hit shows (its `file`) is found by both.
            resolved = resolve_erasure_sources(store, requested, withdraw=withdraw)
            targets = [s for s in requested if s in resolved]
            unseen = [s for s in requested if s not in resolved]
            unseen_note = f"not found (check for typos): {', '.join(unseen)}"
        if security_policy is not None and targets:
            assert security_context is not None
            if gen_store is None:
                erasable = sorted({source for name in targets for source in resolved[name]})
                try:
                    authorize_erasure_sources(
                        store, None, erasable, security_policy, security_context,
                        withdraw=withdraw, requested=requested,
                    )
                except ErasureNotAuthorized as exc:
                    reason = str(exc)
                    if exc.denied_subjects:
                        reason = "source authorization denied for " + ", ".join(exc.denied_subjects)
                    raise SystemExit(f"{command}: {reason}; nothing deleted") from None
            else:
                subjects = store.erasure_subjects(targets, recorded=withdraw)
                denied = sorted({
                    name for source in targets for name in subjects.get(source, ())
                    if not security_policy.decide(name, security_context).allowed
                })
                if denied:
                    raise SystemExit(f"{command}: source authorization denied for " + ", ".join(denied))
        try:
            refuse_ambiguous_names(resolved, targets)
        except ErasureRequestInvalid as exc:
            raise SystemExit(f"{command}: {exc}; nothing deleted") from None
        if not args.yes:
            preview: dict[str, str] = {}
            for name in targets:
                preview.setdefault(resolved[name][0], name)
            print(
                f"DRY RUN: would {command} {len(preview)} source(s): "
                f"{', '.join(preview.values()) if preview else '(none)'}"
            )
            if unseen:
                print(unseen_note)
            if gen_store is not None and targets:
                # The irreversible half of an erasure on this route, stated before --yes rather
                # than discovered when a later build silently skips the URI (CCA DOC-021).
                print(
                    "on the generation route each of these is also TOMBSTONED: no future "
                    "generation build re-admits it, and nothing deletes a tombstone."
                )
            print("nothing deleted — re-run with --yes to actually delete.")
        else:
            # One source per call: `delete_sources` commits a separate transaction each,
            # so a failure part way through leaves the earlier ones erased. Reporting from
            # a finally means a partial erasure is never silent.
            # An unseen name is passed on too: nothing of it is deleted or tombstoned (it
            # resolves to no rows), but the facts its memo supplied are retracted (or withdrawn)
            # and erased, which is how an erasure whose fact cleanup failed after its chunks went
            # is completed (issue 1616: a withdraw re-run by the name a search hit shows).
            names = [*targets, *unseen]
            if names:
                # Imported here, not at module top: it pulls in pydantic, which every `recall
                # index` and `recall search` otherwise paid for at startup without using it.
                from recall_mcp.lifecycle import forget_memory, withdraw_memory

                control_plane = ControlPlane(args.dsn) if gen_store is not None else None
                remove = withdraw_memory if withdraw else forget_memory
                try:
                    message = remove(
                        store, names, control_plane=control_plane,
                        security_policy=security_policy, security_context=security_context,
                        # A lite store refits inline, so the next `recall search` is served.
                        embedder=embedder,
                    ).message
                except ErasurePreflightRefused as exc:
                    raise SystemExit(f"{command}: {exc}; nothing deleted") from None
                print(message[:1].lower() + message[1:])
            if unseen:
                print(unseen_note)
            if getattr(args, "vacuum", False):
                vacuum = getattr(store, "vacuum", None)
                if callable(vacuum):
                    vacuum()
                    print("vacuumed the lite store file")


def refusal_message(exc: TrustRefusal) -> str:
    """Render a strict-mode refusal as the CLI error it is, rather than a traceback.

    A refusal is the gate working. Before this, `recall search` let `TrustRefusal` escape to the
    top of the interpreter, so the single most common outcome of a fresh install -- documented as
    exactly that on the troubleshooting page -- arrived as an eleven-frame Python traceback ending
    in `recall.trust_policy.TrustRefusal: INDEX_NOT_READY: refused in strict trust mode`. That
    reads as a crash in the tool, which is the opposite of what happened, and it buries the one
    line that says what to do next.

    Three things go in, and the choice of each is the point:

    - **The code, first and alone on its line.** `TrustFailureCode` is a published interface that
      callers automate on, and the spelling is pinned by test. Someone reading this error is one
      link away from the table in `docs/CALIBRATION.md` that explains it, printed by its
      published URL because the wheel ships no `docs/`.
    - **`exc.advice`**, which already exists for precisely this and states, per code, that no
      trustworthy decision was possible. That distinction -- the gate could not run, as against
      the gate ran and found nothing -- is the whole reason the codes exist, so it must survive
      into the operator-facing text rather than being paraphrased here.
    - **The identity**, because "which tenant, which generation" is the first question anyone
      asks and it is already on the exception.

    ⛔ **No corpus bytes, and that needs no filter here.** `TrustRefusal` is built only from
    fields the system controls: no chunk text, no source names, no preview, not even the query.
    This function cannot leak what it was never given, which is the property the exception was
    designed around and the reason it is safe to print in full.

    `terminal_safe` is still applied to the identifiers. They are system-controlled in the sense
    that matters for leakage, but `--tenant` is operator-supplied and a tenant name carrying
    `\\x1b[2K\\r` could erase the line it was printed on -- the same trick `terminal_safe` exists
    to stop for corpus-controlled strings elsewhere in this module.
    """
    lines = [
        f"{exc.code.value}: refused in strict trust mode.",
        "",
        exc.advice,
        "",
        f"  tenant             {terminal_safe(exc.tenant_id) or '-'}",
        f"  generation         {terminal_safe(exc.generation_id) or '-'}",
        f"  calibration status {terminal_safe(exc.calibration_status) or '-'}",
    ]
    if exc.calibration_id:
        lines.append(f"  calibration        {terminal_safe(exc.calibration_id)}")
    lines += [
        "",
        # Named as an INSPECTION mode with its cost stated, never as the fix. A relaxed gate has
        # no failure mode once it is unnecessary -- it stops erroring and quietly stamps
        # `degraded` on answers that had earned `trusted` -- so an error message that recommends
        # it without saying what it costs is how a workaround outlives the problem it solved.
        "To look at results while you finish setting up, RECALL_TRUST_MODE=development retrieves",
        "and marks every result degraded with no certified threshold behind it. It is for",
        "inspection, not for serving. Every code above is explained in",
        CALIBRATION_DOC_URL,
    ]
    return "\n".join(lines)


def _refuse_under_source_policy(command: str, reason: str) -> None:
    """Refuse `command` when a source policy is configured that `command` cannot enforce."""
    try:
        source_policy = load_source_policy()
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"{command}: cannot load source policy ({type(exc).__name__})"
        ) from exc
    if source_policy is not None:
        raise SystemExit(f"{command}: source policy is configured, but {reason}")


def _cmd_scopes(args: argparse.Namespace) -> None:
    # Inventory aggregates cannot currently apply source authorization. Refuse before reading
    # even Lite metadata: labels and counts can reveal sources that this caller cannot retrieve.
    _refuse_under_source_policy(
        "recall scopes", "scope inventory cannot enforce source authorization"
    )
    # Scope inventory reads only provenance and counts. It deliberately does not resolve an
    # embedder, because the command is documented as a cheap metadata listing and must work on a
    # minimal install without optional embedding packages. The sentinel dimension is unused here;
    # schema compatibility is checked by embedding commands that actually consume vectors.
    metadata_dimension = 1
    from recall.runtime_route import RouteConfigurationError

    try:
        # The same route `search` filters, so a folder listed here is one search can find; the
        # environment alone disagreed with it under RECALL_INDEX_MODE=generation in development.
        route = _runtime_route(args)
    except RouteConfigurationError as exc:
        raise SystemExit(f"recall scopes: {exc}") from exc
    if (refusal := route.table_refusal(args.table, "recall scopes")) is not None:
        raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        from recall.cli_commands._lite import lite_read_meta

        if (refusal := lite_route_refusal(args.dsn, route)) is not None:
            raise SystemExit(refusal)
        meta = lite_read_meta("recall scopes", args)
        if meta is None:
            # Listing must not create the file.
            _print_scopes(args.dimension, [], 0)
            return
        path = lite_dsn_path(args.dsn)
        if meta.get("tenant") != args.tenant:
            # As on PostgreSQL, a tenant with no rows lists nothing; a lite file holds one tenant.
            held = terminal_safe(meta.get("tenant"))
            print(f"{path} holds tenant {held!r}; pass --tenant {held} to list it", file=sys.stderr)
            _print_scopes(args.dimension, [], 0)
            return
        with open_legacy_store(args.dsn, dim=int(meta["dim"]), table=args.table, tenant=args.tenant) as store:
            rows, undeclared = cast("LiteStore", store).scope_summary(args.dimension)
        _print_scopes(args.dimension, rows, undeclared)
        return
    if route.uses_generation:
        from recall.generation_store import GenerationStore

        store_context: PgVectorStore = GenerationStore(
            args.dsn, metadata_dimension, tenant=args.tenant
        )
    else:
        store_context = PgVectorStore(
            args.dsn, dim=metadata_dimension, table=args.table, tenant=args.tenant
        )
    with store_context as store:
        rows = store.scope_inventory(args.dimension)
        undeclared = store.scope_undeclared_count(args.dimension)
    _print_scopes(args.dimension, rows, undeclared)


def _print_scopes(dimension: str, rows: list[tuple[str, int, int]], undeclared: int) -> None:
    label = "folder" if dimension == "folder" else "facet"
    if not rows:
        print(f"no {label} values in this corpus")
    else:
        # Values come from indexed metadata, so a file name or facet can carry terminal escapes:
        # printed as text, never interpreted. The root folder's value is the empty string, which
        # prints as nothing and reads as a rendering bug, so it is named.
        shown_rows = [(terminal_safe(value) if value else "(root)", chunks, documents) for value, chunks, documents in rows]
        # The header is a row too: values shorter than it would leave its columns misaligned.
        width = max(len(label), *(len(shown) for shown, _c, _d in shown_rows))
        print(f"{label:<{width}}  {'chunks':>7}  {'docs':>5}")
        for shown, chunks, documents in shown_rows:
            print(f"{shown:<{width}}  {chunks:>7}  {documents:>5}")
    if undeclared:
        # Stated as its own line, never as a row: "no facet" is not a facet, and a corpus indexed
        # before facets were read looks identical to one whose authors declare none. A large
        # number here beside an empty listing means the corpus needs rebuilding, not re-authoring.
        print(f"\n{undeclared} chunk(s) declare no {label} and no --{label} filter will match them")


def _search_scope(args: argparse.Namespace) -> Scope | None:
    """`--folder` / `--facet` as a `Scope`, or None when neither was given.

    `getattr` rather than direct access: this helper is reached from more than one parser, and a
    parser that has not declared the flags should search the whole corpus rather than raise.
    None, not `Scope()`, so an unscoped search takes the identical path it took before scoping
    existed instead of one that merely renders to the same SQL.
    """
    folder = getattr(args, "folder", None)
    facet = getattr(args, "facet", None)
    if folder is None and facet is None:
        return None
    return Scope(folder=folder, facet=facet)


def _lite_search_environment(store: object) -> dict[str, str] | None:
    """The process environment with the store's per-tenant rescue mode applied."""
    tenant = getattr(store, "tenant", None)
    if not isinstance(tenant, str):
        return None
    import os

    from recall._env import tenant_retrieval_environment

    return tenant_retrieval_environment(os.environ, tenant)


def _cmd_search(args: argparse.Namespace) -> None:
    # First, before any model or database work: a configuration that still asks for the removed
    # entailment judge is refused rather than served the wider, unjudged results.
    _refuse_removed_entailment()
    sqlite_snapshot = getattr(args, "sqlite_snapshot", None)
    if sqlite_snapshot is not None and args.locale:
        raise SystemExit("recall search: --sqlite-snapshot requires the canonical output; omit --locale")
    route = _runtime_route(args)
    if (refusal := route.table_refusal(args.table, "recall search")) is not None:
        raise SystemExit(refusal)
    # Before the embedder and the store: an empty `--folder "$DIR"` is a typing mistake, and it
    # must not cost a model load or a connection before it is reported (CCA BUG-010).
    try:
        scope = _search_scope(args)
    except ValueError as exc:
        raise SystemExit(f"recall search: {exc}") from exc
    # Also before the embedder: the MCP server refuses a bad judge setting at startup, and the CLI
    # must refuse it as a message before a model load, not as a traceback after the search.
    try:
        judge = resolve_answerability_judge(os.environ)
        mode = answerability_mode(os.environ)
    except ValueError as exc:
        raise SystemExit(f"recall search: {exc}") from exc
    embedder = _make_embedder(_lite_read_embedder(args, "search"))
    # ⚠️ Deliberately NOT `load_for(embedder.name)`, and a bug audit talked me into that once.
    #
    # `trusted_search` only consults the generation-bound resolver when `calibration is None`
    # (recall/trust.py). Passing a legacy artifact sets calibration_status="legacy_unbound",
    # which the strict policy maps to CALIBRATION_UNCERTIFIED, so pre-loading it REFUSES
    # searches on a deployment that has a properly certified, generation-bound calibration.
    # recall/trust.py states the rule directly: legacy JSON "is deliberately never auto-loaded:
    # it has no tenant, generation, pipeline, corpus, or labelled query-set binding".
    #
    # 🔑 The open consequence, which is a DESIGN question and not an oversight: the artifact
    # `recall calibrate` writes is therefore not read back by this path. Resolve that by
    # deciding where install-time calibration binds, not by reinstating the line below.
    calibration = None
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    if route.uses_generation:
        from recall.generation_store import GenerationStore

        store_context: PgVectorStore = GenerationStore(
            args.dsn, embedder.dim, tenant=args.tenant
        )
    else:
        store_context = open_legacy_store(
            args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
        )
    with store_context as store:
        store.check_schema()
        policy, search_calibration = _cli_trust(embedder, calibration)
        source_security_policy = load_source_policy()
        source_access_context = (
            access_context_from_environment(args.tenant, purpose="retrieval")
            if source_security_policy is not None
            else None
        )
        # RECALL_DECISION_LEDGER=1 appends this decision (or its refusal) to the tenant's
        # audit table. Off unless the operator asked; a malformed value warns and stays off.
        from recall.decision_ledger import DecisionLedger

        # Caught at the call, not around the whole command: a refusal from `trusted_search` is a
        # policy decision with a rendered form, while an exception from the printing below would
        # be a real bug and must keep its traceback.
        try:
            result = trusted_search(
                store,
                embedder,
                args.query,
                # `-k` has no lower bound and `trusted_search`
                # refuses k < 1 as its FIRST statement, so `-k 0` tracebacked out of the
                # library before any of this command's own guards were reached. Clamped at
                # the source; the clamp in `_print_evidence` stays as defence in depth.
                k=max(1, args.k),
                scope=scope,
                calibration=search_calibration,
                policy=policy,
                security_policy=source_security_policy,
                access_context=source_access_context,
                document_expansion=(
                    DocumentExpansionPolicy(enabled=True) if args.expand_documents else None
                ),
                ledger=DecisionLedger.from_env(store, actor="cli"),
                # The tenant's rescue mode as the lite builder resolves it (`recall.lite.atomic`),
                # so a write and a search agree on whether an artifact is needed.
                env=_lite_search_environment(store),
            )
        except TrustRefusal as exc:
            print(refusal_message(exc), file=sys.stderr)
            raise SystemExit(EXIT_REFUSED) from exc
        if mode != "annotate":
            result = admitted(result, max(1, args.k), judge, veto=mode == "gate")
        if sqlite_snapshot is not None:
            snapshot_abstained = _print_evidence(
                result, max_items=args.k, document_mode=args.expand_documents,
                sqlite_snapshot=sqlite_snapshot, judge=judge,
            )
            _exit_for(snapshot_abstained, result.decision_state)
            return
        # The listing's verdict covers what a retrieval bundle of `-k` cites; `--evidence` prints
        # that same bundle, except in document mode, which selects other passages and is judged
        # again on them.
        result = judged(result, max(1, args.k), judge)
        print(f"  route: {route.describe()}")
        _print_result(result)
        if delivery_logging_enabled():
            record_delivery(
                surface="cli_search", query=result.query, tenant=result.tenant_id or args.tenant,
                candidates=result.hits, rank_cut=result.diagnostics.rank_cut_ids,
                delivered=[delivered_hit(hit) for hit in result.hits], reasons={}, otherwise="not_delivered",
                abstained=result.abstained, trust_state=result.trust_state,
            )
        if args.locale:
            _print_localized_result(result, args.locale)
        if args.evidence:
            _print_evidence(
                result,
                max_items=args.k,
                document_mode=args.expand_documents,
                judge=judge if args.expand_documents else None,
            )
        _exit_for(result.abstained, result.decision_state)


def _exit_for(abstained: bool, decision_state: str | None) -> None:
    """Map an abstention, and a question set aside as out of scope, to their distinct exit statuses."""
    if decision_state == "out_of_scope":
        raise SystemExit(EXIT_OUT_OF_SCOPE)
    if abstained:
        raise SystemExit(EXIT_ABSTAINED)


def _cmd_demo(args: argparse.Namespace) -> None:
    # Checked first, as `search` does: a configuration that still asks for the removed
    # entailment judge is refused before the embedder loads a model or probes a provider.
    _refuse_removed_entailment()
    # The demo indexes, and prints names and previews of hits, without a source policy.
    _refuse_under_source_policy(
        "recall demo", "the demo indexes and prints hits without source authorization"
    )
    # `chunks` is where every real legacy corpus lives, so fictional demo documents (or whatever
    # folder named `corpus` sits in the cwd) indexed there would be retrieved beside real memory
    # (CCA STAKES-008). Refused rather than redirected: a scratch table is one flag away, and
    # `recall quickstart` already isolates its own corpus.
    # Compared case-folded: PostgreSQL folds an unquoted `Chunks` to the same table.
    if args.table.lower() == DEFAULT_TABLE:
        raise SystemExit(
            f"recall demo: refusing to index the demo corpus into {DEFAULT_TABLE!r}, the table "
            "real memory is kept in. Pass --table with a scratch table (prepared with "
            "`recall --table <name> schema apply`), or run `recall quickstart`, which keeps its "
            "corpus in a table and tenant of its own."
        )
    route = _runtime_route(args)
    embedder = _make_embedder(args.embedder)
    # Never auto-loaded; see the note beside `calibration = None` in `_cmd_search` above.
    calibration = None
    if route.uses_generation:
        raise SystemExit(f"{route.describe()}: the filesystem demo is unavailable")
    with PgVectorStore(
        args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
    ) as store:
        store.check_schema()
        stats = Indexer(
            store,
            embedder,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path("corpus")
        print(f"indexed {stats.chunks} chunks from {stats.files} files\n")
        _run_queries(
            store,
            embedder,
            [
                "what did we decide about caching?",
                "do we inject retrieved context into the prompt?",
                "how many requests per second can a client make?",
                # A deliberately unanswerable demo query. Its subject is chosen NOT to appear
                # in `recall/eval/offtopic_subjects.json`: a distinctive word from that pool,
                # written anywhere under `recall/`, disqualifies its subject for every code
                # corpus rooted at this repository. `tests/test_eval_synthetic.py` asserts it.
                "how do we handle llamas on mars?",
            ],
            calibration,
        )


def _cmd_code(args: argparse.Namespace) -> None:
    # Checked first, as in `_cmd_demo`.
    _refuse_removed_entailment()
    _refuse_under_source_policy(
        "recall code", "it indexes and prints hits without source authorization"
    )
    route = _runtime_route(args)
    embedder = _make_embedder(args.embedder)
    # Never auto-loaded; see the note beside `calibration = None` in `_cmd_search` above.
    calibration = None
    if route.uses_generation:
        raise SystemExit(f"{route.describe()}: local source indexing is unavailable")
    # index recall's own package source (content-agnostic engine, code-aware chunking)
    src = Path(__file__).resolve().parents[1]
    with PgVectorStore(
        args.dsn, dim=embedder.dim, table="recall_code", tenant=args.tenant
    ) as store:
        store.check_schema()
        stats = Indexer(
            store,
            embedder,
            chunker=chunk_code,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path(src, glob="**/*.py")
        print(f"indexed {stats.chunks} code chunks from {stats.files} files\n")
        _run_queries(
            store,
            embedder,
            [
                "where is reciprocal rank fusion implemented?",
                "how are embeddings stored in postgres?",
                "how does cross-encoder reranking reorder hits?",
            ],
            calibration,
        )


def _runtime_route(args: argparse.Namespace) -> RuntimeRoute:
    """Use the route resolved by `recall.cli`, with a library-test fallback."""

    route = getattr(args, "_runtime_route", None)
    return route if route is not None else resolve_runtime_route()
