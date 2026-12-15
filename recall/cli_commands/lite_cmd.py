"""`recall lite`: commands for the one-file local store (`recall setup --lite`).

`recall lite refresh` brings the store up to date with its memo folder; the MCP server does the same
on its own (`recall_mcp.lite_refresh`), so this is for a person, a script, or a scheduler. `--check`
says what a refresh would find and changes nothing. See `recall.lite.refresh`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from recall.cli_commands import EXIT_BUSY, EXIT_FAILED, EXIT_OK
from recall.lite.writer_lock import DEFAULT_WAIT_S, WAIT_ENV

if TYPE_CHECKING:
    from recall.index_budget import IndexBudget
    from recall.lite.refresh import Snapshot
    from recall.security_policy import AccessContext, SourceSecurityPolicy



def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_lite = sub.add_parser(
        "lite",
        help="the one-file local store: keep it current with its memo folder",
        description=(
            "Commands for the one-file local store that `recall setup --lite` creates. `refresh` brings "
            "it up to date with its memo folder; the MCP server does the same on its own."
        ),
    )
    lite_sub = p_lite.add_subparsers(dest="lite_cmd", required=True)
    p_refresh = lite_sub.add_parser(
        "refresh",
        help="index what changed in the memo folder and recalibrate; --check reports only",
        description=(
            "Bring a lite store up to date with its memo folder: skip at once when no memo changed, "
            "otherwise index under the store's write lane (a refresh already queued makes this one "
            "unnecessary) and recalibrate. Exit 0 refreshed, unchanged or coalesced; 1 failed; 3 busy. "
            "With --check: write nothing, exit 0 when current and 1 otherwise (changed, never "
            "refreshed, or the memo folder or the store missing)."
        ),
    )
    p_refresh.set_defaults(func=_cmd_refresh)
    p_refresh.add_argument("--store", type=Path, default=None,
                           help="the SQLite file (default: the file a sqlite:/// --serving-dsn, "
                                "RECALL_SERVING_DSN or RECALL_DSN names, else .recall/memory.db in "
                                "the current directory)")
    p_refresh.add_argument("--memory", type=Path, action="append", default=None,
                           help="a memo folder; repeatable (default: the folders the store was last "
                                "refreshed from, else RECALL_INDEX_ROOT, else the current directory, "
                                "as `recall setup --lite` defaults)")
    from recall.cli import StoreGiven

    # SUPPRESS, not None: a default here would overwrite `recall --embedder X lite refresh`'s X.
    p_refresh.add_argument("--embedder", action=StoreGiven, default=argparse.SUPPRESS,
                           help="the embedder to refresh with (default: RECALL_EMBEDDER, else the one "
                                "the store recorded). A RECALL_EMBEDDER that differs from the recorded "
                                "one is refused without --force; a different value typed here switches "
                                "the store to it, with a warning, and re-embeds the memo folders")
    p_refresh.add_argument("--force", action="store_true",
                           help="refresh even when no memo changed; also confirms switching to a "
                                "RECALL_EMBEDDER that differs from the embedder the store recorded, "
                                "which re-embeds every memo under the memo folders")
    p_refresh.add_argument("--allow-prune", action="store_true",
                           help="override the prune guard for this run after confirming the files "
                                "are gone. In folders with at least five previously indexed files, "
                                "pruning is refused at or above RECALL_MAX_PRUNE_FRACTION "
                                "(default 0.5) of those files. Automatic refresh never overrides "
                                "the guard.")
    p_refresh.add_argument("--wait", type=_finite_seconds, default=None,
                           help=f"seconds to queue for the write lane (default: {WAIT_ENV['write']}, "
                                f"{DEFAULT_WAIT_S['write']:.0f})")
    p_refresh.add_argument("--check", action="store_true", help="report what a refresh would find; change nothing")
    p_refresh.add_argument("--json", action="store_true", help="print the report as JSON")

    p_review = lite_sub.add_parser(
        "review",
        help="decide the supersession proposals a refresh queued: list, accept or reject",
        description=(
            "A refresh that indexes a new memo proposes the older memo it most likely replaces. "
            "`list` shows what waits; `accept <claim>` writes `supersedes:` into the newer memo; "
            "`reject <claim>` records the claim so it is never proposed again. Exit 0 done, 1 refused."
        ),
    )
    p_review.set_defaults(func=_cmd_review)
    p_review.add_argument("action", choices=("list", "accept", "reject"))
    p_review.add_argument("claim", nargs="?", default=None, help="the claim to decide (accept, reject)")
    p_review.add_argument("--store", type=Path, default=None,
                          help="the SQLite file, as for `recall lite refresh`")
    p_review.add_argument("--memory", type=Path, default=None,
                          help="the memo folder the proposals name memos in (default: the folder the "
                               "store's refreshes file names under, as `recall lite refresh` records it)")
    p_review.add_argument("--note", default="",
                          help="why, in your words (default: that you decided at the command line)")

    p_sessions = lite_sub.add_parser(
        "session-review", help="compare retrieval over an explicitly exported session archive",
    )
    sessions_sub = p_sessions.add_subparsers(dest="session_action", required=True)
    p_build = sessions_sub.add_parser("build", help="build a new local session archive from JSONL")
    p_build.add_argument("--export", type=Path, required=True, help="approved UTF-8 session export")
    p_build.add_argument("--archive", type=Path, required=True, help="new SQLite archive path")
    p_build.add_argument("--model", choices=("fastembed", "hashing"), default="fastembed",
                         help="fastembed for local embeddings, hashing for deterministic smoke tests")
    p_build.set_defaults(func=_cmd_session_review)
    p_search = sessions_sub.add_parser("search", help="retrieve unverified historical session excerpts")
    p_search.add_argument("--archive", type=Path, required=True, help="existing session review archive")
    p_search.add_argument("--arm", choices=("bm25", "hybrid", "fusion"), default="fusion")
    p_search.add_argument("query")
    p_search.set_defaults(func=_cmd_session_review)


def _cmd_session_review(args: argparse.Namespace) -> None:
    import sqlite3
    from dataclasses import asdict

    from recall.cli_commands._shared import _make_embedder
    from recall.confinement import within
    from recall.lite.session_review import CONTEXT_CHARS, archive_embedder, build_archive, review_archive
    from recall.security_policy import source_policy_configured

    if source_policy_configured():
        raise SystemExit("recall lite session-review: unavailable when a managed source policy is configured")
    archive = args.archive.expanduser()
    try:
        if args.session_action == "build":
            root = Path(os.environ.get("RECALL_INDEX_ROOT") or ".").expanduser().resolve()
            export = within(root, args.export.expanduser())
            if export is None or export.suffix.lower() != ".jsonl" or not export.is_file():
                raise ValueError("the JSONL export must be a file inside RECALL_INDEX_ROOT")
            if archive.exists() or archive.is_symlink():
                raise FileExistsError("choose a new archive path")
            count = build_archive(export, archive, args.model, _make_embedder(args.model))
            payload = {"status": "built", "chunks": count}
        else:
            query = args.query.strip()
            if not query:
                raise ValueError("a non-empty query is required")
            model = archive_embedder(archive)
            if model not in {"fastembed", "hashing"}:
                raise ValueError("the archive must use a supported local model")
            excerpts = review_archive(archive, query, args.arm, _make_embedder(model))
            payload = {
                "status": "historical_unverified",
                "arm": args.arm,
                "body_budget": CONTEXT_CHARS,
                "body_characters": sum(len(excerpt.body) for excerpt in excerpts),
                "sessions": [asdict(excerpt) for excerpt in excerpts],
            }
    except (OSError, sqlite3.Error, ValueError) as exc:
        # The brief JSONL diagnostic in the builder omits transcript text.
        if isinstance(exc, UnicodeError):
            raise SystemExit("recall lite session-review: the export must be valid UTF-8 JSONL") from exc
        raise SystemExit(f"recall lite session-review: {exc}") from exc
    print(json.dumps(payload))


def _cmd_review(args: argparse.Namespace) -> None:
    import getpass
    import sqlite3
    from contextlib import closing

    from recall.db_constants import DEFAULT_TABLE
    from recall.lite import is_lite_dsn, lite_dsn_path
    from recall.lite.setup import default_store_path
    from recall.security_policy import source_policy_configured
    from recall.supersession_proposals import DecisionRefused, decide, pending, prepare, render
    from recall.trust_verdicts import terminal_safe

    if source_policy_configured():
        raise SystemExit("recall lite review is unavailable while a source policy is configured")
    if args.table != DEFAULT_TABLE:
        raise SystemExit(
            f"recall lite review: a lite store has one table, {DEFAULT_TABLE!r}; --table "
            f"{args.table!r} cannot be honoured. Use another sqlite:/// file instead"
        )

    db = (
        args.store
        or (lite_dsn_path(args.dsn) if is_lite_dsn(args.dsn) else default_store_path(Path.cwd()))
    ).resolve()
    key_root = _key_root(db)
    if args.memory is not None:
        roots = [args.memory.resolve()]
    else:
        from recall.lite.refresh import _key_base

        key_root = None if key_root is None else key_root.resolve()
        roots = sorted({_key_base(folder.resolve(), key_root) for folder in _roots(args, db)})
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as store:
            if getattr(args, "tenant_given", False):
                recorded = store.execute("SELECT value FROM meta WHERE key = 'tenant'").fetchone()
                if recorded is None:
                    raise DecisionRefused("cannot verify the Lite store's recorded tenant for --tenant")
                if recorded != (args.tenant,):
                    raise DecisionRefused(
                        f"this store holds tenant {recorded[0]!r}, but --tenant names {args.tenant!r}. "
                        "Select the matching store or omit --tenant to use this store's tenant."
                    )
            if args.action == "list":
                found = [proposal for root in roots for proposal in pending(root, None, store=store)]
                print("\n".join(render(found)) if found else "no supersession proposal waits for a decision")
                return
            if not args.claim:
                raise DecisionRefused("name the claim; recall lite review list shows them")
            located = [(root, review) for root in roots if (review := prepare(root, args.claim, store=store)) is not None]
            if len(located) > 1:
                raise DecisionRefused("more than one memo folder has this claim; select one with --memory")
            if not located:
                raise DecisionRefused(f"no pending supersession claim {args.claim!r}; review the current queue")
            root, reviewed = located[0]
            note = args.note.strip() or f"{args.action}ed at the command line"
            result = decide(
                root, args.claim, accept=args.action == "accept", decided_by=getpass.getuser(),
                note=note, reviewed=reviewed, store=store,
            )
    except (DecisionRefused, OSError, sqlite3.Error) as exc:
        raise SystemExit(f"recall lite review {args.action}: {terminal_safe(str(exc))}") from exc
    if result["decision"] == "accepted":
        print(f"accepted: {terminal_safe(result['edited'])} now declares supersedes: {terminal_safe(result['supersedes'])}")
    elif result["decision"] == "rejected":
        print(f"rejected: {terminal_safe(args.claim)} will not be proposed again")
    if result.get("warning"):
        print(terminal_safe(result["warning"]))
    if result["decision"] == "reconciliation_required":
        raise SystemExit(EXIT_FAILED)


def _finite_seconds(value: str) -> float:
    """`--wait` as a number of seconds, refusing nan and inf as `writer_lock._wait_default` refuses
    them from the environment: nan would read as "try once" and inf as "wait forever", both
    silently (CCA NUM-007). A negative value is clamped to 0 downstream, as from the environment."""
    seconds = float(value)
    if not math.isfinite(seconds):
        raise argparse.ArgumentTypeError(f"must be a finite number of seconds, got {value!r}")
    return seconds


def _roots(args: argparse.Namespace, db: Path) -> list[Path]:
    """The memo folders: as given, else those the store was last refreshed from, else as setup.

    The recorded folders come first because `recall setup --lite` writes RECALL_INDEX_ROOT into the
    MCP server's environment, not the shell's: a plain `recall lite refresh` must still find the
    folder the server refreshes, or the two would fight over one state file (CCA ENV-002).
    """
    from recall.lite.refresh import read_state

    if args.memory:
        return list(args.memory)
    recorded = read_state(db).get("roots")
    if isinstance(recorded, list) and recorded and all(isinstance(r, str) for r in recorded):
        return [Path(r) for r in recorded]
    return [Path(os.environ.get("RECALL_INDEX_ROOT", "").strip() or Path.cwd())]


def _key_root(db: Path) -> Path | None:
    """The folder stored names are relative to: the server's (recorded in the state file), else
    RECALL_INDEX_ROOT, else none (each memo folder names its own files)."""
    from recall.lite.refresh import read_state

    recorded = read_state(db).get("key_root")
    if isinstance(recorded, str) and recorded:
        return Path(recorded)
    configured = os.environ.get("RECALL_INDEX_ROOT", "").strip()
    return Path(configured) if configured else None


def _policy(tenant: str) -> tuple[SourceSecurityPolicy | None, AccessContext | None]:
    """The operator's source policy and the refresh context, or (None, None).

    The context is the server's (`refresh_access_context`), not `recall index`'s: both write one
    state file, so they must decide alike.
    """
    from recall.lite.refresh import refresh_access_context
    from recall.security_policy import load_source_policy

    policy = load_source_policy()
    if policy is None:
        return None, None
    return policy, refresh_access_context(tenant)


def _budget() -> IndexBudget | None:
    """The configured budget, or None (with a warning) when it is malformed: it never stops a refresh."""
    import sys

    from recall.index_budget import budget_from_env

    try:
        return budget_from_env(os.environ)
    except ValueError as exc:
        print(f"warning: {exc}; the budget is not checked", file=sys.stderr)
        return None


def _warn_if_over_budget(snap: Snapshot, budget: IndexBudget | None) -> None:
    """A person may index past the budget; the server will not, so say so (CCA SEC-002)."""
    import sys

    from recall.lite.refresh import over_budget

    if budget is None:
        return
    refusal = over_budget(snap, budget)
    if refusal is not None:
        print(
            f"warning: {refusal.removesuffix(' Nothing was indexed.')} This refresh ran anyway, "
            "because a person asked for it; the MCP server refuses to refresh a folder this large "
            "on its own.",
            file=sys.stderr,
        )


def _print_report(values: dict[str, object], text: str, tenant: str | None, *, as_json: bool) -> None:
    """A refresh or check report, led by the tenant the store records (None: no store yet)."""
    if as_json:
        print(json.dumps({"tenant": tenant, **values}, indent=2, default=str))
        return
    print(text if tenant is None else f"tenant       {tenant} (recorded in the store)\n{text}")


def _cmd_refresh(args: argparse.Namespace) -> None:
    from recall.db_constants import DEFAULT_TABLE, DEFAULT_TENANT
    from recall.lite import is_lite_dsn, lite_dsn_path
    from recall.lite.inspect import lite_file_meta
    from recall.lite.refresh import Outcome, RecordedEmbedderBinding, check, policy_key, refresh, snapshot
    from recall.lite.setup import default_store_path

    # Refused before any store is opened: a lite store has one table, so a typed --table would
    # refresh (and could prune) the real store (#1428).
    if args.table != DEFAULT_TABLE:
        raise SystemExit(
            f"recall lite refresh: a lite store has one table, '{DEFAULT_TABLE}'; --table "
            f"{args.table!r} cannot be honoured. Use another --store file instead; nothing was refreshed"
        )
    # The store `recall search` and `recall index` follow when no --store is typed: the lite DSN
    # `recall setup --lite` prints for the shell, else the default in the current directory
    # (CCA ENV-006).
    db = (
        args.store
        or (lite_dsn_path(args.dsn) if is_lite_dsn(args.dsn) else default_store_path(Path.cwd()))
    ).resolve()
    # A typed --tenant must match the one tenant the store records (#1448).
    exists = db.exists()
    meta = (lite_file_meta(db) or {}) if exists else {}
    recorded_tenant = meta.get("tenant") or None
    if exists and getattr(args, "tenant_given", False):
        if recorded_tenant is None:
            raise SystemExit(
                f"recall lite refresh: could not verify the recorded tenant for {db}; "
                f"cannot honour --tenant {args.tenant!r}; nothing was refreshed"
            )
        if args.tenant != recorded_tenant:
            raise SystemExit(
                f"recall lite refresh: {db} holds tenant {recorded_tenant!r}; --tenant {args.tenant!r} "
                f"does not match it. Pass --tenant {recorded_tenant} or omit it; nothing was refreshed"
            )
    tenant = recorded_tenant or DEFAULT_TENANT
    roots = _roots(args, db)
    budget = _budget()
    if args.check:
        policy, context = _policy(tenant)
        report = check(db, roots, policy=policy_key(policy, context), budget=budget)
        _print_report(report.to_dict(), report.render(), recorded_tenant, as_json=args.json)
        raise SystemExit(EXIT_OK if report.current else EXIT_FAILED)
    if not exists or not db.exists():
        raise SystemExit(f"no lite store at {db}; create one with `recall setup --lite`")

    from recall.cli_commands import _shared
    from recall.lite import LiteStore

    binding = RecordedEmbedderBinding.from_meta(meta)
    choice = _shared._lite_embedder_spec(
        args, binding.spec, db, force=args.force,
        how_to_switch="pass --force to re-embed every memo with it",
        recorded_profile=binding.profile,
    )
    spec, profile, switched = choice.spec, choice.profile, choice.switched
    name = spec or binding.model
    ask = f"which embedder built {db}? Pass --embedder or set RECALL_EMBEDDER"
    if not name:
        # A wrong embedder of the same width does not raise: it ranks nonsense. So never guess.
        raise SystemExit(f"{ask} (the store has not recorded one yet)")
    try:
        # The shared helper, so refresh translates an unusable embedder exactly as every other
        # command does (CCA CODE-029); it raises SystemExit chained to the resolver's error.
        embedder = _shared._make_embedder(name)
    except SystemExit as exc:
        if not spec and isinstance(exc.__cause__, ValueError):
            # A store set up before the spec was recorded holds only the model's own name, such
            # as BAAI/bge-small-en-v1.5, which names no provider; guessing one is the nonsense above.
            raise SystemExit(
                f"{ask} (the store recorded the model {name!r}, which names no embedder)"
            ) from None
        raise
    _shared._refuse_unbound_embedder(embedder, binding.model, db, args, switched=switched)
    # A typed embedder the calibration is not bound to must re-embed too, or the refusal's own
    # advice (pass --embedder) would end `unchanged` on an unchanged folder.
    rebind = binding.model is not None and embedder.name != binding.model
    # A store that recorded no spec (built by an older `recall index`) records this one, which only
    # a run that reaches the write lane does; an unchanged folder would return before it (CCA BUG-003).
    # A store that recorded a spec before profiles were recorded adopts its profile the same way,
    # or every profile guard would skip it for good (CCA STAKES-001).
    adopt = bool(spec) and (not binding.spec or binding.profile is None)
    # One walk serves both the refresh's change check and the budget warning below (CCA
    # PERF-004): the memo files are the same before and after, and the walk is the cost.
    snap = snapshot(roots)
    with LiteStore(db, dim=embedder.dim, tenant=tenant) as store:
        policy, context = _policy(store.tenant)
        result = refresh(
            store,
            roots,
            embedder,
            # A switch must reach the indexer: the no-change check looks at the memos only (CCA
            # BUG-001), so without this a typed switch on an unchanged folder did nothing.
            force=args.force or switched or rebind or adopt,
            wait_s=args.wait,
            allow_prune=args.allow_prune,
            security_policy=policy,
            security_context=context,
            key_root=_key_root(db),
            before=snap,
            # Also on a store that recorded no spec, so the guard engages from now on, and on a
            # rebind, so the binding names the new vectors.
            record_spec=spec if spec and (switched or rebind or adopt) else None,
            record_profile=profile,
            expected_embedder_binding=binding,
        )
    _print_report(result.to_dict(), result.render(), recorded_tenant, as_json=args.json)
    _warn_if_over_budget(snap, budget)
    if result.outcome is Outcome.FAILED:
        raise SystemExit(EXIT_FAILED)
    if result.outcome is Outcome.BUSY:
        raise SystemExit(EXIT_BUSY)
