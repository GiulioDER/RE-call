"""The CLI preview and confirmation flow for forget and withdraw."""

from __future__ import annotations

import argparse
import os
from typing import TYPE_CHECKING, NamedTuple

from recall.backends import lite_route_refusal, open_legacy_store
from recall.cli_commands import PG_DEAD_ROW_VERSIONS
from recall.cli_commands._shared import _make_embedder, _runtime_route, _typed_and_shell_embedder
from recall.control_plane import ControlPlane
from recall.lite import LiteStoreError, is_lite_dsn, lite_dsn_path
from recall.security_policy import access_context_from_environment, load_source_policy
from recall.store import PgVectorStore

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generation_store import GenerationStore
    from recall.runtime_route import RuntimeRoute
    from recall.security_policy import AccessContext, SourceSecurityPolicy


def _check_lite_forget_target(dsn: str, tenant: str, command: str = "forget") -> dict[str, str]:
    """Return read-only metadata for a lite file forget can open.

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
    meta = lite_file_meta(path, require_corpus=True)
    if meta is None:
        raise SystemExit(f"{command}: {path} is not a lite store (it lacks the RE-call corpus schema); nothing deleted or written")
    if meta.get("tenant") != tenant:
        raise SystemExit(
            f"{command}: {path} holds tenant {meta.get('tenant')!r}, not {tenant!r}; pass --tenant "
            f"{meta.get('tenant')}; nothing deleted"
        )
    return meta


def _cmd_forget(args: argparse.Namespace) -> None:
    _cmd_remove(args, withdraw=False)


def _cmd_withdraw(args: argparse.Namespace) -> None:
    _cmd_remove(args, withdraw=True)


class _Resolution(NamedTuple):
    """What the preview and the erasure act on: each found name's sources, and the rest."""

    resolved: dict[str, list[str]]
    targets: list[str]
    unseen: list[str]
    unseen_note: str


def _cmd_remove(args: argparse.Namespace, *, withdraw: bool) -> None:
    """`recall forget`, or with `withdraw`, `recall withdraw`: one preview-then-erase flow."""
    from recall.memory_lifecycle import ErasurePreflightRefused, refuse_ambiguous_names

    command = "withdraw" if withdraw else "forget"
    route = _runtime_route(args)
    security_policy = load_source_policy()
    security_context = (
        access_context_from_environment(args.tenant, purpose="erasure")
        if security_policy is not None
        else None
    )
    generation_mode = route.uses_generation
    lite_meta = _refuse_before_opening(args, route, command)
    embedder = _make_embedder(str(args.embedder)) if lite_meta is None else None
    if embedder is not None:
        dim = embedder.dim
    else:
        assert lite_meta is not None
        try:
            dim = int(lite_meta["dim"])
        except ValueError as exc:
            raise SystemExit(f"{command}: invalid Lite store embedding width; nothing deleted") from exc
    gen_store, forget_store = _open_erasure_store(args, dim, generation_mode)
    with forget_store as store:
        store.check_schema()
        requested = _requested_sources(store, args.sources, command, security_policy, security_context)
        found = _resolve(store, requested, withdraw=withdraw, generation_route=gen_store is not None)
        if security_policy is not None:
            assert security_context is not None
            _authorize_targets(
                store, command, requested, found, security_policy, security_context, withdraw=withdraw
            )
        try:
            refuse_ambiguous_names(
                store, None, found.resolved, found.targets, security_policy, security_context, withdraw=withdraw
            )
        except ErasurePreflightRefused as exc:
            raise SystemExit(f"{command}: {exc}; nothing deleted") from None
        if not args.yes:
            _print_preview(command, found, generation_route=gen_store is not None)
        else:
            _erase(
                args, store, command, found, withdraw=withdraw,
                generation_route=gen_store is not None, security_policy=security_policy,
                security_context=security_context, embedder=embedder, lite_meta=lite_meta,
            )


def _refuse_before_opening(
    args: argparse.Namespace, route: RuntimeRoute, command: str,
) -> dict[str, str] | None:
    """Check the route and options, then return any Lite target's validated metadata."""
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    if (refusal := route.table_refusal(args.table, f"recall {command}")) is not None:
        raise SystemExit(refusal)
    if is_lite_dsn(args.dsn):
        return _check_lite_forget_target(args.dsn, args.tenant, command)
    if getattr(args, "vacuum", False):
        raise SystemExit(
            f"{command}: --vacuum applies to a lite store; on PostgreSQL, {PG_DEAD_ROW_VERSIONS}; "
            "nothing deleted"
        )
    return None


def _open_erasure_store(
    args: argparse.Namespace, dim: int, generation_mode: bool
) -> tuple[GenerationStore | None, PgVectorStore]:
    """The store the erasure runs on, and the same store typed as a GenerationStore on that route."""
    from recall.generation_store import GenerationStore

    # Keep a GenerationStore-typed handle alongside the widened one: the corpus probe
    # exists only on the subclass, and narrowing here is what lets the type checker see it.
    gen_store: GenerationStore | None = (
        GenerationStore(args.dsn, dim, tenant=args.tenant) if generation_mode else None
    )
    forget_store: PgVectorStore = (
        gen_store
        if gen_store is not None
        else open_legacy_store(args.dsn, dim=dim, table=args.table, tenant=args.tenant)
    )
    return gen_store, forget_store


def _requested_sources(
    store: PgVectorStore,
    sources: list[str],
    command: str,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
) -> list[str]:
    """The named sources once each, refused whole if one is blank or the policy denies one."""
    requested = list(dict.fromkeys(sources))
    # Reject a blank argument before anything commits. `recall forget "$A" "$B" --yes`
    # with one variable unset otherwise erased the first source, raised out of the
    # per-source loop, and printed nothing at all.
    if any(not source.strip() for source in requested):
        raise SystemExit(
            f"{command}: empty source argument (an unset shell variable?); nothing deleted"
        )
    if security_policy is not None:
        from recall.memory_lifecycle import denied_erasure_requests

        assert security_context is not None
        denied = denied_erasure_requests(store, None, requested, security_policy, security_context)
        if denied:
            raise SystemExit(f"{command}: source authorization denied for " + ", ".join(denied))
    return requested


def _resolve(
    store: PgVectorStore, requested: list[str], *, withdraw: bool, generation_route: bool
) -> _Resolution:
    """The requested names the tenant holds, by any name RE-call shows for them.

    The preview asks the resolution the erasure acts on, so a name a search hit or `recall
    provenance current` shows (a memo's `file`) is found by both, on every route. On the
    generation route it covers every generation, the manifests and the adopted v0.8 table.
    """
    from recall.memory_lifecycle import resolve_erasure_sources

    resolved = resolve_erasure_sources(store, requested, withdraw=withdraw)
    unseen = [s for s in requested if s not in resolved]
    note = (
        "not present in any generation, manifest, or the adopted v0.8 table, so "
        "NOT erased and NOT tombstoned (check for typos)"
        if generation_route
        else "not found (check for typos)"
    )
    return _Resolution(
        resolved=resolved,
        targets=[s for s in requested if s in resolved],
        unseen=unseen,
        unseen_note=f"{note}: {', '.join(unseen)}",
    )


def _authorize_targets(
    store: PgVectorStore,
    command: str,
    requested: list[str],
    found: _Resolution,
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext,
    *,
    withdraw: bool,
) -> None:
    """Refuse the erasure if the policy denies any name a found source, or a requested path the store
    has no row for, is known by."""
    from recall.memory_lifecycle import ErasureNotAuthorized, authorize_erasure_sources

    try:
        authorize_erasure_sources(
            store, None, found.resolved, security_policy, security_context,
            withdraw=withdraw, requested=requested,
        )
    except ErasureNotAuthorized as exc:
        reason = str(exc)
        if exc.denied_subjects:
            reason = "source authorization denied for " + ", ".join(exc.denied_subjects)
        raise SystemExit(f"{command}: {reason}; nothing deleted") from None


def _print_preview(command: str, found: _Resolution, *, generation_route: bool) -> None:
    """The dry run: what `--yes` would erase, counted by source, and what it would not."""
    preview: dict[str, str] = {}
    for name in found.targets:
        preview.setdefault(found.resolved[name][0], name)
    print(
        f"DRY RUN: would {command} {len(preview)} source(s): "
        f"{', '.join(preview.values()) if preview else '(none)'}"
    )
    if found.unseen:
        print(found.unseen_note)
    if generation_route and found.targets:
        # The irreversible half of an erasure on this route, stated before --yes rather
        # than discovered when a later build silently skips the URI (CCA DOC-021).
        print(
            "on the generation route each of these is also TOMBSTONED: no future "
            "generation build re-admits it, and nothing deletes a tombstone."
        )
    print("nothing deleted: re-run with --yes to actually delete.")


def _erase(
    args: argparse.Namespace,
    store: PgVectorStore,
    command: str,
    found: _Resolution,
    *,
    withdraw: bool,
    generation_route: bool,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    embedder: Embedder | None,
    lite_meta: dict[str, str] | None,
) -> None:
    """`--yes`: erase the found names and the unseen ones, report it, then vacuum if asked."""
    from recall.memory_lifecycle import ErasurePreflightRefused

    # One source per call: `delete_sources` commits a separate transaction each,
    # so a failure part way through leaves the earlier ones erased. Reporting from
    # a finally means a partial erasure is never silent.
    # An unseen name is passed on too: nothing of it is deleted or tombstoned (it
    # resolves to no rows), but the facts its memo supplied are retracted (or withdrawn)
    # and erased, which is how an erasure whose fact cleanup failed after its chunks went
    # is completed (issue 1616: a withdraw re-run by the name a search hit shows).
    names = [*found.targets, *found.unseen]
    cleanup_incomplete = False
    if names:
        # Imported here, not at module top: it pulls in pydantic, which every `recall
        # index` and `recall search` otherwise paid for at startup without using it.
        from recall.memory_lifecycle import _restate_after_withdrawal, forget_memory, withdraw_memory

        control_plane = ControlPlane(args.dsn) if generation_route else None
        withdrew: list[bool] = []
        try:
            if withdraw:
                withdrawn = withdraw_memory(
                    store, names, control_plane=control_plane,
                    security_policy=security_policy, security_context=security_context,
                    embedder=embedder, withdrew=withdrew if lite_meta is not None else None,
                )
                message, upkeep = withdrawn.message, lite_meta is not None and withdrawn.chunks_removed
                cleanup_incomplete = withdrawn.cleanup_incomplete
            else:
                forgotten = forget_memory(
                    store, names, control_plane=control_plane,
                    security_policy=security_policy, security_context=security_context,
                    embedder=embedder,
                )
                message, upkeep = forgotten.message, lite_meta is not None and forgotten.chunks_removed
                cleanup_incomplete = forgotten.cleanup_incomplete
        except ErasurePreflightRefused as exc:
            raise SystemExit(f"{command}: {exc}; nothing deleted") from None
        try:
            if upkeep and lite_meta is not None:
                message = _lite_erasure_upkeep(args, lite_meta, store, message, restate=any(withdrew))
            elif any(withdrew):
                message = _restate_after_withdrawal(store, message)
        finally:
            print(message[:1].lower() + message[1:])
    if found.unseen:
        print(found.unseen_note)
    if getattr(args, "vacuum", False):
        vacuum = getattr(store, "vacuum", None)
        if callable(vacuum):
            checkpoint_finished = vacuum()
            print("vacuumed the lite store file")
            if checkpoint_finished is False:
                print("WARNING: the vacuum checkpoint did not finish, so deleted bytes may remain in the write-ahead log.")
                cleanup_incomplete = True
    if cleanup_incomplete:
        raise SystemExit(1)


def _lite_erasure_upkeep(
    args: argparse.Namespace, lite_meta: dict[str, str], store: PgVectorStore, message: str, *, restate: bool,
) -> str:
    """Try to refit a Lite store after its erasure has committed; with `restate`, record the facts
    its memos state whether or not the refit runs (`_after_lite_erasure`)."""
    from recall.lite.refresh import profile_mismatch
    from recall.memory_lifecycle import _after_lite_erasure

    restore = profile_mismatch(lite_meta.get("embedder_profile"), os.environ.get("RECALL_EMBED_PROFILE", "").strip())
    if restore is not None:
        stale = f"{message} Calibration: stale. {restore}, then run `recall lite refresh`."
        return _after_lite_erasure(store, None, stale, restate=restate)
    typed, _ = _typed_and_shell_embedder(args)
    spec = typed or lite_meta.get("embedder_spec") or str(args.embedder)
    try:
        embedder = _make_embedder(spec)
    except SystemExit:
        failed = f"{message} Lite upkeep could not initialize the embedder. Run `recall lite refresh`."
        return _after_lite_erasure(store, None, failed, restate=restate)
    return _after_lite_erasure(store, embedder, message, restate=restate)


def _register_forget(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
            "field printed by `recall search`; a name matching more than one stored source (a `recall index` path and a generation's file:// URI for one memo) is refused as ambiguous, and the refusal lists the exact names to pass (under a source policy, only if you may erase each by its path). A source this store has never seen is reported as NOT "
            "erased and NOT tombstoned rather than acted on, though on a lite store or the legacy table the facts it supplied are still "
            "erased if no other memo had that name, which is how a forget whose fact erasure failed is completed. "
            "A generation store decides facts by memo name: there they are erased once no stored memo has that "
            "name, and a full path does not separate memos that shared it. The fact values "
            "these sources supplied are erased with them: a fact whose only evidence they were is "
            "retracted, so it is no longer listed, and its value and every evidence card citing these "
            "sources are rewritten in place under fresh ids, and the replay receipts naming them are "
            "deleted, so the fact ledger keeps the shape of its history and not the value. A value another "
            "surviving memo also states stays. On a lite store or the legacy table a memo whose "
            "file was deleted from disk, and pruned by the next index, counts as surviving: its "
            "fact is hidden until the file comes back, unless this forget names that memo too, "
            "by its file name if no other memo had that name, otherwise by its full source path "
            "(a memo pruned before 0.15.0 left no record and counts as forgotten). On a lite store the freed bytes are zeroed in the "
            f"file and its write-ahead log; on PostgreSQL, {PG_DEAD_ROW_VERSIONS}, and PostgreSQL's "
            "WAL, replicas and backups are the operator's to manage. Whatever a forgotten memo "
            "superseded stays retired: to give it back, because the memo was a mistake, use "
            "`recall withdraw`."
        ),
        help="permanently delete indexed memory for the given source(s); irreversible",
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
        "and changes nothing: this command is the right-to-erasure path, it is "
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


def _register_withdraw(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_withdraw = sub.add_parser(
        "withdraw",
        description=(
            "Withdraw memory that was a MISTAKE: erase the named source(s) exactly as `recall "
            "forget` does (IRREVERSIBLE, and tombstoned on the generation route, "
            "RECALL_INDEX_MODE=generation, the default under RECALL_ENV=production), and give back "
            "what they superseded. `forget` keeps retired whatever a memo superseded; `withdraw` "
            "voids its `supersedes:` claims, so what it replaced is current again, and whatever "
            "superseded it now supersedes what it replaced (in a -> b -> c, withdrawing b leaves a "
            "retired by c). In the fact ledger each statement accepted on their evidence alone "
            "is withdrawn and stops retiring what it superseded; a fact another memo still states "
            "stays current and can keep retiring that value, so name every memo that states it in "
            "one call to take them all back. The fact values these sources "
            "supplied are erased as `recall forget` erases them. A memo forgotten or pruned "
            "earlier can be withdrawn by its file name if no other memo had that name, otherwise by "
            "its full source path; a generation store decides facts by memo name, which a full path does "
            "not separate. On every store the facts of a memo already forgotten are decided by its memo "
            "name, so withdrawing any memo that had that name, by its full source path too, can also "
            "withdraw them, under a source policy only when a memo is recorded under that name and you "
            "may erase each one."
        ),
        help="erase memory that was a mistake and bring back what it replaced; irreversible",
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


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_forget(sub)
    _register_withdraw(sub)
