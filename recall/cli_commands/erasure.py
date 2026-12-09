"""The CLI preview and confirmation flow for forget and withdraw."""

from __future__ import annotations

import argparse

from recall.backends import lite_route_refusal, open_legacy_store
from recall.cli_commands._shared import _lite_read_embedder, _make_embedder, _runtime_route
from recall.control_plane import ControlPlane
from recall.lite import LiteStoreError, is_lite_dsn, lite_dsn_path
from recall.security_policy import access_context_from_environment, load_source_policy
from recall.store import PgVectorStore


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
