"""CLI registration and handlers for quickstart."""

from __future__ import annotations

import argparse
from pathlib import Path

from recall.context import context_policy_for_profile
from recall.embeddings import Embedder, embedding_profile_id
from recall.index import Indexer
from recall.store import (
    DEFAULT_TABLE,
    PgVectorStore,
    redacted_dsn,
    require_secure_dsn,
)
from recall.trust_policy import TrustPolicy
from recall.cli_commands._shared import (
    _make_embedder,
    _refuse_removed_entailment,
    _run_queries,
)

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    register_quickstart(sub)


def register_quickstart(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _quickstart_blurb = (
        "start a throwaway database, index the bundled demo corpus and answer three queries"
    )
    p_quickstart = sub.add_parser(
        "quickstart",
        help=_quickstart_blurb,
        description=(
            f"{_quickstart_blurb}. One command from a fresh `pip install` to a real answer, "
            "including the PostgreSQL it needs. Nothing is calibrated and nothing is registered "
            "with an agent: this exists to show what the retrieval layer does, and prints the "
            "next step for each. Remove everything it created with `recall quickstart --remove`."
        ),
    )
    # ⚠️ **No `_opens_db=True`, and that is the point.** The flag drives `main()`'s DSN resolution,
    # its secure-DSN guard and its .env refusal, all of which act on a DSN this command does not
    # have yet: it PROVISIONS the database it is about to use. Declaring the flag would refuse the
    # run over a configuration problem the quickstart exists to bypass, which is exactly the dead
    # end the `setup` carve-out below already had to be written for once.
    p_quickstart.set_defaults(func=_cmd_quickstart)
    # ⚠️ `--existing-dsn`, NOT `--dsn`. The parent parser already owns `--dsn` (aliased from
    # `--serving-dsn`, with a default), so a subparser option of the same name would be a second
    # `--dsn` whose meaning depended on which side of the word `quickstart` the reader typed it,
    # and only one of the two would be read. A distinct name cannot be given by accident.
    p_quickstart.add_argument(
        "--existing-dsn",
        dest="existing_dsn",
        default=None,
        help=(
            "use a PostgreSQL you already have instead of starting one. Needs the pgvector "
            "extension available and a role that may create tables. Skips Docker entirely."
        ),
    )
    p_quickstart.add_argument(
        "--remove",
        action="store_true",
        help="stop the quickstart database and destroy its volume, then exit",
    )


def _cmd_quickstart(args: argparse.Namespace) -> None:
    _quickstart(args)


def _quickstart(args: argparse.Namespace) -> None:
    """`recall quickstart`: provision, index, answer, and say what to do next.

    Kept apart from the shared resolved-DSN/embedder/store flow deliberately: this command
    resolves its own DSN by creating the database, so folding it into that flow would mean
    making three shared preconditions conditional. It is also the one command whose whole value
    is the ORDER of what the reader sees, and that order is much easier to keep right when it is
    readable in one screen.

    Nothing here is calibrated. `_cli_trust` therefore prints its uncertified-threshold notice, and
    that notice is a feature of this command rather than noise to be suppressed: the first thing a
    reader should learn is that the threshold answering their queries is not a calibration, because
    the second thing they will want is the command that fits a real one.
    """
    from recall.quickstart import QUICKSTART_TABLE, next_steps, remove_stack
    from recall.schema import SchemaTooOld, apply_migrations, schema_status

    if args.remove:
        target = remove_stack()
        print(
            "removed the quickstart database and its volume"
            if target
            else "nothing to remove: no quickstart stack has been created on this machine"
        )
        return

    # Before Docker, the database and the embedder: this command applied the removed judge
    # whenever RECALL_ENTAILMENT was on, exactly as `recall search` did, so it refuses the same way.
    _refuse_removed_entailment()

    provisioned = _quickstart_check_target(args)

    # Resolved before the database is touched: an unusable `--embedder` is a mistake the reader can
    # fix in a second, and discovering it after a PostgreSQL image has been pulled wastes minutes
    # on their first impression of this project. `dim` is also needed to apply the schema, and the
    # schema's vector width is welded to the table.
    embedder = _make_embedder(args.embedder)

    dsn, compose_path = _quickstart_database(args, provisioned)

    # ⛔ **Own table first, default target ONLY if the database demands it.**
    #
    # Two hazards pull in opposite directions and the order below is what satisfies both.
    #
    # On a FRESH database, `quickstart_chunks` alone raises `SchemaTooOld`: global generation
    # migrations are recorded against `chunks` and no other table may be migrated before them.
    # That is documented in the README and it is the state every new reader is in. Applying the
    # default target unconditionally fixes it and was the first attempt.
    #
    # ⚠️ It was wrong, and `--existing-dsn` is where it bites. A reader pointing this at a database
    # they already use has a `chunks` table at THEIR embedder's width, and an unconditional call
    # asks for it at this command's width: `SchemaIncompatible: table 'chunks' uses vector(64),
    # requested dimension is 384`. The quickstart would refuse to run against exactly the database
    # its own flag invites, and its whole isolation story is that it never touches `chunks`.
    #
    # Attempting the quickstart table first distinguishes the two by asking the database rather
    # than guessing. Where `chunks` already exists at another width the globals are already
    # applied, the first call succeeds, and `chunks` is never opened.
    #
    # ⚠️ A `SchemaTooOld` is NOT proof of an empty database: an older recall install whose global
    # migrations are only partly applied raises it too (CCA DAT-009). Migrating that install's
    # `chunks` and globals forward is the operator's decision, so the default target is applied
    # only when the ledger records nothing at all, for `chunks` or for the globals. The stack this
    # command provisioned is its own, so an upgrade still migrates that one forward.
    try:
        apply_migrations(dsn, table=QUICKSTART_TABLE, dim=embedder.dim)
    except SchemaTooOld as exc:
        installed = schema_status(dsn, table=DEFAULT_TABLE, dim=embedder.dim).migrations
        if not provisioned and any(migration.state != "pending" for migration in installed):
            raise SystemExit(
                "recall quickstart: this database holds an older recall install whose schema is "
                "not current, and the quickstart will not migrate it for you. Bring it up to date "
                "with `recall schema apply` first if you mean to, or point the quickstart at a "
                "database of its own."
            ) from exc
        apply_migrations(dsn, table=DEFAULT_TABLE, dim=embedder.dim)
        apply_migrations(dsn, table=QUICKSTART_TABLE, dim=embedder.dim)
    print(f"  applied the schema to {QUICKSTART_TABLE} at dim={embedder.dim}")

    _quickstart_index_and_ask(dsn, embedder)
    _quickstart_explain()
    for line in next_steps(dsn, provisioned=provisioned, compose_path=compose_path):
        print(line)


def _quickstart_check_target(args: argparse.Namespace) -> bool:
    """Refuse an insecure `--existing-dsn`, or a machine without Docker, before any write."""
    from recall.quickstart import docker_unavailable_reason

    provisioned = args.existing_dsn is None
    if not provisioned:
        # The global CLI guard cannot see this command's separately supplied DSN.
        try:
            require_secure_dsn(args.existing_dsn)
        except PermissionError as exc:
            raise SystemExit(f"the quickstart's existing DSN is refused: {exc}") from exc
    if provisioned:
        # Checked BEFORE anything is written. A reader without Docker should get advice, not a
        # half-provisioned directory they then have to know to delete.
        reason = docker_unavailable_reason()
        if reason:
            raise SystemExit(reason)
    return provisioned


def _quickstart_database(
    args: argparse.Namespace, provisioned: bool
) -> tuple[str, Path | None]:
    """Start the throwaway database or name the reader's; return its DSN and compose file."""
    from recall.quickstart import provision

    if provisioned:
        print("starting a throwaway PostgreSQL (first run pulls an image, later runs reuse it)")
        dsn, port, compose_path, reused = provision()
        print(f"  {'reused' if reused else 'started'} the quickstart database on 127.0.0.1:{port}")
    else:
        # `redacted_dsn`, because this one is the reader's and may carry a real password. The
        # quickstart's own DSN is printed in full a few lines up, deliberately: see `next_steps`.
        dsn, compose_path = args.existing_dsn, None
        print(f"using the database you supplied: {redacted_dsn(dsn)}")
    return dsn, compose_path


def _quickstart_index_and_ask(dsn: str, embedder: Embedder) -> None:
    """Index the demo corpus into its own table and tenant, then ask the three queries."""
    from recall.quickstart import DEMO_QUERIES, QUICKSTART_TABLE, QUICKSTART_TENANT, demo_corpus

    # ⚠️ Its own table AND its own tenant. These 22 documents are fiction about a fictional
    # service; indexed into `chunks`/`default` they would be retrieved beside a reader's real
    # memory the first time they pointed anything real at the same database.
    with PgVectorStore(
        dsn, dim=embedder.dim, table=QUICKSTART_TABLE, tenant=QUICKSTART_TENANT
    ) as store:
        store.check_schema()
        stats = Indexer(
            store,
            embedder,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path(demo_corpus())
        # ⚠️ Report what the STORE holds, not only what this run wrote. Re-indexing skips a file
        # whose content hash is unchanged, so the second run of the quickstart wrote nothing and
        # printed "indexed 0 chunks from 0 files", which reads as a failed index rather than as a
        # corpus that was already there. `stats` is still shown when it is non-zero, because
        # "wrote 22" and "found 22 already present" are genuinely different events.
        held = store.count()
        if stats.chunks:
            print(f"  indexed {stats.chunks} chunks from {stats.files} files\n")
        else:
            print(f"  corpus already indexed: {held} chunks present, nothing to re-read\n")
        print("Three queries. The second one is the reason this project exists.\n")
        # ⚠️ **Development trust, stated here rather than inherited, and this was a real crash.**
        # `TrustPolicy.from_env` defaults to STRICT, and a strict policy refuses an uncalibrated
        # corpus outright: every one of these three queries died with
        # `TrustRefusal: INDEX_NOT_READY` and the reader's first run ended in a traceback. That is
        # correct behaviour for the library and wrong for this command, because this corpus is
        # uncalibrated BY CONSTRUCTION: calibration needs labelled queries the reader has not
        # written yet, and demanding them here would rebuild the seven-step install this command
        # exists to replace.
        #
        # Scoped to these three queries and never exported, so nothing the reader runs afterwards
        # inherits a relaxed posture. `_cli_trust` still prints its uncertified-threshold notice,
        # which is the honest half: the reader is told the number is not a calibration, and the
        # next-steps block below tells them which command fits a real one.
        _run_queries(
            store,
            embedder,
            list(DEMO_QUERIES),
            None,
            policy=TrustPolicy.development(),
        )


def _quickstart_explain() -> None:
    """Say what the three queries showed, and what the DEGRADED code on every result means."""
    print("What just happened, in order:")
    print("  1. an ordinary question, answered from the corpus;")
    print(
        "  2. a question whose nearest match is a RETRACTED claim. `cache_ttl_v2.md` supersedes "
        "`cache_ttl_v1.md`, so the 15 minute answer is marked superseded and points at the 60 "
        "second one that replaced it. A plain vector index returns the retracted answer here;"
    )
    print("  3. a question the corpus cannot answer, refused rather than answered.\n")
    # Explained rather than hidden. Every result above carries a DEGRADED code, which a
    # first-time reader reads as breakage and which is in fact the system declining to overstate
    # what it knows. Suppressing the flag for the demo would be the exact dishonesty this project
    # is about; leaving it unexplained loses the reader instead. So: say what it means, and name
    # the command that certifies a corpus. No code is named: which one this corpus reports
    # depends on its binding, and `recall setup` does not clear either (CCA DOC-022).
    print(
        "The DEGRADED code on every result above is not an error. It is this corpus telling you "
        "its threshold was never fitted to it, so no verdict here is certified. That is the state "
        "a strict deployment REFUSES to answer from, and it is why the demo had to ask for "
        "development trust explicitly. `recall wizard` builds a calibrated, promoted generation, "
        "which is what certifies a corpus.\n"
    )


