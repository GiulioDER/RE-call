"""The ``recall provenance`` command group."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recall.cli_commands import PG_DEAD_ROW_VERSIONS
from recall.provenance_controller import (
    FactApplicationRequest,
    ProvenanceController,
    decision_payload,
    evidence_card_from_payload,
    source_digest,
)
from recall.types import AtomicFact, EvidenceCard

if TYPE_CHECKING:
    import sqlite3

    from recall.fact_current import CurrentFactsStatus
    from recall.fact_events import FactEvent
    from recall.fact_retraction import FactOperation
    from recall.lite import LiteStore
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "provenance",
        help="apply structured facts through the deterministic provenance controller",
        description=(
            "Apply structured facts through server-created evidence cards, or inspect the current "
            "tenant-scoped deterministic provenance projection."
        ),
    )
    parser.set_defaults(_opens_db=True, func=_cmd_provenance)
    commands = parser.add_subparsers(dest="provenance_cmd", required=True)

    apply = commands.add_parser("apply", help="apply a claim using server-created evidence cards")
    apply.add_argument("--claim", required=True, help="JSON file containing one atomic fact")
    apply.add_argument("--cards", required=True, help="JSON file containing evidence cards")
    apply.add_argument("--request-id", required=True)
    apply.add_argument("--generation", required=True)
    apply.add_argument("--writer", default="cli")
    apply.add_argument("--sqlite-path", default=None, metavar="PATH")
    apply.add_argument("--source-root", default=None, metavar="PATH")

    current = commands.add_parser("current", help="read the current fact projection")
    current.add_argument("--as-of", default=None)
    current.add_argument("--sqlite-path", default=None, metavar="PATH")

    rebuild = commands.add_parser(
        "rebuild",
        help="rebuild the materialized current facts from the fact ledger",
        description=(
            "Rebuild the tenant's materialized current facts (recall.fact_current) from its "
            "immutable fact ledger. They are derived state. A read replays the ledger whenever "
            "they lag it, so filing missing events changes only how fast a read is answered. A read does "
            "not notice a row filed wrongly (by an older build, or by an edit): such a row can give a "
            "wrong answer, which --check --verify reports and a rebuild corrects. "
            "--check reports without writing. --reconcile materializes only the events the tables lack. "
            "On PostgreSQL it repairs derived rows directly in bounded batches while preserving the "
            "materialization outbox's delivery state. --check --verify "
            "also recomputes every row from the ledger and compares, so an edited table is found "
            "even when the counts agree; it exits 1 on a difference."
        ),
    )
    mode = rebuild.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report whether the tables are current; write nothing")
    mode.add_argument("--reconcile", action="store_true", help="materialize only the events the tables lack")
    rebuild.add_argument(
        "--verify", action="store_true",
        help="with --check: recompute every row from the ledger and compare; exit 1 on a difference",
    )
    rebuild.add_argument("--sqlite-path", default=None, metavar="PATH")
    erase = commands.add_parser(
        "erase",
        help="erase every fact value this tenant's fact ledger holds (tenant erasure)",
        description=(
            "Erase every fact value the tenant's fact ledger holds, as `recall forget` erases the "
            "values of the memos it forgets: every fact payload and every evidence card are "
            "rewritten in place under fresh ids, so the ledger keeps the shape of its history "
            "(event types, times, memo names) and no value or hash of one, and the replay receipts "
            "naming them are deleted. An observation that measured one of those values loses its value "
            "and the hash of its output, and keeps refusing every claim of its key that holds at the "
            "instant it was observed, until it expires or "
            "`recall observations remove` takes it back; one that measured another value keeps it, and "
            "loses only the hash of its output when that output is the same as an erased one's. "
            "Nothing is listed by `recall_current_facts` afterwards. Chunks are not touched; "
            "forget their sources too. IRREVERSIBLE. Without --yes it only previews the counts. "
            "On PostgreSQL it runs through the controller role (RECALL_FACT_WRITE_DSN) and "
            f"{PG_DEAD_ROW_VERSIONS}; WAL, replicas and backups are the operator's to manage. It waits "
            "up to 300 seconds for other operations of the tenant, such as fact applications, index runs, "
            "generation gc and other erasures, to end. "
            "On a lite store the freed bytes are zeroed in the file and its write-ahead log."
        ),
    )
    erase.add_argument("--yes", action="store_true", help="actually erase; without it, preview only")
    erase.add_argument(
        "--vacuum",
        action="store_true",
        help="lite store only: VACUUM the file afterwards, which also compacts it",
    )
    erase.set_defaults(sqlite_path=None)


def _read_cards(path: str) -> tuple[EvidenceCard, ...]:
    payload: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("cards", [])
    if not isinstance(payload, list):
        raise SystemExit("--cards must contain a JSON array or an evidence result object")
    try:
        return tuple(evidence_card_from_payload(item) for item in payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"invalid evidence card payload: {exc}") from exc


def _lite_file(path: Path) -> tuple[dict[str, str] | None, set[str]]:
    """A lite file's `meta` table (None when it has none) and its table names, read-only."""
    import sqlite3

    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None, set()
    try:
        tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "meta" not in tables:
            return None, tables
        return {str(key): str(value) for key, value in conn.execute("SELECT key, value FROM meta").fetchall()}, tables
    except sqlite3.Error:
        return None, set()
    finally:
        conn.close()


def _lite_target(args: argparse.Namespace) -> tuple[Path, dict[str, str], set[str]]:
    """The lite file a `sqlite:///` DSN names, checked without writing to it.

    The generation route is refused by name; a file that does not exist, or is not a lite store,
    is refused untouched. Opening a `LiteStore` on either would create it, or stamp it with a
    tenant and a width, which a later `recall index` at the real width then refuses.
    """
    from recall.backends import lite_route_refusal
    from recall.lite import LiteStoreError, lite_dsn_path
    from recall.runtime_route import resolve_runtime_route

    route = getattr(args, "_runtime_route", None) or resolve_runtime_route()
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    try:
        path = lite_dsn_path(args.dsn)
    except LiteStoreError as exc:
        raise SystemExit(f"{exc}; nothing was read or created") from None
    if not path.exists():
        raise SystemExit(f"{path} does not exist; nothing was read or created (build it with `recall setup --lite`)")
    meta, tables = _lite_file(path)
    if meta is None or "dim" not in meta:
        raise SystemExit(f"{path} is not a lite store (its RE-call metadata is incomplete); nothing was read or written")
    return path, meta, tables


def _open_lite(args: argparse.Namespace, dim: int) -> LiteStore:
    """The lite store at the width `dim`, a mismatch refused by name instead of a traceback."""
    from recall.backends import open_legacy_store
    from recall.lite import LiteStoreError, lite_dsn_path
    from recall.lite.inspect import lite_file_meta

    path = lite_dsn_path(args.dsn)
    if lite_file_meta(path, require_corpus=True) is None:
        raise SystemExit(f"{path} is not a lite store (it lacks the RE-call corpus schema); nothing was written")
    try:
        store = open_legacy_store(args.dsn, dim=dim, table=args.table, tenant=args.tenant)
    except LiteStoreError as exc:
        raise SystemExit(f"provenance: {exc}") from exc
    return cast("LiteStore", store)


def _controller_dsn(serving_dsn: str) -> str:
    import os

    from recall.dsn_security import redacted_dsn, require_secure_dsn
    from recall.fact_retraction import FACT_WRITE_DSN_ENV

    controller_dsn = os.environ.get(FACT_WRITE_DSN_ENV, "").strip()
    if controller_dsn and controller_dsn != serving_dsn:
        try:
            require_secure_dsn(controller_dsn)
        except PermissionError as exc:
            reason = str(exc).replace(redacted_dsn(controller_dsn), "the controller connection")
            raise SystemExit(f"provenance: {FACT_WRITE_DSN_ENV}: {reason}") from None
    return controller_dsn


def _fact_write_targets(serving_dsn: str, operation: FactOperation) -> tuple[str, str]:
    from recall.fact_retraction import FACT_WRITE_DSN_ENV, fact_write_targets

    controller_dsn = _controller_dsn(serving_dsn)
    try:
        return fact_write_targets(
            serving_dsn, {FACT_WRITE_DSN_ENV: controller_dsn}, operation=operation,
        )
    except ValueError as exc:
        raise SystemExit(f"provenance: {exc}") from None


def _rebuild_postgres(args: argparse.Namespace, action: str) -> tuple[Any, int, dict[str, object] | None]:
    from recall.fact_current import PostgresCurrentFacts

    dsn = args.dsn if action == "check" else _fact_write_targets(args.dsn, "projection")[0]
    facts = PostgresCurrentFacts(dsn, tenant_id=args.tenant)
    if action == "check":
        return facts.status(), 0, facts.verify().to_payload() if args.verify else None
    if action == "rebuild":
        return facts.rebuild(), 0, None
    # Repair derived rows directly. External outbox acknowledgements belong to their
    # configured materializer and cannot also represent current-table repair.
    reconciled = 0
    while delivered := facts.reconcile(limit=1000):
        reconciled += delivered
    return facts.status(), reconciled, None


@contextmanager
def _lite_fact_snapshot(
    path: Path, args: argparse.Namespace, command: str,
) -> Iterator[tuple[sqlite3.Connection, set[str]]]:
    import sqlite3

    from recall.db_constants import DEFAULT_TABLE

    if args.table != DEFAULT_TABLE:
        raise SystemExit(
            f"{command}: a lite store has one table, {DEFAULT_TABLE!r}. "
            f"--table {args.table!r} cannot be honoured"
        )
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if conn.execute("SELECT value FROM meta WHERE key = 'tenant'").fetchone() != (args.tenant,):
                raise SystemExit(f"{command}: the store tenant changed during inspection. Retry the command.")
            yield conn, tables
    except sqlite3.Error as exc:
        raise SystemExit(f"{command}: cannot read the Lite fact tables ({type(exc).__name__})") from None


def _check_lite(path: Path, args: argparse.Namespace) -> tuple[CurrentFactsStatus, int, dict[str, object] | None]:
    from recall.fact_current import (
        CURRENT_EVENTS_TABLE,
        CURRENT_STATE_TABLE,
        CURRENT_TABLE,
        CurrentFactsStatus,
        SQLiteCurrentFacts,
    )
    from recall.fact_ledger import FACT_LEDGER_TABLE

    with _lite_fact_snapshot(path, args, "provenance rebuild") as (conn, tables):
        if FACT_LEDGER_TABLE not in tables:
            empty: dict[str, object] | None = (
                {"matches": True, "reason": "no fact was ever applied"} if args.verify else None
            )
            return CurrentFactsStatus(args.tenant, 0, 0, 0, "table", None), 0, empty
        current_tables = {CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE, CURRENT_TABLE}
        if current_tables <= tables:
            facts = SQLiteCurrentFacts(conn, tenant_id=args.tenant)
            return facts.status(), 0, facts.verify().to_payload() if args.verify else None
        row = conn.execute(
            "SELECT count(*) FROM recall_fact_ledger_events WHERE tenant_id = ?", (args.tenant,)
        ).fetchone()
        assert row is not None
        count = int(row[0])
        if tables & current_tables:
            reason = "the current-facts schema is incomplete. Run recall provenance rebuild to repair it"
            verification: dict[str, object] | None = (
                {"matches": False, "reason": reason} if args.verify else None
            )
            return CurrentFactsStatus(args.tenant, count, 0, 0, "replay", reason), 0, verification
        reason = "the file has no current-facts tables yet"
        verification = {"matches": count == 0, "reason": reason} if args.verify else None
        return CurrentFactsStatus(args.tenant, count, 0, 0, "table", reason), 0, verification


def _rebuild_lite(args: argparse.Namespace, action: str) -> tuple[Any, int, dict[str, object] | None]:
    from recall.fact_current import CurrentFactsStatus, SQLiteCurrentFacts
    from recall.fact_ledger import FACT_LEDGER_TABLE
    from recall.lite.facts import ensure_fact_tables

    path, meta, tables = _lite_target(args)
    if meta.get("tenant") != args.tenant:
        raise SystemExit(f"provenance rebuild: {path} holds tenant {meta.get('tenant')!r}; pass --tenant {meta.get('tenant')}")
    if action == "check":
        return _check_lite(path, args)
    if FACT_LEDGER_TABLE not in tables:
        # No fact was ever applied: nothing to rebuild, and opening the ledger would create it.
        return CurrentFactsStatus(args.tenant, 0, 0, 0, "table", None), 0, None
    with _open_lite(args, int(meta["dim"])) as store:
        ensure_fact_tables(store)
        facts = SQLiteCurrentFacts(store._conn, tenant_id=args.tenant, write=store._write)
        if action == "rebuild":
            return facts.rebuild(), 0, None
        # A lite file has no outbox: its appends materialize in their own transaction, so what
        # the tables lack was written by an older build, and is filed directly.
        reconciled = facts.reconcile()
        return facts.status(), reconciled, None


def _cmd_rebuild(args: argparse.Namespace, lite: bool) -> None:
    if args.sqlite_path:
        raise SystemExit(
            "provenance rebuild: the --sqlite-path adapter replays its file in memory and keeps no "
            "current-facts tables; pass the store's DSN instead (PostgreSQL, or a sqlite:/// lite store)"
        )
    if args.verify and not args.check:
        raise SystemExit("provenance rebuild: --verify needs --check (it reports and writes nothing)")
    action = "check" if args.check else "reconcile" if args.reconcile else "rebuild"
    status, reconciled, verification = _rebuild_lite(args, action) if lite else _rebuild_postgres(args, action)
    payload: dict[str, object] = {"action": action, "reconciled": reconciled, **status.to_payload()}
    if verification is not None:
        payload["verify"] = verification
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    if verification is not None and not verification["matches"]:
        raise SystemExit(1)


def _current_lite(
    args: argparse.Namespace, instant: datetime,
) -> tuple[tuple[FactEvent, ...], dict[str, tuple[EvidenceCard, ...]]]:
    from recall.fact_current import (
        CURRENT_EVENTS_TABLE,
        CURRENT_STATE_TABLE,
        CURRENT_TABLE,
        SQLiteTables,
        current_view,
    )
    from recall.fact_ledger import FACT_LEDGER_TABLE
    from recall.provenance_listing import listing_from_current_view, project_current

    path, meta, tables = _lite_target(args)
    if meta.get("tenant") != args.tenant:
        print(f"{path} holds tenant {meta.get('tenant')!r}; pass --tenant {meta.get('tenant')} to read it", file=sys.stderr)
        return (), {}
    if FACT_LEDGER_TABLE not in tables:
        return (), {}
    with _lite_fact_snapshot(path, args, "provenance current") as (conn, snapshot_tables):
        if FACT_LEDGER_TABLE not in snapshot_tables:
            return (), {}
        ledger = SQLiteTables(conn, args.tenant)
        current_tables = {CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE, CURRENT_TABLE}
        if current_tables <= snapshot_tables and (view := current_view(ledger, instant, None)) is not None:
            return listing_from_current_view(view.current, view.support, instant, None)
        history = ledger.events(None)
        return listing_from_current_view(project_current(history, instant), history, instant, None)


def _require_sqlite_ledger(path: Path) -> None:
    """Refuse a path that holds no fact ledger: opening one there creates it, and it lists no fact."""
    import sqlite3

    from recall.fact_ledger import FACT_LEDGER_TABLE

    if not path.exists():
        raise SystemExit(f"provenance current: {path} does not exist; nothing was read or created")
    try:
        # Not `mode=ro`, which cannot read a file whose last writer was killed in a transaction.
        with closing(sqlite3.connect(path)) as conn:
            found = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (FACT_LEDGER_TABLE,)
            ).fetchone()
    except sqlite3.Error as exc:
        raise SystemExit(f"provenance current: cannot read {path}: {exc}") from None
    if found is None:
        raise SystemExit(f"provenance current: {path} holds no fact ledger; none was created")


def _cmd_current(args: argparse.Namespace, lite: bool) -> None:
    """`recall provenance current`: the tenant's current facts, read from its ledger alone."""
    from recall.fact_ledger import PostgresFactLedger, SQLiteFactLedger
    from recall.provenance_controller import current_fact_listing, listing_payload
    from recall.security_policy import access_context_from_environment, load_source_policy

    # Apply the same whole-source rule as `recall_current_facts`. Omit unreadable memos and
    # any fact left without a readable memo (CCA SEC-001 sibling, PR 977).
    permitted: Callable[[str], bool] | None = None
    if (security_policy := load_source_policy()) is not None:
        from recall.application.provenance import _readable_whole

        context = access_context_from_environment(args.tenant, purpose="retrieval")
        permitted = partial(_readable_whole, security_policy, context)

    instant = (
        datetime.fromisoformat(args.as_of.replace("Z", "+00:00"))
        if args.as_of
        else datetime.now(UTC)
    )
    if args.sqlite_path:
        _require_sqlite_ledger(Path(args.sqlite_path))
        with SQLiteFactLedger(args.sqlite_path, tenant_id=args.tenant) as ledger:
            listing = current_fact_listing(ledger, args.tenant, instant, None)
    elif lite:
        listing = _current_lite(args, instant)
    else:
        listing = current_fact_listing(
            PostgresFactLedger(args.dsn, tenant_id=args.tenant), args.tenant, instant, None
        )
    # The listing `recall_current_facts` prints, read from the ledger alone: the CLI has no
    # store to ask which memos are served, so it says `unchecked`, as the MCP tool does for
    # a store with no lookup.
    print(json.dumps({
        "tenant_id": args.tenant,
        "as_of": instant.isoformat(),
        **listing_payload(*listing, permitted),
        "served_state": "unchecked",
    }, ensure_ascii=False, indent=2, sort_keys=True))


def _managed_apply_access(tenant: str) -> tuple[SourceSecurityPolicy | None, AccessContext | None]:
    from recall.security_policy import access_context_from_environment, load_source_policy

    try:
        policy = load_source_policy()
        if policy is None:
            return None, None
        return policy, access_context_from_environment(tenant, purpose="retrieval")
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(
            f"provenance apply: invalid source policy or access context ({type(exc).__name__})"
        ) from None


def _cmd_provenance(args: argparse.Namespace) -> None:
    from recall.backends import is_lite_dsn
    from recall.fact_ledger import SQLiteFactLedger

    # A `sqlite:///` DSN is a lite store: its own fact ledger and cards, the same output as
    # PostgreSQL. `--sqlite-path` stays the separate local adapter it always was.
    lite = not args.sqlite_path and is_lite_dsn(args.dsn)
    if args.provenance_cmd == "rebuild":
        _cmd_rebuild(args, lite)
        return
    if args.provenance_cmd == "current":
        _cmd_current(args, lite)
        return

    if args.provenance_cmd == "erase":
        _erase(args, lite=lite)
        return
    if args.provenance_cmd != "apply":
        raise SystemExit(f"unknown provenance command {args.provenance_cmd!r}")
    if args.source_root and not args.sqlite_path:
        # Only the `--sqlite-path` adapter hashes card sources beneath a root; the Lite and
        # PostgreSQL paths apply through `apply_fact_memory`, which takes none (#1440).
        raise SystemExit(
            "provenance apply: --source-root would be ignored: it applies only with --sqlite-path. "
            "Nothing was read or changed. Drop --source-root, or add --sqlite-path."
        )
    claim_payload = json.loads(Path(args.claim).read_text(encoding="utf-8"))
    cards = _read_cards(args.cards)
    claim = AtomicFact.from_payload(claim_payload)
    request = FactApplicationRequest(claim, tuple(card.card_id for card in cards), args.request_id)

    if args.sqlite_path:
        if not args.source_root:
            raise SystemExit("--source-root is required with --sqlite-path")
        root = Path(args.source_root).resolve()

        def current_digest(card: EvidenceCard) -> str | None:
            path = (root / card.source).resolve()
            try:
                path.relative_to(root)
                return source_digest(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                return None

        from recall.provenance_cards import SQLiteEvidenceCardStore

        with (
            SQLiteEvidenceCardStore(args.sqlite_path, tenant_id=args.tenant) as card_store,
            SQLiteFactLedger(args.sqlite_path, tenant_id=args.tenant) as ledger,
        ):
            card_store.put(cards)
            decision = ProvenanceController(
                tenant_id=args.tenant,
                generation_id=args.generation,
                cards=card_store,
                ledger=ledger,
                source_digest_for=current_digest,
                writer=args.writer,
            ).apply_fact(request)
        print(json.dumps(decision_payload(decision), ensure_ascii=False, indent=2, sort_keys=True))
        return

    from recall.cli_commands._shared import _make_embedder
    from recall.store import PgVectorStore

    security_policy, access_context = _managed_apply_access(args.tenant)
    embedder = _make_embedder(args.embedder)
    if lite:
        path, meta, _tables = _lite_target(args)
        if meta.get("tenant") != args.tenant:
            raise SystemExit(f"provenance apply: {path} holds tenant {meta.get('tenant')!r}; pass --tenant {meta.get('tenant')}")
        if int(meta["dim"]) != embedder.dim:
            raise SystemExit(
                f"provenance apply: {path} was built at width {meta['dim']}, but the embedder "
                f"({args.embedder}) has width {embedder.dim}; use the embedder the store was built with"
            )
        with _open_lite(args, embedder.dim) as lite_store:
            # A lite store's generation is the digest of what it holds, so it cannot take one
            # from the command line. `apply_fact_memory` uses the store's own generation, so
            # without this check a stale --generation would be silently ignored.
            if args.generation != lite_store.generation_id:
                raise SystemExit(
                    f"provenance apply: --generation {args.generation!r} is not this lite store's; "
                    f"it is {lite_store.generation_id} now (it moves with every write to the store)"
                )
            _print_applied(
                cast("PgVectorStore", lite_store), embedder, claim_payload, cards, args,
                security_policy=security_policy, access_context=access_context,
            )
        return
    with PgVectorStore(
        args.dsn,
        dim=embedder.dim,
        table=args.table,
        tenant=args.tenant,
        generation_id=args.generation,
    ) as store:
        _print_applied(
            store, embedder, claim_payload, cards, args,
            security_policy=security_policy, access_context=access_context,
        )


def _erase(args: argparse.Namespace, *, lite: bool) -> None:
    """`recall provenance erase`: redact every fact value of the tenant (`recall.fact_redaction`)."""
    import sqlite3

    from recall.fact_ledger import FACT_LEDGER_TABLE, PostgresFactLedger, PostgresMaterializationOutbox
    from recall.fact_redaction import (
        RECEIPTS_TABLE,
        TENANT_ERASE_WRITER,
        LiteFactRedactor,
        PostgresFactRedactor,
        RedactionReport,
        preview_lite_redaction,
    )

    def emit(report: RedactionReport, *, dry_run: bool, warning: str = "") -> None:
        print(json.dumps({
            "tenant_id": args.tenant,
            "dry_run": dry_run,
            "facts_redacted": report.facts_redacted,
            "events_rewritten": report.events_rewritten,
            "cards_redacted": report.cards_redacted,
            "observations_redacted": report.observations_redacted,
            # A preview reads neither the receipts nor the queue, and 0 would say that it did.
            **({} if dry_run else {
                "receipts_deleted": report.receipts_deleted, "deliveries_dropped": report.deliveries_dropped,
            }),
            "redaction_id": report.redaction_id,
            **({"warning": warning} if warning else {}),
        }, ensure_ascii=False, indent=2, sort_keys=True))

    if lite:
        path, meta, tables = _lite_target(args)
        if meta.get("tenant") != args.tenant:
            raise SystemExit(f"provenance erase: {path} holds tenant {meta.get('tenant')!r}; pass --tenant {meta.get('tenant')}")
        if not args.yes:
            with _lite_fact_snapshot(path, args, "provenance erase") as (conn, snapshot_tables):
                report = preview_lite_redaction(conn, args.tenant, snapshot_tables)
            emit(report, dry_run=True)
            return
        if not tables & {FACT_LEDGER_TABLE, PostgresMaterializationOutbox.TABLE, RECEIPTS_TABLE}:
            emit(RedactionReport(), dry_run=False)
            return
        with _open_lite(args, int(meta["dim"])) as store:
            redactor = LiteFactRedactor(store)
            with store.erasing():
                report = redactor.redact(everything=True, reason="tenant_erase", writer=TENANT_ERASE_WRITER)
            from recall.lite.store import erase_note

            # A blocked closing checkpoint or a failed one-time VACUUM leaves erased bytes on disk,
            # which `recall forget` reports and this did not.
            warning = erase_note(store, "recall provenance erase --yes --vacuum")
            compaction_error: sqlite3.Error | None = None
            if args.vacuum:
                try:
                    store.vacuum()
                except sqlite3.Error as exc:
                    compaction_error = exc
                    warning = f"{warning} Explicit VACUUM failed after the erasure committed ({exc}).".strip()
        emit(report, dry_run=False, warning=warning)
        if compaction_error is not None:
            raise SystemExit(1) from compaction_error
        return
    if args.vacuum:
        raise SystemExit(
            f"provenance erase: --vacuum applies to a lite store; on PostgreSQL, {PG_DEAD_ROW_VERSIONS}; "
            "nothing erased"
        )
    ledger_dsn, card_dsn = _fact_write_targets(args.dsn, "redaction" if args.yes else "ledger")
    pg = PostgresFactRedactor(ledger_dsn, tenant_id=args.tenant, card_dsn=card_dsn)
    if not args.yes:
        emit(pg.preview(), dry_run=True)
        return
    # As a forget does: an application that checked its cards before this would append their value after it.
    with PostgresFactLedger(ledger_dsn, tenant_id=args.tenant).erasure_lock(shared=False):
        report = pg.redact(everything=True, reason="tenant_erase", writer=TENANT_ERASE_WRITER)
    emit(report, dry_run=False)


def _print_applied(
    store: PgVectorStore,
    embedder: Any,
    claim_payload: Any,
    cards: Sequence[EvidenceCard],
    args: argparse.Namespace,
    *,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    """Apply the claim through the MCP path on `store` and print its decision, for either backend."""
    from recall.application.provenance import apply_fact_memory

    print(json.dumps(apply_fact_memory(
        store,
        embedder,
        claim=claim_payload,
        evidence_card_ids=[card.card_id for card in cards],
        request_id=args.request_id,
        writer=args.writer,
        security_policy=security_policy,
        access_context=access_context,
    ), ensure_ascii=False, indent=2, sort_keys=True))
