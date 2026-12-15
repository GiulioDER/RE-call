"""Tenant-scoped review of captured queries and attested historical calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Any, Literal, TypeVar

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError

from recall import decision_ledger
from recall.cli_commands._input import read_input_bytes
from recall.db_constants import TENANT_GUC
from recall.decision_ledger import review_query

REVIEW_EVENT = "search_answerability_review"
ARCHIVE_EVENT = "search_review_archive"
RETENTION_DAYS = 30
MAX_BATCH = 1000
MAX_INPUT_BYTES = 4 * 2**20

Reference = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
_LABEL = Literal["answerable", "in_domain_near_miss", "off_topic", "unreviewed"]
_REFERENCE = TypeAdapter(Reference)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    event_id: Reference
    label: _LABEL
    review_ref: Reference
    call_ref: Reference
    corpus_ref: Reference
    evidence_refs: Annotated[list[Reference], Field(min_length=1, max_length=20)]


class ArchivedCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    row_ref: Reference
    observed_at: AwareDatetime | date
    client: Reference | None = None
    query: Annotated[str, StringConstraints(min_length=1, max_length=32_768)]
    k: Annotated[int, Field(gt=0)] | None


_T = TypeVar('_T')
_REVIEWS = TypeAdapter(list[Review])
_ARCHIVES = TypeAdapter(list[ArchivedCall])
_RETENTION_INTERVAL = sql.Literal(f"{RETENTION_DAYS} days")
_VISIBLE = sql.SQL("""
    d.tenant_id = %s AND d.event_type = ANY(%s)
    AND d.payload->>'review_version' = %s
    AND d.payload->>'query_status' = 'complete'
    AND d.created_at >= now() - interval {retention}
    AND CASE WHEN d.event_type = {archive}
        THEN (d.payload->>'expires_at')::timestamptz > now() ELSE TRUE END
""").format(retention=_RETENTION_INTERVAL, archive=sql.Literal(ARCHIVE_EVENT))
_ORDER = {
    "recent": sql.SQL("d.created_at DESC, d.event_id"),
    "above": sql.SQL("margin ASC, d.event_id"),
    "below": sql.SQL("margin DESC, d.event_id"),
    "unmeasured": sql.SQL("d.created_at DESC, d.event_id"),
}
_BAND = {
    "recent": sql.SQL("TRUE"),
    "above": sql.SQL("(d.payload->>'score_margin')::double precision >= 0"),
    "below": sql.SQL("(d.payload->>'score_margin')::double precision < 0"),
    "unmeasured": sql.SQL("d.payload->>'score_margin' IS NULL"),
}


def _visible_params(tenant: str) -> tuple[str, list[str], str]:
    events = [decision_ledger.REVIEW_DECISION_EVENT, decision_ledger.REVIEW_REFUSAL_EVENT, ARCHIVE_EVENT]
    return tenant, events, str(decision_ledger.REVIEW_VERSION)


def register_query_review(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    command = commands.add_parser("query-review", help="review opt-in captures from one tenant")
    actions = command.add_subparsers(dest="review_action", required=True)
    sample = actions.add_parser("sample", help="list review candidates or adjudicated cases")
    sample.add_argument("--band", choices=tuple(_BAND), default="recent")
    sample.add_argument("--calibration")
    sample.add_argument("--limit", type=int, choices=range(1, MAX_BATCH + 1), metavar="1..1000", default=20)
    sample.add_argument("--include-query", action="store_true", help="include retained query text in private output")
    sample.add_argument("--reviewed", action="store_true")
    sample.add_argument("--offset", type=int, default=0)
    review = actions.add_parser("record", help="append a batch of human reviews")
    review.add_argument("--reviewer", required=True, help="opaque human reviewer ID")
    review.add_argument("--human-reviewed", action="store_true", required=True)
    review.add_argument("input", help="private JSON file or - for stdin")
    archive = actions.add_parser("import", help="stage genuine archived calls as unreviewed")
    archive.add_argument("--archive-ref", required=True, help="opaque manifest ID for the private original")
    archive.add_argument("--genuine-calls", action="store_true", required=True)
    archive.add_argument("--retention-days", required=True, type=int, choices=range(1, RETENTION_DAYS + 1))
    archive.add_argument("input", help="private JSON file or - for stdin")
    command.set_defaults(func=_command)


def _read_batch(adapter: TypeAdapter[list[_T]], path: str) -> list[_T]:
    data = read_input_bytes(path, MAX_INPUT_BYTES)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 4 MiB")
    entries = adapter.validate_json(data)
    if not 1 <= len(entries) <= MAX_BATCH:
        raise ValueError("expected 1 to 1000 entries")
    return entries


def _sample(conn: psycopg.Connection[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = conn.execute(sql.SQL("""
        WITH latest_review AS (
            SELECT DISTINCT ON (payload->>'decision_id')
                payload->>'decision_id' AS decision_id, payload, actor, created_at
            FROM recall_audit_events
            WHERE tenant_id = %s AND event_type = {review_event}
              AND created_at >= now() - interval {retention}
            ORDER BY payload->>'decision_id', created_at DESC, event_id DESC
        )
        SELECT d.event_id, d.actor, d.created_at, d.payload - 'query' AS observation,
               CASE WHEN %s THEN d.payload->>'query' END AS query,
               (d.payload->>'score_margin')::double precision AS margin,
               COALESCE(r.payload->>'label', 'unreviewed') AS answerability_label,
               r.payload || jsonb_build_object('reviewer', r.actor, 'reviewed_at', r.created_at) AS review
        FROM recall_audit_events d
        LEFT JOIN latest_review r ON r.decision_id = d.event_id
        WHERE {visible} AND {band}
          AND (%s::text IS NULL OR d.payload->>'calibration_id' = %s)
          AND (COALESCE(r.payload->>'label', 'unreviewed') <> 'unreviewed') = %s
        ORDER BY {order} LIMIT %s OFFSET %s
    """).format(
        retention=_RETENTION_INTERVAL, review_event=sql.Literal(REVIEW_EVENT), visible=_VISIBLE, band=_BAND[args.band], order=_ORDER[args.band],
    ),
        (args.tenant, args.include_query, *_visible_params(args.tenant), args.calibration, args.calibration,
         args.reviewed, args.limit, args.offset),
    ).fetchall()
    for row in rows:
        row["observation"].pop("answerability_label", None)
        if not args.include_query:
            del row["query"]
    return rows


def _event_id(kind: str, *parts: str) -> str:
    return kind + "_" + hashlib.sha256(json.dumps(parts).encode("ascii")).hexdigest()


def _record(
    conn: psycopg.Connection[dict[str, Any]], tenant: str, reviewer: str, entries: list[Review],
) -> int:
    ids = [entry.event_id for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("each decision can be reviewed once per batch")
    found = conn.execute(sql.SQL("""
        SELECT d.event_id FROM recall_audit_events d WHERE {visible} AND d.event_id = ANY(%s)
    """).format(visible=_VISIBLE), (*_visible_params(tenant), ids)).fetchall()
    if len(found) != len(ids):
        raise ValueError("batch contains an unavailable or ineligible decision for this tenant")
    rows = []
    for entry in entries:
        payload = entry.model_dump(exclude={"event_id"})
        payload["decision_id"] = entry.event_id
        rows.append((
            tenant, _event_id("qr", reviewer, json.dumps(payload, sort_keys=True)),
            REVIEW_EVENT, reviewer, Jsonb(payload),
        ))
    insert_sql = """INSERT INTO recall_audit_events (tenant_id, event_id, event_type, actor, payload)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, event_id) DO NOTHING"""
    with conn.cursor() as cursor:
        cursor.executemany(insert_sql, rows)
    return len(entries)


def _import(
    conn: psycopg.Connection[dict[str, Any]], args: argparse.Namespace,
    archive_ref: str, entries: list[ArchivedCall],
) -> int:
    if len({entry.row_ref for entry in entries}) != len(entries):
        raise ValueError("archive row references must be unique within a batch")
    now = datetime.now(UTC)
    rows = []
    for entry in entries:
        observed = entry.observed_at
        if isinstance(observed, datetime):
            if observed > now:
                raise ValueError("observed_at must be the original call time")
            earliest = observed
        else:
            if observed > now.date() + timedelta(days=1):
                raise ValueError("observed_at must be the original call date")
            if observed < now.date() - timedelta(days=args.retention_days):
                continue
            earliest = datetime.combine(observed, time.min, tzinfo=UTC) - timedelta(hours=14)
        expires = earliest + timedelta(days=args.retention_days)
        if expires <= now:
            continue
        payload = {
            "review_version": decision_ledger.REVIEW_VERSION, "answerability_label": "unreviewed", "query_origin": "archived_call",
            "archive_ref": archive_ref, "row_ref": entry.row_ref, "k": entry.k,
            "observed_at": observed.isoformat(), "expires_at": expires.isoformat(),
            "client": entry.client,
            **review_query(entry.query),
        }
        rows.append((
            args.tenant, _event_id("qa", archive_ref, entry.row_ref), ARCHIVE_EVENT,
            "operator-import", Jsonb(payload), earliest,
        ))
    if not rows:
        return 0
    insert_sql = """INSERT INTO recall_audit_events
                    (tenant_id, event_id, event_type, actor, payload, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, event_id) DO NOTHING"""
    with conn.cursor() as cursor:
        cursor.executemany(insert_sql, rows)
        return cursor.rowcount


def _command(args: argparse.Namespace) -> None:
    if args.dsn.startswith("sqlite:"):
        raise SystemExit("query review requires a PostgreSQL audit ledger")
    if args.table != "chunks":
        raise SystemExit("query review uses the tenant audit ledger and does not accept a custom --table")
    if not getattr(args, "tenant_given", False) or not args.tenant.strip():
        raise SystemExit("query review requires an explicit --tenant")
    try:
        if args.review_action == "sample" and args.offset < 0:
            raise ValueError("offset must be nonnegative")
        if args.review_action == "record":
            reviewer = _REFERENCE.validate_python(args.reviewer)
            reviews = _read_batch(_REVIEWS, args.input)
        elif args.review_action == "import":
            archive_ref = _REFERENCE.validate_python(args.archive_ref)
            archives = _read_batch(_ARCHIVES, args.input)
        with psycopg.connect(args.dsn, row_factory=dict_row, options="-c statement_timeout=15000") as conn:
            conn.execute("SELECT set_config(%s, %s, true)", (TENANT_GUC, args.tenant))
            if args.review_action == "sample":
                output = {"tenant": args.tenant, "cases": _sample(conn, args)}
            elif args.review_action == "record":
                output = {"tenant": args.tenant, "accepted": _record(conn, args.tenant, reviewer, reviews)}
            else:
                output = {"tenant": args.tenant, "inserted": _import(conn, args, archive_ref, archives)}
    except ValidationError as exc:
        raise SystemExit(f"query review input failed validation ({exc.error_count()} errors)") from None
    except (OSError, psycopg.Error) as exc:
        raise SystemExit(f"query review unavailable ({type(exc).__name__})") from None
    except ValueError as exc:
        raise SystemExit(f"query review: {exc}") from None
    print(json.dumps(output, default=str))
