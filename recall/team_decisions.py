"""Durable proposals for a tenant's reviewed decisions."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from urllib.parse import quote
from uuid import uuid4

import psycopg

from recall.errors import RecallError
from recall.generation_repository import GenerationRepository
from recall.generation_types import GenerationRecord, UnsafePromotion


_KEY = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_REVISION = re.compile(r"[0-9a-f]{32}")
_MAX_BYTES = 65536
_COLUMNS = (
    "revision, decision_key, expected_revision, submitted_by, content, content_hash, "
    "status, reviewed_by, approval_version, review_reason"
)


class DecisionError(RecallError):
    """The decision workflow could not apply the requested operation."""


@dataclass(frozen=True)
class Decision:
    revision: str
    decision_key: str
    expected_revision: str | None
    submitted_by: str
    content: str
    content_hash: str
    status: str
    reviewed_by: str | None
    approval_version: int | None
    review_reason: str | None


CanRead = Callable[[str], bool]


def decision_source(tenant: str, decision_key: str) -> str:
    if not _KEY.fullmatch(decision_key):
        raise DecisionError("use a decision key of 1 to 63 lowercase letters, digits or hyphens")
    return f"s3://recall-team-decisions/{quote(tenant, safe='')}/{decision_key}.md"


def _content(body: str, valid_from: date | None, valid_until: date | None) -> str:
    first_line = body.removeprefix("\ufeff").lstrip().split("\n", 1)[0].strip()
    if not body.strip() or first_line == "---" or "\x00" in body:
        raise DecisionError("supply non-empty decision text without front matter or NUL characters")
    if valid_from is not None and valid_until is not None and valid_until < valid_from:
        raise DecisionError("valid_until must be on or after valid_from")
    fields = [f"{key}: {value.isoformat()}" for key, value in (
        ("valid_from", valid_from), ("valid_until", valid_until),
    ) if value is not None]
    content = "\n".join(("---", *fields, "---", body)) if fields else body
    if len(content.encode("utf-8")) > _MAX_BYTES:
        raise DecisionError("a decision revision must fit within 64 KiB")
    return content


def _reason(text: str) -> str:
    text = text.strip()
    if not text or len(text.encode("utf-8")) > 2048 or "\x00" in text:
        raise DecisionError("a review reason must contain between 1 and 2048 UTF-8 bytes")
    return text


def check_publication(
    conn: psycopg.Connection, tenant: str, target: GenerationRecord,
) -> int | None:
    """Check the target against the review state while holding the tenant pointer lock."""
    state = conn.execute(
        "SELECT team_withdrawal_version FROM recall_tenant_state WHERE tenant_id = %s",
        (tenant,),
    ).fetchone()
    if state is None or state[0] is None:
        return None
    project = conn.execute(
        "SELECT approval_version, withdrawal_version FROM recall_team_projects "
        "WHERE tenant_id = %s AND enabled FOR UPDATE",
        (tenant,),
    ).fetchone()
    candidate = conn.execute(
        "SELECT approval_version, withdrawal_version, manifest_digest FROM recall_team_generations "
        "WHERE tenant_id = %s AND generation_id = %s",
        (tenant, target.generation_id),
    ).fetchone()
    if project is None or candidate != (*project, target.manifest_digest) or project[1] != state[0]:
        raise UnsafePromotion("build a reviewed candidate from the current decision inventory first")
    return int(project[1])


class TeamDecisions(GenerationRepository):
    """Submit and review exact revisions independently of corpus construction."""

    def _project(self, conn: psycopg.Connection) -> tuple[bool, int, int]:
        row = conn.execute(
            "SELECT enabled, approval_version, withdrawal_version FROM recall_team_projects "
            "WHERE tenant_id = %s FOR UPDATE",
            (self.tenant_id,),
        ).fetchone()
        if row is None:
            raise DecisionError("initialize this team's decision project first")
        return bool(row[0]), int(row[1]), int(row[2])

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO recall_team_projects (tenant_id) VALUES (%s) ON CONFLICT DO NOTHING",
                (self.tenant_id,),
            )

    def propose(
        self, key: str, body: str, *, expected: str | None = None, revision: str | None = None,
        valid_from: date | None = None, valid_until: date | None = None,
    ) -> Decision:
        source = decision_source(self.tenant_id, key)
        revision = uuid4().hex if revision is None else revision
        if not _REVISION.fullmatch(revision) or (expected is not None and not _REVISION.fullmatch(expected)):
            raise DecisionError("a revision must be 32 lowercase hexadecimal characters")
        content = _content(body, valid_from, valid_until)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        with self._connect() as conn, conn.transaction():
            self._project(conn)
            prior = self._find(conn, revision)
            if prior is not None:
                if (prior.decision_key, prior.expected_revision, prior.submitted_by, prior.content_hash) != (
                    key, expected, self.actor, digest,
                ):
                    raise DecisionError("the proposal revision is already in use")
                return prior
            if expected != self._latest_revision(conn, key):
                raise DecisionError("the predecessor changed; submit against its current revision")
            row = conn.execute(
                f"INSERT INTO recall_team_decisions "  # noqa: S608, constant result columns
                "(tenant_id, revision, decision_key, expected_revision, submitted_by, content, content_hash) "
                f"VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING {_COLUMNS}",
                (self.tenant_id, revision, key, expected, self.actor, content, digest),
            ).fetchone()
            assert row is not None
            self._audit(conn, "team_decision_proposed", source_uri=source, payload={"revision": revision})
            return Decision(*row)

    def _find(self, conn: psycopg.Connection, revision: str) -> Decision | None:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM recall_team_decisions WHERE tenant_id = %s AND revision = %s",  # noqa: S608, constant result columns
            (self.tenant_id, revision),
        ).fetchone()
        return Decision(*row) if row is not None else None

    def _latest_revision(self, conn: psycopg.Connection, key: str) -> str | None:
        row = conn.execute(
            "SELECT revision FROM recall_team_decisions WHERE tenant_id = %s AND decision_key = %s "
            "AND approval_version IS NOT NULL ORDER BY approval_version DESC LIMIT 1",
            (self.tenant_id, key),
        ).fetchone()
        return str(row[0]) if row is not None else None

    def inspect(self, revision: str, *, may_read: CanRead) -> Decision:
        with self._connect() as conn:
            decision = self._find(conn, revision)
        if decision is None or not may_read(decision_source(self.tenant_id, decision.decision_key)):
            raise DecisionError("decision revision is unavailable")
        return decision

    def review(
        self, revision: str, digest: str, *, approve: bool, reason: str, may_read: CanRead,
    ) -> Decision:
        reason = _reason(reason)
        with self._connect() as conn, conn.transaction():
            _, version, _ = self._project(conn)
            decision = self._find(conn, revision)
            if decision is None or not may_read(decision_source(self.tenant_id, decision.decision_key)):
                raise DecisionError("decision revision is unavailable")
            if decision.submitted_by == self.actor:
                raise DecisionError("a different principal must review the proposal")
            if decision.content_hash != digest:
                raise DecisionError("the reviewed content digest does not match the proposal")
            status = "approved" if approve else "rejected"
            if (decision.status, decision.reviewed_by, decision.review_reason) == (status, self.actor, reason):
                return decision
            if decision.status != "pending":
                raise DecisionError("the proposal has already been reviewed")
            if approve and decision.expected_revision != self._latest_revision(conn, decision.decision_key):
                raise DecisionError("the predecessor changed; review a new proposal")
            next_version = version + 1 if approve else None
            row = conn.execute(
                f"UPDATE recall_team_decisions SET status = %s, reviewed_by = %s, approval_version = %s, review_reason = %s "  # noqa: S608, constant result columns
                f"WHERE tenant_id = %s AND revision = %s RETURNING {_COLUMNS}",
                (status, self.actor, next_version, reason, self.tenant_id, revision),
            ).fetchone()
            if approve:
                conn.execute(
                    "UPDATE recall_team_projects SET approval_version = %s WHERE tenant_id = %s",
                    (next_version, self.tenant_id),
                )
            self._audit(conn, f"team_decision_{status}", source_uri=decision_source(
                self.tenant_id, decision.decision_key,
            ), payload={"revision": revision, "content_hash": digest, "predecessor": decision.expected_revision})
            assert row is not None
            return Decision(*row)

    def enable(self) -> None:
        """Reserve an empty generation tenant for reviewed decisions."""
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO recall_tenant_state (tenant_id) VALUES (%s) ON CONFLICT DO NOTHING",
                (self.tenant_id,),
            )
            state = self._lock_tenant_state(conn)
            enabled, _, withdrawal = self._project(conn)
            if enabled:
                return
            if state is None or any(state):
                raise DecisionError("use a new generation tenant for the reviewed decision project")
            conn.execute(
                "UPDATE recall_tenant_state SET team_withdrawal_version = %s WHERE tenant_id = %s",
                (withdrawal, self.tenant_id),
            )
            conn.execute(
                "UPDATE recall_team_projects SET enabled = true WHERE tenant_id = %s",
                (self.tenant_id,),
            )
            self._audit(conn, "team_decisions_enabled")

    def status(self) -> dict[str, object]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT p.enabled, p.approval_version, p.withdrawal_version, s.active_generation_id, "
                "s.active_team_withdrawal_version, g.approval_version "
                "FROM recall_team_projects p LEFT JOIN recall_tenant_state s USING (tenant_id) "
                "LEFT JOIN recall_team_generations g ON g.tenant_id = p.tenant_id "
                "AND g.generation_id = s.active_generation_id WHERE p.tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        if row is None:
            raise DecisionError("initialize this team's decision project first")
        enabled, approval, withdrawal, active, active_withdrawal, active_approval = row
        return {
            "enabled": enabled, "approval_version": approval, "withdrawal_version": withdrawal,
            "active_generation": active, "active_approval_version": active_approval,
            "withdrawal_blocks_active_generation": active is not None and withdrawal != active_withdrawal,
        }

    def withdraw(self, revision: str, *, reason: str, may_read: CanRead) -> None:
        """Invalidate all generations that predate a current decision's withdrawal."""
        reason = _reason(reason)
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            enabled, version, withdrawal = self._project(conn)
            decision = self._find(conn, revision)
            if decision is None:
                raise DecisionError("decision revision is unavailable")
            source = decision_source(self.tenant_id, decision.decision_key)
            if not may_read(source):
                raise DecisionError("decision revision is unavailable")
            if decision.status == "withdrawn":
                return
            if decision.status != "approved":
                raise DecisionError("withdraw an approved decision revision")
            current = revision == self._latest_revision(conn, decision.decision_key)
            revision_version = version + 1 if current else decision.approval_version
            conn.execute(
                "UPDATE recall_team_decisions SET status = 'withdrawn', approval_version = %s "
                "WHERE tenant_id = %s AND revision = %s",
                (revision_version, self.tenant_id, revision),
            )
            conn.execute(
                "UPDATE recall_team_projects SET approval_version = %s, withdrawal_version = %s "
                "WHERE tenant_id = %s",
                (version + 1, withdrawal + 1, self.tenant_id),
            )
            if enabled:
                conn.execute(
                    "UPDATE recall_tenant_state SET team_withdrawal_version = %s WHERE tenant_id = %s",
                    (withdrawal + 1, self.tenant_id),
                )
            self._audit(conn, "team_decision_withdrawn", source_uri=source, payload={
                "revision": revision, "reason": reason, "prior_approval_version": decision.approval_version,
            })

    def inventory(self) -> tuple[int, int, tuple[Decision, ...]]:
        with self._connect() as conn, conn.transaction():
            enabled, version, withdrawal = self._project(conn)
            if not enabled:
                raise DecisionError("enable this team's decision project first")
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM ("  # noqa: S608, constant result columns
                f"SELECT DISTINCT ON (decision_key) {_COLUMNS} FROM recall_team_decisions "
                "WHERE tenant_id = %s AND approval_version IS NOT NULL "
                "ORDER BY decision_key, approval_version DESC) AS current_decisions "
                "WHERE status = 'approved' ORDER BY decision_key",
                (self.tenant_id,),
            ).fetchall()
            return version, withdrawal, tuple(Decision(*row) for row in rows)

    def register_candidate(self, generation: GenerationRecord, version: int, withdrawal: int) -> None:
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            if self._project(conn) != (True, version, withdrawal):
                raise DecisionError("the review inventory changed during the build; build again")
            conn.execute(
                "INSERT INTO recall_team_generations "
                "(tenant_id, generation_id, approval_version, withdrawal_version, manifest_digest) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (self.tenant_id, generation.generation_id, version, withdrawal, generation.manifest_digest),
            )
            self._audit(conn, "team_candidate_built", generation_id=generation.generation_id,
                        payload={"approval_version": version, "withdrawal_version": withdrawal})
