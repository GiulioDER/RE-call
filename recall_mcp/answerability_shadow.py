"""Capture final code-tenant evidence for an opt-in answerability shadow run."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sqlite3
import stat
import time
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread

from recall.answerability import answerability_mode, evidence_payload
from recall.application.models import EvidenceResult, SearchResult
from recall.observability import METRICS
from recall.security_policy import AccessContext, SourceSecurityPolicy, caller_may_egress

CAPTURE_FILE = "RECALL_ANSWERABILITY_SHADOW_FILE"
CODE_TENANT = "re-call-code-gen"
MAX_CAPTURES = 250
MAX_BYTES = 128 * 1024
MAX_AGE_SECONDS = 60
_LOG = logging.getLogger(__name__)
_LAUNCH = Lock()
_Pending = tuple[str, str, SearchResult | EvidenceResult, float]
_PENDING: Queue[_Pending] = Queue(maxsize=16)
_worker: Thread | None = None


def _count(outcome: str) -> None:
    METRICS.increment("recall_answerability_shadow_capture", 1, outcome=outcome)


def _packet(result: SearchResult | EvidenceResult) -> str | None:
    if isinstance(result, EvidenceResult):
        if result.decision != "answer" or not result.items:
            return None
        ordered = [(hit.chunk_id, hit.source, hit.text) for hit in result.items if hit.verdict == "ok"]
        if len(ordered) != len(result.items):
            return None
    else:
        if result.abstained or result.evidence is None or result.evidence.decision != "answer":
            return None
        hits = {hit.chunk_id: hit for hit in result.hits if hit.chunk_id and hit.verdict == "ok"}
        if not result.evidence.citable or any(key not in hits for key in result.evidence.citable):
            return None
        ordered = [(key, hits[key].source, hits[key].text) for key in result.evidence.citable]
    if len(ordered) != len({key for key, _, _ in ordered}):
        return None
    return evidence_payload(result.query, [
        {"chunk_id": key, "source": source, "text": text} for key, source, text in ordered
    ])


def _private_file(file: str) -> Path:
    path = Path(file)
    if os.name != "posix" or not path.is_absolute():
        raise ValueError("the shadow spool needs a private absolute POSIX path")
    directory = path.parent.lstat()
    spool = path.lstat()
    if (
        not stat.S_ISDIR(directory.st_mode) or directory.st_mode & 0o077
        or not stat.S_ISREG(spool.st_mode) or spool.st_mode & 0o077
        or directory.st_uid != os.geteuid() or spool.st_uid != os.geteuid()
        or spool.st_nlink != 1
    ):
        raise ValueError("the shadow spool is not private")
    return path


def _append(file: str, tool: str, result: SearchResult | EvidenceResult, captured_at: float) -> str:
    payload = _packet(result)
    if payload is None:
        return "no_citable_packet"
    if len(payload.encode("utf-8")) > MAX_BYTES:
        return "packet_too_large"
    if time.time() - captured_at > MAX_AGE_SECONDS:
        return "queue_expired"

    path = _private_file(file)
    query_sha = hashlib.sha256(result.query.encode("utf-8")).hexdigest()
    payload_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=0.25)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT expires_at FROM shadow_run WHERE singleton = 1").fetchone()
        if row is None:
            return "run_expired"
        expires_at = row[0]
        if not isinstance(expires_at, (int, float)) or not math.isfinite(expires_at):
            return "invalid_deadline"
        if expires_at <= time.time():
            return "run_expired"
        if conn.execute("SELECT count(*) FROM shadow_packets").fetchone()[0] >= MAX_CAPTURES:
            return "capture_limit"
        inserted = conn.execute(
            "INSERT INTO shadow_packets "
            "(query_sha, payload_sha, captured_at, tool, generation, profile, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(query_sha) DO NOTHING",
            (query_sha, payload_sha, captured_at, tool, result.index_generation, result.retrieval_profile, payload),
        )
        return "captured" if inserted.rowcount else "duplicate"


def _drain() -> None:
    while True:
        work = _PENDING.get()
        try:
            _count(_append(*work))
        except (OSError, sqlite3.Error, ValueError, UnicodeError) as exc:
            _count("capture_failed")
            _LOG.warning("Answerability shadow capture failed (%s)", type(exc).__name__)
        finally:
            _PENDING.task_done()


def capture(
    env: Mapping[str, str],
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
    tenants: tuple[str, ...],
    tool: str,
    result: SearchResult | EvidenceResult,
) -> None:
    path = env.get(CAPTURE_FILE)
    if not path or tenants != (CODE_TENANT,) or answerability_mode(env) != "annotate":
        return
    if not caller_may_egress(env, policy, context):
        _count("egress_denied")
        return
    if result.trust_state != "trusted" or not result.calibrated or result.stale or not result.index_generation:
        _count("not_trusted")
        return

    global _worker
    with _LAUNCH:
        if _worker is None:
            worker = Thread(target=_drain, daemon=True, name="recall-answerability-shadow")
            try:
                worker.start()
            except RuntimeError:
                _count("worker_unavailable")
                return
            _worker = worker
    try:
        _PENDING.put_nowait((path, tool, result, time.time()))
    except Full:
        _count("queue_full")
