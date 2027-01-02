"""Exercise MCP shadow capture through response rendering and SQLite storage."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from recall.application.models import EvidenceItemModel, EvidenceResult, SearchEvidence, SearchHit, SearchResult
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall_mcp import answerability_shadow, server_search
from recall_mcp.compat import serving_json
from recall_mcp.translation import NullTranslationProvider, render_evidence_response, render_search_response


_QUESTION = "Quelle version ?"
_PASSAGE = {"chunk_id": "current", "source": "notes.md", "text": "Version révisée."}


def _result(tool: str) -> SearchResult | EvidenceResult:
    common = dict(
        query=_QUESTION, calibrated=True, stale=False, index_generation="generation",
        advice="Use the citable passage.",
    )
    if tool == "search":
        return SearchResult.model_construct(
            **common, abstained=False, evidence=SearchEvidence(decision="answer", citable=["current"]),
            hits=[
                SearchHit(**_PASSAGE, score=1.0, confidence=1.0, verdict="ok"),
                SearchHit(chunk_id="other", source="other.md", text="Not cited.",
                          score=0.9, confidence=0.9, verdict="ok"),
            ],
        )
    return EvidenceResult.model_construct(
        **common, decision="answer", items=[
            EvidenceItemModel(**_PASSAGE, cosine=1.0, confidence=1.0, verdict="ok"),
        ],
    )


@pytest.mark.parametrize("tool", ["search", "evidence"])
def test_capture_requires_a_rendered_response(tool: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """See red_proofs.toml#answerability-shadow-before-render."""
    tenant = answerability_shadow.CODE_TENANT
    env: dict[str, str] = {}
    state = {"source_security_policy": SourceSecurityPolicy(()), "translation_provider": NullTranslationProvider()}
    store = SimpleNamespace(tenant=tenant)
    deps = Mock(
        state=Mock(return_value=state),
        require=AsyncMock(return_value=store),
        access_context=Mock(return_value=AccessContext("operator", tenant, egress_allowed=True)),
    )
    pending: Queue[tuple[str, str, SearchResult | EvidenceResult, float]] = Queue()
    monkeypatch.setattr(answerability_shadow, "_PENDING", pending)
    monkeypatch.setattr(answerability_shadow, "_worker", Thread())
    monkeypatch.setattr(server_search, "_runtime_env_for", lambda _: env)
    monkeypatch.setattr(server_search, "_retrieval_plan_for", lambda *args, **kwargs: SimpleNamespace(
        selected_tenants=(tenant,), as_dict=lambda: {},
    ))
    result = _result(tool)
    monkeypatch.setattr(server_search, "_execute_retrieval", lambda *args: (result, None))
    monkeypatch.setattr(server_search, "_collect_proposals", AsyncMock(return_value=[]))
    render = render_search_response if tool == "search" else render_evidence_response

    def call(locale: str | None) -> str:
        return asyncio.run(server_search._run_retrieval_tool(
            deps, Mock(), tool=tool, query=_QUESTION, scope=None, source=None, modality=None,
            route_id=None, locale=locale, federation_config=Mock(), run=Mock(), render=render,
        ))

    canonical = call(None)
    assert pending.empty()
    env[answerability_shadow.CAPTURE_FILE] = "test.sqlite"
    with pytest.raises(ValueError, match="locale"):
        call("invalid locale!")
    assert pending.empty(), "a request rejected during rendering queued a packet"
    deps.access_context.return_value = AccessContext("operator", tenant)
    assert call(None) == canonical
    assert pending.empty(), "a caller without egress permission queued a packet"
    deps.access_context.return_value = AccessContext("operator", tenant, egress_allowed=True)
    assert call("original") == canonical
    assert canonical == serving_json(result.model_copy(update={"retrieval_plan": {}, "pending_supersessions": []}))
    path, queued_tool, queued_result, _ = pending.get_nowait()
    assert (path, queued_tool) == ("test.sqlite", tool)
    packet = answerability_shadow._packet(queued_result)
    assert packet is not None
    assert json.loads(packet) == {
        "question": _QUESTION, "evidence": [_PASSAGE],
    }


def test_spool_requires_a_finite_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """See red_proofs.toml#answerability-shadow-nonfinite-deadline."""
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    spool = private / "shadow.sqlite"
    spool.touch(mode=0o600)
    if os.name != "posix":
        monkeypatch.setattr(answerability_shadow, "_private_file", Path)
    with closing(sqlite3.connect(spool)) as conn, conn:
        conn.executescript(
            "CREATE TABLE shadow_run (singleton INTEGER PRIMARY KEY, expires_at REAL);"
            "CREATE TABLE shadow_packets (query_sha TEXT PRIMARY KEY, payload_sha TEXT,"
            " captured_at REAL, tool TEXT, generation TEXT, profile TEXT, payload TEXT);"
        )
        conn.execute("INSERT INTO shadow_run VALUES (1, ?)", (float("inf"),))

    result = _result("evidence")

    def write() -> str:
        return answerability_shadow._append(str(spool), "evidence", result, time.time())

    assert write() == "invalid_deadline"
    with closing(sqlite3.connect(spool)) as conn, conn:
        assert conn.execute("SELECT COUNT(*) FROM shadow_packets").fetchone() == (0,)
        conn.execute("UPDATE shadow_run SET expires_at = ?", ("not a timestamp",))
    assert write() == "invalid_deadline"
    with closing(sqlite3.connect(spool)) as conn, conn:
        conn.execute("UPDATE shadow_run SET expires_at = ?", (time.time() - 10,))
    assert write() == "run_expired"
    with closing(sqlite3.connect(spool)) as conn, conn:
        conn.execute("UPDATE shadow_run SET expires_at = ?", (time.time() + 60,))
    assert write() == "captured"
    assert write() == "duplicate"
    with closing(sqlite3.connect(spool)) as conn:
        [(payload,)] = conn.execute("SELECT payload FROM shadow_packets").fetchall()
    assert json.loads(payload) == {"question": _QUESTION, "evidence": [_PASSAGE]}
