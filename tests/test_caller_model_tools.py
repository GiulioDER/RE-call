"""The caller-model workflows: SQLite planning in phases, and both as gated MCP tools.

Invariants, and the failure each catches:
- C1 the stateless phases hand the caller exactly the two prompts `generate_sql_from_evidence`
  hands its generator, and return the same SQL: the MCP form drifting from the library form.
- C2 `write` refuses notes that differ from `plan`'s: a caller planning against one set of trusted
  notes and writing against another.
- C3 a snapshot written to after `plan` is refused by `write` and by `validate`.
- C4 neither tool is offered unless its setting turns it on, and a malformed setting stops the
  server: a caller-model tool leaking into every install.
- C5 a snapshot outside the caller's tenant directory under the root is refused: file access.
- C6 a WAL snapshot missing its `-wal` or `-shm` file is refused before it is opened, and nothing
  is created beside it.
- C7 the SQL tool reads the snapshot of the tenant `_require` authorised, and its three phases
  round trip to compiled SQL.
- C8 both tools refuse a token without `recall:read` before reaching any store.
- C9 the repair tool answers exactly as `recall repair-checks` does, phase by phase.
- C10 the repair tool refuses duplicate JSON keys, as the CLI does.
- C11 the two gated tools' published schemas match `tests/fixtures/mcp_caller_model_tool_schemas.json`.
- C12 a caller's reply of an opening fence, 2,000 spaces and no closing fence is answered in under a
  second, and fenced replies unfence as before: one read-scoped call holding the GIL for seconds
  (CCA PERF-001).
- C13 compiling the caller's SQL stops at the snapshot budget, and a reply over 16,000 characters
  is refused: a statement whose compile the progress handler never interrupts (PERF-002).
- C14 a tenant and a snapshot name are each one directory entry, and a link to the tenant's own
  snapshot is still accepted: one tenant reaching another's directory (SEC-002).
- C15 a snapshot root with a space on each side is read per call as startup read it: a tool that is
  registered and then refuses every call (BUG-001).
- C16 a tool surface the settings leave empty stops the server: a server with no tools (BUG-002).
- C17 a note the scan budget drops in `write` does not make the evidence differ from `plan`'s: a
  caller told to start again on an unchanged snapshot (BUG-003).
- C18 a `-wal` file that cannot be examined (in `plan`, `write` and `validate`), and a snapshot
  that cannot be opened, return `sqlite_snapshot_unavailable`: a raw OSError reaching the client
  (BUG-004).
- C19 the repair tool parses its documents off the event loop (PERF-003).
- C20 `recall/sqlite_planning.py` passes mypy on its own: a digest built of a type `_encode` does
  not accept, which only the type checker catches (CCA fix audit FA-1-1).
- C21 a committed write that leaves the database's and the `-wal` file's size and modification
  time as they were is refused, in rollback and in WAL mode: a write missed on a filesystem whose
  timestamps do not move within one tick.

Red proof, 2026-11-28, on a Linux test host: each mutation applied alone, its test run alone,
failing in the intended assertion, then the file restored byte for byte (sha256 checked).
- M1 (C1) `write_sql_prompt` passes `()` for `code_fields`: "the phases' prompts differ from the
  library's".
- M2 (C2) the `evidence_changed` check in `write_sql_prompt` removed: the prompt came back where
  `reason_code='evidence_changed'` was expected.
- M3 (C3) the fingerprint check in `validate_sql_reply` removed: `None == 'snapshot_changed'`.
- M4 (C4) `surface = surface - caller_model_off` removed from `build_server`: "a caller-model tool
  was offered with no setting".
- M5 (C5) `_snapshot_path` resolving `base / name` instead of `confined(base, name)`: an absolute
  path to the caller's file was accepted where `snapshot_not_allowed` was expected.
- M6 (C6) the WAL condition in `_snapshot_path` made false: the path came back where
  `snapshot_wal_files_missing` was expected.
- M7 (C7) `_evidence_bundle` handed `state["store"]`: the stores were the unauthenticated fallback,
  not the ones `_require` returned.
- M8 (C8) `_require` removed from `recall_repair_checks`: "DID NOT RAISE PermissionError" for that
  tool; the SQL tool's case stayed green.
- M9 (C9) `prompt` dropped `response_schema`: the tool's answer differed from the CLI's.
- M10 (C10) `_unique_keys` no longer raising: "DID NOT RAISE ToolError".
- M11 (C11) one word of `recall_repair_checks`'s description changed: "a caller-model tool schema
  changed".

Red proof for C12 to C15, 2026-11-28, on the same Linux host: each run against the code before its
fix (`recall/sqlite_planning.py` and `recall_mcp/server_caller_model.py` as at PR head 5505183d0),
by `cca_checks tautology verify` and again by hand, failing in the intended assertion.
- M12 (C12) `_unfence`'s fence regex: "the fence regex backtracked on the caller's reply", 8.1 s.
- M13 (C13) `_validate_sql` with no length cap and no deadline authorizer: "compiling the caller's
  SQL ran past its budget", 23.6 s. With only the length cap removed (the deadline kept), the
  padded reply came back as `sql`: `None == 'invalid_read_only_sql'`.
- M14 (C14) `_snapshot_path` joining the raw tenant and name: `('team', 'a/x.sqlite')` returned the
  nested path. Against the first fix, which compared the resolved name, its symlink case failed:
  "a link to the tenant's own snapshot was refused".
- M15 (C15) the per-call read of the unstripped root: `'snapshot_not_allowed' is None`.

Red proof for C16 to C19, 2026-11-29, on the same host, against the code before the CCA deferred
pass (the commit after PR head 5505183d0 that fixed C12 to C15), failing as stated.
- M16 (C16) no check after the settings remove tools: "DID NOT RAISE ToolSurfaceError".
- M17 (C17) the digest over the verified notes: `write` returned `reason_code='evidence_changed'`.
- M18 (C18) `_snapshot_fingerprint` catching only FileNotFoundError: the PermissionError from the
  `-wal` stat escaped. With only `_snapshot_path` before its fix, the PermissionError from the open
  escaped.
- M19 (C19) parsing in the async body: "the repair documents were parsed on the event loop".
- M20 (C20) the first form of the C17 fix, `_encode([question, schema, retrieved])`: mypy reported
  `Argument 1 to "_encode" has incompatible type "list[object]"`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import json
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from mcp.server.mcpserver.exceptions import ToolError

import recall.sqlite_planning as planning
import recall_mcp.server_caller_model as caller_model
from recall.calibration_v2 import CalibrationRepository
from recall.cli import main
from recall.decision_ledger import REVIEW_DECISION_EVENT, SEARCH_DECISION_EVENT
from recall.evidence import EvidenceBundle, EvidenceItem
from recall.generation_store import GenerationStore
from recall_mcp.auth import SCOPE_READ
from recall_mcp.server import build_server
from recall_mcp.settings import Settings, bootstrap_settings
from recall_mcp.tool_surface import ToolSurfaceError
from tests.conftest import TEST_DSN, requires_db
from tests.server_modules import setattr_on_server
from tests.test_calibration_v2 import _CalibrationEmbedder, _labels, _ready, calibration_tenant  # noqa: F401 (the fixture)
from tests.test_decision_ledger import _audit_rows
from tests.test_generations import _manifest, _pipeline, _reader
from tests.test_lite_mcp import _env
from tests.test_mcp_tool_authorization import _ALL_SCOPES, _CALLER, _OTHER, _Limiter, _Registry, _state, _Token

PLAN = {
    "grain": "one account",
    "measure": "count accounts with weekly statements and a running loan",
    "fields": ["account.account_id"],
    "joins": [["account.account_id", "loan.account_id"]],
    "filters": [{"field": "account.frequency", "op": "eq", "values": ["WEEKLY"]}],
}
SQL = "SELECT COUNT(*) FROM account JOIN loan USING(account_id) WHERE frequency='POPLATEK TYDNE'"
GATES = {caller_model.SNAPSHOT_ROOT_ENV: "", caller_model.REPAIR_CHECKS_ENV: "on"}
REQUEST = {
    "task": "Keep a note's date when renaming it.",
    "failure": "After reopening the note, the date is blank.",
    "failed_edit": "Update the title in the editor, then save.",
    "checks": [
        {"id": "p1", "role": "preservation", "description": "Rename an undated note."},
        {"id": "d2", "role": "diagnostic", "description": "Reopen and inspect the stored date."},
    ],
}
SELECTION = {"diagnostic": "d2", "preservation": "p1"}
OBSERVATIONS = [{"id": "p1", "outcome": "pass"}, {"id": "d2", "outcome": "fail", "detail": "Empty."}]


def _database(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            "CREATE TABLE account (account_id INTEGER PRIMARY KEY, frequency TEXT, date TEXT);"
            "CREATE TABLE loan (loan_id INTEGER PRIMARY KEY, account_id INTEGER, status TEXT);"
            "INSERT INTO account VALUES (1, 'POPLATEK TYDNE', '1996-01-03');"
            "INSERT INTO loan VALUES (1, 1, 'C');"
        )
        conn.commit()
    return path


def _bundle(*texts: str) -> EvidenceBundle:
    return EvidenceBundle(
        query="How many accounts with weekly statements have a running loan?",
        decision="answer",
        reason_code=None,
        decision_state="supported",
        calibrated=True,
        stale=False,
        embedding_profile="test",
        retrieval_profile="test",
        index_generation="gen-1",
        items=tuple(
            EvidenceItem(str(i), text, f"field-{i}.md", 0, None, None, None, .9, .9) for i, text in enumerate(texts)
        ),
    )


NOTES = ("account.frequency\nStatement schedule.", "loan.status\nRunning contracts use C.")


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    return _database(tmp_path / "analytics.sqlite")


def _phases(bundle: EvidenceBundle, snapshot: Path, replies: list[str]) -> tuple[list[tuple[str, str]], Any]:
    first = planning.plan_sql_prompt(bundle, snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt), first
    second = planning.write_sql_prompt(
        bundle, snapshot, replies[0], evidence_digest=first.evidence_digest,
        snapshot_fingerprint=first.snapshot_fingerprint, code_fields={"account.frequency"},
    )
    assert isinstance(second, planning.SQLitePlanningPrompt), second
    result = planning.validate_sql_reply(
        snapshot, replies[1], snapshot_fingerprint=first.snapshot_fingerprint,
        used_checked_plan=second.used_checked_plan,
    )
    return [(first.system, first.user), (second.system, second.user)], result


def test_the_stateless_phases_send_what_the_library_sends(snapshot: Path) -> None:
    """C1."""
    replies = [json.dumps(PLAN), SQL]
    calls: list[tuple[str, str]] = []

    def generator(system: str, user: str) -> str:
        calls.append((system, user))
        return replies[len(calls) - 1]

    expected = planning.generate_sql_from_evidence(_bundle(*NOTES), snapshot, generator, code_fields={"account.frequency"})
    prompts, result = _phases(_bundle(*NOTES), snapshot, replies)

    assert prompts == calls, "the phases' prompts differ from the library's"
    assert "stored_candidates" in prompts[1][1], "the checked plan lost the code field candidates"
    assert result == expected and result.sql == SQL and result.used_checked_plan


def test_write_refuses_notes_that_changed(snapshot: Path) -> None:
    """C2."""
    first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt)
    second = planning.write_sql_prompt(
        _bundle(NOTES[0]), snapshot, json.dumps(PLAN),
        evidence_digest=first.evidence_digest, snapshot_fingerprint=first.snapshot_fingerprint,
    )
    assert second == planning.SQLiteQueryResult(reason_code="evidence_changed")


def test_a_snapshot_changed_after_planning_is_refused(snapshot: Path) -> None:
    """C3."""
    first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt)
    with closing(sqlite3.connect(snapshot)) as writer:
        writer.execute("INSERT INTO account VALUES (2, 'POPLATEK MESICNE', '1996-01-04')")
        writer.commit()
    second = planning.write_sql_prompt(
        _bundle(*NOTES), snapshot, json.dumps(PLAN),
        evidence_digest=first.evidence_digest, snapshot_fingerprint=first.snapshot_fingerprint,
    )
    assert second == planning.SQLiteQueryResult(reason_code="snapshot_changed")
    validated = planning.validate_sql_reply(snapshot, SQL, snapshot_fingerprint=first.snapshot_fingerprint)
    assert validated.reason_code == "snapshot_changed" and validated.sql is None


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_a_write_that_keeps_size_and_mtime_is_refused(snapshot: Path, journal_mode: str) -> None:
    """C21. See red_proofs.toml#snapshot-fingerprint-ignores-change-counter and
    red_proofs.toml#snapshot-fingerprint-ignores-wal-content."""
    files = (snapshot, snapshot.with_name(snapshot.name + "-wal"))
    with closing(sqlite3.connect(snapshot)) as writer:
        writer.execute(f"PRAGMA journal_mode={journal_mode}")
        writer.execute("INSERT INTO account VALUES (2, 'POPLATEK MESICNE', '1996-01-04')")
        writer.commit()
        first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
        assert isinstance(first, planning.SQLitePlanningPrompt), first
        unchanged = planning.write_sql_prompt(
            _bundle(*NOTES), snapshot, json.dumps(PLAN),
            evidence_digest=first.evidence_digest, snapshot_fingerprint=first.snapshot_fingerprint,
        )
        assert isinstance(unchanged, planning.SQLitePlanningPrompt), "an unwritten snapshot read as changed"
        before = {path: path.stat() for path in files if path.exists()}
        writer.execute("PRAGMA wal_checkpoint")
        writer.execute("INSERT INTO account VALUES (3, 'POPLATEK MESICNE', '1996-01-05')")
        writer.commit()
        for path, stat in before.items():
            assert path.stat().st_size == stat.st_size, f"{path.name} changed size, so no collision was forced"
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        second = planning.write_sql_prompt(
            _bundle(*NOTES), snapshot, json.dumps(PLAN),
            evidence_digest=first.evidence_digest, snapshot_fingerprint=first.snapshot_fingerprint,
        )
        validated = planning.validate_sql_reply(snapshot, SQL, snapshot_fingerprint=first.snapshot_fingerprint)
    assert second == planning.SQLiteQueryResult(reason_code="snapshot_changed")
    assert validated.reason_code == "snapshot_changed" and validated.sql is None


@pytest.fixture
def lite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    for name in ("RECALL_SERVING_DSN", "RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_TRUST_MODE",
                 "RECALL_PINNED_GENERATION_ID", "RECALL_MCP_TOOLS", *GATES):
        monkeypatch.delenv(name, raising=False)
    return _env(tmp_path)


def _offered(env: dict[str, str]) -> set[str]:
    return {tool.name for tool in asyncio.run(build_server(bootstrap_settings(env)).list_tools())}


def test_the_tools_are_offered_only_when_turned_on(lite_env: dict[str, str], tmp_path: Path) -> None:
    """C4."""
    names = {caller_model.SQL_PLAN_TOOL, caller_model.REPAIR_CHECKS_TOOL}
    assert not names & _offered(lite_env), "a caller-model tool was offered with no setting"
    on = {**lite_env, **GATES, caller_model.SNAPSHOT_ROOT_ENV: str(tmp_path)}
    assert names <= _offered(on)
    assert names <= _offered({**on, "RECALL_MCP_TOOLS": "search caller-model"})
    with pytest.raises(ValueError, match=caller_model.REPAIR_CHECKS_ENV):
        _offered({**lite_env, caller_model.REPAIR_CHECKS_ENV: "yse"})
    with pytest.raises(ValueError, match=caller_model.SNAPSHOT_ROOT_ENV):
        _offered({**lite_env, caller_model.SNAPSHOT_ROOT_ENV: str(tmp_path / "missing")})


def test_receipt_sum_is_opt_in(lite_env: dict[str, str]) -> None:
    """Proof in red_proofs.toml#receipt-mcp-default-off."""
    name = caller_model.RECEIPT_SUM_TOOL
    on = {**lite_env, caller_model.RECEIPT_SUM_ENV: "on"}
    assert name not in _offered(lite_env)
    assert name in _offered({**on, "RECALL_MCP_TOOLS": "search caller-model"})
    assert name not in _offered({**on, "RECALL_MCP_TOOLS": "search"})
    with pytest.raises(ValueError, match=caller_model.RECEIPT_SUM_ENV):
        _offered({**lite_env, caller_model.RECEIPT_SUM_ENV: "yse"})


def test_a_snapshot_outside_the_callers_directory_is_refused(tmp_path: Path) -> None:
    """C5."""
    root = tmp_path / "root"
    inside = _database(root / _CALLER / "a.sqlite")
    _database(root / _OTHER / "b.sqlite")
    _database(tmp_path / "outside.sqlite")
    assert caller_model._snapshot_path(str(root), _CALLER, "a.sqlite") == inside.resolve()
    for name in ("", str(inside), "../globex/b.sqlite", "../../outside.sqlite", ".", "missing.sqlite"):
        assert caller_model._snapshot_path(str(root), _CALLER, name) == "snapshot_not_allowed", name
    assert caller_model._snapshot_path(str(root), "..", "outside.sqlite") == "snapshot_not_allowed"
    assert caller_model._snapshot_path("", _CALLER, "a.sqlite") == "snapshot_not_allowed"


def test_a_wal_snapshot_missing_its_files_is_refused_untouched(tmp_path: Path) -> None:
    """C6."""
    path = tmp_path / _CALLER / "wal.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
    assert not path.with_name("wal.sqlite-wal").exists(), "the fixture left its WAL file"
    before = sorted(p.name for p in path.parent.iterdir())
    assert caller_model._snapshot_path(str(tmp_path), _CALLER, "wal.sqlite") == "snapshot_wal_files_missing"
    assert sorted(p.name for p in path.parent.iterdir()) == before, "the check created a file"


def _invoke(name: str, token: _Token, registry: _Registry, root: Path | str, monkeypatch, **kwargs: Any) -> Any:
    setattr_on_server(monkeypatch, "get_access_token", lambda: token)
    for key, value in {**GATES, caller_model.SNAPSHOT_ROOT_ENV: str(root)}.items():
        monkeypatch.setenv(key, value)
    tools = {t.name: t for t in build_server()._tool_manager.list_tools()}
    state = {**_state(registry, _Limiter()), "settings": Settings.from_env({caller_model.SNAPSHOT_ROOT_ENV: str(root)})}
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return asyncio.run(tools[name].fn(ctx=ctx, **kwargs))


def test_receipt_sum_only_accepts_a_complete_source(tmp_path: Path, monkeypatch) -> None:
    """Proof in red_proofs.toml#receipt-mcp-complete-source and red_proofs.toml#receipt-mcp-one-snapshot."""
    monkeypatch.setenv(caller_model.RECEIPT_SUM_ENV, "on")
    bundle = _bundle("Tea 3000\nBread 2000\nTOTAL 5000", "Other receipt 4000\nTOTAL 4000")
    active = set()
    siblings = []
    events = []

    @contextmanager
    def snapshot(name):
        active.add(name)
        try:
            yield
        finally:
            active.remove(name)

    def evidence(state, store, access_context, query, source, k):
        events.append(("read", store.tenant, source, set(active)))
        return bundle

    def related(chunk_id, relation, limit):
        events.append(("related", chunk_id, relation, limit, set(active)))
        return SimpleNamespace(id=chunk_id), siblings

    class Registry(_Registry):
        def get(self, tenant):
            store = super().get(tenant)
            store.read_snapshot = lambda: snapshot("transaction")
            store.snapshot = lambda: snapshot("generation")
            store.related_chunks = related
            return store

    monkeypatch.setattr(caller_model, "_trusted_evidence_bundle", evidence)
    token = _Token([SCOPE_READ], {"tenant": _CALLER})

    def call():
        return json.loads(_invoke(
            caller_model.RECEIPT_SUM_TOOL, token, Registry(), tmp_path, monkeypatch,
            query="Total of all items", source="field-0.md", scope="whole_receipt",
        ))

    accepted = call()
    assert accepted["status"] == "calculated" and accepted["value"] == 5000
    assert accepted["index_generation"] == "gen-1"
    assert [field["chunk_id"] for field in accepted["operands"]] == ["0", "0"]
    pinned = {"generation", "transaction"}
    assert events == [("read", _CALLER, "field-0.md", pinned), ("related", "0", "source", 1, pinned)]
    siblings.append(object())
    fallback = call()
    assert fallback["status"] == "fallback" and fallback["reason_code"] == "receipt_ineligible"
    assert "Tea 3000" in fallback["user_message"]


@requires_db
@pytest.mark.parametrize("event_type", [SEARCH_DECISION_EVENT, REVIEW_DECISION_EVENT])
def test_the_receipt_sum_answers_while_the_decision_ledger_writes(
    calibration_tenant: Any, event_type: str,  # noqa: F811 (takes the fixture's value)
) -> None:
    """red_proofs.toml#receipt-mcp-ledger-in-read-only-transaction."""
    tenant, manager = calibration_tenant
    embedder = _CalibrationEmbedder()
    generation = _ready(manager, embedder, b"Tea 3000\nBread 2000\nTOTAL 5000", "v1")
    repository = CalibrationRepository(TEST_DSN, tenant, actor="pytest")
    repository.publish(repository.calibrate(generation, _labels(), embedder).calibration_id)
    manager.promote(generation, unsafe_development=True)
    env = {"RECALL_QUERY_REVIEW_TENANTS": tenant} if event_type == REVIEW_DECISION_EVENT else {
        "RECALL_DECISION_LEDGER": "1",
    }
    state = {"embedder": embedder, "settings": Settings.from_env(env)}
    with GenerationStore(TEST_DSN, embedder.dim, tenant=tenant) as store:
        try:
            answer = caller_model._whole_receipt_sum(state, store, None, "answer-total", "memo.md")
        except psycopg.errors.InFailedSqlTransaction as exc:
            answer = {"status": repr(exc)}
        recorded = _audit_rows(store, event_type, "answer-total")
    assert (answer["status"], answer.get("value")) == ("calculated", 5000)
    assert len(recorded) == 1, "the search left no audit row"


@requires_db
def test_receipt_sum_checks_completeness_during_erasure(calibration_tenant, monkeypatch):  # noqa: F811 (takes the fixture's value)
    """red_proofs.toml#receipt-mcp-completeness-during-erasure."""
    tenant, manager = calibration_tenant
    embedder = _CalibrationEmbedder()
    receipt = "Tea 3000\nBread 2000\nTOTAL 5000"
    data = f"{receipt}\n\nSecond receipt page".encode()
    manifest = _manifest(tenant, data)
    generation = manager.create(manifest, _pipeline(embedder.name)).generation_id
    manager.build(generation, _reader(manifest, data), embedder, lambda text: text.split("\n\n"))
    manager.validate(generation)
    manager.promote(generation, unsafe_development=True)
    source = manifest.objects[0].uri
    state = {"embedder": embedder, "settings": Settings.from_env({})}
    with GenerationStore(TEST_DSN, embedder.dim, tenant=tenant) as store:
        hits = store.query_dense(embedder.embed([receipt])[0], k=2, source=source)
        seed = next(hit.chunk for hit in hits if hit.chunk.text == receipt)
        bundle = _bundle(receipt)
        evidence = replace(bundle, index_generation=generation, items=(
            replace(bundle.items[0], chunk_id=seed.id, source=source),
        ))
        monkeypatch.setattr(caller_model, "_trusted_evidence_bundle", lambda *_: evidence)
        related = store.related_chunks
        execute = store._with_retry

        def check_while_erasing(*args):
            with monkeypatch.context() as during_check:
                def read_seed_then_erase(op):
                    result = execute(op)
                    during_check.setattr(store, "_with_retry", execute)
                    assert manager.forget(source).chunks_removed == 2
                    return result

                during_check.setattr(store, "_with_retry", read_seed_then_erase)
                return related(*args)

        monkeypatch.setattr(store, "related_chunks", check_while_erasing)
        answer = caller_model._whole_receipt_sum(state, store, None, "answer-total", source)
    assert (answer["status"], answer.get("reason_code")) == ("fallback", "receipt_ineligible")


def test_receipt_sum_fallback_only_forwards_current_scoped_evidence() -> None:
    """Proof in red_proofs.toml#receipt-mcp-fallback-scope and red_proofs.toml#receipt-mcp-fallback-trust."""
    bundle = _bundle("Tea 3000", "Other receipt 4000")
    fallback = caller_model._receipt_sum_fallback(bundle, "field-0.md")
    assert "Tea 3000" in fallback["user_message"] and "Other receipt 4000" not in fallback["user_message"]
    degraded = replace(bundle, trust_state="degraded")
    assert caller_model._receipt_sum_fallback(degraded, "field-0.md") == {
        "status": "fallback", "reason_code": "receipt_ineligible",
    }


def test_receipt_sum_requires_read_scope_before_retrieval(tmp_path: Path, monkeypatch) -> None:
    """Proof in red_proofs.toml#receipt-mcp-read-scope."""
    monkeypatch.setenv(caller_model.RECEIPT_SUM_ENV, "on")
    registry = _Registry()
    monkeypatch.setattr(caller_model, "_whole_receipt_sum", lambda *_args: {"status": "calculated"})
    with pytest.raises(PermissionError, match="recall:read"):
        _invoke(caller_model.RECEIPT_SUM_TOOL, _Token([], {"tenant": _CALLER}), registry, tmp_path, monkeypatch,
                query="Total of all items", source="field-0.md", scope="whole_receipt")
    assert not registry.requested


def test_the_sql_tool_reads_the_authorised_tenants_snapshot(tmp_path: Path, monkeypatch) -> None:
    """C7."""
    root = tmp_path / "root"
    _database(root / _CALLER / "a.sqlite")
    stores: list[object] = []

    def evidence(state, store, access_context, query, source, k):
        stores.append(store)
        return _bundle(*NOTES)

    monkeypatch.setattr(caller_model, "_evidence_bundle", evidence)
    registry, token = _Registry(), _Token([SCOPE_READ], {"tenant": _CALLER})

    def call(**kwargs: Any) -> dict[str, Any]:
        return json.loads(_invoke("recall_sql_plan", token, registry, root, monkeypatch, snapshot="a.sqlite", **kwargs))

    first = call(phase="plan", query="weekly accounts")
    second = call(phase="write", query="weekly accounts", reply=json.dumps(PLAN),
                  evidence_digest=first["evidence_digest"], snapshot_fingerprint=first["snapshot_fingerprint"])
    third = call(phase="validate", reply=SQL, snapshot_fingerprint=second["snapshot_fingerprint"],
                 used_checked_plan=second["used_checked_plan"])

    assert stores and all(store is registry.handed_out[i] for i, store in enumerate(stores))
    assert first["index_generation"] == "gen-1" and second["used_checked_plan"] is True
    assert third == {"phase": "validate", "sql": SQL, "clarification": None, "reason_code": None,
                     "used_checked_plan": True}
    other = _Token([SCOPE_READ], {"tenant": _OTHER})
    refused = json.loads(_invoke("recall_sql_plan", other, _Registry(), root, monkeypatch,
                                 snapshot="a.sqlite", phase="plan", query="q"))
    assert refused["reason_code"] == "snapshot_not_allowed", "another tenant read the caller's snapshot"


def _fingerprint(snapshot: Path) -> str:
    first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt), first
    return first.snapshot_fingerprint


def test_a_degenerate_fence_is_unfenced_in_linear_time(snapshot: Path) -> None:
    """C12."""
    reply = "\x60\x60\x60" + " " * 2_000 + "x"
    start = time.monotonic()
    result = planning.validate_sql_reply(snapshot, reply, snapshot_fingerprint=_fingerprint(snapshot))
    assert time.monotonic() - start < 1.0, "the fence regex backtracked on the caller's reply"
    assert result.reason_code == "invalid_read_only_sql"
    for raw, body in (("\x60\x60\x60sqlite\nSELECT 1\n\x60\x60\x60", "SELECT 1"), ("\x60\x60\x60SELECT 1\x60\x60\x60", "SELECT 1"),
                      ("\x60\x60\x60sqlx\nSELECT 1\x60\x60\x60", "sqlx\nSELECT 1"), ("\x60" * 5, "\x60" * 5)):
        assert planning._unfence(raw, "sql|sqlite") == body, raw


def _cte_chain(depth: int) -> str:
    ctes = ["c0 AS (SELECT account_id FROM account)"]
    ctes += [f"c{i} AS NOT MATERIALIZED (SELECT x.account_id FROM c{i - 1} x, c{i - 1} y)" for i in range(1, depth + 1)]
    return f"WITH {', '.join(ctes)} SELECT * FROM c{depth}"


def test_compiling_the_callers_sql_is_bounded(snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C13."""
    monkeypatch.setattr(planning, "_BUDGET_SECONDS", 0.1, raising=False)
    fingerprint = _fingerprint(snapshot)
    start = time.monotonic()
    result = planning.validate_sql_reply(snapshot, _cte_chain(15), snapshot_fingerprint=fingerprint)
    assert time.monotonic() - start < 2.0, "compiling the caller's SQL ran past its budget"
    assert result.reason_code == "invalid_read_only_sql"
    padded = "SELECT 1 /*" + "x" * 16_000 + "*/"
    assert planning.validate_sql_reply(snapshot, padded, snapshot_fingerprint=fingerprint).reason_code == "invalid_read_only_sql"


def test_a_snapshot_name_or_tenant_must_be_one_directory_entry(tmp_path: Path) -> None:
    """C14."""
    root = tmp_path / "root"
    own = _database(root / "team" / "own.sqlite")
    _database(root / "team" / "a" / "x.sqlite")
    assert caller_model._snapshot_path(str(root), "team", "own.sqlite") == own.resolve()
    for tenant, name in (("team", "a/x.sqlite"), ("team/a", "x.sqlite"), (".", "team/own.sqlite"),
                         ("team", "a/../own.sqlite")):
        assert caller_model._snapshot_path(str(root), tenant, name) == "snapshot_not_allowed", (tenant, name)
    try:
        (root / "team" / "current.sqlite").symlink_to(own)
    except OSError:
        pytest.skip("this host cannot create symlinks without privilege")
    assert caller_model._snapshot_path(str(root), "team", "current.sqlite") == own.resolve(), (
        "a link to the tenant's own snapshot was refused"
    )


def test_a_padded_snapshot_root_is_read_as_startup_read_it(tmp_path: Path, monkeypatch) -> None:
    """C15."""
    root = tmp_path / "root"
    _database(root / _CALLER / "a.sqlite")
    monkeypatch.setattr(caller_model, "_evidence_bundle", lambda *_args: _bundle(*NOTES))
    token = _Token([SCOPE_READ], {"tenant": _CALLER})
    answer = json.loads(_invoke("recall_sql_plan", token, _Registry(), f" {root} ", monkeypatch,
                                snapshot="a.sqlite", phase="plan", query="weekly accounts"))
    assert answer.get("reason_code") is None, answer


def test_a_surface_left_empty_by_the_settings_stops_the_server(lite_env: dict[str, str]) -> None:
    """C16."""
    with pytest.raises(ToolSurfaceError, match="keeps no tool"):
        _offered({**lite_env, "RECALL_MCP_TOOLS": "caller-model"})


def test_a_note_dropped_by_the_scan_budget_does_not_change_the_evidence(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17."""
    verify, verified = planning._verify_rules, []

    def verify_then_drop(conn: sqlite3.Connection, bundle: EvidenceBundle) -> Any:
        notes, checks = verify(conn, bundle)
        verified.append(len(notes.items))
        return (notes if len(verified) == 1 else replace(notes, items=notes.items[:1])), checks

    monkeypatch.setattr(planning, "_verify_rules", verify_then_drop)
    first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt), first
    second = planning.write_sql_prompt(
        _bundle(*NOTES), snapshot, json.dumps(PLAN),
        evidence_digest=first.evidence_digest, snapshot_fingerprint=first.snapshot_fingerprint,
    )
    assert verified == [2, 2], "the write phase did not lose a verified note"
    assert isinstance(second, planning.SQLitePlanningPrompt), second


def test_an_unreadable_snapshot_is_reported_not_raised(snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C18."""
    fingerprint = _fingerprint(snapshot)
    stat = Path.stat

    def wal_denied(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name.endswith("-wal"):
            raise PermissionError(13, "denied", str(self))
        return stat(self, *args, **kwargs)

    first = planning.plan_sql_prompt(_bundle(*NOTES), snapshot)
    assert isinstance(first, planning.SQLitePlanningPrompt), first
    monkeypatch.setattr(Path, "stat", wal_denied)
    phases = {
        "plan": planning.plan_sql_prompt(_bundle(*NOTES), snapshot),
        "write": planning.write_sql_prompt(
            _bundle(*NOTES), snapshot, json.dumps(PLAN),
            evidence_digest=first.evidence_digest, snapshot_fingerprint=fingerprint,
        ),
        "validate": planning.validate_sql_reply(snapshot, SQL, snapshot_fingerprint=fingerprint),
    }
    monkeypatch.undo()
    assert {phase: getattr(turn, "reason_code", None) for phase, turn in phases.items()} == dict.fromkeys(
        phases, "sqlite_snapshot_unavailable"
    )

    def denied(self: Path, *args: Any, **kwargs: Any) -> Any:
        raise PermissionError(13, "denied", str(self))

    root = snapshot.parent
    _database(root / _CALLER / "a.sqlite")
    monkeypatch.setattr(Path, "open", denied)
    assert caller_model._snapshot_path(str(root), _CALLER, "a.sqlite") == "sqlite_snapshot_unavailable"


def test_the_repair_tool_parses_off_the_event_loop(tmp_path: Path, monkeypatch) -> None:
    """C19."""
    threads: list[int] = []
    parse = caller_model.parse_document

    def recorded(*args: Any) -> Any:
        threads.append(threading.get_ident())
        return parse(*args)

    monkeypatch.setattr(caller_model, "parse_document", recorded)
    token = _Token([SCOPE_READ], {"tenant": _CALLER})
    _invoke("recall_repair_checks", token, _Registry(), tmp_path, monkeypatch, phase="prompt", request=json.dumps(REQUEST))
    assert threads and threading.get_ident() not in threads, "the repair documents were parsed on the event loop"


def test_the_planning_module_type_checks() -> None:
    """C20."""
    if importlib.util.find_spec("mypy") is None:
        pytest.skip("mypy is in the dev extra; the typecheck job runs it elsewhere")
    if "MUTANT_UNDER_TEST" in os.environ:
        pytest.skip("under mutation testing the module is mutmut's rewrite, which mutmut type-checks itself")
    root = Path(__file__).resolve().parents[1]
    # In a child process: mypy/main.py raises sys.setrecursionlimit to 16384 for the whole process,
    # which let a later test in the same worker compile a regex it relies on failing to compile.
    run = subprocess.run(
        [
            sys.executable, "-m", "mypy", "--no-incremental", f"--cache-dir={os.devnull}",
            "--follow-imports=silent", "--config-file", str(root / "pyproject.toml"),
            str(root / "recall" / "sqlite_planning.py"),
        ],
        capture_output=True, text=True, cwd=root, check=False,
    )
    problems = [line for line in (run.stdout + run.stderr).splitlines() if ": error:" in line]
    assert (run.returncode, problems) == (0, []), "\n".join(problems) or run.stderr


@pytest.mark.parametrize("name", ["recall_sql_plan", "recall_repair_checks"])
def test_both_tools_refuse_a_token_without_read(name: str, tmp_path: Path, monkeypatch) -> None:
    """C8."""
    registry = _Registry()
    token = _Token(sorted(_ALL_SCOPES - {SCOPE_READ}), {"tenant": _CALLER})
    kwargs = {"snapshot": "a.sqlite", "phase": "plan", "query": "q"} if name == "recall_sql_plan" else {
        "phase": "prompt", "request": json.dumps(REQUEST)}
    with pytest.raises(PermissionError, match=SCOPE_READ):
        _invoke(name, token, registry, tmp_path, monkeypatch, **kwargs)
    assert registry.requested == []


def test_the_repair_tool_answers_as_the_cli_does(tmp_path: Path, monkeypatch, capsys) -> None:
    """C9."""
    paths = []
    for label, payload in (("request", REQUEST), ("selection", SELECTION), ("observations", OBSERVATIONS)):
        paths.append(tmp_path / f"{label}.json")
        paths[-1].write_text(json.dumps(payload), encoding="utf-8")
    token = _Token([SCOPE_READ], {"tenant": _CALLER})
    texts = {"request": json.dumps(REQUEST), "selection": json.dumps(SELECTION),
             "observations": json.dumps(OBSERVATIONS)}
    for count, phase in enumerate(("prompt", "resolve", "feedback"), start=1):
        main(["--dsn", f"sqlite:///{(tmp_path / 'missing.db').as_posix()}", "repair-checks", phase, *map(str, paths[:count])])
        cli = capsys.readouterr().out.strip()
        arguments = dict(list(texts.items())[:count])
        assert _invoke("recall_repair_checks", token, _Registry(), tmp_path, monkeypatch, phase=phase, **arguments) == cli


def test_the_repair_tool_refuses_duplicate_keys(tmp_path: Path, monkeypatch) -> None:
    """C10."""
    token = _Token([SCOPE_READ], {"tenant": _CALLER})
    duplicated = json.dumps(REQUEST)[:-1] + ', "task": "again"}'
    with pytest.raises(ToolError, match="invalid JSON in request"):
        _invoke("recall_repair_checks", token, _Registry(), tmp_path, monkeypatch, phase="prompt", request=duplicated)


GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mcp_caller_model_tool_schemas.json"


def test_the_gated_tools_match_their_golden_schemas(tmp_path: Path, monkeypatch) -> None:
    """C11 and red_proofs.toml#receipt-mcp-explicit-scope.

    Regenerate with `RECALL_REGENERATE_TOOL_GOLDEN=1`, as for `tests/fixtures/mcp_tool_schemas.json`.
    """
    from tests.test_mcp_tool_schema_golden import REGENERATE, _published_tools, _render

    monkeypatch.delenv("RECALL_MCP_TOOLS", raising=False)
    monkeypatch.setenv(caller_model.SNAPSHOT_ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(caller_model.REPAIR_CHECKS_ENV, "on")
    monkeypatch.setenv(caller_model.RECEIPT_SUM_ENV, "on")
    names = {caller_model.SQL_PLAN_TOOL, caller_model.REPAIR_CHECKS_TOOL, caller_model.RECEIPT_SUM_TOOL}
    rendered = _render([t for t in _published_tools() if t["name"] in names])
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    assert json.loads(rendered) == json.loads(GOLDEN.read_text(encoding="utf-8")), "a caller-model tool schema changed"
