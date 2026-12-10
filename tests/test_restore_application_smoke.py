from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest

import recall.ops.restore_smoke as smoke
from recall.embeddings import HashingEmbedder
from recall.generation_build import BuildRequest, pipeline_for
from recall.generations import GenerationManager
from recall.lineage import IndexManifestV1, ManifestObjectV1
from recall.manifest import LocalObjectReader
from recall.runtime_route import resolve_runtime_route
from recall.ops.restore_smoke import _rpc_payload, _smoke_environment
from tests.conftest import requires_db


def test_restore_smoke_uses_the_restored_dsn_and_exact_search_surface(
    tmp_path: Path, monkeypatch
) -> None:
    token_file = tmp_path / "tokens.json"
    monkeypatch.setenv("RECALL_RESTORE_SMOKE_EMBEDDER", "hashing")

    environment = _smoke_environment(
        "postgresql://restore.example/recall",
        "tenant-a",
        token_file,
        8123,
        "t" * 43,
    )

    assert environment["RECALL_SERVING_DSN"] == "postgresql://restore.example/recall"
    assert environment["RECALL_MCP_TOOLS"] == "search"
    assert environment["RECALL_AUTH_MODE"] == "static"
    assert environment["RECALL_EMBEDDER"] == "hashing"
    assert environment["RECALL_ENV"] == "development"
    assert resolve_runtime_route(environment).mode == "generation"
    assert json.loads(token_file.read_text(encoding="utf-8"))["principals"][0]["tenant"] == "tenant-a"


def test_restore_smoke_decodes_json_and_sse_mcp_responses() -> None:
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}

    assert _rpc_payload({"Content-Type": "application/json"}, json.dumps(payload).encode()) == payload
    assert _rpc_payload(
        {"Content-Type": "text/event-stream"},
        f"event: message\ndata: {json.dumps(payload)}\n\n".encode(),
    ) == payload


@pytest.mark.parametrize("timeout", ["invalid", "nan", "inf", "-inf", "0", "-1"])
def test_invalid_smoke_timeout_never_starts_a_child(monkeypatch, timeout) -> None:
    """BUG-002: bad configuration must be rejected before creating a child.

    Red proof: 3ada1afd0 run_application_smoke starts Process before parsing or checking
    the timeout. Every unchanged parameter case fails the ``started == []`` assertion;
    invalid numeric text additionally used to bypass child cleanup entirely.
    """
    started = []

    class Process:
        def poll(self):
            return 1

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def start(*args, **kwargs):
        started.append(True)
        return Process()

    monkeypatch.setenv("RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS", timeout)
    monkeypatch.setattr(smoke.subprocess, "Popen", start)
    caught = None
    try:
        smoke.run_application_smoke(
            dsn="postgresql://restore.example/recall", tenant="tenant-a",
            expected_generation="generation-a", representative_chunk_id="chunk-a",
        )
    except (ValueError, smoke.ApplicationSmokeError) as exc:
        caught = exc
    assert started == [], "invalid timeout configuration must not create a child process"
    assert isinstance(caught, smoke.ApplicationSmokeError)
    assert "timeout" in str(caught)


def _search_tool_result(document: dict[str, object]) -> dict[str, object]:
    """Shape a ``recall_search`` tools/call result exactly as the shipped app returns it.

    The tool returns a JSON string, so the search document is serialised inside
    ``structuredContent["result"]`` and repeated as the first text block. Measured against the
    real application in ``test_restore_smoke_reaches_readyz_in_the_real_application``.
    """
    text = json.dumps(document)
    return {"structuredContent": {"result": text}, "content": [{"type": "text", "text": text}]}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "tenant-other"),
        ("generation_id", "generation-other"),
    ],
)
def test_restore_smoke_rejects_wrong_returned_identity(field, value) -> None:
    """A search answered from the wrong tenant or generation must fail the smoke.

    Invariant: the restored application must answer from the tenant and generation the drill
    restored. Failure mode: a healthy HTTP process serves a different tenant or a stale
    generation while the smoke reports success.

    Proof record: target symbol ``_validate_search_identity``. Mutation 1 deletes the tenant
    ``raise``; node ``[tenant_id-tenant-other]`` fails with ``DID NOT RAISE``. Mutation 2 deletes
    the generation ``raise``; node ``[generation_id-generation-other]`` fails the same way. Both
    pass with the guards restored.
    """
    document = {"tenant_id": "tenant-a", "generation_id": "generation-a", "hits": []}
    document[field] = value

    with pytest.raises(smoke.ApplicationSmokeError, match=field.split("_")[0]):
        smoke._validate_search_identity(
            _search_tool_result(document),
            tenant="tenant-a",
            expected_generation="generation-a",
        )


def test_restore_smoke_reads_identity_from_the_text_block_when_unstructured() -> None:
    """A client that drops ``structuredContent`` still carries the document as text."""
    document = {"tenant_id": "tenant-a", "generation_id": "generation-a"}
    result = _search_tool_result(document)
    del result["structuredContent"]

    assert smoke._validate_search_identity(
        result, tenant="tenant-a", expected_generation="generation-a"
    ) == {"tenant_id": "tenant-a", "generation_id": "generation-a"}


def test_restore_smoke_rejects_a_search_result_without_a_document() -> None:
    with pytest.raises(smoke.ApplicationSmokeError, match="no search document"):
        smoke._validate_search_identity(
            {"content": []}, tenant="tenant-a", expected_generation="generation-a"
        )


def test_restore_smoke_runs_readiness_handshake_surface_and_search(monkeypatch) -> None:
    """The receipt path must exercise the shipped app protocol and report the served identity."""

    class Process:
        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

    responses = iter(
        [
            (200, {}, b""),
            (200, {"Content-Type": "application/json", "mcp-session-id": "session"}, json.dumps({"result": {}}).encode()),
            (202, {}, b""),
            (200, {"Content-Type": "application/json"}, json.dumps({"result": {"tools": [{"name": "recall_search"}, {"name": "recall_evidence"}]}}).encode()),
            (
                200,
                {"Content-Type": "application/json"},
                json.dumps(
                    {
                        "result": _search_tool_result(
                            {"tenant_id": "tenant-a", "generation_id": "generation-a", "hits": []}
                        )
                    }
                ).encode(),
            ),
        ]
    )
    requests: list[tuple[str, dict[str, object] | None, dict[str, str] | None]] = []

    monkeypatch.setattr(smoke, "_free_port", lambda: 8123)
    monkeypatch.setattr(smoke.subprocess, "Popen", lambda *args, **kwargs: Process())

    def fake_http(url, body=None, *, headers=None, timeout=10):
        requests.append((url, body, headers))
        return next(responses)

    monkeypatch.setattr(smoke, "_http_json", fake_http)

    result = smoke.run_application_smoke(
        dsn="postgresql://restore.example/recall",
        tenant="tenant-a",
        expected_generation="generation-a",
        representative_chunk_id="chunk-a",
    )

    assert result["passed"] is True
    assert result["tenant_id"] == "tenant-a"
    assert result["generation_id"] == "generation-a"
    assert [body.get("method") if body else None for _, body, _ in requests] == [
        None,
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    assert requests[-1][1]["params"]["name"] == "recall_search"


@pytest.mark.parametrize("late_success", [False, True], ids=["retry-budget", "late-success"])
def test_restore_smoke_enforces_readiness_deadline(monkeypatch, late_success: bool) -> None:
    """red_proofs.toml#restore-smoke-readiness-ignores-deadline"""
    now = 0.0
    sleeps = []
    requests = []

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def request(url, body=None, *, headers=None, timeout):
        nonlocal now
        requests.append((url, timeout))
        if late_success and url.endswith("/readyz"):
            now += 1
            return 200, {}, b""
        return 503, {}, b""

    process = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda **_: 0)
    monkeypatch.setenv("RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setattr(smoke, "_free_port", lambda: 8123)
    monkeypatch.setattr(smoke.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(smoke, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(smoke, "_http_json", request)

    with pytest.raises(smoke.ApplicationSmokeError) as error:
        smoke.run_application_smoke(
            dsn="postgresql://restore.example/recall",
            tenant="tenant-a",
            expected_generation="generation-a",
            representative_chunk_id="chunk-a",
        )

    assert str(error.value) == "MCP application did not become ready"
    assert requests == [("http://127.0.0.1:8123/readyz", 0.25)]
    assert sleeps == ([] if late_success else [0.25])


@requires_db
def test_restore_smoke_reaches_readyz_in_the_real_application(
    tmp_path: Path, unprivileged_dsn: str, monkeypatch
) -> None:
    """The real subprocess must boot the generated environment and complete retrieval.

    Proof record: baseline is the current generated ``RECALL_ENV=restore-drill`` value, target
    symbol is ``run_application_smoke``, and the expected baseline failure is route resolution
    before ``/readyz``. This is intentionally a real process and a real generation, not a mocked
    ``Popen`` or HTTP transport.
    """
    tenant = f"restore-smoke-{uuid4().hex[:12]}"
    body = b"restore smoke representative evidence"
    source = tmp_path / "memo.md"
    source.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    manifest = IndexManifestV1(
        tenant,
        "restore-smoke-v1",
        (
            ManifestObjectV1(
                source.as_uri(), digest, "text/markdown", len(body), digest
            ),
        ),
    )
    manager = GenerationManager(unprivileged_dsn, tenant, actor="pytest", environment="test")
    embedder = HashingEmbedder()
    request = BuildRequest(commit_root=None)
    chunker, pipeline = pipeline_for(embedder, request)
    generation = manager.create(manifest, pipeline)
    manager.build(
        generation.generation_id,
        LocalObjectReader([tmp_path]),
        embedder,
        chunker,
    )
    manager.validate(generation.generation_id)
    manager.promote(generation.generation_id, unsafe_development=True)
    monkeypatch.setenv("RECALL_RESTORE_SMOKE_EMBEDDER", "hashing")

    try:
        result = smoke.run_application_smoke(
            dsn=unprivileged_dsn,
            tenant=tenant,
            expected_generation=generation.generation_id,
            representative_chunk_id="restore smoke representative evidence",
        )
    finally:
        with psycopg.connect(unprivileged_dsn, autocommit=True) as connection:
            connection.execute(
                "SELECT set_config('recall.tenant_id', %s, false)", (tenant,)
            )
            for table in (
                "recall_source_tombstones",
                "recall_audit_events",
                "recall_ingest_jobs",
                "recall_tenant_state",
                "recall_generations",
                "recall_chunks_v1",
            ):
                connection.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (tenant,))

    assert result["passed"] is True
    assert result["tenant_id"] == tenant
    assert result["generation_id"] == generation.generation_id


_JSON = {"Content-Type": "application/json"}
_READY = (200, {}, b"")
_INITIALIZED = (200, {**_JSON, "mcp-session-id": "session"}, json.dumps({"result": {}}).encode())
_NOTIFIED = (202, {}, b"")
_TOOLS = (
    200,
    _JSON,
    json.dumps(
        {"result": {"tools": [{"name": "recall_search"}, {"name": "recall_evidence"}]}}
    ).encode(),
)


class _SmokeProcess:
    """A child that stays up, records how it was stopped and can refuse the first wait."""

    def __init__(self, *, exits: bool = False, hangs: bool = False) -> None:
        self.exits = exits
        self.hangs = hangs
        self.stopped: list[object] = []

    def poll(self) -> int | None:
        return 0 if self.exits else None

    def terminate(self) -> None:
        self.stopped.append("terminate")

    def kill(self) -> None:
        self.stopped.append("kill")

    def wait(self, timeout: float | None = None) -> int:
        self.stopped.append(("wait", timeout))
        if self.hangs and len(self.stopped) == 2:
            raise smoke.subprocess.TimeoutExpired("recall_mcp.server", timeout or 0)
        return 0


def _drive_smoke(
    monkeypatch: pytest.MonkeyPatch, responses: list[object], process: _SmokeProcess
) -> tuple[object, list[str]]:
    """Run the smoke against scripted HTTP answers; return its result or error and each method."""
    answers = iter(responses)
    methods: list[str] = []

    def fake_http(url, body=None, *, headers=None, timeout=10):
        methods.append(str(body.get("method")) if body else url.rsplit("/", 1)[-1])
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(smoke, "_free_port", lambda: 8123)
    monkeypatch.setattr(smoke.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(smoke, "_http_json", fake_http)
    monkeypatch.setattr(smoke.time, "sleep", lambda _seconds: None)
    try:
        outcome: object = smoke.run_application_smoke(
            dsn="postgresql://restore.example/recall",
            tenant="tenant-a",
            expected_generation="generation-a",
            representative_chunk_id="chunk-a",
        )
    except Exception as exc:
        outcome = exc
    return outcome, methods


_SEARCH_ERROR = {"result": {"isError": True, "content": []}}


@pytest.mark.parametrize(
    ("responses", "expected_methods", "message"),
    [
        pytest.param(
            [_READY, (500, {}, b"")],
            ["readyz", "initialize"],
            "MCP initialize returned HTTP 500",
            id="initialize-http",
        ),
        pytest.param(
            [_READY, (200, _JSON, json.dumps({"error": {"code": -1}}).encode())],
            ["readyz", "initialize"],
            "MCP initialize returned a JSON-RPC error",
            id="initialize-rpc-error",
        ),
        pytest.param(
            [_READY, (200, _JSON, json.dumps({"result": {}}).encode())],
            ["readyz", "initialize"],
            "MCP initialize did not issue a session",
            id="no-session",
        ),
        pytest.param(
            [_READY, _INITIALIZED, (400, {}, b"")],
            ["readyz", "initialize", "notifications/initialized"],
            "MCP initialized notification was rejected",
            id="notification-rejected",
        ),
        pytest.param(
            [_READY, _INITIALIZED, _NOTIFIED, (500, {}, b"")],
            ["readyz", "initialize", "notifications/initialized", "tools/list"],
            "MCP tools/list was rejected",
            id="tools-list-rejected",
        ),
        pytest.param(
            [
                _READY,
                _INITIALIZED,
                _NOTIFIED,
                (200, _JSON, json.dumps({"result": {"tools": [{"name": "recall_search"}]}}).encode()),
            ],
            ["readyz", "initialize", "notifications/initialized", "tools/list"],
            "restore smoke served unexpected tools: ['recall_search']",
            id="unexpected-tools",
        ),
        pytest.param(
            [_READY, _INITIALIZED, _NOTIFIED, _TOOLS, (500, {}, b"")],
            ["readyz", "initialize", "notifications/initialized", "tools/list", "tools/call"],
            "MCP recall_search was rejected",
            id="search-rejected",
        ),
        pytest.param(
            [_READY, _INITIALIZED, _NOTIFIED, _TOOLS, (200, _JSON, json.dumps(_SEARCH_ERROR).encode())],
            ["readyz", "initialize", "notifications/initialized", "tools/list", "tools/call"],
            'MCP recall_search returned an application error: {"result": {"content": [], "isError": true}}',
            id="search-application-error",
        ),
    ],
)
def test_restore_smoke_refuses_each_failed_protocol_step(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[object],
    expected_methods: list[str],
    message: str,
) -> None:
    """Each step of the MCP exchange that the app refuses ends the smoke with its own message.

    Red proof: one row per step, red_proofs.toml#restore-smoke-initialize-status,
    red_proofs.toml#restore-smoke-initialize-rpc-error, red_proofs.toml#restore-smoke-no-session,
    red_proofs.toml#restore-smoke-notification-status,
    red_proofs.toml#restore-smoke-tools-list-status, red_proofs.toml#restore-smoke-tool-set,
    red_proofs.toml#restore-smoke-search-status and
    red_proofs.toml#restore-smoke-application-error-ignored.
    """
    process = _SmokeProcess()
    outcome, methods = _drive_smoke(monkeypatch, responses, process)

    assert isinstance(outcome, smoke.ApplicationSmokeError), outcome
    assert str(outcome) == message
    assert methods == expected_methods
    assert process.stopped == ["terminate", ("wait", 15)]


def test_restore_smoke_waits_through_an_unready_and_unreachable_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A /readyz that fails or is not 200 yet is polled again until it answers 200.

    Red proof: red_proofs.toml#restore-smoke-readyz-error-is-fatal.
    """
    process = _SmokeProcess()
    unreachable = smoke.ApplicationSmokeError("application smoke request failed: refused")
    search = (
        200,
        _JSON,
        json.dumps(
            {
                "result": _search_tool_result(
                    {"tenant_id": "tenant-a", "generation_id": "generation-a"}
                )
            }
        ).encode(),
    )
    outcome, methods = _drive_smoke(
        monkeypatch,
        [unreachable, (503, {}, b""), _READY, _INITIALIZED, _NOTIFIED, _TOOLS, search],
        process,
    )

    assert outcome == {
        "passed": True,
        "transport": "streamable-http",
        "authenticated": True,
        "tools": ["recall_evidence", "recall_search"],
        "search": "recall_search",
        "tenant_id": "tenant-a",
        "generation_id": "generation-a",
    }
    assert methods == [
        "readyz",
        "readyz",
        "readyz",
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]


def test_restore_smoke_refuses_an_app_that_exits_before_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that has exited is reported as such, before any request is sent.

    Red proof: red_proofs.toml#restore-smoke-exited-child.
    """
    process = _SmokeProcess(exits=True)
    outcome, methods = _drive_smoke(monkeypatch, [], process)

    assert isinstance(outcome, smoke.ApplicationSmokeError), outcome
    assert str(outcome) == "MCP application exited before readiness"
    assert methods == []
    assert process.stopped == ["terminate", ("wait", 15)]


def test_restore_smoke_gives_up_when_the_app_never_becomes_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A /readyz that never answers 200 before the deadline ends the smoke.

    Red proof: red_proofs.toml#restore-smoke-never-ready.
    """
    monkeypatch.setenv("RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS", "0.05")
    process = _SmokeProcess()
    readings = [100.0, 100.01]
    monkeypatch.setattr(smoke.time, "monotonic", lambda: readings.pop(0) if readings else 100.2)
    outcome, methods = _drive_smoke(monkeypatch, [(503, {}, b"")], process)

    assert isinstance(outcome, smoke.ApplicationSmokeError), outcome
    assert str(outcome) == "MCP application did not become ready"
    assert methods == ["readyz"]
    assert process.stopped == ["terminate", ("wait", 15)]


def test_restore_smoke_kills_an_app_that_ignores_terminate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child still running 15 seconds after terminate is killed and waited for again.

    Red proof: red_proofs.toml#restore-smoke-kill-after-timeout.
    """
    process = _SmokeProcess(hangs=True)
    outcome, _methods = _drive_smoke(monkeypatch, [_READY, (500, {}, b"")], process)

    assert str(outcome) == "MCP initialize returned HTTP 500"
    assert process.stopped == ["terminate", ("wait", 15), "kill", ("wait", 5)]
