"""Application level recovery smoke test for a restored database."""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from recall.errors import RecallError


HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


class ApplicationSmokeError(RuntimeError, RecallError):
    """Raised when the restored application cannot complete its authenticated MCP request."""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    url: str,
    body: dict[str, object] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10,
) -> tuple[int, dict[str, str], bytes]:
    request = Request(
        url,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        method="GET" if body is None else "POST",
    )
    for name, value in (headers or {}).items():
        request.add_unredirected_header(name, value)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()
    except URLError as exc:
        raise ApplicationSmokeError(f"application smoke request failed: {exc.reason}") from exc


def _rpc_payload(headers: dict[str, str], body: bytes) -> dict[str, object]:
    content_type = headers.get("Content-Type", "")
    if not content_type:
        content_type = next(
            (value for key, value in headers.items() if key.lower() == "content-type"), ""
        )
    text = body.decode("utf-8")
    if "text/event-stream" in content_type:
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = json.loads(line.removeprefix("data:").strip())
                if isinstance(payload, dict):
                    return payload
        raise ApplicationSmokeError("MCP response contained no JSON-RPC event")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ApplicationSmokeError("MCP response was not a JSON-RPC object")
    return payload


def _search_document(result: object) -> dict[str, object]:
    """Return the JSON document ``recall_search`` serialises into its tool result.

    The tool returns a JSON string, so FastMCP wraps it as ``structuredContent["result"]`` and
    repeats it as the first text block. The identity lives inside that string, not at the top
    level of ``structuredContent``.
    """
    text: object = None
    if isinstance(result, dict):
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            text = structured.get("result")
        if not isinstance(text, str):
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                text = content[0].get("text")
    if not isinstance(text, str):
        raise ApplicationSmokeError("MCP recall_search returned no search document")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ApplicationSmokeError("MCP recall_search returned a non-JSON search document") from exc
    if not isinstance(document, dict):
        raise ApplicationSmokeError("MCP recall_search returned a non-object search document")
    return document


def _validate_search_identity(
    result: object, *, tenant: str, expected_generation: str
) -> dict[str, object]:
    """Validate that ``recall_search`` answered from the restored tenant and generation."""
    document = _search_document(result)
    returned_tenant = document.get("tenant_id")
    if returned_tenant != tenant:
        raise ApplicationSmokeError(
            f"MCP recall_search returned tenant {returned_tenant!r}, expected {tenant!r}"
        )
    returned_generation = document.get("generation_id")
    if returned_generation != expected_generation:
        raise ApplicationSmokeError(
            "MCP recall_search returned generation "
            f"{returned_generation!r}, expected {expected_generation!r}"
        )
    return {"tenant_id": returned_tenant, "generation_id": returned_generation}


def _smoke_environment(
    dsn: str, tenant: str, token_file: Path, port: int, token: str
) -> dict[str, str]:
    """Build an isolated app environment from the restored DSN and smoke credentials."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("RECALL_")}
    package_root = str(Path(__file__).resolve().parents[2])
    inherited_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (package_root, inherited_pythonpath) if path
    )
    base_url = f"http://127.0.0.1:{port}"
    environment.update(
        {
            # Restore smoke uses the development trust and static-token path, but must still use
            # the production-shaped generation route. `restore-drill` is not a runtime environment
            # accepted by `resolve_runtime_route`, so leaving that label here makes the generated
            # process exit during lifespan startup before `/readyz` can ever become healthy.
            "RECALL_ENV": "development",
            "RECALL_TRANSPORT": "streamable-http",
            "RECALL_MCP_STATELESS": "0",
            "RECALL_SERVING_DSN": dsn,
            "RECALL_TENANT": tenant,
            "RECALL_INDEX_MODE": "generation",
            "RECALL_EMBEDDER": os.environ.get("RECALL_RESTORE_SMOKE_EMBEDDER", "fastembed"),
            "RECALL_MCP_TOOLS": "search",
            # Static tokens are a development only recovery harness. Relaxing the trust gate here
            # lets the smoke verify application startup and retrieval plumbing even when the
            # restored fixture intentionally contains no calibration artifact. Production serving
            # remains strict and uses OIDC in the ECS task definition.
            "RECALL_TRUST_MODE": "development",
            "RECALL_RATE_LIMIT_BACKEND": "off",
            "RECALL_AUTH_MODE": "static",
            "RECALL_AUTH_TOKENS_FILE": str(token_file),
            "RECALL_AUTH_ISSUER_URL": base_url,
            "RECALL_AUTH_RESOURCE_URL": base_url,
            "RECALL_HOST": "127.0.0.1",
            "RECALL_PORT": str(port),
        }
    )
    token_file.write_text(
        json.dumps(
            {
                "principals": [
                    {
                        "name": "restore-smoke",
                        "token": token,
                        "tenant": tenant,
                        "scopes": ["recall:read"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    token_file.chmod(0o600)
    return environment


def _smoke_timeout_seconds() -> float:
    """Read and validate the configured readiness timeout."""
    try:
        timeout = float(os.environ.get("RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS", "180"))
    except ValueError as exc:
        raise ApplicationSmokeError("restore smoke timeout must be finite and positive") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ApplicationSmokeError("restore smoke timeout must be finite and positive")
    return timeout


def _wait_until_ready(process: subprocess.Popen[bytes], base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if process.poll() is not None:
            raise ApplicationSmokeError("MCP application exited before readiness")
        try:
            status, _, _ = _http_json(f"{base_url}/readyz", timeout=min(3, remaining))
        except (ApplicationSmokeError, TimeoutError):
            status = 0
        remaining = deadline - time.monotonic()
        if status == 200 and remaining > 0:
            break
        if remaining > 0:
            time.sleep(min(0.5, remaining))
    else:
        raise ApplicationSmokeError("MCP application did not become ready")


def _open_session(mcp_url: str, token: str) -> dict[str, str]:
    """Initialize an authenticated MCP session and return the headers that carry it."""
    auth_headers = {**HEADERS, "Authorization": f"Bearer {token}"}
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "restore-smoke", "version": "1.0"},
        },
    }
    status, response_headers, response_body = _http_json(
        mcp_url, initialize, headers=auth_headers, timeout=30
    )
    if status != 200:
        raise ApplicationSmokeError(f"MCP initialize returned HTTP {status}")
    initialized = _rpc_payload(response_headers, response_body)
    if "error" in initialized:
        raise ApplicationSmokeError("MCP initialize returned a JSON-RPC error")
    session_id = response_headers.get("mcp-session-id")
    if not session_id:
        raise ApplicationSmokeError("MCP initialize did not issue a session")
    session_headers = {**auth_headers, "mcp-session-id": session_id}

    status, _, _ = _http_json(
        mcp_url,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=session_headers,
        timeout=30,
    )
    if status not in {200, 202}:
        raise ApplicationSmokeError("MCP initialized notification was rejected")
    return session_headers


def _served_tool_names(mcp_url: str, session_headers: dict[str, str]) -> list[str]:
    """List the served tools, refusing any set other than the search pair."""
    status, response_headers, response_body = _http_json(
        mcp_url,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        headers=session_headers,
        timeout=30,
    )
    if status != 200:
        raise ApplicationSmokeError("MCP tools/list was rejected")
    tools_payload = _rpc_payload(response_headers, response_body)
    result = tools_payload.get("result")
    tools = result.get("tools", []) if isinstance(result, dict) else []
    tool_names = sorted(
        item["name"] for item in tools if isinstance(item, dict) and "name" in item
    )
    if tool_names != ["recall_evidence", "recall_search"]:
        raise ApplicationSmokeError(f"restore smoke served unexpected tools: {tool_names}")
    return tool_names


def _search_identity(
    mcp_url: str,
    session_headers: dict[str, str],
    *,
    tenant: str,
    expected_generation: str,
    representative_chunk_id: str,
) -> dict[str, object]:
    """Call ``recall_search`` once and return the tenant and generation it answered from."""
    status, response_headers, response_body = _http_json(
        mcp_url,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "recall_search",
                "arguments": {"query": representative_chunk_id, "k": 1},
            },
        },
        headers=session_headers,
        timeout=60,
    )
    if status != 200:
        raise ApplicationSmokeError("MCP recall_search was rejected")
    search_payload = _rpc_payload(response_headers, response_body)
    result = search_payload.get("result")
    if "error" in search_payload or (isinstance(result, dict) and result.get("isError")):
        raise ApplicationSmokeError(
            "MCP recall_search returned an application error: "
            + json.dumps(search_payload, sort_keys=True)
        )
    return _validate_search_identity(
        result, tenant=tenant, expected_generation=expected_generation
    )


def _stop_application(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_application_smoke(
    *, dsn: str, tenant: str, expected_generation: str, representative_chunk_id: str
) -> dict[str, object]:
    """Start the shipped HTTP app and complete one authenticated retrieval request.

    The response identity is part of the recovery contract. A successful HTTP request is not
    enough: the smoke must prove that the restored application served the expected tenant and
    generation. The representative chunk itself is checked in the database by the drill; the
    search here uses its id as query text, which cannot be relied on to rank that chunk first.
    """
    timeout = _smoke_timeout_seconds()
    token = secrets.token_urlsafe(32)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    # Use Starlette's canonical route, avoiding the /mcp/ redirect.
    mcp_url = f"{base_url}/mcp"
    with tempfile.TemporaryDirectory(prefix="recall-restore-smoke-") as directory:
        token_file = Path(directory) / "tokens.json"
        environment = _smoke_environment(dsn, tenant, token_file, port, token)
        process = subprocess.Popen(
            [sys.executable, "-P", "-m", "recall_mcp.server"],
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_until_ready(process, base_url, timeout)
            session_headers = _open_session(mcp_url, token)
            tool_names = _served_tool_names(mcp_url, session_headers)
            identity = _search_identity(
                mcp_url,
                session_headers,
                tenant=tenant,
                expected_generation=expected_generation,
                representative_chunk_id=representative_chunk_id,
            )
            return {
                "passed": True,
                "transport": "streamable-http",
                "authenticated": True,
                "tools": tool_names,
                "search": "recall_search",
                **identity,
            }
        finally:
            _stop_application(process)


__all__ = ["ApplicationSmokeError", "run_application_smoke"]
