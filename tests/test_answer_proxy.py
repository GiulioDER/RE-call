"""A plain http model request goes straight to its server, never through the environment's proxy."""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from recall import answer_provider, model_http
from recall.reasoning_expansion import resolve_expansion_provider
from recall.setup import probe_reasoning_model

_REPLY = b'{"choices": [{"message": {"content": "{}"}}]}'


@contextmanager
def _server() -> Iterator[tuple[int, list[tuple[str, str | None]]]]:
    """A server on this machine, and the method and key of every request that reached it."""
    seen: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.command, self.headers["Authorization"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(_REPLY)))
            self.end_headers()
            self.wfile.write(_REPLY)

        def do_CONNECT(self) -> None:
            seen.append((self.command, self.headers["Authorization"]))
            self.send_error(502)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_port, seen
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _answer(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    # The opener reads the environment when its module loads, as at the start of a process.
    spec = importlib.util.spec_from_file_location("model_http_at_start", model_http.__file__)
    assert spec is not None and spec.loader is not None
    started = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(started)
    monkeypatch.setattr(answer_provider, "NO_REDIRECT_OPENER", started.NO_REDIRECT_OPENER)
    answer_provider._OpenRouterClient(base_url, api_key="a-key", timeout=10).chat(
        model="a-model", messages=[], max_tokens=1, reasoning_effort=None
    )


def _openai_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK is optional; like it, the double makes its own http client when given none."""

    def openai(*, api_key: str, base_url: str, http_client: Any = None, **kwargs: Any) -> object:
        def create(**body: Any) -> None:
            with http_client or httpx2.Client() as client:
                headers = {"Authorization": f"Bearer {api_key}"}
                client.post(f"{base_url}/chat/completions", headers=headers, json=body)

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    sdk = SimpleNamespace(OpenAI=openai, DefaultHttpxClient=httpx2.Client)
    monkeypatch.setitem(sys.modules, "openai", sdk)
    monkeypatch.setattr("recall.setup_choices.module_available", lambda name: True)


def _expansion(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    _openai_sdk(monkeypatch)
    provider = resolve_expansion_provider(
        {
            "RECALL_REASONING_EXPANSION": "1",
            "RECALL_REASONING_EXPANSION_MODEL": "a-model",
            "RECALL_REASONING_EXPANSION_API_KEY": "a-key",
            "RECALL_REASONING_EXPANSION_BASE_URL": base_url,
        }
    )
    assert provider is not None
    provider.client.chat.completions.create()


def _setup_probe(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    _openai_sdk(monkeypatch)
    failure = probe_reasoning_model(base_url=base_url, api_key="a-key", model="a-model")
    if failure is not None:
        raise OSError(failure)


_SENDERS = [
    pytest.param(_answer, id="answer"),
    pytest.param(_expansion, id="expansion"),
    pytest.param(_setup_probe, id="setup"),
]


@pytest.fixture
def no_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


@pytest.mark.usefixtures("no_proxy_settings")
@pytest.mark.parametrize("send", _SENDERS)
def test_a_plain_http_request_does_not_go_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch, send: Callable[[pytest.MonkeyPatch, str], None]
) -> None:
    """Red proof: `red_proofs.toml#local-answer-request-skips-the-proxy`,
    `red_proofs.toml#local-expansion-request-skips-the-proxy` and
    `red_proofs.toml#local-setup-probe-skips-the-proxy`."""
    with _server() as (proxy_port, proxied), _server() as (port, received):
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy_port}")
        send(monkeypatch, f"http://127.0.0.1:{port}/v1")

    assert proxied == [], "the proxy received the request and its key"
    assert received == [("POST", "Bearer a-key")]


@pytest.mark.usefixtures("no_proxy_settings")
@pytest.mark.parametrize("send", _SENDERS)
def test_an_https_request_still_uses_the_proxy_without_showing_it_the_key(
    monkeypatch: pytest.MonkeyPatch, send: Callable[[pytest.MonkeyPatch, str], None]
) -> None:
    """Red proof: `red_proofs.toml#https-model-request-keeps-the-proxy`."""
    with _server() as (proxy_port, proxied):
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{proxy_port}")
        with pytest.raises((OSError, httpx2.ProxyError)):
            send(monkeypatch, "https://gateway.invalid/v1")

    assert proxied == [("CONNECT", None)]
