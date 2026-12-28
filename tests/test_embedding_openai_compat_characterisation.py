"""Characterisation of the `OpenAICompatEmbedder` refusals no other test reached.

`OpenAICompatEmbedder.__init__` was split into named steps with no change in behaviour. These tests
were written against the unsplit constructor and assert the literal refusal it raised for each
input. The `openai` SDK is replaced by a stand-in that records its construction, so nothing reaches
the network and no key is spent.
"""

from __future__ import annotations

import sys
import traceback
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from recall.embedding_providers.openai_compat import OpenAICompatEmbedder


def _refusal(**kwargs: Any) -> str:
    """`type: message` of what the constructor raised, or "built" when it returned."""
    try:
        OpenAICompatEmbedder(**kwargs)
    except (ValueError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return "built"


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every `OpenAI(...)` construction, from a stand-in SDK that never opens a connection."""
    built: list[dict[str, Any]] = []

    class OpenAI:
        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)
            self.embeddings = SimpleNamespace(
                create=lambda **request: SimpleNamespace(
                    data=[SimpleNamespace(index=0, embedding=[0.5, 0.25])]
                )
            )

    fake = ModuleType("openai")
    setattr(fake, "OpenAI", OpenAI)
    setattr(fake, "DefaultHttpxClient", dict)
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return built


_SHAPE = (
    "ValueError: base_url must be an absolute HTTP(S) URL without credentials, query, or fragment"
)
_DOTS = "ValueError: base_url path must not contain dot segments or duplicate separators"
_HOST = "ValueError: base_url hostname is not an approved OpenAI-compatible endpoint"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        pytest.param("   ", "ValueError: base_url must be a non-empty URL", id="blank"),
        pytest.param(
            "http://localhost/" + "a" * 2_048,
            "ValueError: base_url exceeds the maximum supported length",
            id="too-long",
        ),
        pytest.param(
            "http://localhost/v1\x00",
            "ValueError: base_url must not contain control characters",
            id="control-character",
        ),
        pytest.param(
            "http://localhost:99999/v1",
            "ValueError: base_url must be a valid absolute HTTP(S) URL",
            id="bad-port",
        ),
        pytest.param("ftp://localhost/v1", _SHAPE, id="ftp-scheme"),
        pytest.param("http://user@localhost/v1", _SHAPE, id="credentials"),
        pytest.param("http://localhost/v1?x=1", _SHAPE, id="query"),
        pytest.param("http://localhost/a/../v1", _DOTS, id="dot-segment"),
        pytest.param("http://localhost/a//v1", _DOTS, id="double-separator"),
        pytest.param(
            "http://localhost/a/b/c/d/e/f/g/h/v1",
            "ValueError: base_url path exceeds the maximum supported length or depth",
            id="too-deep",
        ),
        pytest.param("https://example.com/v1", _HOST, id="unapproved-host"),
        pytest.param("http://openrouter.ai/api/v1", _HOST, id="plain-http-remote"),
        pytest.param(
            "https://openrouter.ai/v1",
            "ValueError: base_url must use the canonical path for the approved remote endpoint",
            id="remote-path",
        ),
        pytest.param(
            "https://openrouter.ai:8443/api/v1",
            "ValueError: approved remote OpenAI-compatible endpoints must use port 443",
            id="remote-port",
        ),
    ],
)
def test_each_unapproved_base_url_is_refused_with_its_own_reason(
    clients: list[dict[str, Any]], base_url: str, expected: str
) -> None:
    """Cites, one row per refusal:

    red_proofs.toml#openai-compat-blank-base-url-accepted
    red_proofs.toml#openai-compat-long-base-url-accepted
    red_proofs.toml#openai-compat-control-character-accepted
    red_proofs.toml#openai-compat-bad-port-message-changed
    red_proofs.toml#openai-compat-ftp-scheme-accepted
    red_proofs.toml#openai-compat-credentials-accepted
    red_proofs.toml#openai-compat-query-accepted
    red_proofs.toml#openai-compat-dot-segments-accepted
    red_proofs.toml#openai-compat-deep-path-accepted
    red_proofs.toml#openai-compat-unapproved-host-accepted
    red_proofs.toml#openai-compat-remote-path-accepted
    red_proofs.toml#openai-compat-remote-port-accepted
    """
    assert _refusal(base_url=base_url, api_key="k") == expected
    assert clients == [], "a refused base_url must not build a client"


def test_a_loopback_server_needs_an_explicit_key(clients: list[dict[str, Any]]) -> None:
    """Cites red_proofs.toml#openai-compat-unrecognised-host-key-not-required."""
    assert _refusal(base_url="http://localhost:8000/v1") == (
        "RuntimeError: OpenAICompatEmbedder requires an explicit api_key for an unrecognized "
        "base_url"
    )
    assert clients == []


def test_an_empty_provider_key_is_refused(
    clients: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#openai-compat-empty-key-accepted."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert _refusal(base_url="https://API.openai.com:443/v1/") == (
        "RuntimeError: OpenAICompatEmbedder needs OPENAI_API_KEY for "
        "'https://API.openai.com:443/v1/', or an explicit api_key"
    )
    assert _refusal(base_url="https://openrouter.ai/api/v1", api_key="") == (
        "RuntimeError: OpenAICompatEmbedder needs OPENROUTER_API_KEY for "
        "'https://openrouter.ai/api/v1', or an explicit api_key"
    )
    assert clients == []


def test_a_non_positive_width_is_refused_after_the_client_is_built(
    clients: list[dict[str, Any]],
) -> None:
    """Cites red_proofs.toml#openai-compat-zero-dimensions-accepted."""
    assert _refusal(base_url="https://API.openai.com:443/v1/", api_key="k", dimensions=0) == (
        "ValueError: dimensions must be positive"
    )
    assert clients == [
        {"api_key": "k", "base_url": "https://API.openai.com:443/v1", "max_retries": 0, "http_client": None}
    ]


@pytest.mark.parametrize(
    ("base_url", "direct"),
    [
        pytest.param("http://localhost:8000/v1", True, id="this-machine"),
        pytest.param("https://127.0.0.1:8000/v1", True, id="this-machine-over-https"),
        pytest.param("https://openrouter.ai/api/v1", False, id="hosted"),
    ],
)
def test_only_a_server_on_this_machine_is_reached_without_the_proxy(
    clients: list[dict[str, Any]], base_url: str, direct: bool
) -> None:
    """Cites red_proofs.toml#openai-compat-local-server-uses-the-proxy."""
    assert _refusal(base_url=base_url, api_key="k") == "built"
    [client] = clients
    transport = client.get("http_client")
    assert (transport is not None and transport["trust_env"] is False) is direct


@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("https://user:not-a-real-password\uff20x@localhost/v1", id="delimiter"),
        pytest.param("https://user:not-a-real-password/x@localhost/v1", id="slash"),
    ],
)
def test_a_base_url_that_does_not_parse_is_refused_without_its_password(
    clients: list[dict[str, Any]], base_url: str
) -> None:
    """Cites red_proofs.toml#openai-compat-unparsable-url-is-not-chained."""
    with pytest.raises(ValueError) as caught:
        OpenAICompatEmbedder(base_url=base_url, api_key="k")
    assert str(caught.value) == "base_url must be a valid absolute HTTP(S) URL"
    assert "not-a-real-password" not in "".join(traceback.format_exception(caught.value))
    assert clients == []
