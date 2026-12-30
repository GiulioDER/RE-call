"""Where a request that carries an API key may go over plain http."""
from __future__ import annotations

import sys
import traceback
from types import SimpleNamespace

import pytest

from recall.answer_provider import OpenRouterAnswerProvider, resolve_answer_provider
from recall.compiled_graph.provider import ProviderConfig
from recall.proof_provider import resolve_proof_provider
from recall.reasoning_expansion import resolve_expansion_provider
from recall.setup import LOCAL_API_KEY
from recall.truth_extraction._openai_engine import _client_from_env


def _resolve_answer(url: str, key: str, provider: str = "openai") -> object:
    return resolve_answer_provider(
        {
            "RECALL_REASONING_ANSWER_ENABLED": "1",
            "RECALL_REASONING_ANSWER_PROVIDER": provider,
            "RECALL_REASONING_ANSWER_MODEL": "a-model",
            "RECALL_REASONING_ANSWER_API_KEY": key,
            "RECALL_REASONING_ANSWER_BASE_URL": url,
        }
    )


def _refusal(url: str, key: str, provider: str = "openai") -> str | None:
    try:
        _resolve_answer(url, key, provider)
    except ValueError as error:
        return str(error)
    return None


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
@pytest.mark.parametrize(
    "url", ["http://gateway.example/v1", "http://192.168.1.20/v1", "http://localhost.example/v1"]
)
def test_an_answer_key_is_not_sent_over_plain_http(provider: str, url: str) -> None:
    """Red proof: `red_proofs.toml#answer-key-needs-https`."""
    with pytest.raises(ValueError, match="RECALL_REASONING_ANSWER_BASE_URL must use https"):
        _resolve_answer(url, "a-key", provider)


def test_a_proof_key_is_not_sent_over_plain_http() -> None:
    """Red proof: `red_proofs.toml#answer-key-needs-https`."""
    with pytest.raises(ValueError, match="RECALL_REASONING_PROOF_BASE_URL must use https"):
        resolve_proof_provider(
            {
                "RECALL_REASONING_PROOF_ENABLED": "1",
                "RECALL_REASONING_PROOF_MODEL": "a-model",
                "RECALL_REASONING_PROOF_REVISION": "pinned",
                "RECALL_REASONING_PROOF_API_KEY": "a-key",
                "RECALL_REASONING_PROOF_BASE_URL": "http://gateway.example/v1",
            }
        )


def test_an_expansion_key_is_not_sent_over_plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: `red_proofs.toml#expansion-key-needs-https`."""
    sdk = SimpleNamespace(OpenAI=lambda **kwargs: object(), DefaultHttpxClient=dict)
    monkeypatch.setitem(sys.modules, "openai", sdk)
    with pytest.raises(ValueError, match="RECALL_REASONING_EXPANSION_BASE_URL must use https"):
        resolve_expansion_provider(
            {
                "RECALL_REASONING_EXPANSION": "1",
                "RECALL_REASONING_EXPANSION_MODEL": "a-model",
                "RECALL_REASONING_EXPANSION_API_KEY": "a-key",
                "RECALL_REASONING_EXPANSION_BASE_URL": "http://gateway.example/v1",
            }
        )


@pytest.mark.parametrize("prefix", ["RECALL_EXTRACTION", "RECALL_ARBITER", "RECALL_COMPILED_GRAPH"])
def test_a_base_url_that_does_not_parse_is_refused_without_its_password(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Red proof: `red_proofs.toml#key-transport-unparsable-url-is-not-quoted`,
    `red_proofs.toml#key-transport-unparsable-url-is-not-chained`."""
    sdk = SimpleNamespace(OpenAI=lambda **kwargs: object(), DefaultHttpxClient=dict)
    monkeypatch.setitem(sys.modules, "openai", sdk)
    password = "not-a-real-password"
    env = {
        f"{prefix}_API_KEY": "a-key",
        f"{prefix}_MODEL": "a-model",
        f"{prefix}_BASE_URL": f"https://user:{password}\uff20x@gateway.example/v1",
    }
    with pytest.raises(ValueError) as caught:
        if prefix == "RECALL_COMPILED_GRAPH":
            ProviderConfig.from_env(env)
        else:
            _client_from_env(env, prefix=prefix)
    assert str(caught.value) == f"{prefix}_BASE_URL must be an absolute http(s) URL"
    assert password not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "url",
    [
        "http://gateway.example/v1",
        "http://203.0.113.7/v1",
        "http://134744072/v1",
        "http://0x08080808/v1",
        "http://[2001:db8:0:0:0:0:0:1]/v1",
        "http://lan.example/v1",
    ],
)
def test_a_server_without_a_key_needs_https_outside_the_local_network(url: str) -> None:
    """Red proof: `red_proofs.toml#keyless-http-stays-on-the-local-network`."""
    with pytest.raises(ValueError, match="RECALL_REASONING_ANSWER_BASE_URL must use https"):
        _resolve_answer(url, LOCAL_API_KEY)


@pytest.mark.parametrize(
    "url", ["http://localhost./v1", "http://box.local./v1", "http://[0:0:0:0:0:ffff:192.168.1.5]/v1"]
)
def test_a_refused_local_spelling_is_called_not_recognized(url: str) -> None:
    """Red proof: `red_proofs.toml#keyless-http-refusal-says-not-recognized`."""
    with pytest.raises(ValueError, match="its host is not recognized as"):
        _resolve_answer(url, LOCAL_API_KEY)


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://gateway.example/v1", "a-key"),
        ("http://localhost:8000/v1", "a-key"),
        ("http://127.0.0.1:8000/v1", "a-key"),
        ("http://[::1]:8000/v1", "a-key"),
        ("http://192.168.1.20:8000/v1", LOCAL_API_KEY),
        ("http://100.64.0.0:8000/v1", LOCAL_API_KEY),
        ("http://[fd00:0:0:0:0:0:0:1]:8000/v1", LOCAL_API_KEY),
        ("http://workstation:8000/v1", LOCAL_API_KEY),
        ("http://box.local:8000/v1", LOCAL_API_KEY),
        ("http://host.docker.internal:8000/v1", LOCAL_API_KEY),
        ("http://10.0.0.5:8000/v1", LOCAL_API_KEY),
        ("http://172.16.0.5:8000/v1", LOCAL_API_KEY),
        ("http://169.254.1.5:8000/v1", LOCAL_API_KEY),
        ("http://[fe80:0:0:0:0:0:0:1]:8000/v1", LOCAL_API_KEY),
        ("http://box.lan:8000/v1", LOCAL_API_KEY),
        ("http://box.home.arpa:8000/v1", LOCAL_API_KEY),
    ],
)
def test_https_this_machine_and_a_keyless_local_server_are_accepted(url: str, key: str) -> None:
    """Red proof: `red_proofs.toml#keyless-http-reaches-every-private-range`,
    `red_proofs.toml#keyless-http-reaches-lan-and-home-arpa-names`."""
    assert _refusal(url, key) is None
    assert isinstance(_resolve_answer(url, key), OpenRouterAnswerProvider)


def test_a_full_tailscale_name_is_local_only_without_a_key() -> None:
    """Red proof: `red_proofs.toml#tailscale-names-are-local`."""
    url = "http://box.tail1234.ts.net:8000/v1"
    assert _refusal(url, LOCAL_API_KEY) is None
    assert "must use https" in (_refusal(url, "a-key") or "")


@pytest.mark.parametrize("url", ["http://gateway.example:11434", "http://203.0.113.7:11434/v1"])
def test_ollama_needs_https_outside_the_local_network(url: str) -> None:
    """Red proof: `red_proofs.toml#ollama-needs-https-outside-the-local-network`."""
    with pytest.raises(ValueError, match="RECALL_REASONING_ANSWER_BASE_URL must use https"):
        _resolve_answer(url, "", "ollama")


@pytest.mark.parametrize(
    "url", ["http://localhost:11434", "http://192.168.1.20:11434/v1", "http://ollama:11434", "https://gateway.example"]
)
def test_ollama_may_use_plain_http_on_the_local_network(url: str) -> None:
    """Red proof: `red_proofs.toml#ollama-is-held-to-the-key-rule`."""
    assert _refusal(url, "", "ollama") is None
