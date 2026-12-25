"""Optional local answer provider for the reasoning evidence boundary."""

from __future__ import annotations

from collections.abc import Mapping
from ipaddress import ip_address
from typing import Any
import hashlib
import json
import math
import os
import threading
import time
from types import SimpleNamespace
from urllib import request
from urllib.parse import urlparse

from recall.errors import RecallError
from recall.evidence import AnswerProfile
from recall.model_http import (
    ANSWER_RATE_OFF as ANSWER_RATE_OFF,
    DIRECT_OPENER,
    NO_REDIRECT_OPENER,
    OPENROUTER_BASE_URL,
    CallRateGate as CallRateGate,
    client_is_local,
    configure_call_rate as configure_call_rate,
    model_is_local,
)
from recall.provider_metadata import ProviderMetadata

#: A version label, not a hash of the prompt text, so it is bumped by hand whenever
#: `recall.evidence.SYSTEM_PROMPT` changes. v2 (2026-09-29): the prompt now says "JSON",
#: which OpenAI requires for ``response_format: json_object``.
ANSWER_PROMPT_DIGEST = hashlib.sha256(b"recall-answer-provider-v2").hexdigest()

#: Ceiling on answer calls per minute, PER PROCESS, read from
#: `RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN`. Not per tenant: it guards one API key's spend,
#: which belongs to the deployment, and `recall_mcp.limits.RateLimiter` is tenant keyed and absent
#: on stdio. Restored 2026-11-19 (issue 1405): its reader was deleted by 410cfd81b (#585) while
#: `.env.example` went on calling it the only bound on paid calls.
DEFAULT_ANSWER_CALLS_PER_MIN = 30.0

class AnswerRateLimited(RuntimeError, RecallError):
    """The process-wide ceiling on answer calls was reached.

    `recall.reasoning.reason` catches it like any provider failure and abstains with a sanitized
    `ProviderFailure` naming this class, so the name has to read as a diagnosis on its own.
    """


_ANSWER_RATE_GATE = CallRateGate(
    "RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN", "answer provider", AnswerRateLimited
)


class OllamaAnswerProvider:
    """Call Ollama's native chat endpoint and return raw answer JSON."""

    provider_id = "recall.reasoning.answer.ollama"

    def __init__(
        self,
        client: Any,
        *,
        model_id: str,
        revision: str = "unpinned",
        max_tokens: int = 512,
        context_tokens: int = 4096,
        thinking: bool = False,
        reasoning_effort: str | None = "none",
        cost_per_1k_tokens: float | None = 0.0,
    ) -> None:
        if not model_id.strip():
            raise ValueError("answer model id must be non-empty")
        if max_tokens < 1 or max_tokens > 4096:
            raise ValueError("answer max tokens must be between 1 and 4096")
        if context_tokens < 512 or context_tokens > 32768:
            raise ValueError("answer context tokens must be between 512 and 32768")
        if context_tokens <= max_tokens and not isinstance(client, _OpenRouterClient):
            # Ollama's num_ctx holds the prompt and the output together, so a window no larger
            # than max_tokens leaves no room for the evidence at all. The OpenRouter client never
            # sends a context window, so the setting is ignored there and not checked.
            raise ValueError("answer context tokens must exceed answer max tokens")
        self.client = client
        self.model_id = model_id
        self.revision = revision
        self.max_tokens = max_tokens
        self.context_tokens = context_tokens
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.cost_per_1k_tokens = cost_per_1k_tokens
        initial_metadata = ProviderMetadata(
            provider_id=self.provider_id,
            model_id=model_id,
            model_revision=revision,
            prompt_digest=ANSWER_PROMPT_DIGEST,
        )
        self._last_metadata = initial_metadata
        self._metadata_local = threading.local()
        self._metadata_local.value = initial_metadata

    @property
    def is_local(self) -> bool:
        return model_is_local(self.client, self.model_id)

    def __call__(self, system: str, user: str) -> str:
        # Debited before the call, so a refusal costs nothing and is not recorded as latency.
        try:
            _ANSWER_RATE_GATE.take()
        except AnswerRateLimited:
            # Recorded as a call with no usage, so the abstention it becomes does not report the
            # previous call's tokens and cost as its own (CCA NUM-002).
            self._record_metadata(None, time.perf_counter())
            raise
        started = time.perf_counter()
        response: object | None = None
        try:
            if isinstance(self.client, _NativeOllamaClient):
                from recall.evidence import DATED_PREMISE_SYSTEM_PROMPT

                response = self.client.chat(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=self.max_tokens,
                    context_tokens=self.context_tokens,
                    thinking=self.thinking,
                    # The schema follows the profile: the premise system prompt is a library
                    # constant, so identity says which envelope the reader was asked for.
                    premise=system is DATED_PREMISE_SYSTEM_PROMPT,
                )
            elif isinstance(self.client, _OpenRouterClient):
                response = self.client.chat(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                )
            else:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    extra_body={"think": self.thinking},
                )
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise ValueError("answer provider returned no choices")
            content = getattr(getattr(choices[0], "message", None), "content", None)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("answer provider returned empty content")
            return content
        finally:
            self._record_metadata(response, started)

    def _record_metadata(self, response: object | None, started: float) -> None:
        usage = getattr(response, "usage", None) if response is not None else None
        prompt = _usage_int(usage, "prompt_tokens")
        completion = _usage_int(usage, "completion_tokens")
        total = _usage_int(usage, "total_tokens")
        if (
            (total is None or total == 0)
            and prompt is not None
            and completion is not None
            and prompt + completion > 0
        ):
            total = prompt + completion
        monetary_cost = None
        if self.cost_per_1k_tokens is not None and total is not None:
            monetary_cost = round(total * self.cost_per_1k_tokens / 1000.0, 8)
        metadata = ProviderMetadata(
            provider_id=self.provider_id,
            model_id=self.model_id,
            model_revision=self.revision,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
            monetary_cost_usd=monetary_cost,
            prompt_digest=ANSWER_PROMPT_DIGEST,
        )
        self._last_metadata = metadata
        self._metadata_local.value = metadata

    def provider_metadata(self) -> ProviderMetadata:
        return getattr(self._metadata_local, "value", self._last_metadata)


class OpenRouterAnswerProvider(OllamaAnswerProvider):
    """Call an OpenAI-compatible OpenRouter endpoint and return raw answer JSON."""

    provider_id = "recall.reasoning.answer.openrouter"


def resolve_answer_profile(env: Mapping[str, str] | None = None) -> AnswerProfile:
    """The answer prompt profile, from ``RECALL_REASONING_ANSWER_PROFILE``; unset means ``dated``.

    ``dated`` became the default on 2026-09-29 after two pre-registered measurements (LongMemEval-S
    with one reader, +0.108; LoCoMo with a second, +0.185). ``plain`` remains as the opt-out.

    Resolved once at each front door (the MCP server's startup and the CLI) beside the provider,
    and refused there when unknown, so a typo stops the process with the variable named instead of
    silently answering with the default prompt.
    """
    from recall.evidence import ANSWER_PROFILES

    source = env if env is not None else os.environ
    profile = source.get("RECALL_REASONING_ANSWER_PROFILE", "dated").strip().lower() or "dated"
    for known in ANSWER_PROFILES:
        if profile == known:
            return known
    raise ValueError(
        f"RECALL_REASONING_ANSWER_PROFILE must be one of {', '.join(ANSWER_PROFILES)}"
    )


def _resolve_endpoint(source: Mapping[str, str], provider: str) -> tuple[str, str, float]:
    """The API key, base URL and timeout, resolved together.

    The legacy key is sent only to the server its own base URL names, when one is set.
    """
    api_key = ""
    if provider != "ollama":
        api_key = source.get("RECALL_REASONING_ANSWER_API_KEY", "").strip()
    if not api_key and provider == "openrouter":
        api_key = source.get("OPENROUTER_API_KEY", "").strip()
    legacy_url = legacy_timeout = ""
    if not api_key and provider != "ollama":
        api_key = source.get("RECALL_REASONING_API_KEY", "").strip()
        if api_key:
            legacy_url = source.get("RECALL_REASONING_BASE_URL", "").strip()
        if api_key and provider == "openai":
            legacy_timeout = source.get("RECALL_REASONING_TIMEOUT", "").strip()

    url_name = "RECALL_REASONING_ANSWER_BASE_URL"
    base_url = "http://127.0.0.1:11434/v1" if provider == "ollama" else OPENROUTER_BASE_URL
    if url_name in source:
        base_url = source[url_name].strip()
    elif legacy_url and provider == "openai":
        url_name, base_url = "RECALL_REASONING_BASE_URL", legacy_url
    server = _server(url_name, base_url)
    if url_name == "RECALL_REASONING_BASE_URL" and server[0] == "http":
        if not _is_this_machine(server[1]):
            raise ValueError(f"{url_name} must use https, because the API key is sent to it")
    if legacy_url and server != _server("RECALL_REASONING_BASE_URL", legacy_url):
        raise ValueError(
            "RECALL_REASONING_API_KEY belongs to the server in RECALL_REASONING_BASE_URL and is "
            "not sent to another one; set RECALL_REASONING_ANSWER_API_KEY for this endpoint"
        )

    timeout_name = "RECALL_REASONING_ANSWER_TIMEOUT"
    raw_timeout = source.get(timeout_name, "60")
    if timeout_name not in source and legacy_timeout:
        timeout_name, raw_timeout = "RECALL_REASONING_TIMEOUT", legacy_timeout
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise ValueError(f"{timeout_name} must be finite and positive") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{timeout_name} must be finite and positive")
    return api_key, base_url, timeout


def _server(name: str, url: str) -> tuple[str, str | None, int]:
    """The scheme, host and port of ``url``, refused under ``name`` when it is not absolute."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be an absolute http(s) URL")
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


def _is_this_machine(host: str | None) -> bool:
    try:
        return ip_address(host or "").is_loopback
    except ValueError:
        return host == "localhost"


def resolve_answer_provider(
    env: Mapping[str, str] | None = None,
) -> OllamaAnswerProvider | OpenRouterAnswerProvider | None:
    """Resolve the explicitly enabled answer provider, otherwise return ``None``."""

    source = env if env is not None else os.environ
    enabled = source.get("RECALL_REASONING_ANSWER_ENABLED", "0").strip().lower()
    if enabled in {"", "0", "false", "no", "off"}:
        return None
    if enabled not in {"1", "true", "yes", "on"}:
        raise ValueError("RECALL_REASONING_ANSWER_ENABLED must be an explicit boolean")
    provider = source.get("RECALL_REASONING_ANSWER_PROVIDER", "ollama").strip().lower()
    if provider not in {"ollama", "openrouter", "openai"}:
        raise ValueError(
            "RECALL_REASONING_ANSWER_PROVIDER must be 'ollama', 'openrouter', or 'openai'"
        )
    model = source.get("RECALL_REASONING_ANSWER_MODEL", "").strip()
    if not model:
        raise ValueError(
            "RECALL_REASONING_ANSWER_MODEL is required when the answer provider is enabled"
        )
    api_key, base_url, timeout = _resolve_endpoint(source, provider)
    try:
        max_tokens = int(source.get("RECALL_REASONING_ANSWER_MAX_TOKENS", "512"))
    except ValueError:
        raise ValueError("RECALL_REASONING_ANSWER_MAX_TOKENS must be an integer") from None
    try:
        context_tokens = int(source.get("RECALL_REASONING_ANSWER_CONTEXT_TOKENS", "4096"))
    except ValueError:
        raise ValueError(
            "RECALL_REASONING_ANSWER_CONTEXT_TOKENS must be an integer"
        ) from None
    cost_raw = source.get("RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS", "").strip()
    cost_per_1k_tokens: float | None = None
    if cost_raw:
        try:
            cost_per_1k_tokens = float(cost_raw)
        except ValueError:
            raise ValueError(
                "RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS must be a finite non-negative number"
            ) from None
        if not math.isfinite(cost_per_1k_tokens) or cost_per_1k_tokens < 0:
            raise ValueError(
                "RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS must be a finite non-negative number"
            )
    revision = source.get("RECALL_REASONING_ANSWER_REVISION", "unpinned")
    reasoning_effort: str | None = None
    if provider == "openrouter":
        reasoning_effort = source.get("RECALL_REASONING_ANSWER_REASONING_EFFORT", "none").strip().lower()
        if reasoning_effort not in {"none", "minimal", "low", "medium", "high"}:
            raise ValueError(
                "RECALL_REASONING_ANSWER_REASONING_EFFORT must be none, minimal, low, medium, or high"
            )
    configure_call_rate(
        _ANSWER_RATE_GATE,
        source.get("RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN", ""),
        DEFAULT_ANSWER_CALLS_PER_MIN,
    )
    client: Any
    if provider == "ollama":
        client = _NativeOllamaClient(base_url, timeout=timeout)
        return OllamaAnswerProvider(
            client,
            model_id=model,
            revision=revision,
            max_tokens=max_tokens,
            context_tokens=context_tokens,
            thinking=source.get("RECALL_REASONING_ANSWER_THINKING", "0").lower()
            in {"1", "true", "yes", "on"},
        )
    if not api_key:
        raise ValueError(
            "RECALL_REASONING_ANSWER_API_KEY or OPENROUTER_API_KEY is required for OpenRouter"
        )
    client = _OpenRouterClient(base_url, api_key=api_key, timeout=timeout)
    return OpenRouterAnswerProvider(
        client,
        model_id=model,
        revision=revision,
        max_tokens=max_tokens,
        context_tokens=context_tokens,
        cost_per_1k_tokens=cost_per_1k_tokens,
        reasoning_effort=reasoning_effort if provider == "openrouter" else None,
    )


def _usage_int(usage: object | None, name: str) -> int | None:
    value = getattr(usage, name, None) if usage is not None else None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer() and value >= 0:
        return int(value)
    return None


class _NativeOllamaClient:
    """Small stdlib client for Ollama's native API.

    The native API is used because it exposes Qwen's ``think`` switch directly.
    This keeps answer generation bounded by ``num_predict`` instead of spending
    the whole output budget on hidden reasoning tokens.
    """

    def __init__(self, base_url: str, *, timeout: float) -> None:
        parsed = urlparse(base_url.rstrip("/"))
        path = parsed.path.removesuffix("/v1")
        self.endpoint = parsed._replace(path=f"{path}/api/chat").geturl()
        self.timeout = timeout

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        context_tokens: int,
        thinking: bool,
        premise: bool = False,
    ) -> object:
        properties: dict[str, object] = {
            "answer": {"type": ["string", "null"]},
            "citations": {"type": "array", "items": {"type": "string"}},
            "insufficient_evidence": {"type": "boolean"},
        }
        required = ["answer", "citations", "insufficient_evidence"]
        if premise:
            # The ``dated-premise`` envelope (`recall.evidence.parse_premise_answer_envelope`).
            properties["premise_correction"] = {"type": ["string", "null"]}
            required.append("premise_correction")
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": thinking,
            "format": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "options": {
                "temperature": 0,
                "num_predict": max_tokens,
                "num_ctx": context_tokens,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with (
            DIRECT_OPENER.open(req, timeout=self.timeout)
            if client_is_local(self)
            else request.urlopen(req, timeout=self.timeout)
        ) as response:
            raw = json.loads(response.read().decode("utf-8"))
        message = raw.get("message") or {}
        usage = SimpleNamespace(
            prompt_tokens=raw.get("prompt_eval_count"),
            completion_tokens=raw.get("eval_count"),
            total_tokens=(raw.get("prompt_eval_count") or 0)
            + (raw.get("eval_count") or 0),
        )
        choice = SimpleNamespace(
            message=SimpleNamespace(content=message.get("content")),
        )
        return SimpleNamespace(choices=[choice], usage=usage)


class _OpenRouterClient:
    """Small stdlib client for OpenRouter's OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str, *, api_key: str, timeout: float) -> None:
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.api_key = api_key
        self.timeout = timeout

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        reasoning_effort: str | None,
    ) -> object:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        opener = DIRECT_OPENER if client_is_local(self) else NO_REDIRECT_OPENER
        with opener.open(req, timeout=self.timeout) as response:
            raw = json.loads(response.read().decode("utf-8"))
        choices = raw.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        usage = raw.get("usage") or {}
        usage_object = SimpleNamespace(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )
        choice = SimpleNamespace(message=SimpleNamespace(content=message.get("content")))
        return SimpleNamespace(choices=[choice], usage=usage_object)


__all__ = [
    "AnswerRateLimited",
    "NO_REDIRECT_OPENER",
    "OPENROUTER_BASE_URL",
    "OllamaAnswerProvider",
    "OpenRouterAnswerProvider",
    "resolve_answer_profile",
    "resolve_answer_provider",
]
