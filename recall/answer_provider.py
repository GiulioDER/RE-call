"""Optional local answer provider for the reasoning evidence boundary."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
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

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

#: Disables the ceiling. A word, not a number: `0` reads as both "no limit" and "nothing
#: allowed", and in a spend control that ambiguity is how a cap gets removed by mistake.
ANSWER_RATE_OFF = "off"


class AnswerRateLimited(RuntimeError, RecallError):
    """The process-wide ceiling on answer calls was reached.

    `recall.reasoning.reason` catches it like any provider failure and abstains with a sanitized
    `ProviderFailure` naming this class, so the name has to read as a diagnosis on its own.
    """


class CallRateGate:
    """A per-minute ceiling on paid calls, as a sliding window shared by every provider of its
    kind that this process resolves (`_ANSWER_RATE_GATE`, and the reasoning expansion gate in
    `recall.reasoning_expansion`).

    Module level on purpose: a window on the provider instance would be emptied by every new
    provider, and the MCP server and the proof provider each resolve their own.

    A window, not a token bucket: a bucket that starts full and also refills admits close to
    twice the ceiling in the first minute, or in any minute after an idle one, and the documented
    bound is "N calls per minute" (CCA NUM-001, run 20261119T182325Z).
    """

    def __init__(self, variable: str, label: str, error: type[RuntimeError]) -> None:
        #: The variable that sets it, named in every refusal and parse error.
        self.variable = variable
        self._label = label
        self._error = error
        self._lock = threading.Lock()
        self._rate: float | None = None
        self._configured = False
        self._ceiling = 0.0
        self._calls = 0
        self._window = 0.0
        self._admitted: deque[float] = deque()
        self._latest = 0.0

    def configure(self, calls_per_min: float | None, *, fixed: bool = False) -> None:
        """Set the ceiling (`None` for none), emptying the window only on a real change.

        The compare and set is under the lock because tool bodies run on threads: two concurrent
        resolves that both saw the old value would each empty the window.
        """
        rate = None if calls_per_min is None else calls_per_min / 60.0
        with self._lock:
            if fixed and self._configured and rate != self._rate:
                raise ValueError(f"{self.variable} must use one rate per process")
            self._configured = True
            if rate == self._rate:
                return
            self._rate = rate
            self._admitted.clear()
            self._latest = time.monotonic()
            if calls_per_min is None:
                return
            self._ceiling = calls_per_min
            # At least one whole call, or a ceiling under 1/min (0.5 is one call every two
            # minutes) would refuse everything: under 1/min the window widens instead.
            if calls_per_min >= 1.0:
                # A fractional ceiling rounds down, so no 60 s span ever holds more than it.
                self._calls = math.floor(calls_per_min)
                self._window = 60.0
            else:
                self._calls = 1
                self._window = 60.0 / calls_per_min

    def has_room(self, calls: int) -> bool:
        """Whether `calls` more would be admitted now, debiting nothing; `take` still decides."""
        with self._lock:
            if self._rate is None:
                return True
            now = max(time.monotonic(), self._latest)
            live = sum(1 for admitted in self._admitted if admitted > now - self._window)
            return live + calls <= self._calls

    def take(self) -> None:
        """Debit one call, or raise the gate's error naming the wait."""
        with self._lock:
            if self._rate is None:
                return
            # Never behind the latest reading, so a clock that steps back cannot make an
            # admitted call look older than it is and free its slot early.
            now = max(time.monotonic(), self._latest)
            self._latest = now
            while self._admitted and self._admitted[0] <= now - self._window:
                self._admitted.popleft()
            if len(self._admitted) < self._calls:
                self._admitted.append(now)
                return
            wait = self._admitted[0] + self._window - now
            # The configured value, read under the lock: the window's capacity rounds a ceiling
            # under 1/min up to one call, and a concurrent configure could change it (CCA NUM-003).
            ceiling = self._ceiling
        raise self._error(
            f"{self._label} ceiling of {ceiling:g} calls/min reached; retry in "
            f"{wait:.1f}s, or raise {self.variable} "
            f"(or set it to '{ANSWER_RATE_OFF}' to remove the ceiling)"
        )


_ANSWER_RATE_GATE = CallRateGate(
    "RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN", "answer provider", AnswerRateLimited
)


def configure_call_rate(gate: CallRateGate, raw: str, default: float, *, fixed: bool = False) -> None:
    """Set `gate` from its variable's raw value: empty is `default`, `off` removes it."""
    value = raw.strip().lower()
    if value == ANSWER_RATE_OFF:
        gate.configure(None, fixed=fixed)
        return
    if not value:
        gate.configure(default, fixed=fixed)
        return
    try:
        limit = float(value)
    except ValueError:
        raise ValueError(f"{gate.variable} must be a number or '{ANSWER_RATE_OFF}'") from None
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(
            f"{gate.variable} must be finite and positive, or "
            f"'{ANSWER_RATE_OFF}' to remove the ceiling"
        )
    gate.configure(limit, fixed=fixed)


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
    default_base_url = (
        "http://127.0.0.1:11434/v1" if provider == "ollama" else OPENROUTER_BASE_URL
    )
    base_url = source.get("RECALL_REASONING_ANSWER_BASE_URL", default_base_url).strip()
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("RECALL_REASONING_ANSWER_BASE_URL must be an absolute http(s) URL")
    try:
        timeout = float(source.get("RECALL_REASONING_ANSWER_TIMEOUT", "60"))
    except ValueError:
        raise ValueError("RECALL_REASONING_ANSWER_TIMEOUT must be finite and positive") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("RECALL_REASONING_ANSWER_TIMEOUT must be finite and positive")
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
    api_key = source.get("RECALL_REASONING_ANSWER_API_KEY", "").strip()
    if not api_key and provider == "openrouter":
        api_key = source.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        api_key = source.get("RECALL_REASONING_API_KEY", "").strip()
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
        with request.urlopen(req, timeout=self.timeout) as response:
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


class _NoRedirect(request.HTTPRedirectHandler):
    """Refuse every redirect, so the 30x surfaces as an ``HTTPError``.

    The default handler follows a POST 301/302/303 as a GET and copies every header but
    Content-Length and Content-Type, the bearer key included, to whatever host and scheme the
    Location names. A chat completion has no legitimate redirect to follow.
    """

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


NO_REDIRECT_OPENER = request.build_opener(_NoRedirect)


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
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with NO_REDIRECT_OPENER.open(req, timeout=self.timeout) as response:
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
