"""Transport policy and call limits shared by hosted model clients."""
from __future__ import annotations

import math
import os
import re
import ssl
import threading
import time
import weakref
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from ipaddress import ip_address, ip_network
from types import SimpleNamespace
from typing import Any, Literal
from urllib import request
from urllib.parse import urlparse


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

#: The value of an API key variable for a server that needs none. `recall setup` writes it.
LOCAL_API_KEY = "unused-local-key"

#: The private and link-local ranges, and the shared range Tailscale assigns addresses from.
_LOCAL_NETWORKS = tuple(
    ip_network(block)
    for block in (
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10",
        "fc00::/7", "fe80::/10",
    )
)
#: One label that is not a number (a resolver reads `0x08080808` as an address), or a local suffix.
_LOCAL_NAME = re.compile(
    r"(?!0x)(?=.*[a-z])[a-z0-9_-]+|[a-z0-9._-]+\.(local|lan|home\.arpa|ts\.net)"
    r"|host\.docker\.internal"
)

#: Disables the ceiling. A word, not a number: `0` reads as both "no limit" and "nothing
#: allowed", and in a spend control that ambiguity is how a cap gets removed by mistake.
ANSWER_RATE_OFF = "off"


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


def parse_call_rate(variable: str, raw: str, default: float) -> float | None:
    """Parse a rate without configuring a gate. Empty uses the default and `off` removes it."""
    value = raw.strip().lower()
    if value == ANSWER_RATE_OFF:
        return None
    if not value:
        return default
    try:
        limit = float(value)
    except ValueError:
        raise ValueError(f"{variable} must be a number or '{ANSWER_RATE_OFF}'") from None
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(
            f"{variable} must be finite and positive, or "
            f"'{ANSWER_RATE_OFF}' to remove the ceiling"
        )
    return limit


def configure_call_rate(gate: CallRateGate, raw: str, default: float, *, fixed: bool = False) -> None:
    """Set `gate` from its variable's raw value."""
    gate.configure(parse_call_rate(gate.variable, raw, default), fixed=fixed)


def host_is_local(host: str | None) -> bool:
    """Whether a host is this machine: ``localhost`` or a loopback IP address."""
    try:
        return host == "localhost" or ip_address(host or "").is_loopback
    except ValueError:
        return False


def _client_url(client: object) -> str:
    return str(getattr(client, "endpoint", None) or getattr(client, "base_url", None) or "")


def client_is_local(client: object) -> bool:
    """Whether a model client's address is this host. An address it does not expose is not."""
    return host_is_local(urlparse(_client_url(client)).hostname)


def client_is_direct(client: object) -> bool:
    """Whether a model client skips the environment's proxy: it is on this host, or it uses plain
    http, which a proxy can read."""
    return client_is_local(client) or urlparse(_client_url(client)).scheme == "http"


def _sdk_ca_verification() -> ssl.SSLContext | Literal[True]:
    if cafile := os.environ.get("SSL_CERT_FILE"):
        return ssl.create_default_context(cafile=cafile)
    if capath := os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context(capath=capath)
    return True


def direct_http_client(openai: Any, base_url: str, *, preserve_sdk_ca: bool = False) -> Any:
    """Use a proxy-free, redirect-refusing transport for direct clients, else use the SDK's own.

    Owned HTTPS transports keep the SDK's CA policy while proxy discovery is disabled.
    """
    if not client_is_direct(SimpleNamespace(base_url=base_url)):
        return None
    verify = (
        _sdk_ca_verification()
        if preserve_sdk_ca and urlparse(base_url).scheme == "https"
        else ssl.create_default_context()
    )
    return openai.DefaultHttpxClient(trust_env=False, follow_redirects=False, verify=verify)


@contextmanager
def owned_openai_transport(owner: object, openai: Any, base_url: str) -> Iterator[Any]:
    """Close a direct transport on construction failure or when its owner is collected."""
    http_client = direct_http_client(openai, base_url, preserve_sdk_ca=True)
    if http_client is None:
        yield None
        return
    cleanup = weakref.finalize(owner, http_client.close)
    try:
        yield http_client
    except BaseException as error:
        try:
            cleanup()
        except Exception:  # BROAD-CATCH: cleanup-only
            error.add_note("Closing the direct OpenAI transport failed.")
        raise


def model_is_local(client: object, model_id: str) -> bool:
    """Whether a model runs on this host: a local client, and not a name Ollama runs on its cloud.

    The Ollama daemon on this host forwards a cloud model to Ollama's servers. The name rule is
    `parseSourceSuffix` in Ollama's `internal/modelref/modelref.go`: the text after the last colon
    is `cloud`, or ends in `-cloud` and holds no slash, whatever its case.
    """
    _, colon, suffix = model_id.rpartition(":")
    tag = suffix.strip().lower()
    cloud = colon == ":" and (tag == "cloud" or (tag.endswith("-cloud") and "/" not in tag))
    return client_is_local(client) and not cloud


def check_key_transport(name: str, url: str, *, api_key: str) -> None:
    """Refuse, under ``name``, a ``url`` that is not absolute http(s), or whose plain http would
    expose ``api_key`` or the request.

    Plain http is for this machine, and for a server on the local network that needs no key.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        raise ValueError(f"{name} must be an absolute http(s) URL") from None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be an absolute http(s) URL")
    host = parsed.hostname or ""
    if parsed.scheme == "https" or host_is_local(host):
        return
    if api_key != LOCAL_API_KEY:
        raise ValueError(
            f"{name} must use https, because the API key is sent to it; for a server on the local "
            f"network that needs no key, set the key to {LOCAL_API_KEY}"
        )
    try:
        address = ip_address(host)
    except ValueError:
        local = _LOCAL_NAME.fullmatch(host) is not None
    else:
        local = any(address in network for network in _LOCAL_NETWORKS)
    if not local:
        raise ValueError(
            f"{name} must use https, because its host is not recognized as this machine or a "
            "server on the local network; for this machine, use localhost"
        )


class _NoRedirect(request.HTTPRedirectHandler):
    """Refuse every redirect, so the 30x surfaces as an ``HTTPError``.

    The default handler follows a POST 301/302/303 as a GET and copies every header but
    Content-Length and Content-Type, the bearer key included, to whatever host and scheme the
    Location names. A chat completion has no legitimate redirect to follow.
    """

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


NO_REDIRECT_OPENER = request.build_opener(_NoRedirect)

#: For a client that `client_is_direct`: the environment's proxy variables do not apply to it.
DIRECT_OPENER = request.build_opener(request.ProxyHandler({}), _NoRedirect)
