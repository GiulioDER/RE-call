"""The model engine is one implementation of the existing port, held to the same ladder.

`_engine.py` defined extraction as a PORT: the whole contract is `run(prompt) -> str`, and
whatever comes back goes through `_normalize.normalize_extraction`. So a model engine is a new
entry in `_ENGINES`, not a new architecture, and it cannot skip a rung the rules engine clears.

Properties, one test each:

1. The engine returns the model's text unchanged; interpreting it is the ladder's job.
2. It calls the model at temperature 0.
3. It sends the prompt's rendered `system` and `user` strings, which is what the prompt object
   actually carries (it has no `messages` field).
4. Naming an unknown engine is refused, never downgraded to rules, because silently running a
   different engine makes the audit record wrong about how a claim was produced.
5. The openai engine is selectable by name.
6. Importing the package does NOT import `openai`: the extra is pulled only when chosen.
7. A model answer still faces the ladder, so a non-verbatim quote is refused.
"""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from recall.truth_extraction._engine import (
    _ENGINES,
    DeterministicExtractionEngine,
    resolve_extraction_engine,
)
from recall.truth_extraction._normalize import normalize_extraction
from tests.conftest import requires_openai
from recall.truth_extraction._openai_engine import (
    DEFAULT_EXTRACTION_MODEL,
    UNPARSED_ENDPOINT,
    _host_of,
    _text_of,
)
from recall.truth_extraction._prompt import build_extraction_prompt


class _FakeChat:
    """Records the call so the test can assert on what the model was actually asked."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        self.calls.append({"messages": messages, **kwargs})
        return self.reply


def _engine(reply: str = '{"claims": []}'):
    from recall.truth_extraction._openai_engine import OpenAIExtractionEngine

    chat = _FakeChat(reply)
    return OpenAIExtractionEngine(client=chat, model_id="m", revision="r"), chat


def _prompt(body: str = "body"):
    return build_extraction_prompt(file="a.md", human_body=body, corpus_names=("a.md",))


def test_the_engine_returns_the_model_text_unchanged():
    engine, _ = _engine('{"claims": []}')
    assert engine.run(_prompt()) == '{"claims": []}'


def test_the_engine_calls_the_model_at_temperature_zero():
    engine, chat = _engine()
    engine.run(_prompt())
    assert chat.calls[0]["temperature"] == 0


def test_the_engine_sends_the_rendered_system_and_user_prompts():
    engine, chat = _engine()
    prompt = _prompt()
    engine.run(prompt)
    messages = chat.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == prompt.system
    assert messages[1]["content"] == prompt.user


def test_an_unknown_engine_name_is_refused_rather_than_downgraded():
    with pytest.raises(ValueError, match="not a known engine"):
        resolve_extraction_engine(
            {"RECALL_TRUTH_EXTRACTION": "1", "RECALL_TRUTH_EXTRACTION_ENGINE": "gpt9"}
        )


def test_the_openai_engine_is_selectable_by_name():
    assert "openai" in _ENGINES


def test_importing_the_package_does_not_import_openai():
    """The extra is optional. Naming the engine pulls it; importing the package must not.

    Run in a subprocess because `openai` may already be in this process's modules: it is a
    dependency of the `bench` extra, so an in-process check would pass for the wrong reason.
    """
    code = (
        "import sys, recall.truth_extraction as t;"
        "t.resolve_extraction_engine({'RECALL_TRUTH_EXTRACTION': '1'});"
        "print('openai' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", "importing recall.truth_extraction pulled in openai"


@requires_openai
def test_the_resolved_env_reaches_the_engine_rather_than_os_environ(monkeypatch):
    """`resolve_extraction_engine` takes an explicit mapping; the engine must honour IT.

    A nullary factory could only read `os.environ`, so a caller passing a complete env was
    refused for a key it had supplied, and when the ambient environment did name a model the
    engine answered for THAT model and recorded its name in the cache key and audit record.
    """
    monkeypatch.setenv("RECALL_EXTRACTION_API_KEY", "sk-ambient")
    monkeypatch.setenv("RECALL_EXTRACTION_MODEL", "ambient/model")
    engine = resolve_extraction_engine(
        {
            "RECALL_TRUTH_EXTRACTION": "1",
            "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
            "RECALL_EXTRACTION_API_KEY": "sk-caller",
            "RECALL_EXTRACTION_MODEL": "caller/model",
        }
    )
    assert engine is not None
    assert engine.model_id == "caller/model", "the ambient environment overrode the caller"


@requires_openai
def test_the_endpoint_is_part_of_the_engine_identity():
    """Two endpoints advertising one model name must not share a cache key.

    `extraction_cache_key` hashes engine_id, model_id and revision. Without the host in one of
    them, a local server named the same model as the hosted default collides, and the cache
    serves one endpoint's answers for the other.
    """
    from recall.truth_extraction._cache import extraction_cache_key

    common = {
        "RECALL_TRUTH_EXTRACTION": "1",
        "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
        "RECALL_EXTRACTION_API_KEY": "k",
        "RECALL_EXTRACTION_MODEL": "same/model",
    }
    hosted = resolve_extraction_engine(common | {"RECALL_EXTRACTION_BASE_URL": "https://a.example/v1"})
    local = resolve_extraction_engine(common | {"RECALL_EXTRACTION_BASE_URL": "http://localhost:8000/v1"})
    assert hosted is not None and local is not None
    assert hosted.engine_id != local.engine_id
    prompt = _prompt()
    assert extraction_cache_key(engine=hosted, prompt=prompt) != extraction_cache_key(
        engine=local, prompt=prompt
    )


@requires_openai
def test_a_variable_set_to_empty_falls_back_to_the_default():
    """`export RECALL_EXTRACTION_MODEL=` must behave like unset, not record model_id=''."""
    engine = resolve_extraction_engine(
        {
            "RECALL_TRUTH_EXTRACTION": "1",
            "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
            "RECALL_EXTRACTION_API_KEY": "k",
            "RECALL_EXTRACTION_MODEL": "",
            "RECALL_EXTRACTION_BASE_URL": "",
        }
    )
    assert engine is not None
    assert engine.model_id == DEFAULT_EXTRACTION_MODEL


@pytest.mark.parametrize(
    "reply",
    [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=None),
        SimpleNamespace(),
        SimpleNamespace(choices=[SimpleNamespace(message=None)]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=[{"a": 1}]))]),
    ],
    ids=["no-choices", "null-choices", "no-choices-attr", "no-message", "null-content", "blocks"],
)
def test_a_degenerate_response_becomes_an_empty_answer_not_a_crash(reply):
    """OpenRouter returns HTTP 200 with an error body and NO choices when an upstream fails.

    `reply.choices[0]` would be an unguarded IndexError on a live path, and that exception
    escapes `extract_file_claims` and discards the whole corpus run.

    Calls the PRODUCTION `_text_of`. An earlier version of this test re-implemented the guard
    in its own fake client, which meant deleting the real guard left the suite green: a guard
    that cannot fail. Import the thing under test, never a copy of it.
    """
    assert _text_of(reply) == ""


def test_the_happy_path_still_returns_the_model_text():
    """The degenerate cases above must not be passing because `_text_of` always returns ""."""
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])
    assert _text_of(reply) == "hello"


@requires_openai
def test_the_client_is_built_with_an_explicit_timeout_and_no_sdk_retries(monkeypatch):
    """The SDK default is a 600s read timeout with 2 retries; ours must replace both.

    Nothing pinned this before, so the timeout and `max_retries=0` could be deleted silently.
    """
    import openai

    seen: dict = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **k: None))

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    resolve_extraction_engine(
        {
            "RECALL_TRUTH_EXTRACTION": "1",
            "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
            "RECALL_EXTRACTION_API_KEY": "k",
            "RECALL_EXTRACTION_TIMEOUT": "12.5",
        }
    )
    assert seen["timeout"] == 12.5
    assert seen["max_retries"] == 0, "the SDK's own retries would multiply with ours"


@requires_openai
def test_the_engine_paces_to_a_providers_retry_after(monkeypatch):
    """`max_retries=0` switched the SDK's retries off, and the SDK is what honoured
    `Retry-After`. `retry_with_backoff` picked that up in #305, so this engine inherits it, but
    NOTHING pinned that it still reaches it.

    That asymmetry is the hazard. `max_retries=0` IS pinned by the test above, so deleting the
    `retry_with_backoff` wrapper as redundant would leave that assertion green while the engine
    lost both its retries and its pacing. Against a per-minute rate limit the unpaced schedule
    spends every attempt inside 1.5s, turning a recoverable 429 into a failed corpus ingest.

    The real `retry_with_backoff` runs; only its `sleep` is redirected, so the arithmetic under
    test is the shipped one rather than a copy of it.
    """
    import openai

    import recall.embeddings as embeddings

    slept: list[float] = []
    real_retry = embeddings.retry_with_backoff

    def _capturing(fn, **kwargs):
        return real_retry(fn, **{**kwargs, "sleep": slept.append})

    monkeypatch.setattr(embeddings, "retry_with_backoff", _capturing)

    class _RateLimited(Exception):
        status_code = 429

        def __init__(self) -> None:
            super().__init__("429 rate limit")
            self.response = SimpleNamespace(headers={"retry-after": "30"})

    def _create(**kwargs):
        raise _RateLimited()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    engine = resolve_extraction_engine(
        {
            "RECALL_TRUTH_EXTRACTION": "1",
            "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
            "RECALL_EXTRACTION_API_KEY": "k",
        }
    )
    assert engine is not None
    with pytest.raises(Exception, match="rate limit"):
        engine.run(_prompt())

    assert slept, "the engine did not retry at all, so it never reached the pacing layer"
    assert min(slept) >= 30, (
        f"waited {min(slept)}s against a Retry-After of 30s. Ignoring the header is what "
        "spends all three attempts inside a single rate-limit window."
    )


@requires_openai
def test_a_transient_failure_is_retried_and_a_permanent_one_is_not(monkeypatch):
    import openai

    calls = {"n": 0}

    def _make(fail_with):
        def _create(**kwargs):
            calls["n"] += 1
            raise fail_with

        class _FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

        return _FakeOpenAI

    env = {
        "RECALL_TRUTH_EXTRACTION": "1",
        "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
        "RECALL_EXTRACTION_API_KEY": "k",
    }
    # NOT `monkeypatch.setattr("time.sleep", ...)`. `retry_with_backoff` captured
    # `sleep=time.sleep` as a keyword DEFAULT at definition time, so rebinding the module
    # attribute does nothing and this test really slept for about a second. Patching the jitter
    # draw works because it is resolved at call time, and it makes every backoff zero length.
    monkeypatch.setattr("recall.embedding_core.random.uniform", lambda _a, _b: 0.0)

    monkeypatch.setattr(openai, "OpenAI", _make(TimeoutError("timed out")))
    engine = resolve_extraction_engine(env)
    with pytest.raises(TimeoutError):
        engine.run(_prompt())
    assert calls["n"] == 3, "a transient failure must be retried"

    calls["n"] = 0
    monkeypatch.setattr(openai, "OpenAI", _make(PermissionError("401 unauthorized")))
    engine = resolve_extraction_engine(env)
    with pytest.raises(PermissionError):
        engine.run(_prompt())
    assert calls["n"] == 1, "a permanent failure must fail fast"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://openrouter.ai/api/v1", "openrouter.ai"),
        ("http://localhost:8000/v1", "localhost:8000"),
        ("http://localhost:1234/v1", "localhost:1234"),
        ("myhost.local/v1", "myhost.local"),
        ("myproxy.local:8443/v1?token=sk-live-SECRET", "myproxy.local:8443"),
        ("https://user:sk-secret@host.example/v1", "host.example"),
    ],
)
def test_the_endpoint_identity_carries_host_and_port_and_nothing_else(base_url, expected):
    """Credentials, query and path must never reach the audit record or the cache key."""
    assert _host_of(base_url) == expected


def test_two_local_ports_are_two_identities():
    """Dropping the port leaves the collision this identity exists to close half open."""
    assert _host_of("http://localhost:8000/v1") != _host_of("http://localhost:1234/v1")


def test_an_unparseable_endpoint_is_recorded_as_unidentified_not_verbatim():
    assert _host_of("") == UNPARSED_ENDPOINT
    assert "SECRET" not in _host_of("myproxy.local:8443/v1?token=sk-live-SECRET")


@pytest.mark.parametrize("bad", ["[::1:8000/v1", "[::1]8000", "[", "http://[", "https://["])
def test_a_malformed_ipv6_endpoint_is_refused_not_crashed(bad):
    """`urlsplit` raises on an unbalanced bracket, and the `//` retry can raise where the
    first split did not. A missing closing bracket is an ordinary typo, and this is total."""
    assert _host_of(bad) == UNPARSED_ENDPOINT


def test_an_ipv6_literal_keeps_its_brackets_so_two_endpoints_stay_distinct():
    """Unbracketed, `[::1]:8000` and `[::1:8000]` both render as `::1:8000`: one identity."""
    assert _host_of("http://[::1]:8000/v1") == "[::1]:8000"
    assert _host_of("http://[::1:8000]/v1") == "[::1:8000]"
    assert _host_of("http://[::1]:8000/v1") != _host_of("http://[::1:8000]/v1")


def test_text_blocks_are_read_rather_than_discarded():
    """A gateway returning content blocks sends a WELL FORMED answer; discarding it would
    refuse every file under the `json` rung and blame the model for it."""
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=[{"type": "text", "text": '{"claims": '}, {"type": "text", "text": "[]}"}]
                )
            )
        ]
    )
    assert _text_of(reply) == '{"claims": []}'


@requires_openai
def test_a_non_numeric_timeout_names_the_variable():
    with pytest.raises(ValueError, match="RECALL_EXTRACTION_TIMEOUT"):
        resolve_extraction_engine(
            {
                "RECALL_TRUTH_EXTRACTION": "1",
                "RECALL_TRUTH_EXTRACTION_ENGINE": "openai",
                "RECALL_EXTRACTION_API_KEY": "k",
                "RECALL_EXTRACTION_TIMEOUT": "60s",
            }
        )


@pytest.mark.parametrize("timeout", ["inf", "-inf", "nan"])
def test_a_nonfinite_timeout_is_rejected(monkeypatch, timeout):
    """Cites red_proofs.toml#truth-extraction-timeout-rejects-nonfinite."""
    import sys
    from types import ModuleType

    from recall.truth_extraction._openai_engine import _client_from_env

    class _FakeOpenAI:
        def __init__(self, **_kwargs):
            pass

    openai = ModuleType("openai")
    openai.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai)

    with pytest.raises(ValueError, match="RECALL_EXTRACTION_TIMEOUT"):
        _client_from_env(
            {"RECALL_EXTRACTION_API_KEY": "test-key", "RECALL_EXTRACTION_TIMEOUT": timeout}
        )


def _resolve_extraction(settings):
    from recall.truth_extraction._openai_engine import openai_engine_from_env

    openai_engine_from_env({f"RECALL_EXTRACTION_{name}": value for name, value in settings.items()})


def _resolve_arbiter(settings):
    from recall.supersession_arbiter import resolve_arbiter

    env = {f"RECALL_ARBITER_{name}": value for name, value in settings.items()}
    assert resolve_arbiter({"RECALL_SUPERSESSION_ARBITER": "1", "RECALL_ARBITER_CACHE": "off", **env})


@pytest.fixture
def built(monkeypatch):
    """The options of every client built with a stand-in for the SDK."""
    clients: list[dict] = []
    sdk = SimpleNamespace(OpenAI=lambda **options: clients.append(options), DefaultHttpxClient=dict)
    monkeypatch.setitem(sys.modules, "openai", sdk)
    return clients


both_callers = pytest.mark.parametrize(
    ("resolve", "prefix"),
    [(_resolve_extraction, "RECALL_EXTRACTION"), (_resolve_arbiter, "RECALL_ARBITER")],
    ids=["extraction", "arbiter"],
)


@both_callers
@pytest.mark.parametrize(
    ("base_url", "key"),
    [
        ("http://models.example/v1", "secret"),
        ("http://192.168.1.20:8000/v1", "secret"),
        ("http://models.example/v1", "unused-local-key"),
    ],
    ids=["another-machine", "local-network-with-a-key", "another-machine-without-a-key"],
)
def test_a_plain_http_server_that_would_receive_the_key_is_refused(built, resolve, prefix, base_url, key):
    """Cites red_proofs.toml#truth-extraction-key-over-plain-http."""
    with pytest.raises(ValueError, match=f"{prefix}_BASE_URL must use https"):
        resolve({"API_KEY": key, "BASE_URL": base_url})
    assert built == []


@both_callers
@pytest.mark.parametrize(
    ("base_url", "key", "direct"),
    [
        ("http://localhost:8000/v1", "any", True),
        ("http://192.168.1.20:8000/v1", "unused-local-key", True),
        ("https://models.example/v1", "secret", False),
    ],
    ids=["this-machine", "local-network", "https"],
)
def test_only_a_plain_http_client_ignores_the_proxy(built, resolve, prefix, base_url, key, direct):
    """Cites red_proofs.toml#truth-extraction-plain-http-uses-the-proxy."""
    resolve({"API_KEY": key, "BASE_URL": base_url})
    [client] = built
    transport = client.get("http_client")
    assert (transport is not None and transport["trust_env"] is False) is direct


def test_a_systemic_outage_stops_asking_once_per_file():
    """One failure is this memo's problem; every failure is the engine's.

    Without a break, a wedged endpoint makes all 792 memos pay the full retry and timeout
    budget to learn the same thing, which is over a day of ingest producing nothing.
    """
    from recall.truth_extraction.extract import (
        CONSECUTIVE_ENGINE_FAILURE_LIMIT,
        extract_corpus_claims,
    )

    class _Down(DeterministicExtractionEngine):
        def __init__(self) -> None:
            self.calls = 0

        def run(self, prompt) -> str:
            self.calls += 1
            raise ConnectionError("connection refused")

    engine = _Down()
    documents = {f"{i:02d}.md": "Body.\n" for i in range(20)}
    results = extract_corpus_claims(documents, engine=engine)

    assert len(results) == 20, "every file must still get a result"
    assert all(r.batch_rejection is not None for r in results)
    assert engine.calls == CONSECUTIVE_ENGINE_FAILURE_LIMIT, (
        f"the engine was asked {engine.calls} times; it should stop after "
        f"{CONSECUTIVE_ENGINE_FAILURE_LIMIT}"
    )
    assert "treated as unavailable" in results[-1].batch_rejection.reason


class _MemoryCache:
    def __init__(self) -> None:
        self.entries: dict = {}

    def get(self, key):
        return self.entries.get(key)

    def put(self, key, value) -> None:
        self.entries[key] = value


def _warm(documents):
    cache = _MemoryCache()
    from recall.truth_extraction.extract import extract_corpus_claims

    extract_corpus_claims(documents, engine=DeterministicExtractionEngine(), cache=cache)
    return cache


class _Down(DeterministicExtractionEngine):
    def __init__(self) -> None:
        self.calls = 0

    def run(self, prompt) -> str:
        self.calls += 1
        raise ConnectionError("connection refused")


def test_the_break_never_stands_between_a_caller_and_the_cache():
    """A cache hit costs no engine call, so refusing it saves nothing and destroys the run.

    Measured before the fix: 17 memos with valid cached extractions came back as engine_error
    refusals, turning 16 surviving claims into zero for identical engine cost.
    """
    from recall.truth_extraction.extract import extract_corpus_claims

    # Self-referential: each memo supersedes the previous one, so the targets RESOLVE. Naming
    # a target outside the corpus is refused at the `target_not_in_corpus` rung, which would
    # leave the warm cache holding zero claims and make this test pass for the wrong reason.
    documents = {
        f"{i:02d}.md": f"Doc {i}. This replaces {i - 1:02d}.md.\n" if i else "Doc 0.\n"
        for i in range(20)
    }
    cache = _warm(documents)

    edited = dict(documents)
    for name in ("00.md", "01.md", "02.md", "03.md"):
        edited[name] = documents[name] + "Edited today.\n"

    engine = _Down()
    results = extract_corpus_claims(edited, engine=engine, cache=cache)

    kept = sum(len(r.claims) for r in results)
    assert kept > 0, "the break discarded every cached extraction"
    assert sum(1 for r in results if r.cached) == 16
    assert engine.calls <= 4, "the break should still stop the engine being re-asked"


def test_a_cache_hit_does_not_reset_the_failure_counter():
    """A cached result is no evidence the engine recovered.

    With edited memos interleaved among cached ones, which is what adding files to a corpus
    produces alphabetically, a resetting counter meant the break never tripped at all.
    """
    from recall.truth_extraction.extract import extract_corpus_claims

    # Self-referential: each memo supersedes the previous one, so the targets RESOLVE. Naming
    # a target outside the corpus is refused at the `target_not_in_corpus` rung, which would
    # leave the warm cache holding zero claims and make this test pass for the wrong reason.
    documents = {
        f"{i:02d}.md": f"Doc {i}. This replaces {i - 1:02d}.md.\n" if i else "Doc 0.\n"
        for i in range(20)
    }
    cache = _warm(documents)

    edited = dict(documents)
    for i in range(0, 20, 2):  # every other file misses the cache
        edited[f"{i:02d}.md"] = documents[f"{i:02d}.md"] + "Edited today.\n"

    engine = _Down()
    extract_corpus_claims(edited, engine=engine, cache=cache)
    assert engine.calls == 3, (
        f"the engine was asked {engine.calls} times; interleaved cache hits reset the counter"
    )


def test_an_isolated_failure_does_not_trip_the_break():
    """A corpus with a few awkward memos must not stop; only a run of failures should."""
    from recall.truth_extraction.extract import extract_corpus_claims

    class _Flaky(DeterministicExtractionEngine):
        def run(self, prompt) -> str:
            if prompt.file in {"02.md", "07.md", "13.md"}:
                raise ConnectionError("blip")
            return super().run(prompt)

    documents = {f"{i:02d}.md": "Body. This replaces other.md.\n" for i in range(20)}
    results = extract_corpus_claims(documents, engine=_Flaky())
    refused = [r for r in results if r.batch_rejection is not None]
    assert len(refused) == 3, "isolated failures tripped the systemic break"


def test_an_engine_failure_refuses_one_file_and_spares_the_rest():
    """One bad memo must not abort ingesting the other 791.

    `extract_corpus_claims` collects into a tuple over a generator, so an exception escaping
    one file discards every extraction already built in that run.
    """
    from recall.truth_extraction.extract import extract_corpus_claims

    class _Flaky(DeterministicExtractionEngine):
        def __init__(self) -> None:
            self.seen = 0

        def run(self, prompt) -> str:
            self.seen += 1
            if prompt.file == "2.md":
                raise ConnectionError("connection reset by peer")
            return super().run(prompt)

    documents = {f"{i}.md": f"Doc {i}. This replaces other_{i}.md.\n" for i in range(5)}
    results = extract_corpus_claims(documents, engine=_Flaky())

    assert len(results) == 5, "a single engine failure discarded the whole run"
    failed = [r for r in results if r.file == "2.md"][0]
    assert failed.batch_rejection is not None
    assert failed.batch_rejection.rung == "engine_error"
    # The class name, never the exception text: provider errors echo the request, and the
    # request carries the API key and the memo body.
    assert "ConnectionError" in failed.batch_rejection.reason
    assert "reset by peer" not in failed.batch_rejection.reason
    assert all(r.batch_rejection is None for r in results if r.file != "2.md")


def test_an_engine_failure_is_not_cached():
    """A rate limit is not an answer. Caching it makes a transient failure permanent."""
    from recall.truth_extraction.extract import extract_corpus_claims

    class _Cache:
        def __init__(self) -> None:
            self.entries: dict = {}

        def get(self, key):
            return self.entries.get(key)

        def put(self, key, value) -> None:
            self.entries[key] = value

    class _Down(DeterministicExtractionEngine):
        def run(self, prompt) -> str:
            raise TimeoutError("upstream timed out")

    cache = _Cache()
    extract_corpus_claims({"a.md": "Body.\n"}, engine=_Down(), cache=cache)
    assert cache.entries == {}, "a transient engine failure was written to the cache"


def test_a_model_answer_still_faces_the_ladder():
    """The point of the port: the model gains no ability to skip a rung.

    A quote that is not a verbatim substring of the body is what the ladder exists to catch,
    and it must be caught regardless of which engine produced it.
    """
    body = "The real body text."
    reply = (
        '{"claims": [{"kind": "status", "value": "deprecated",'
        ' "quote": "a line the body never contained"}]}'
    )
    engine, _ = _engine(reply)
    claims, rejections = normalize_extraction(
        engine.run(_prompt(body)), file="a.md", human_body=body, corpus_names=("a.md",)
    )
    assert claims == ()
    assert [r.rung for r in rejections] == ["quote_not_verbatim"]
