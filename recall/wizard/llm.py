"""The provider/key page, the live model catalogue, and the model-authored query generator.

The offline generator in `recall.wizard.queryset` needs neither key nor network and is the fallback
whenever one is unavailable. This is the other arm: a model reads real chunks and writes questions
about them. Whether that is better is a measured question, registered in
`docs/preregistrations/2026-08-16-generated-calibration-query-sets.md`.

Three decisions are load-bearing.

**The security answer gates the page.** Query generation sends sampled chunks of the corpus to
whatever endpoint is chosen. When the user answered that data security is required, cloud providers
are withheld entirely rather than shown as unavailable, matching
`recall.setup.reasoning_provider_choices`: an uninstalled package is something a reader can go and
fix, whereas this is a decision they already made, and re-offering it invites undoing it by
accident.

**The catalogue is fetched, not hardcoded.** `recall.setup.reasoning_model_choices` already carries
the reason in its docstring ("a static list inside a released artifact, and the provider's roster
is not ours"), and was proved right by its own `gpt-4o-mini` default going two generations
stale. The pinned list here is a fallback for when the fetch fails, not the source of truth, and
manual entry stays last on every provider.

**Keys go to `.env` only.** Nothing at serving time needs one, and `.mcp.json` is a file users
commit.
"""

from __future__ import annotations

import json
import re
import random
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, Protocol

from recall.model_http import LOCAL_API_KEY, check_key_transport, owned_openai_transport
from recall.offtopic_queries import _OFFTOPIC_TEMPLATES
from recall.query_text import word_tokens
from recall.observability import get_logger
from recall.setup import (
    LOCAL_BASE_URL_DEFAULT,
    LOCAL_PROVIDER,
    MANUAL_MODEL,
    OPENAI_BASE_URL,
    OPENROUTER_BASE_URL,
    Choice,
    probe_reasoning_model,
)
from recall.wizard.queryset import (
    DEFAULT_PER_CLASS,
    QuerySetError,
    STOPWORDS,
    is_prose,
    prepare_for_calibration,
)

__all__ = [
    "LOCAL_BASE_URL_DEFAULT",
    "LOCAL_PROVIDER",
    "MANUAL_MODEL",
    "OPENAI_BASE_URL",
    "OPENROUTER_BASE_URL",
    "CatalogueModel",
    "OpenAICompatClient",
    "generate_llm",
    "model_choices",
    "openai_catalogue",
    "openrouter_catalogue",
    "provider_choices",
    "validate_credentials",
]

_log = get_logger("wizard.llm")

OPENROUTER_CATALOGUE_URL = "https://openrouter.ai/api/v1/models"
CATALOGUE_TIMEOUT_SECONDS = 8.0

#: Read from the live OpenRouter catalogue on 2026-08-16. `gpt-5.6-luna` is the cheapest full
#: general model there ($0.10/$0.60 per 1M, 1M context) and supports structured outputs.
DEFAULT_OPENROUTER_MODEL = "openai/gpt-5.6-luna"

#: The same model addressed directly, so switching provider changes the base URL and nothing else.
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"

#: How many chunks the model is shown, before the character budget below trims it.
CHUNKS_PER_PROMPT_MULTIPLIER = 3

#: The real bound on prompt size. Counting chunks alone sent 120 of them at the default, which
#: measured 75 000 characters (~18 800 tokens) on this repository's `docs/`, not the "roughly 8k
#: in" the docstring claimed, and more than an 8k or 16k context local endpoint can take. The
#: local endpoint is offered first and unconditionally, so the budget has to suit it.
#:
#: 🔁 Corrected: this used to imply the budget suits an 8k endpoint, and the arithmetic does not
#: support that. It bounds the EXCERPTS only: not the system prompt, not the separators, and not
#: the reply, for which nothing is reserved (`generate_llm` asks for `2 * per_class` questions of
#: each class, 160 at the default). Estimated, not measured against an endpoint: about 6k input
#: tokens for prose at 4 characters per token, about 8k for code at 3, plus roughly 3k of output.
#: So it suits a context of 16k or more; an 8k endpoint can truncate or refuse the reply.
MAX_PROMPT_CHARS = 24_000

#: How many entries the model menu shows. See `model_choices`.
MENU_LIMIT = 12


@dataclass(frozen=True)
class CatalogueModel:
    id: str
    context_length: int | None = None
    prompt_price: float | None = None
    completion_price: float | None = None


#: Fallback only. Ordered with the default first, because `recall.setup._choose` returns
#: `choices[0]` when a reader picks something this machine cannot run.
PINNED_OPENROUTER_MODELS: tuple[CatalogueModel, ...] = (
    CatalogueModel(DEFAULT_OPENROUTER_MODEL),
    CatalogueModel("openai/gpt-5.6-terra"),
    CatalogueModel("deepseek/deepseek-v4-flash-0731"),
    CatalogueModel("qwen/qwen3.7-flash"),
    CatalogueModel("anthropic/claude-haiku-4.5"),
)

PINNED_OPENAI_MODELS: tuple[CatalogueModel, ...] = (
    CatalogueModel(DEFAULT_OPENAI_MODEL),
    CatalogueModel("gpt-5.6-terra"),
    CatalogueModel("gpt-5.6-sol"),
)


class LLMClient(Protocol):
    """Anything that can be asked for JSON matching a schema.

    A protocol rather than the concrete client so the generator is testable without a network, a
    key, or the `openai` package, and so a local endpoint and a cloud one are one code path.
    """

    def complete_json(self, *, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        ...


class OpenAICompatClient:
    """Generate questions with OpenAI, OpenRouter, or an OpenAI-compatible local server.

    Use an absolute `base_url`. HTTPS is required except for loopback servers and keyless
    servers with a recognized local-network hostname or IP address, which can use HTTP.
    For a keyless server, leave `api_key` empty or use `LOCAL_API_KEY`.

    Loopback connections and all permitted HTTP connections bypass environment proxy settings
    and refuse redirects. For a direct connection, set `base_url` to the final URL for the API base.

    Structured output is requested through `response_format`, not asked for in prose. A model told
    to "return JSON" returns JSON with a preamble often enough to matter, and a malformed batch
    here does not fail loudly — it yields fewer questions than the certification floor needs, which
    surfaces much later as a thin query set blamed on the corpus. Endpoints that reject
    `json_schema` fall back to `json_object`, then to a bare call, so a local server without
    schema support still works rather than being unusable.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 180.0,
    ) -> None:
        try:
            import openai
        except ImportError as exc:
            # Guarded, matching `truth_extraction/_openai_engine.py` and `embeddings.py`, whose
            # docstring states the convention: "an optional extra whose absence surfaces as a bare
            # ModuleNotFoundError reads as a bug in the library rather than a choice the user has
            # not yet made". `openai` is in no extra a wizard user would have installed.
            raise ImportError(
                'the LLM query generator requires: pip install "recall-rag[extract]". '
                "Without it, use the offline generator in recall.wizard.queryset, which needs "
                "neither a key nor a network."
            ) from exc

        api_key = api_key.strip() or LOCAL_API_KEY
        check_key_transport("base_url", base_url, api_key=api_key)
        self.model = model
        # `max_retries=0`: a retry here re-sends several thousand tokens, and the caller would
        # rather see the failure than pay for it twice.
        with owned_openai_transport(self, openai, base_url) as http_client:
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
                http_client=http_client,
            )

    def complete_json(self, *, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        formats: list[dict[str, Any] | None] = [
            {
                "type": "json_schema",
                "json_schema": {"name": "query_set", "strict": True, "schema": schema},
            },
            {"type": "json_object"},
            None,
        ]
        last: Exception | None = None
        for response_format in formats:
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
            if response_format is not None:
                kwargs["response_format"] = response_format
            try:
                completion = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # BROAD-CATCH: error-translation
                if type(exc).__name__ == "APIStatusError":
                    if getattr(exc, "status_code", None) in (301, 302, 303, 307, 308):
                        raise QuerySetError(
                            "The endpoint returned an HTTP redirect. Configure the final base URL."
                        ) from None
                if _is_unrecoverable(exc):
                    # A bad key, an unknown model or a refused connection is not fixed by a
                    # different response_format. Retrying it three times costs three round trips
                    # (against `max_retries=0`, chosen two lines up to avoid paying twice) and
                    # ends in a message about model output, pointing the user at their corpus
                    # rather than at their key.
                    #
                    # A rate limit is separated out because it is the one member of this set that
                    # is TRANSIENT. Telling a throttled user to check their credentials sends them
                    # to rotate a key that was never wrong.
                    if type(exc).__name__ == "RateLimitError":
                        raise QuerySetError(
                            f"the endpoint rate-limited this request ({_safe_reason(exc)}). "
                            "Nothing is misconfigured; wait and run the wizard again, or choose a "
                            "model with more headroom."
                        ) from exc
                    raise QuerySetError(
                        f"the endpoint refused the request ({_safe_reason(exc)}). Check the API "
                        f"key, the model id {self.model!r}, and that the endpoint is reachable."
                    ) from exc
                last = exc
                _log.warning(
                    "response_format %s refused (%s); trying the next one",
                    (response_format or {}).get("type", "none"),
                    type(exc).__name__,
                )
                continue
            try:
                # Inside the try: an empty or absent `choices` is exactly what OpenRouter returns
                # for an upstream failure (HTTP 200 with an `error` body), and what OpenAI's
                # content filter and several local servers return. Outside it, that escaped as a
                # raw IndexError/TypeError and skipped the fallback entirely.
                choices = getattr(completion, "choices", None) or []
                if not choices:
                    raise ValueError("the response carried no choices")
                content = (choices[0].message.content or "").strip()
                parsed = json.loads(_strip_code_fence(content))
                if not isinstance(parsed, dict):
                    # `dict(json.loads("[]"))` is `{}` and succeeds, which is precisely the empty
                    # dict this class exists to never return: it would surface much later as a
                    # thin query set blamed on the corpus.
                    raise ValueError(f"top-level JSON is {type(parsed).__name__}, not an object")
                return parsed
            except Exception as exc:  # BROAD-CATCH: fail-open
                last = exc
                _log.warning("could not parse the response as JSON (%s)", type(exc).__name__)
                continue
        raise QuerySetError(
            "the model returned nothing usable through any response format "
            f"({_safe_reason(last) if last is not None else 'no response'})"
        )


#: Exception class names that no change of `response_format` can fix. Matched by name rather than
#: by import, so this module does not depend on `openai` being present to classify an error.
_UNRECOVERABLE = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
    }
)


def _is_unrecoverable(exc: BaseException) -> bool:
    return type(exc).__name__ in _UNRECOVERABLE


#: The opening fence and its optional language tag, with or without a trailing newline. Splitting
#: on the first newline instead discarded the whole payload for a single-line fenced reply
#: (```json {"a": 1}``` became ""), which models do emit.
_FENCE_OPEN = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\n?")


def _strip_code_fence(text: str) -> str:
    """Drop a ```json fence when a model adds one despite being asked for raw JSON."""
    if not text.startswith("```"):
        return text
    body = _FENCE_OPEN.sub("", text, count=1).rsplit("```", 1)[0].strip()
    # Never return less than nothing: if the unwrap emptied the payload, the caller is better off
    # trying to parse the original and reporting a real JSON error.
    return body or text


# --------------------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------------------


def provider_choices(*, security_required: bool, internet: bool) -> list[Choice]:
    """Providers for query generation, local first.

    Local leads because `_choose` refuses a menu whose first entry is unavailable, and a local
    endpoint is the only option needing neither a key nor a network, so it is the only entry that
    can be offered unconditionally.
    """
    choices = [
        Choice(
            label="local endpoint",
            value=LOCAL_PROVIDER,
            description="An OpenAI compatible server you run yourself, such as Ollama or vLLM",
        )
    ]
    if security_required:
        # Withheld, not marked unavailable. See the module docstring.
        return choices

    note = "no internet connection was detected" if not internet else ""
    for label, value, description in (
        ("openrouter", OPENROUTER_BASE_URL, "Many providers behind one key"),
        ("openai", OPENAI_BASE_URL, "OpenAI directly, for an existing OpenAI key"),
    ):
        choices.append(
            Choice(
                label=label,
                value=value,
                description=description,
                available=internet,
                unavailable_note=note,
            )
        )
    return choices


def validate_credentials(*, base_url: str, api_key: str, model: str) -> str | None:
    """`None` when one real call succeeded, else what went wrong.

    Delegates to `recall.setup.probe_reasoning_model`, which already sends one minimal completion
    on a timeout-bounded daemon thread and never raises. A wrong key, a retired model id and a
    local server that is not running are the three likely failures, and each is far cheaper to
    find here than midway through generating a corpus's query set.
    """
    api_key = api_key.strip() or LOCAL_API_KEY
    try:
        check_key_transport("base_url", base_url, api_key=api_key)
    except ValueError as exc:
        return str(exc)
    return probe_reasoning_model(base_url=base_url, api_key=api_key, model=model)


# --------------------------------------------------------------------------------------
# The catalogue
# --------------------------------------------------------------------------------------


#: The live roster is around 1 MB. This bounds what a captive portal, a proxy error page or a
#: misbehaving endpoint can make `recall setup` buffer into memory.
MAX_CATALOGUE_BYTES = 8 * 1024 * 1024


def _fetch(url: str, *, headers: dict[str, str] | None = None) -> bytes:
    request = urllib.request.Request(url)
    # Unredirected: urllib copies ordinary headers onto a followed redirect, and the only header
    # sent here is the provider key.
    for name, value in (headers or {}).items():
        request.add_unredirected_header(name, value)
    with urllib.request.urlopen(request, timeout=CATALOGUE_TIMEOUT_SECONDS) as response:  # noqa: S310
        body = response.read(MAX_CATALOGUE_BYTES + 1)
    if len(body) > MAX_CATALOGUE_BYTES:
        raise ValueError(f"catalogue response exceeded {MAX_CATALOGUE_BYTES} bytes")
    return bytes(body)


def _safe_reason(exc: BaseException) -> str:
    """A log-safe description of `exc`, never its message.

    `http.client` raises `ValueError("Invalid header value %r" % value)` where `value` is the whole
    `Bearer <key>`, which happens whenever a key carries a trailing newline — the ordinary result
    of pasting one out of a terminal. Logging `%s` of the exception therefore wrote the user's API
    key into a warning line. Only the class name is ever logged now.
    """
    return type(exc).__name__


def _as_price(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def openrouter_catalogue() -> list[CatalogueModel]:
    """The live OpenRouter roster, or the pinned fallback. Never raises.

    Public and unauthenticated, so this runs before a key is entered and the menu can show real
    ids at real prices. A model whose completion price is zero does not generate and cannot author
    questions, so it is filtered out rather than offered.
    """
    models: list[CatalogueModel] = []
    try:
        payload = json.loads(_fetch(OPENROUTER_CATALOGUE_URL))
        entries = payload["data"]
        if not isinstance(entries, list):
            # The loop used to sit outside this try, so `{"data": null}` — an ordinary gateway
            # error shape — escaped as a TypeError and broke the "never raises" contract.
            raise TypeError(f"'data' is {type(entries).__name__}, not a list")
    except Exception as exc:  # BROAD-CATCH: fail-open
        _log.warning("falling back to the pinned model list: %s", _safe_reason(exc))
        return list(PINNED_OPENROUTER_MODELS)

    for entry in entries:
        try:
            model_id = str(entry["id"])
            pricing = entry.get("pricing") or {}
            completion = _as_price(pricing.get("completion"))
            # Strictly positive, not merely truthy. Zero means the model does not generate (an
            # embedding model) and cannot author questions. NEGATIVE is the live roster's sentinel
            # for a variable price, carried by the router pseudo-models `openrouter/auto`,
            # `openrouter/fusion` and friends — which pick a different underlying model per call,
            # so a calibration measured through one would be bound to a model nobody can name.
            # `if not completion` kept every one of them, because -1.0 is truthy.
            if completion is None or completion <= 0:
                continue
            models.append(
                CatalogueModel(
                    id=model_id,
                    context_length=entry.get("context_length"),
                    prompt_price=_as_price(pricing.get("prompt")),
                    completion_price=completion,
                )
            )
        except Exception:  # one malformed entry must not lose the roster  # BROAD-CATCH: fail-open
            continue
    return models or list(PINNED_OPENROUTER_MODELS)


#: `/v1/models` returns every model on the account, including ones that cannot answer a chat
#: completion at all. Offering `text-embedding-3-small` under the label "writes the calibration
#: questions for your corpus" is the same defect the OpenRouter path was fixed for.
_NON_CHAT_PREFIXES = (
    "text-embedding",
    "text-moderation",
    "omni-moderation",
    "whisper",
    "tts-",
    "dall-e",
    "gpt-image",
    "sora",
    "babbage",
    "davinci",
)


def openai_catalogue(api_key: str) -> list[CatalogueModel]:
    """OpenAI's chat-capable roster for this key, or the pinned fallback. Never raises."""
    try:
        payload = json.loads(
            _fetch(
                f"{OPENAI_BASE_URL}/models",
                # Stripped: a key carrying the trailing newline you get from pasting one out of a
                # terminal makes `http.client` raise a ValueError whose message is the whole
                # header, key included.
                headers={"Authorization": f"Bearer {api_key.strip()}"},
            )
        )
        entries = payload["data"]
        if not isinstance(entries, list):
            raise TypeError(f"'data' is {type(entries).__name__}, not a list")
    except Exception as exc:  # BROAD-CATCH: fail-open
        _log.warning("falling back to the pinned model list: %s", _safe_reason(exc))
        return list(PINNED_OPENAI_MODELS)

    models: list[CatalogueModel] = []
    for item in entries:
        try:
            # Per entry, matching the OpenRouter loop: one malformed record must not lose the
            # roster, which is what a single comprehension inside the try did.
            model_id = str(item["id"])
        except Exception:  # BROAD-CATCH: fail-open
            continue
        if model_id.startswith(_NON_CHAT_PREFIXES):
            continue
        models.append(CatalogueModel(model_id))
    return models or list(PINNED_OPENAI_MODELS)


def model_choices(base_url: str, *, api_key: str = "") -> list[Choice]:
    """A menu for `base_url`: the default first, live ids after it, manual entry last.

    No price appears in a label. `recall.setup.reasoning_model_choices` states the convention and
    the reason: a
    number in a shipped menu is a measurement nothing re-checks. The live catalogue carries prices
    for a caller that wants to show them next to the id it just fetched.
    """
    if base_url == OPENAI_BASE_URL:
        default, catalogue = DEFAULT_OPENAI_MODEL, openai_catalogue(api_key)
    else:
        default, catalogue = DEFAULT_OPENROUTER_MODEL, openrouter_catalogue()

    # Capped. `recall.setup._choose` prints every entry as a numbered line before prompting, and
    # the live OpenRouter roster is ~390 models: a 390-line scroll is not a page anybody can read,
    # and this is the page being added. The cheapest capable models are the useful ones here,
    # since the workload is a few thousand tokens once per corpus. Manual entry, kept last, is
    # what covers everything not shown.
    rest = [m for m in catalogue if m.id != default]
    rest.sort(key=lambda m: (m.completion_price if m.completion_price is not None else 1e9, m.id))
    ordered = [default] + [m.id for m in rest[: MENU_LIMIT - 1]]
    choices = [
        Choice(
            label=model_id,
            value=model_id,
            description="Writes the calibration questions for your corpus",
        )
        for model_id in ordered
    ]
    choices.append(
        Choice(
            label="enter a model id",
            value=MANUAL_MODEL,
            description="Type an id yourself, for anything not listed",
        )
    )
    return choices


# --------------------------------------------------------------------------------------
# The generator
# --------------------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You write labelled evaluation questions for a retrieval system.

You are given excerpts from one document collection. Produce two lists.

1. `answerable`: questions a reader could answer USING THESE EXCERPTS. Each must be grounded in a
   specific excerpt, phrased as somebody familiar with the subject would actually ask it. Do not
   quote an excerpt verbatim; ask about what it says.

2. `unanswerable`: questions from a COMPLETELY DIFFERENT SUBJECT AREA that this collection does not
   cover at all. These must NOT be near-misses, variations, or harder versions of the answerable
   questions, and must NOT reuse the collection's vocabulary or subject matter. Pick unrelated
   everyday or scientific topics instead.

The second instruction is the one that matters and the easy one to get wrong. A plausible
near-miss is indistinguishable from an answerable question to a retrieval system, which makes the
whole measurement useless. Genuinely unrelated is what is wanted.

Return only the two lists, each with exactly the requested number of entries.
"""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        "unanswerable": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answerable", "unanswerable"],
    "additionalProperties": False,
}


#: A corpus term counts as "subject matter" only if it is not everywhere in the corpus. Above this
#: share of chunks a word is the corpus's connective tissue ("should", "before", "value"), not what
#: it is about, and matching on it rejects any question written in English.
#:
#: 0.05, and not by taste. Measured against this repository's `docs/`, where
#: `offtopic_subjects_absent_from` independently finds 13 of 25 subjects disjoint and so defines
#: the answer as 60 of 125 pool questions rejected:
#:
#:     stopwords only, threshold 2   86 rejects   26 disagreements
#:     stopwords only, threshold 3   42 rejects   18 disagreements
#:     df<=5%,  threshold 2          60 rejects    0 disagreements   <-- exact
#:     df<=5%,  threshold 3          30 rejects   30 disagreements
#:     df<=10%, threshold 2          73 rejects   13 disagreements
#:     df<=25%, threshold 2          86 rejects   26 disagreements
#:
#: Only one configuration agrees exactly, and it also catches 4 of 4 genuinely on-topic questions.
#: A larger fraction admits MORE words as subject matter and therefore rejects more, which is the
#: opposite of the intuition that a looser ceiling is safer.
#:
#: The ceiling alone also drops the corpus's own core topic words, which grow as frequent as the
#: connective tissue precisely because the corpus is about them; `_TOPICAL_REPETITION_FLOOR`
#: below is what keeps those.
_UBIQUITOUS_DF_FRACTION = 0.05

#: Floor for the ceiling above, so a small corpus does not filter itself into silence. At 5% with
#: no floor a 30-chunk corpus admitted only words appearing in ONE chunk, which on any corpus whose
#: chunks resemble each other left the subject set EMPTY — and an empty set makes
#: `_reuses_corpus_vocabulary` return False for everything, so the guard stops guarding while every
#: test that feeds it a large corpus still passes.
_MIN_DF_CEILING = 3

#: A word above the df ceiling is still SUBJECT MATTER if chunks that mention it repeat it this
#: often (total occurrences / chunks containing it). The ceiling alone conflates two kinds of
#: frequent word: a corpus is ubiquitous in its OWN topic, so on a corpus about abstention the
#: word "abstention" is everywhere for the opposite reason "rather" is — and dropping it accepts
#: a model-generated gap question about the very thing the corpus discusses. What separates the
#: two is repetition within a chunk: a chunk ABOUT a topic names it several times, while
#: connective tissue appears once per chunk everywhere.
#:
#: 1.3, measured 2026-08-23 on this repository's `docs/` (2,916 chunks), where the two
#: populations barely overlap: among the 121 words the ceiling dropped, connective tissue tops
#: out at 1.19 ("three", "still", "measured") while the product's subject matter runs 1.30+
#: ("recall" 1.69, "generation" 1.67, "corpus" 1.50, "threshold" 1.50, "calibration" 1.39).
#: Swept 1.3 / 1.4 / 1.5 / 1.6 / 1.8: every floor keeps the pool agreement exact (80 rejects,
#: 0 disagreements), and 1.3 alone restores >=4 matches on all four canned on-topic
#: questions, against a margin of ZERO before the exemption ("abstention" sat at df 144 under a
#: ceiling of 145, one ordinary new doc from being dropped). Headings were measured as the
#: alternative topicality signal and failed: this corpus writes discursive headings, so "work"
#: and "first" are heading words here, and every heading floor produced the same 18 false
#: rejections of certified-disjoint pool questions, every one matched on template words like
#: "first" and "work" rather than on anything about its subject. The subjects themselves are
#: deliberately not quoted here: a pool word written under `recall/` joins every code corpus
#: rooted at this repository and disqualifies its subject, which
#: `test_no_distinctive_pool_word_appears_in_recall_source` enforces.
#:
#: The scale of the ratio is tied to `chunk_text`-sized chunks (~800 characters): longer chunks
#: would lift connective words above 1 occurrence per chunk and close the gap.
_TOPICAL_REPETITION_FLOOR = 1.3


def _corpus_subject_words(chunks: Sequence[str]) -> set[str]:
    """The corpus's SUBJECT vocabulary: prose words that are not stopwords and not ubiquitous —
    unless the corpus is ABOUT them, which within-chunk repetition is what detects.

    The first version intersected against every token in the corpus, filtered only by
    `len(w) > 4`. Measured on this repository's `docs/` (1815 chunks, 8853 word types), that
    rejected 83 of the 125 questions in the project's own certified-disjoint off-topic pool,
    because "should", "before", "which" and "engine" all appear in a corpus of any size. At the
    default that raised `QuerySetError` on every real corpus — after the paid model call had
    already been made. A three-chunk test fixture with 24 word types cannot show this.
    """
    total = max(1, len(chunks))
    df: Counter[str] = Counter()
    tf: Counter[str] = Counter()
    for chunk in chunks:
        words = [w for w in word_tokens([chunk]) if is_prose(w) and w not in STOPWORDS]
        df.update(set(words))
        tf.update(words)
    ceiling = max(_MIN_DF_CEILING, int(total * _UBIQUITOUS_DF_FRACTION))
    subject_words = {
        word
        for word, count in df.items()
        if count <= ceiling or tf[word] / count >= _TOPICAL_REPETITION_FLOOR
    }
    if not subject_words and df:
        # Every term looked ubiquitous, which happens on a corpus whose chunks are near-copies of
        # each other. Returning the empty set would silently disable the filter, so fall back to
        # every prose term: over-strict is recoverable (the model is asked for extra), while a
        # guard that quietly stops guarding is not.
        _log.warning("every corpus term looked ubiquitous; using the unfiltered vocabulary")
        return set(df)
    return subject_words


#: The offline generator's reusable template vocabulary, which `_reuses_corpus_vocabulary` ignores.
#: Built once: the templates are constants, and the check runs once per gap question.
_TEMPLATE_WORDS = frozenset(
    word
    for template in _OFFTOPIC_TEMPLATES
    for word in word_tokens([template.replace("{s}", "")])
    if is_prose(word) and word not in STOPWORDS
)


def _reuses_corpus_vocabulary(query: str, subject_words: set[str]) -> bool:
    """Whether `query` leans on the corpus's SUBJECT MATTER.

    A gap question is allowed ordinary English: `synthetic.py` measured its own templates at
    median top cosine 0.570 with 78% below the answerable floor, so shared function words are
    demonstrably harmless. What is not allowed is the topic, so both sides are reduced to
    non-stopword prose terms and the corpus side to terms that are not ubiquitous in it. The
    fixed offline generator uses the same subject test, so its reusable template vocabulary is
    removed before comparing the question with the corpus.
    """
    content = {
        w for w in word_tokens([query]) if is_prose(w) and w not in STOPWORDS
    }
    return bool((content - _TEMPLATE_WORDS) & subject_words)


def generate_llm(
    chunks: Sequence[str],
    *,
    client: LLMClient,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """A labelled set authored by `client` from real excerpts of `chunks`.

    Chunk selection is seeded, so the prompt does not drift between runs of the registered
    measurement. What the model returns is of course not deterministic, which is why the
    comparison reports the fitted threshold rather than treating either arm as reproducible
    byte for byte.

    The model is asked for extra of each class, because some of what it returns is discarded:
    duplicates, and gap questions that ignored the instruction and reused the corpus's subject
    matter. Asking for exactly `per_class` and discarding any would leave the set short.
    """
    if per_class < 1:
        raise QuerySetError("per_class must be at least 1")
    if not chunks:
        raise QuerySetError("no chunks to generate questions from")

    rng = random.Random(seed)
    sample_size = min(len(chunks), per_class * CHUNKS_PER_PROMPT_MULTIPLIER)

    # Trimmed by characters, not by count: a chunk is up to 800 characters, so a count-based bound
    # says nothing about how large the prompt gets.
    #
    # Filled in SAMPLED order with `continue`, not sorted order with `break`. This is the second
    # time this exact mistake was made in this package — see the same lesson at
    # `recall/wizard/queryset.py`'s sampling loop — and it produces the same result: trimming a
    # sorted sample from the tail keeps only its lowest-indexed part. Measured on this
    # repository's `docs/` at the default, sorted-and-break showed the model 39 chunks drawn from
    # 3 of 51 files; sampled-and-continue fills the same budget with 40 chunks from 21 of 51. A
    # question set written from three documents is not a question set about the corpus.
    #
    # `continue` also matters on its own: one oversized chunk near the front should skip itself,
    # not end the selection.
    kept: list[int] = []
    budget = MAX_PROMPT_CHARS
    for index in rng.sample(range(len(chunks)), sample_size):
        if len(chunks[index]) <= budget:
            budget -= len(chunks[index])
            kept.append(index)
    # Sorted only for presentation, so excerpts reach the model in corpus order.
    excerpts = [chunks[i] for i in sorted(kept)]
    if not excerpts:
        raise QuerySetError(
            f"every sampled chunk is longer than the {MAX_PROMPT_CHARS} character prompt budget"
        )

    # Generous margin. Duplicates and gap questions that reused the corpus's subject matter are
    # both discarded, and asking for barely more than `per_class` left the set short whenever the
    # model ignored the disjointness instruction more than a couple of times.
    asked = per_class * 2
    user = (
        f"Write {asked} answerable and {asked} unanswerable questions.\n\n"
        "Excerpts from the collection:\n\n"
        + "\n\n---\n\n".join(excerpts)
    )

    payload = client.complete_json(system=_SYSTEM_PROMPT, user=user, schema=_SCHEMA)
    for class_name in ("answerable", "unanswerable"):
        items = payload.get(class_name)
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise QuerySetError(f"model output {class_name!r} must be an array of objects")

    corpus_words = _corpus_subject_words(chunks)
    entries: list[dict[str, Any]] = []
    for item in payload.get("answerable") or []:
        query = item.get("query")
        if isinstance(query, str) and query.strip():
            entries.append({"query": query.strip(), "answerable": True})

    dropped = 0
    for item in payload.get("unanswerable") or []:
        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            continue
        if _reuses_corpus_vocabulary(query, corpus_words):
            # Enforced rather than trusted. The instruction says a different subject area and a
            # model will sometimes write a near-miss anyway, which is the case measured as not
            # separable at all.
            dropped += 1
            continue
        entries.append({"query": query.strip(), "answerable": False})

    if dropped:
        _log.warning("dropped %d gap question(s) that reused the corpus vocabulary", dropped)

    # Trimmed per class AFTER canonicalization, so duplicates the model produced do not consume a
    # slot and leave the set short.
    canonical = prepare_for_calibration(entries, min_per_class=per_class)
    answerable = [e for e in canonical if e["answerable"]][:per_class]
    unanswerable = [e for e in canonical if not e["answerable"]][:per_class]
    return answerable + unanswerable
