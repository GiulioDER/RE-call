"""Which past decisions govern a task, read by a hosted model from the task and its memory.

Experimental, and off unless `RECALL_TASK_DECISIONS` is true. One call sends the task and the whole
text of every source it is given to OpenRouter, and returns a short list of rules, each naming the
source that states it. It changes no verdict, ranking or citable set.

The system prompt, the message layout, the model and its limits are the configuration that was
measured on coding session transcripts, kept byte-identical because the result holds for them only.
Its effect on a collection of memos is not measured.

The MCP tool uses this module with the shared OpenRouter transport policy and bounded response
reader from the same RE-call release.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal
from urllib import request
from urllib.error import HTTPError

from recall._env import strict_bool
from recall.answer_provider import (
    NO_REDIRECT_OPENER,
    OPENROUTER_BASE_URL,
    CallRateGate,
    configure_call_rate,
)
from recall.answerability import MAX_RESPONSE_BYTES, _read_by, parse_json_object
from recall.errors import RecallError
from recall.observability import get_logger

_log = get_logger("task_decisions")

__all__ = [
    "DEFAULT_CALLS_PER_MIN",
    "ENABLE_VARIABLE",
    "MAX_CONCURRENT_CALLS",
    "MAX_MEMORY_CHARS",
    "MAX_RESPONSE_BYTES",
    "MODEL",
    "RATE_VARIABLE",
    "TIMEOUT_SECONDS",
    "SourceText",
    "TaskDecision",
    "TaskDecisions",
    "TaskDecisionsRateLimited",
    "Transport",
    "activate_task_decisions",
    "decide",
    "openrouter_transport",
    "parse_decisions",
    "render",
    "request_body",
    "resolve_task_decisions",
    "validate_task_decisions",
]

ENABLE_VARIABLE = "RECALL_TASK_DECISIONS"
RATE_VARIABLE = "RECALL_TASK_DECISIONS_MAX_CALLS_PER_MIN"
#: The answerability judge's default ceiling, for the same reason: it guards one key's spend.
DEFAULT_CALLS_PER_MIN = 30.0
MODEL = "deepseek/deepseek-v4.1-flash-1214"
ENDPOINT = f"{OPENROUTER_BASE_URL}/chat/completions"
#: Reasoning tokens count against `max_tokens`.
MAX_TOKENS = 6000
ATTEMPTS = 3
#: The wait after the first failed attempt, and half the wait after the second.
RETRY_WAIT_SECONDS = 3.0
#: The caller waits at most this long, over all attempts. The longest measured call took 33.8 s.
TIMEOUT_SECONDS = 45.0
#: Calls in flight at once, per process: each holds a thread for its whole wait.
MAX_CONCURRENT_CALLS = 4
#: Above the longest input that was measured. Sources past it are left out whole, never cut.
MAX_MEMORY_CHARS = 120_000
_PAYMENT_REQUIRED = 402

SYSTEM_PROMPT = """A coding agent is about to start the task below. A memory store returned past work sessions that may or may not concern it. Tell the agent which decisions from those sessions govern this task.

A decision is a rule, convention or choice that people settled in a session and that later work must follow: what to do, what never to do, which tool, value, format or order to use.

Work through the sessions one at a time:
1. Does the session settle a decision? Many settle none.
2. What does the decision cover: which files, system, repository, kind of data? Read the limits the session itself states, such as "only for ..." or "this says nothing about ...".
3. Is the thing this task creates or changes inside that cover? A decision about a similar file, another system, another repository or another pipeline does not govern this task, even when the topic or the wording is close. If the session limits the decision to a place the task does not name, leave it out.
4. Would following it change how this task is done? If not, leave it out.

Report only decisions that pass all four. An empty list is a normal answer. A decision that governs the task must not be missed either: the agent will not see it stated anywhere else.

For each one give the session number, the rule, complete enough to act on without the session, with every exact name, command, value, format and limit copied as written, and what in the task brings it inside the decision's cover. Add nothing that the session does not say. Do not solve the task.

Answer with JSON only: {"decisions": [{"session": <number>, "rule": "...", "why_it_covers_this_task": "..."}]}"""

#: The opening bracket of a tag of the message's own layout, inside a task or a source.
_LAYOUT_TAG = re.compile(r"<(?=[\s/]*(?:session|task)\b)", re.IGNORECASE)

#: The request body and its absolute monotonic deadline, to the assistant's text.
Transport = Callable[[dict[str, object], float], str]


@dataclass(frozen=True)
class SourceText:
    """One whole source, as the model reads it. `label` names it in the answer."""

    label: str
    text: str


@dataclass(frozen=True)
class TaskDecision:
    label: str
    rule: str
    why: str


@dataclass(frozen=True)
class TaskDecisions:
    """`none` means the model named no decision; `unavailable` means there is no answer."""

    status: Literal["found", "none", "unavailable"]
    decisions: tuple[TaskDecision, ...] = ()
    #: Labels of the sources `MAX_MEMORY_CHARS` left out, so never read.
    omitted: tuple[str, ...] = ()


class TaskDecisionsRateLimited(RuntimeError, RecallError):
    """The process-wide ceiling on paid task decision calls was reached."""


_RATE_GATE = CallRateGate(RATE_VARIABLE, "task decisions", TaskDecisionsRateLimited)
_IN_FLIGHT = threading.BoundedSemaphore(MAX_CONCURRENT_CALLS)


def _inert(text: str) -> str:
    """`text` with every tag of the message's layout defused, so no memory can close its block."""
    return _LAYOUT_TAG.sub("&lt;", text)


def request_body(task: str, sources: Sequence[SourceText]) -> dict[str, object]:
    """The measured request: the task, each source as a numbered session, and the task again."""
    asked = f"<task>\n{_inert(task)}\n</task>"
    sessions = "\n\n".join(
        f'<session number="{number}">\n{_inert(source.text)}\n</session>'
        for number, source in enumerate(sources, 1)
    )
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "reasoning": {"effort": "low"},
        "provider": {"data_collection": "deny"},
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{asked}\n\n{sessions}\n\n{asked}"},
        ],
    }


def parse_decisions(reply: str, sources: Sequence[SourceText]) -> tuple[TaskDecision, ...]:
    """The decisions that state a rule and name a source that was shown; the others are dropped.

    ValueError when the reply holds no list of decisions, or a list with none that can be used: that
    is a bad reply, not the answer that no decision applies.
    """
    found = parse_json_object(reply).get("decisions")
    if not isinstance(found, list):
        raise ValueError("decisions is not a list")
    kept = tuple(decision for entry in found if (decision := _decision(entry, sources)) is not None)
    if found and not kept:
        raise ValueError("no decision names a shown session and states a rule")
    return kept


def _decision(entry: object, sources: Sequence[SourceText]) -> TaskDecision | None:
    if not isinstance(entry, dict):
        return None
    number, rule, why = (entry.get(key) for key in ("session", "rule", "why_it_covers_this_task"))
    if isinstance(number, str) and number.isdecimal():
        number = int(number)
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= len(sources):
        return None
    if not isinstance(rule, str) or not rule.strip():
        return None
    return TaskDecision(sources[number - 1].label, rule.strip(), why.strip() if isinstance(why, str) else "")


def render(decisions: Sequence[TaskDecision]) -> str:
    """The block as it was measured, one line per decision, or an empty string for none."""
    if not decisions:
        return ""
    lines = "".join(f"- {_one_line(d.rule)} (session {_one_line(d.label)})\n" for d in decisions)
    return f"Decisions from past sessions that govern this task:\n{lines}\n"


def _one_line(text: str) -> str:
    return " ".join(part for line in text.splitlines() if (part := line.strip()))


def decide(
    task: str, sources: Sequence[SourceText], transport: Transport, *, timeout: float = TIMEOUT_SECONDS
) -> TaskDecisions:
    """The decisions in `sources`, best ranked first, that govern `task`.

    With a blank task or no source nothing is sent. `unavailable` when no call gives a usable reply
    within `timeout` seconds, when `MAX_CONCURRENT_CALLS` are already in flight, when no source
    fits `MAX_MEMORY_CHARS`, or when a worker cannot start. A call that outlasts `timeout` keeps
    its slot until it ends.
    """
    if not task.strip() or not sources:
        return TaskDecisions("none")
    shown, omitted = _within_limit(sources)
    unavailable = TaskDecisions("unavailable", omitted=omitted)
    if not shown:
        _log.warning("Task decisions skipped: none of %d sources fits the limit", len(sources))
        return unavailable
    if not _IN_FLIGHT.acquire(blocking=False):
        _log.warning("Task decisions skipped: %d calls already in flight", MAX_CONCURRENT_CALLS)
        return unavailable
    deadline = time.monotonic() + timeout
    outcome: list[TaskDecisions] = []

    def run() -> None:
        try:
            answer = _ask(task, shown, transport, deadline)
            if time.monotonic() < deadline:
                outcome.append(answer)
        finally:
            _IN_FLIGHT.release()

    # Daemon, so a call still resolving a name or connecting never holds up interpreter exit.
    worker = threading.Thread(target=run, name="task-decisions", daemon=True)
    try:
        worker.start()
    except RuntimeError:
        _IN_FLIGHT.release()
        _log.warning("Task decisions skipped: worker could not start")
        return unavailable
    worker.join(max(0.0, deadline - time.monotonic()))
    if not outcome:
        _log.warning("Task decisions gave no answer within %.0f s", timeout)
        return unavailable
    answer = outcome[0]
    _log.info("Task decisions: %s, %d decisions from %d sources, %d left out",
              answer.status, len(answer.decisions), len(shown), len(omitted))
    return replace(answer, omitted=omitted)


def _within_limit(sources: Sequence[SourceText]) -> tuple[list[SourceText], tuple[str, ...]]:
    """The sources that fit `MAX_MEMORY_CHARS` whole, offered in rank order, and the others' labels."""
    shown: list[SourceText] = []
    omitted: list[str] = []
    used = 0
    for source in sources:
        if used + len(source.text) > MAX_MEMORY_CHARS:
            omitted.append(source.label)
            continue
        used += len(source.text)
        shown.append(source)
    return shown, tuple(omitted)


def _ask(task: str, sources: Sequence[SourceText], transport: Transport, deadline: float) -> TaskDecisions:
    body = request_body(task, sources)
    for attempt in range(1, ATTEMPTS + 1):
        if time.monotonic() >= deadline:
            break
        try:
            found = parse_decisions(transport(body, deadline), sources)
        except Exception as exc:  # BROAD-CATCH: error-translation, a fault is never "no decision"
            _log.warning("Task decisions attempt %d failed (%s)", attempt, type(exc).__name__)
            refused = isinstance(exc, TaskDecisionsRateLimited) or (
                isinstance(exc, HTTPError) and exc.code == _PAYMENT_REQUIRED
            )
            wait = RETRY_WAIT_SECONDS * attempt
            if refused or attempt == ATTEMPTS or time.monotonic() + wait >= deadline:
                break
            time.sleep(wait)
            continue
        return TaskDecisions("found" if found else "none", found)
    return TaskDecisions("unavailable")


def openrouter_transport(api_key: str) -> Transport:
    def call(body: dict[str, object], deadline: float) -> str:
        req = request.Request(ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
                              headers={"Content-Type": "application/json"})
        # Unredirected as well as sent through the no-redirect opener: a 30x never carries the key.
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        if time.monotonic() >= deadline:
            raise TimeoutError("task decisions deadline expired")
        _RATE_GATE.take()
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("task decisions deadline expired")
        with NO_REDIRECT_OPENER.open(req, timeout=timeout) as response:
            raw = _read_by(response, deadline, max_bytes=MAX_RESPONSE_BYTES)
        data = json.loads(raw.decode("utf-8"))
        return str(data["choices"][0]["message"].get("content") or "")

    return call


def _task_decisions_key(env: Mapping[str, str]) -> str:
    api_key = env.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError(f"{ENABLE_VARIABLE} is on but OPENROUTER_API_KEY is empty")
    return api_key


def validate_task_decisions(env: Mapping[str, str]) -> None:
    """Validate server settings without initializing the live call gate."""
    if strict_bool(env.get(ENABLE_VARIABLE), name=ENABLE_VARIABLE):
        from recall.model_http import parse_call_rate

        _task_decisions_key(env)
        parse_call_rate(RATE_VARIABLE, env.get(RATE_VARIABLE, ""), DEFAULT_CALLS_PER_MIN)


def activate_task_decisions(env: Mapping[str, str]) -> Transport:
    """Build the transport for a selected tool and set the live rate."""
    api_key = _task_decisions_key(env)
    configure_call_rate(_RATE_GATE, env.get(RATE_VARIABLE, ""), DEFAULT_CALLS_PER_MIN, fixed=True)
    return openrouter_transport(api_key)


def resolve_task_decisions(env: Mapping[str, str]) -> Transport | None:
    """Build the enabled transport and set the one task decision rate per process."""
    if strict_bool(env.get(ENABLE_VARIABLE), name=ENABLE_VARIABLE):
        return activate_task_decisions(env)
    return None
