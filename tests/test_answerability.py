"""The opt-in answerability judge fills `query_support` or vetoes confident hits in gate mode.
No network: the HTTP opener is replaced, so the request body the judge would send is read here.

Invariants and the failure each one catches:
- A1 off by default: no setting means no judge, and a typo or a missing key refuses at startup.
- A2 the request is the measured one (model, reasoning on, temperature 0, 8000 tokens, usage
  included, no provider pin), with the measured system prompt and only the citable hits as evidence.
- A3 the VERDICT decides: `stated: false, confidence: 99` is `not_stated`.
- A4 a call that raises is `failed`; replies the strict parser refuses three times are `unparsed`,
  and a refused reply is retried before a verdict is taken.
- A5 nothing citable means no call and `not_checked`.
- A6 in annotate mode through `recall_search` and `recall_evidence` the verdict reaches
  `query_support` while hits, abstention and citable evidence are unchanged.
- A7 the reasoning response decoder keeps a judged support and refuses an inconsistent one.
- A8 every attempt shares one deadline: past it, no further call is made and the support is
  `failed` (CCA PERF-001, run 20261128T104334Z).
- A9 a search that finds `MAX_CONCURRENT_CALLS` judge calls in flight is `failed` without a call
  (CCA PERF-002).
- A10 the judge's call-rate ceiling refuses a call over it as `failed`, and a bad ceiling refuses
  at startup (CCA PERF-003).
- A11 `recall_search` and `recall_evidence` send the judge the same bytes for the same hits, with
  the source label the bundle shows, and report the judge as its own stage, outside the retrieval
  budget (CCA BUG-001, CODE-001, PERF-004).
- A12 the CLI judges exactly the evidence it prints (CCA BUG-002).
- A13 a reply that trickles in through a real HTTP response is abandoned at the first piece read
  after the deadline (CCA FA-1-1, FA-2-1).
- A14 the search waits no longer than the deadline for a call stuck anywhere, and the call keeps
  its in-flight slot until it ends (CCA FA-2-2).
- A15 a reply nested past the recursion limit is unparsed, not an error (CCA STAKES-004).
- A16 `recall search` refuses a bad judge setting as a message before the embedder loads (CCA
  ENV-001).
- A17 `recall search` sends its citable evidence to the judge and prints the verdict (CCA
  CODE-008).
- A18 to A20 guard the fix audit repairs: one OPENROUTER_BASE_URL in the `recall` package, every
  name any package imports from the judge public, and no false claim about the opener (CCA
  FA-1-1, FA-1-3, FA-1-2; A18 and A19 widened for FA-2-2 and FA-2-3).
- A21 the agent SDK refuses a bad judge setting at construction (CCA ENV-001, BUG-003; red proof
  below, FA-3-2).
- A22 to A25 a verdict travels only with the evidence it judged (CCA STAKES-003): a bundle, an
  expanded result, a repaired bundle and a snapshot-checked bundle keep `query_support` when they
  cite exactly the judged passages, and are `not_checked` when they cite others or none.
- A26 the reasoning response decoder refuses a judged support on a bundle with no items.
- A27 `recall_search` with search evidence off cites nothing, so it calls no judge and reports
  `not_checked` (CCA run 20261128T203053Z, architect gate on PR 1541).
- A28 the judge posts to OpenRouter's chat completions endpoint, built from the shared
  `OPENROUTER_BASE_URL` (CCA FA-1-8).

Red proof, 2026-11-28, on the remote test host, each mutation applied alone to `recall/answerability.py` or the named
file, then reverted; every test below failed in its own assertion:
- A1 `test_a1_off_by_default_and_refuses_a_bad_setting`: `resolve_answerability_judge` returning
  None without reading the key (the `raise ValueError` for an empty key deleted).
- A2 `test_a2_the_request_is_the_measured_one`: `"reasoning": {"enabled": True}` removed from the
  body; and `citable_evidence` dropping its `if hit.verdict == "ok"` filter (since replaced by
  `bundle_evidence` over the evidence bundle, which admits `ok` hits only).
- A3 `test_a3_the_verdict_decides_not_the_confidence`: status computed as
  `"stated" if _confidence >= 50 else "not_stated"`.
- A4 `test_a4_failures_are_distinct_from_verdicts`: the `except Exception` branch returning
  `QuerySupport(status="stated", ...)`; and `ATTEMPTS = 1`.
- A5 `test_a5_nothing_citable_sends_nothing`: the `if not evidence` early return deleted.
- A6 `test_a6_search_and_evidence_carry_the_verdict_only`: the `judged(...)` line in
  `recall_mcp/retrieval.py::search_memory` deleted, and separately the `judge_query_support` line
  in `evidence_memory`.
- A7 `test_a7_the_decoder_keeps_and_checks_judged_support`: `_query_support_from_dict` restored to
  its pre-change body, which refuses any non-null `method`.
- A27 `tests/test_answerability.py::test_a27_search_without_citable_evidence_sends_nothing_to_the_judge`:
  baseline, the unfixed `recall_mcp/retrieval.py::search_memory` at `95f836959`, which judged
  before reading RECALL_SEARCH_EVIDENCE; failed `AssertionError: recall_search judged evidence it
  does not cite` (`status: 'stated' != 'not_checked'`), 2026-11-28 on the remote test host,
  when the test was named `test_a22_...`; it was renumbered, unchanged, once STAKES-003 took A22.

Red proof for STAKES-003, 2026-11-28, on the remote test host. The "cites other or no passages"
half of A22 to A26 ran against PR 1535's head `95f836959`, which copied the verdict at every site,
and each failed in its own assertion: A22 with all four reshaped bundles (`abstained`,
`answer_slot_gap`, `fewer items`, `budget exhausted`) still `stated`; A23 "an expanded result kept
a verdict on fewer hits"; A24 "a repaired bundle kept a verdict on fewer items"; A25 "a check that
dropped items kept the verdict"; A26 "DID NOT RAISE". The "cites exactly the judged passages" half
passed there, so it was proved against the fix instead, each mutation applied alone:
- A22 `recall/evidence.py::_judged_support` returning `QuerySupport()` on a match: "a bundle citing
  exactly the judged items lost it".
- A23 `unchanged = False` in `recall/reasoning_expansion.py::merge_trusted_results`: "an expansion
  that added nothing lost the verdict".
- A24 the `tuple(selected) == initial.items` test in `recall/proof_obligations.py::_merge_bundles`
  replaced by `False`: "a repair that added nothing lost the verdict".
- A25 the `prepared.items != bundle.items` test in `recall/sqlite_rules.py::_verify_rules` replaced
  by `True`: "a check that kept every item lost the verdict".

A25's last assertion, an abstaining check, never ran on `95f836959`, which failed earlier in the
test, so it was proved alone (CCA DOC-003, run 20261128T203053Z): the same test in
`_verify_rules` narrowed to `prepared.items != bundle.items and items` failed with "an abstaining
check kept the verdict".

Red proof for the fix audit's deferred findings, 2026-11-29, on the remote test host, each
mutation applied alone, the named test run, the file restored; each failed in its own assertion:
- A28 `test_a28_the_judge_posts_to_the_shared_openrouter_endpoint` (FA-1-8): `ENDPOINT` in
  `recall/answerability.py` built as `f"{OPENROUTER_BASE_URL}/completions"`; failed
  `AssertionError: ['https://openrouter.ai/api/v1/completions']`.
- A18 `test_a18_the_openrouter_base_url_has_one_definition` (FA-2-2): the import in
  `recall/setup.py` replaced by the annotated `OPENROUTER_BASE_URL: str = "https://..."`, which
  the earlier `ast.Assign` filter skipped; failed `AssertionError: ['recall/answer_provider.py',
  'recall/setup.py']`.
- A19 `test_a19_every_name_imported_from_the_judge_is_public` (FA-2-3): `recall_agent/memory.py`,
  outside the earlier list of three importers, also importing `MAX_CONCURRENT_CALLS`; failed
  `AssertionError: {'MAX_CONCURRENT_CALLS'}`.
- A21 `test_a21_recall_agent_memory_refuses_a_bad_judge_setting_at_construction` (FA-3-2): the
  `resolve_answerability_judge(env)` line in `recall_agent/memory.py::RecallAgentMemory.__init__`
  deleted; failed `Failed: DID NOT RAISE ValueError`.
"""

from __future__ import annotations

import ast
import hashlib
import http.client
import asyncio
import io
import json
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import answerability
from recall import evidence as evidence_core
from recall.answer_provider import OPENROUTER_BASE_URL, CallRateGate
from recall.cli_commands import search_cmd
from recall.cli_commands._shared import EXIT_ABSTAINED
from recall.evidence import AnswerSlot, EvidencePolicy, EvidenceValidationError, build_evidence_bundle
from recall.reasoning_expansion import merge_trusted_results
from recall.reasoning_response import reasoning_response_from_dict
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.support import QuerySupport
from recall.trust_verdicts import NOT_STATED_REASON
from recall.types import EvidenceCard, TrustedResult
from recall_mcp import server_lifespan
from recall_mcp.settings import Settings, _validate_runtime_options
from tests.test_query_support_reasoning import _response
from tests import test_search_evidence
from tests.test_search_evidence import _FakeSearch, _both
from tests.test_wizard_cca_hunt2_cli import _quiet_environment, _reached

ON = {"RECALL_ANSWERABILITY_JUDGE": "1", "OPENROUTER_API_KEY": "sk-or-offline-fixture"}


class _Opener:
    """Records each request and answers with the next canned assistant text."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.bodies: list[dict] = []
        self.headers: list[dict] = []
        self.timeouts: list[float] = []
        self.urls: list[str] = []

    def open(self, req, timeout):
        self.timeouts.append(timeout)
        self.urls.append(req.full_url)
        self.bodies.append(json.loads(req.data))
        self.headers.append(dict(req.header_items()))
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply()
        if isinstance(reply, Exception):
            raise reply
        if hasattr(reply, "read"):
            return reply
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())


@pytest.fixture
def opener(monkeypatch):
    def install(*replies):
        fake = _Opener(*replies)
        monkeypatch.setattr(answerability, "NO_REDIRECT_OPENER", fake)
        return fake
    return install


@pytest.fixture(autouse=True)
def _fresh_rate_gate(monkeypatch):
    """Each test starts with an empty window: the gate is process wide on purpose."""
    monkeypatch.setattr(answerability, "_RATE_GATE", CallRateGate(
        answerability.RATE_VARIABLE, "answerability judge", answerability.AnswerabilityRateLimited))


def _result(verdicts):
    return _FakeSearch(verdicts)(None, None, "q?", k=5)


def _judge(verdicts, env=ON):
    transport = answerability.resolve_answerability_judge(env)
    assert transport is not None
    return answerability.judged(_result(verdicts), 5, transport).query_support


def test_a1_off_by_default_and_refuses_a_bad_setting() -> None:
    assert answerability.resolve_answerability_judge({}) is None
    assert answerability.resolve_answerability_judge({"RECALL_ANSWERABILITY_JUDGE": "0"}) is None
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        answerability.resolve_answerability_judge({"RECALL_ANSWERABILITY_JUDGE": "1"})
    with pytest.raises(ValueError, match="not a boolean"):
        answerability.resolve_answerability_judge({"RECALL_ANSWERABILITY_JUDGE": "ture"})
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        _validate_runtime_options({"RECALL_ANSWERABILITY_JUDGE": "1"})


def test_a2_the_request_is_the_measured_one(opener) -> None:
    fake = opener('{"stated": true, "confidence": 97}')
    support = _judge(["ok", "superseded", "ok"])
    assert support.status == "stated"
    (body,) = fake.bodies
    assert {k: v for k, v in body.items() if k != "messages"} == {
        "model": "deepseek/deepseek-v4-pro-0813", "temperature": 0, "max_tokens": 8000,
        "usage": {"include": True}, "reasoning": {"enabled": True},
    }, "the request is not the measured configuration"
    system, user = body["messages"]
    assert system == {"role": "system", "content": answerability.JUDGE_SYSTEM}
    assert json.loads(user["content"]) == {"question": "q?", "evidence": [
        {"chunk_id": "c0", "source": "note0.md", "text": "text 0"},
        {"chunk_id": "c2", "source": "note2.md", "text": "text 2"},
    ]}, "the judge saw evidence that is not citable"
    assert fake.headers[0]["Authorization"] == "Bearer sk-or-offline-fixture"


def test_a3_the_verdict_decides_not_the_confidence(opener) -> None:
    opener('{"stated": false, "confidence": 99}')
    assert _judge(["ok"]) == QuerySupport(
        status="not_stated", method="llm_judge", model=answerability.MODEL)


def test_a4_failures_are_distinct_from_verdicts(opener) -> None:
    opener(OSError("connection reset"))
    assert _judge(["ok"]).status == "failed"
    fake = opener("no json", '{"stated": "yes", "confidence": 90}', '{"stated": true, "confidence": 101}')
    assert _judge(["ok"]).status == "unparsed"
    assert len(fake.bodies) == 3
    opener("no json", '{"stated": true, "confidence": 80}')
    assert _judge(["ok"]).status == "stated", "a refused reply was not retried"


def test_a5_nothing_citable_sends_nothing(opener) -> None:
    fake = opener()
    assert _judge(["superseded"]) == QuerySupport()
    assert fake.bodies == []


def test_a6_search_and_evidence_carry_the_verdict_only(opener) -> None:
    plain_search, plain_evidence = _both(["ok", "superseded", "ok"])
    fake = opener('{"stated": false, "confidence": 3}', '{"stated": false, "confidence": 3}')
    search, evidence = _both(["ok", "superseded", "ok"], env=ON)
    assert len(fake.bodies) == 2
    assert search.query_support.status == "not_stated", "recall_search did not carry the verdict"
    assert evidence.query_support.status == "not_stated", "recall_evidence did not carry the verdict"
    assert plain_search.query_support.status == "not_checked"

    def rest(model):
        data = model.model_dump()
        return {k: v for k, v in data.items() if k not in {"query_support"} and not k.endswith("_ms")}
    assert rest(search) == rest(plain_search), "the judge changed something besides query_support"
    assert rest(evidence) == rest(plain_evidence), "the judge changed something besides query_support"


def test_a7_the_decoder_keeps_and_checks_judged_support() -> None:
    payload = _response().to_dict()
    judged = {"status": "stated", "scope": "returned_evidence", "method": "llm_judge", "model": "m"}
    payload["trusted_evidence"]["query_support"] = judged
    try:
        decoded = reasoning_response_from_dict(payload)
    except EvidenceValidationError as exc:
        pytest.fail(f"the decoder refused a judged support: {exc}")
    assert asdict(decoded.trusted_evidence.query_support) == judged
    payload["trusted_evidence"]["query_support"] = {**judged, "method": None}
    with pytest.raises(EvidenceValidationError, match="exactly when a judge ran"):
        reasoning_response_from_dict(payload)


def _reply(text: str) -> bytes:
    return json.dumps({"choices": [{"message": {"content": text}}]}).encode()


class _Clock:
    """`answerability.time`, advanced only by the test."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def at(self, when: float, reply):
        def answer():
            self.now = when
            return reply
        return answer


def test_a8_every_attempt_shares_one_deadline(opener, monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(answerability, "time", clock)
    fake = opener(clock.at(50.0, "no json"), clock.at(61.0, '{"stated": true, "confidence": 90}'))
    assert _judge(["ok"]).status == "failed", "a reply was taken past the shared deadline"
    assert fake.timeouts == [answerability.TIMEOUT_SECONDS, answerability.TIMEOUT_SECONDS - 50.0], (
        "an attempt got a fresh timeout instead of the time remaining"
    )


class _TrickleSocket:
    """A socket whose reply headers arrive at once and whose body arrives one byte per receive,
    each 25 s after the last: inside any socket timeout, so urllib's timeout never fires.

    Read through a real `http.client.HTTPResponse` over an `io.BufferedReader`, the stack urllib
    returns, so `read(n)` waits for n bytes or the end of the body exactly as it does in production.
    """

    def __init__(self, clock: _Clock, body: bytes) -> None:
        head = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body)
        self.raw = _TrickleRaw(clock, head, body)

    def makefile(self, mode: str) -> io.BufferedReader:
        return io.BufferedReader(self.raw)


class _TrickleRaw(io.RawIOBase):
    def __init__(self, clock: _Clock, head: bytes, body: bytes) -> None:
        self.clock, self.head, self.body = clock, head, body

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if self.head:
            size = min(len(buffer), len(self.head))
            buffer[:size], self.head = self.head[:size], self.head[size:]
            return size
        if not self.body:
            return 0
        self.clock.now += 25.0
        buffer[0], self.body = self.body[0], self.body[1:]
        return 1


def _trickling_response(clock: _Clock, text: str) -> http.client.HTTPResponse:
    response = http.client.HTTPResponse(_TrickleSocket(clock, _reply(text)))  # type: ignore[arg-type]  # a fake socket: HTTPResponse only calls makefile
    response.begin()
    return response


def test_a13_a_trickling_reply_is_abandoned_at_the_deadline(opener, monkeypatch) -> None:
    """FA-1-1 and FA-2-1 (CCA run 20261128T104334Z, fix audit passes 1 and 2): a reply body that
    keeps arriving inside every socket timeout is abandoned at the first piece read after the
    shared deadline, so the judgement's own thread ends there instead of reading on.
    """
    clock = _Clock()
    monkeypatch.setattr(answerability, "time", clock)
    opener(_trickling_response(clock, '{"stated": true, "confidence": 90}'))
    assert _judge(["ok"]).status == "failed", "a trickling reply was read past the deadline"
    assert clock.now < answerability.TIMEOUT_SECONDS + 25.0, "the read went on after the deadline"


def test_oversized_judge_response_stops_before_parsing(opener, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#answerability-response-exceeds-limit."""
    reply = _reply('{"stated": true, "confidence": 90}')
    content = reply + b" " * 32
    bytes_read = 0
    parsed: list[str] = []

    class Response(io.BytesIO):
        def read1(self, size: int = -1) -> bytes:
            nonlocal bytes_read
            chunk = super().read1(8 if size < 0 else min(size, 8))
            bytes_read += len(chunk)
            return chunk

    def loads(text: str) -> object:
        parsed.append(text)
        return json.loads(text)

    opener(Response(content))
    monkeypatch.setattr(answerability, "MAX_RESPONSE_BYTES", len(reply), raising=False)
    monkeypatch.setattr(answerability, "json", SimpleNamespace(dumps=json.dumps, loads=loads))

    assert (_judge(["ok"]).status, parsed) == ("failed", [])
    assert bytes_read == len(reply) + 1, "the judge read beyond the first byte over the limit"


def test_a14_the_search_waits_no_longer_than_the_deadline(opener, monkeypatch) -> None:
    """FA-2-2 (CCA run 20261128T104334Z, fix audit pass 2): a call stuck where no socket read
    returns (resolving a name, connecting, waiting for headers) does not hold the search past
    `TIMEOUT_SECONDS`; it keeps its in-flight slot until it ends.
    """
    stuck = threading.Event()
    busy = threading.BoundedSemaphore(1)
    monkeypatch.setattr(answerability, "_IN_FLIGHT", busy)
    monkeypatch.setattr(answerability, "TIMEOUT_SECONDS", 0.2)

    def hang():
        stuck.wait(10.0)
        return '{"stated": true, "confidence": 90}'

    opener(hang)
    started = time.monotonic()
    try:
        assert _judge(["ok"]).status == "failed", "a stuck call produced a verdict"
        assert time.monotonic() - started < 5.0, "the search waited for a stuck call"
        assert not busy.acquire(blocking=False), "a call still running gave up its slot"
    finally:
        stuck.set()
    assert busy.acquire(timeout=10.0), "the call never gave its slot back once it ended"


def test_a9_a_busy_judge_is_failed_without_a_call(opener, monkeypatch) -> None:
    busy = threading.BoundedSemaphore(1)
    busy.acquire()
    monkeypatch.setattr(answerability, "_IN_FLIGHT", busy)
    fake = opener('{"stated": true, "confidence": 90}')
    assert _judge(["ok"]).status == "failed", "a search waited for a busy judge"
    assert fake.bodies == []
    busy.release()
    assert _judge(["ok"]).status == "stated"
    assert busy.acquire(blocking=False), "the judge did not give its slot back"


def test_a10_the_call_rate_ceiling_refuses_as_failed(opener) -> None:
    env = {**ON, answerability.RATE_VARIABLE: "1"}
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    assert _judge(["ok"], env).status == "stated"
    assert _judge(["ok"], env).status == "failed", "a call over the ceiling was made"
    assert len(fake.bodies) == 1
    with pytest.raises(ValueError, match=answerability.RATE_VARIABLE):
        _validate_runtime_options({**ON, answerability.RATE_VARIABLE: "0"})


def test_a11_both_tools_judge_the_same_bytes_and_time_the_judge(opener, monkeypatch) -> None:
    original = test_search_evidence._hit

    def walked(i, verdict, demoted_confidence=0.2):
        # An indexed chunk's source is the path as walked; the bundle shows the relative file.
        hit = original(i, verdict, demoted_confidence)
        return replace(hit, chunk=replace(hit.chunk, source=f"/corpus/root/note{i}.md"))

    monkeypatch.setattr(test_search_evidence, "_hit", walked)
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    search, evidence = _both(["ok", "ok"], env=ON)
    search_body, evidence_body = fake.bodies
    assert search_body["messages"] == evidence_body["messages"], "the two tools judged different bytes"
    evidence_sent = json.loads(search_body["messages"][1]["content"])["evidence"]
    assert [item["source"] for item in evidence_sent] == ["note0.md", "note1.md"]
    for model in (search, evidence):
        assert "answerability_judge" in model.stage_ms, "the judge's time is not its own stage"


def test_a12_the_cli_judges_what_it_prints(opener, capsys) -> None:
    fake = opener('{"stated": true, "confidence": 90}')
    transport = answerability.resolve_answerability_judge(ON)
    search_cmd._print_evidence(_result(["ok", "ok", "ok"]), max_items=1, judge=transport)
    printed = json.loads(capsys.readouterr().out)
    (body,) = fake.bodies
    judged_ids = [item["chunk_id"] for item in json.loads(body["messages"][1]["content"])["evidence"]]
    assert judged_ids == [item["chunk_id"] for item in printed["bundle"]["items"]], (
        "the CLI judged passages it did not print"
    )
    assert printed["bundle"]["query_support"]["status"] == "stated"


def test_a15_a_reply_nested_past_the_recursion_limit_is_unparsed(opener) -> None:
    """STAKES-004 (CCA deferred run 20261128T130601Z): a reply whose JSON nests deeper than the
    recursion limit is an attempt the strict parser refused, not an error that fails the search.
    """
    nested = '{"stated": ' + "[" * 200000 + "]" * 200000 + "}"
    opener(nested, nested, nested)
    assert _judge(["ok"]).status == "unparsed", "a deeply nested reply escaped the parse loop"


def _cli_args(**overrides):
    import argparse

    values = dict(query="q?", folder=None, facet=None, embedder="hashing",
                  dsn="postgresql://u:p@127.0.0.1:1/recall", table="chunks", tenant="default",
                  _runtime_route=None, k=5, locale=None, evidence=False, expand_documents=False)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_a16_recall_search_refuses_a_bad_judge_setting_before_loading(monkeypatch) -> None:
    """ENV-001 (CCA deferred run 20261128T130601Z): `recall search` with the judge on and no key
    ends with a "recall search:" message before the embedder loads, as the MCP server refuses
    the same setting at startup, instead of a traceback after the search.
    """
    _quiet_environment(monkeypatch)
    monkeypatch.setenv("RECALL_ANSWERABILITY_JUDGE", "1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(search_cmd, "_make_embedder", _reached("the embedder"))
    with pytest.raises(SystemExit) as caught:
        search_cmd._cmd_search(_cli_args())
    message = str(caught.value.code)
    assert message.startswith("recall search:") and "OPENROUTER_API_KEY" in message, message


class _CliStore:
    generation_id = "gen-7"

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def check_schema(self) -> None:
        return None


def _stub_cli_search(monkeypatch, env, policy=None) -> None:
    _quiet_environment(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(search_cmd, "_make_embedder",
                        lambda *_a, **_k: test_search_evidence._Embedder())
    monkeypatch.setattr(search_cmd, "open_legacy_store", lambda *_a, **_k: _CliStore())
    monkeypatch.setattr(search_cmd, "_cli_trust", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(search_cmd, "load_source_policy", lambda *_a, **_k: policy)
    monkeypatch.setattr(search_cmd, "_lite_search_environment", lambda *_a, **_k: None)
    monkeypatch.setattr(search_cmd, "trusted_search",
                        lambda *_a, **_k: _result(["ok", "ok"]))


def test_a17_recall_search_judges_its_listing(opener, monkeypatch, capsys) -> None:
    """CODE-008 (CCA deferred run 20261128T130601Z): `recall search` with the judge on sends its
    citable evidence to the judge once and prints the verdict in the listing.
    """
    _stub_cli_search(monkeypatch, ON)
    fake = opener('{"stated": true, "confidence": 90}')
    search_cmd._cmd_search(_cli_args())
    assert len(fake.bodies) == 1, "recall search did not send its evidence to the judge"
    assert "query support: stated" in capsys.readouterr().out


_ROOT = Path(__file__).resolve().parents[1]


def _source(path: str) -> str:
    return (_ROOT / path).read_text(encoding="utf-8")


def _module_tree(path: str) -> ast.Module:
    return ast.parse(_source(path))


def _package_trees(pattern: str):
    """Each module the glob `pattern` names under the repository root, as (path, tree)."""
    for file in sorted(_ROOT.glob(pattern)):
        path = file.relative_to(_ROOT).as_posix()
        yield path, _module_tree(path)


def _assigns(node: ast.AST, name: str) -> bool:
    if isinstance(node, ast.Assign):
        return any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    return (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
            and node.target.id == name)


def _imported_module(path: str, node: ast.ImportFrom) -> str:
    """The absolute module a `from ... import` in `path` reads, relative forms resolved."""
    if node.level == 0:
        return node.module or ""
    package = path.removesuffix(".py").split("/")[:-node.level]
    return ".".join([*package, *([node.module] if node.module else [])])


def test_a18_the_openrouter_base_url_has_one_definition() -> None:
    """FA-1-1 (CCA deferred run 20261128T130601Z, fix audit pass 1), widened for FA-2-2:
    `OPENROUTER_BASE_URL` is assigned, plainly or with an annotation, in
    `recall/model_http.py` and in no other module of the `recall` package; the setup wizard
    and the judge import it, so they cannot drift to different endpoints.
    """
    defining = [path for path, tree in _package_trees("recall/**/*.py")
                if any(_assigns(node, "OPENROUTER_BASE_URL") for node in ast.walk(tree))]
    assert defining == ["recall/model_http.py"], defining


def test_a19_every_name_imported_from_the_judge_is_public() -> None:
    """FA-1-3 (CCA deferred run 20261128T130601Z, fix audit pass 1), widened for FA-2-3: each
    name any module of the repository's `recall*` packages imports from `recall.answerability`,
    relative imports included, is in its `__all__`, the public surface it declares.
    """
    imported = {alias.name for path, tree in _package_trees("recall*/**/*.py")
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
                and _imported_module(path, node) == "recall.answerability"
                for alias in node.names}
    assert imported, "no module imports from recall.answerability, so nothing was checked"
    assert imported <= set(answerability.__all__), imported - set(answerability.__all__)


def test_a20_no_comment_claims_one_opener_serves_every_openrouter_caller() -> None:
    """FA-1-2 (CCA deferred run 20261128T130601Z, fix audit pass 1). A prose guard, not a
    behaviour test: the opener comment claimed every OpenRouter caller in the package used it,
    while `recall/compiled_graph/provider.py` keeps its own, so the claim was deleted, and this
    keeps that false invariant from returning to `recall/answer_provider.py`.
    """
    source = _source("recall/answer_provider.py")
    assert "Every OpenRouter caller" not in source, "the false opener invariant is back"


def test_a21_recall_agent_memory_refuses_a_bad_judge_setting_at_construction() -> None:
    """ENV-001 and its merged BUG-003 (CCA deferred run 20261128T130601Z, architect REVISE):
    the agent SDK's `RecallAgentMemory` refuses the judge on without a key when it is built, as
    the MCP server does at startup, instead of raising a raw ValueError from inside a search.
    """
    from recall_agent.memory import RecallAgentMemory

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        RecallAgentMemory(env={"RECALL_ANSWERABILITY_JUDGE": "1"})


def _stated(opener):
    """A result the judge found `stated` on the three passages a bundle of five cites."""
    opener('{"stated": true, "confidence": 90}')
    transport = answerability.resolve_answerability_judge(ON)
    assert transport is not None
    result = answerability.judged(_result(["ok", "ok", "ok"]), 5, transport)
    assert result.query_support.status == "stated"
    return result


class _OneTokenPerChar:
    def count_tokens(self, text: str) -> int:
        return len(text)


def test_a22_a_bundle_keeps_a_verdict_only_on_the_items_it_judged(opener) -> None:
    result = _stated(opener)
    same = build_evidence_bundle(result, EvidencePolicy(max_items=5))
    assert same.query_support.status == "stated", "a bundle citing exactly the judged items lost it"
    reshaped = {
        "abstained": build_evidence_bundle(
            replace(result, abstained=True, reason="corpus gap"), EvidencePolicy(max_items=5)),
        "answer_slot_gap": build_evidence_bundle(result, EvidencePolicy(
            max_items=5, answer_slots=(AnswerSlot("owner", ("nobody",)),))),
        "fewer items": build_evidence_bundle(result, EvidencePolicy(max_items=1)),
        "budget exhausted": build_evidence_bundle(result, EvidencePolicy(
            max_items=5, max_tokens=1, tokenizer=_OneTokenPerChar())),
    }
    assert [len(bundle.items) for bundle in reshaped.values()] == [0, 0, 1, 0]
    carried = {name: bundle.query_support.status for name, bundle in reshaped.items()
               if bundle.query_support != QuerySupport()}
    assert not carried, f"a verdict was copied onto items it did not judge: {carried}"


def test_a23_an_expanded_result_keeps_a_verdict_only_on_the_hits_it_judged(opener) -> None:
    result = _stated(opener)
    same = merge_trusted_results(result, [result], original_query="q?")
    assert same.query_support.status == "stated", "an expansion that added nothing lost the verdict"
    wider = merge_trusted_results(result, [_result(["ok"] * 5)], original_query="q?")
    assert len(wider.hits) == 5
    assert wider.query_support == QuerySupport(), "an expanded result kept a verdict on fewer hits"


def test_a24_a_repaired_bundle_keeps_a_verdict_only_on_the_items_it_judged(opener) -> None:
    from recall.proof_obligations import _merge_bundles

    bundle = build_evidence_bundle(_stated(opener), EvidencePolicy(max_items=5))
    assert _merge_bundles(bundle, bundle).query_support.status == "stated", (
        "a repair that added nothing lost the verdict")
    repair = build_evidence_bundle(_result(["ok"] * 5), EvidencePolicy(max_items=5))
    repaired = _merge_bundles(bundle, repair)
    assert len(repaired.items) == 5
    assert repaired.query_support == QuerySupport(), "a repaired bundle kept a verdict on fewer items"


def test_a25_a_snapshot_check_keeps_a_verdict_only_on_the_items_it_judged(opener) -> None:
    import sqlite3

    from recall.sqlite_rules import _verify_rules

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t (c TEXT)")
    bundle = build_evidence_bundle(_stated(opener), EvidencePolicy(max_items=5))
    notes = replace(bundle, items=tuple(replace(item, text="t.c\nThe column holds a name.")
                                        for item in bundle.items))
    kept, _checks = _verify_rules(conn, notes)
    assert kept.query_support.status == "stated", "a check that kept every item lost the verdict"
    mixed = replace(notes, items=(notes.items[0], *bundle.items[1:]))
    fewer, _checks = _verify_rules(conn, mixed)
    assert len(fewer.items) == 1
    assert fewer.query_support == QuerySupport(), "a check that dropped items kept the verdict"
    none, _checks = _verify_rules(conn, bundle)
    assert none.items == () and none.decision == "abstain"
    assert none.query_support == QuerySupport(), "an abstaining check kept the verdict"


def test_a26_the_decoder_refuses_a_verdict_on_no_evidence() -> None:
    payload = _response().to_dict()
    payload["trusted_evidence"]["items"] = []
    reasoning_response_from_dict(payload)
    payload["trusted_evidence"]["query_support"] = {
        "status": "stated", "scope": "returned_evidence", "method": "llm_judge", "model": "m"}
    with pytest.raises(EvidenceValidationError, match="judged no evidence"):
        reasoning_response_from_dict(payload)


def test_a27_search_without_citable_evidence_sends_nothing_to_the_judge(opener) -> None:
    """With `RECALL_SEARCH_EVIDENCE=off`, `recall_search` lists no citable passages, so it makes
    no judge call and reports `not_checked`; `recall_evidence` still judges its own bundle. The
    control, search evidence on, makes the call for both tools.
    """
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    search, evidence = _both(["ok", "ok"], env={**ON, "RECALL_SEARCH_EVIDENCE": "off"})
    assert search.evidence is None
    assert search.query_support == QuerySupport(), "recall_search judged evidence it does not cite"
    assert len(fake.bodies) == 1, "recall_search sent passages to the judge"
    assert evidence.query_support.status == "stated", "recall_evidence stopped judging its bundle"

    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    search, evidence = _both(["ok", "ok"], env=ON)
    assert search.evidence is not None and search.evidence.citable == ["c0", "c1"]
    assert search.query_support.status == "stated", "the control made no judge call"
    assert len(fake.bodies) == 2


def test_a28_the_judge_posts_to_the_shared_openrouter_endpoint(opener) -> None:
    """FA-1-8 (CCA deferred pass on PR 1535, fix audit): the judge's request URL is OpenRouter's
    chat completions endpoint, built from the `OPENROUTER_BASE_URL` it shares with the answer
    provider, so a judge that builds or pins its own URL is caught.
    """
    fake = opener('{"stated": true, "confidence": 90}')
    assert _judge(["ok"]).status == "stated"
    assert fake.urls == [f"{OPENROUTER_BASE_URL}/chat/completions"], fake.urls
    assert fake.urls == ["https://openrouter.ai/api/v1/chat/completions"], fake.urls


ADMIT = {**ON, "RECALL_ANSWERABILITY_JUDGE_MODE": "admit"}


def _admitted(verdicts, env=ON, max_items=5):
    transport = answerability.resolve_answerability_judge(env)
    assert transport is not None
    return answerability.admitted(_result(verdicts), max_items, transport)


def test_a29_admit_mode_is_rejected_and_bad_settings_refuse() -> None:
    """A29: no setting means `annotate`; removed admission mode and unknown modes are rejected.
    red_proofs.toml#answerability-admit-needs-the-judge"""
    assert answerability.answerability_mode({}) == "annotate"
    assert answerability.answerability_mode(ON) == "annotate"
    def refusal(check, env) -> str:
        try:
            check(env)
        except ValueError as exc:
            return str(exc)
        return "accepted"

    mode = answerability.answerability_mode
    assert "must be one of" in refusal(mode, {**ON, "RECALL_ANSWERABILITY_JUDGE_MODE": "admti"})
    assert "must be one of" in refusal(mode, ADMIT), "removed admission mode was accepted"
    assert "must be one of" in refusal(_validate_runtime_options, ADMIT), \
        "the server accepted the removed admission mode"


def test_a30_stated_never_admits_threshold_refusals(opener) -> None:
    """A30: a `stated` verdict annotates the result but cannot promote `low_confidence` hits.
    red_proofs.toml#answerability-admit-only-low-confidence"""
    fake = opener('{"stated": true, "confidence": 95}')
    result = _gated(["low_confidence", "superseded", "low_confidence"])
    assert {hit.chunk.id: hit.verdict for hit in result.hits} == {
        "c0": "low_confidence", "c1": "superseded", "c2": "low_confidence"}
    assert result.abstained
    assert result.query_support.status == "stated"
    assert result.query_support_chunk_ids == ("c0", "c1", "c2")
    (body,) = fake.bodies
    assert [item["chunk_id"] for item in json.loads(body["messages"][1]["content"])["evidence"]] == [
        "c0", "c1", "c2"], "the judge did not read every top hit"


def test_a31_any_other_verdict_changes_nothing_but_query_support(opener) -> None:
    """A31: `not_stated`, `failed` and `unparsed` admit nothing: verdicts and abstention stand, and
    `query_support` reports the verdict on the hits judged.
    red_proofs.toml#answerability-admit-only-on-stated"""
    opener('{"stated": false, "confidence": 97}')
    result = _admitted(["low_confidence", "low_confidence"])
    assert [hit.verdict for hit in result.hits] == ["low_confidence", "low_confidence"]
    assert result.abstained and result.query_support.status == "not_stated"
    opener(OSError("connection reset"))
    result = _admitted(["low_confidence"])
    assert result.hits[0].verdict == "low_confidence" and result.abstained
    assert result.query_support.status == "failed"


def test_a32_no_threshold_refusal_or_no_certified_trust_means_no_call(opener) -> None:
    """A32: top hits with no `low_confidence` send nothing; nor does a result that is not
    `trusted`, whose threshold is not certified. red_proofs.toml#answerability-admit-trusted-only"""
    fake = opener()
    transport = answerability.resolve_answerability_judge(ON)
    plain = _result(["ok", "superseded"])
    assert answerability.admitted(plain, 5, transport) is plain
    degraded = replace(_result(["low_confidence"]), trust_state="degraded")
    assert answerability.admitted(degraded, 5, transport) is degraded
    beyond = _result(["superseded", "low_confidence"])
    assert answerability.admitted(beyond, 1, transport) is beyond, "a hit past max_items was judged"
    assert fake.bodies == []


def test_a33_removed_admit_mode_refuses_and_gate_judges_once_each(opener) -> None:
    """A33: removed admission mode refuses; gate judges each retrieval once and leaves low hits
    refused even when the judge says they state the answer.
    red_proofs.toml#answerability-admit-reaches-retrieval and
    red_proofs.toml#answerability-admit-judged-once"""
    fake = opener()
    search, evidence = _both(["low_confidence", "low_confidence"], env=ON)
    assert search.abstained and evidence.decision == "abstain"
    assert fake.bodies == [], "annotate mode judged a result with nothing citable"
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    with pytest.raises(ValueError, match="must be one of"):
        answerability.answerability_mode(ADMIT)
    search, evidence = _both(["low_confidence", "low_confidence"], env=GATE)
    assert search.abstained, "recall_search promoted low confidence hits"
    assert [hit.verdict for hit in search.hits] == ["low_confidence", "low_confidence"]
    assert evidence.decision == "abstain" and list(evidence.items) == []
    assert len(fake.bodies) == 2, f"{len(fake.bodies)} judge calls for two retrievals"

    # A judged result is reused when the same passages are prepared for a bundle.
    fake = opener('{"stated": true, "confidence": 90}')
    transport = answerability.resolve_answerability_judge(ON)
    assert transport is not None
    result = answerability.judged(_result(["ok"]), 5, transport)
    judged_count = len(fake.bodies)
    answerability.judged(result, 5, transport)
    assert len(fake.bodies) == judged_count == 1, "a judged result was sent to the judge twice"
    answerability.judged_bundle(
        build_evidence_bundle(result, EvidencePolicy(max_items=5)), "q?", transport
    )
    assert len(fake.bodies) == judged_count == 1, "judged passages were sent to the judge twice"

    # A bundle also keeps its verdict when passed through its own judging helper again.
    fake = opener('{"stated": true, "confidence": 90}')
    bundle = build_evidence_bundle(_result(["ok"]), EvidencePolicy(max_items=5))
    judged = answerability.judged_bundle(bundle, "q?", transport)
    judged_count = len(fake.bodies)
    answerability.judged_bundle(judged, "q?", transport)
    assert len(fake.bodies) == judged_count == 1, "a judged bundle was sent to the judge twice"


def _disagreements(caplog) -> list:
    return [record for record in caplog.records
            if record.name == "recall.answerability" and hasattr(record, "judged")]


def _one_disagreement(caplog):
    records = _disagreements(caplog)
    assert len(records) == 1, f"{len(records)} disagreement records, expected one"
    return records[0]


def test_a34_a_not_stated_verdict_on_passed_evidence_is_logged_without_text(opener, caplog) -> None:
    """A34: when the judge says `not_stated` about evidence the confidence threshold passed, one
    record names the generation, a hash of the query and each judged hit's id, confidence and
    verdict, and carries no query or chunk text. A `stated` verdict, or `not_stated` on hits the
    threshold refused, records nothing. Every judging path logs: `judged`, `judged_bundle` and
    `admitted`. red_proofs.toml#answerability-logs-a-disagreement"""
    caplog.set_level("INFO", logger="recall.answerability")
    transport = answerability.resolve_answerability_judge(ON)
    assert transport is not None
    opener('{"stated": false, "confidence": 2}')
    answerability.judged(_result(["ok", "superseded", "ok"]), 5, transport)
    record = _one_disagreement(caplog)
    assert record.generation == "gen-7"
    assert record.query_sha256 == hashlib.sha256(b"q?").hexdigest()
    assert record.judged == [{"chunk_id": "c0", "confidence": 0.9, "verdict": "ok"},
                             {"chunk_id": "c2", "confidence": 0.9, "verdict": "ok"}]
    assert "q?" not in record.getMessage() and "text " not in str(record.__dict__)

    caplog.clear()
    opener('{"stated": true, "confidence": 90}', '{"stated": false, "confidence": 4}')
    answerability.judged(_result(["ok"]), 5, transport)
    answerability.admitted(_result(["low_confidence"]), 5, transport)
    assert _disagreements(caplog) == [], "a verdict that agrees with the threshold was logged"

    opener('{"stated": false, "confidence": 4}')
    answerability.admitted(_result(["ok", "low_confidence"]), 5, transport)
    record = _one_disagreement(caplog)
    assert [row["verdict"] for row in record.judged] == ["ok", "low_confidence"]

    caplog.clear()
    opener('{"stated": false, "confidence": 4}')
    bundle = build_evidence_bundle(_result(["ok"]), EvidencePolicy(max_items=5))
    answerability.judged_bundle(bundle, "q?", transport)
    record = _one_disagreement(caplog)
    assert record.judged == [{"chunk_id": "c0", "confidence": 0.9, "verdict": "ok"}]


GATE = {**ON, "RECALL_ANSWERABILITY_JUDGE_MODE": "gate"}


def _gated(verdicts, max_items=5):
    transport = answerability.resolve_answerability_judge(ON)
    assert transport is not None
    return answerability.admitted(_result(verdicts), max_items, transport, veto=True)


def test_a35_gate_mode_needs_the_judge() -> None:
    """A35: `gate` refuses to start with the judge off.
    red_proofs.toml#answerability-gate-needs-the-judge"""
    assert answerability.answerability_mode(GATE) == "gate"
    gate_alone = {"RECALL_ANSWERABILITY_JUDGE_MODE": "gate"}
    for check in (answerability.answerability_mode, _validate_runtime_options):
        try:
            check(gate_alone)
            refusal = "accepted"
        except ValueError as exc:
            refusal = str(exc)
        assert "gate needs RECALL_ANSWERABILITY_JUDGE=1" in refusal, \
            f"{check.__name__} accepted gate mode with the judge off"


def test_a36_not_stated_withholds_the_ok_hits_it_read(opener) -> None:
    """A36: in `gate` mode a `not_stated` verdict on top hits that the threshold passed turns each
    `ok` among them `not_stated`, leaves the other refusals alone, and abstains with the judge's
    reason; the judge read every top hit. red_proofs.toml#answerability-gate-vetoes-not-stated"""
    fake = opener('{"stated": false, "confidence": 95}')
    result = _gated(["ok", "superseded", "ok"])
    assert {hit.chunk.id: hit.verdict for hit in result.hits} == {
        "c0": "not_stated", "c1": "superseded", "c2": "not_stated"}, "the veto did not withhold"
    assert result.abstained and result.reason == NOT_STATED_REASON
    assert result.decision_state == "no_supporting_evidence"
    assert result.query_support.status == "not_stated"
    assert result.query_support_chunk_ids == ("c0", "c2", "c1")
    (body,) = fake.bodies
    assert [item["chunk_id"] for item in json.loads(body["messages"][1]["content"])["evidence"]] == [
        "c0", "c2", "c1"], "the judge did not read every top hit"


def test_a37_a_fault_or_an_unjudged_hit_never_withholds(opener) -> None:
    """A37: `failed` and `unparsed` withhold nothing (a judge fault leaves the threshold's decision
    standing), and an `ok` hit past `max_items`, which the judge did not read, keeps the result
    answering. red_proofs.toml#answerability-gate-only-on-not-stated and
    red_proofs.toml#answerability-gate-keeps-unjudged-ok"""
    opener(OSError("connection reset"))
    result = _gated(["ok", "ok"])
    assert [hit.verdict for hit in result.hits] == ["ok", "ok"], "a judge fault withheld answers"
    assert not result.abstained and result.query_support.status == "failed"
    opener("no json here", "still none", "nor here")
    result = _gated(["ok"])
    assert result.hits[0].verdict == "ok" and result.query_support.status == "unparsed"
    opener('{"stated": false, "confidence": 95}')
    result = _gated(["ok", "ok"], max_items=1)
    assert [hit.verdict for hit in result.hits] == ["ok", "not_stated"]
    assert not result.abstained and result.reason == "", "an unjudged ok hit stopped answering"


def test_a38_stated_on_answering_hits_changes_only_query_support(opener) -> None:
    """A38: in `gate` mode a `stated` verdict on top hits the threshold passed changes no verdict;
    and no refusal is promoted."""
    opener('{"stated": true, "confidence": 95}')
    result = _gated(["ok", "superseded"])
    assert [hit.verdict for hit in result.hits] == ["ok", "superseded"] and not result.abstained
    assert result.query_support.status == "stated"
    fake = opener()
    plain = _result(["ok", "ok"])
    assert _admitted(["ok", "ok"]) == plain and fake.bodies == []


def test_a39_gate_mode_reaches_search_and_evidence_once_each(opener) -> None:
    """A39: gate mode never promotes refused hits, and withholds confident hits the judge says do
    not state the answer, with ONE judge call per retrieval.
    red_proofs.toml#answerability-gate-reaches-retrieval"""
    stated = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    search, evidence = _both(["low_confidence", "low_confidence"], env=GATE)
    assert search.abstained and evidence.decision == "abstain"
    assert [hit.verdict for hit in search.hits] == ["low_confidence", "low_confidence"]
    assert len(stated.bodies) == 2
    fake = opener('{"stated": false, "confidence": 90}', '{"stated": false, "confidence": 90}')
    search, evidence = _both(["ok", "ok"], env=GATE)
    assert search.abstained, "recall_search answered from hits the judge withheld"
    assert [hit.verdict for hit in search.hits] == ["not_stated", "not_stated"]
    assert search.evidence is not None and search.evidence.citable == []
    assert evidence.decision == "abstain" and list(evidence.items) == []
    assert len(fake.bodies) == 2, f"{len(fake.bodies)} judge calls for two retrievals"


def test_search_and_its_judge_skip_provenance_cards(opener, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#search-materializes-unused-provenance-cards"""
    built = evidence_core.cards_from_trusted_result
    card_builds: list[TrustedResult] = []

    def record_build(result: TrustedResult) -> tuple[EvidenceCard, ...]:
        card_builds.append(result)
        return built(result)

    def with_facts(result: TrustedResult) -> TrustedResult:
        facts = [{"subject": "project", "predicate": "status", "object": "open"}]
        hits = [
            replace(hit, chunk=replace(hit.chunk, metadata={**hit.chunk.metadata, "facts": facts}))
            for hit in result.hits
        ]
        return replace(result, hits=hits)

    test_search_evidence._transform_fake_result(monkeypatch, with_facts)
    monkeypatch.setattr(evidence_core, "cards_from_trusted_result", record_build)
    transport = opener('{"stated": true, "confidence": 95}', '{"stated": true, "confidence": 95}')
    search, evidence = _both(["ok", "superseded", "ok"], env=ON)

    assert search.evidence is not None
    assert search.evidence.citable == [item.chunk_id for item in evidence.items] == ["c0", "c2"]
    assert [card.chunk_id for card in evidence.cards] == ["c0", "c2"]
    assert search.query_support.status == evidence.query_support.status == "stated"
    assert len(transport.bodies) == 2
    assert len(card_builds) == 1


def test_answerability_veto_advice_describes_unsupported_evidence(opener) -> None:
    """red_proofs.toml#answerability-gate-evidence-advice-misstates-abstention
    red_proofs.toml#answerability-gate-search-advice-misstates-abstention
    """
    opener('{"stated": false, "confidence": 90}', '{"stated": false, "confidence": 90}')
    search, evidence = _both(["ok", "ok"], env=GATE)

    assert search.abstained and "does not state the answer" in search.reason
    assert evidence.decision == "abstain"
    assert "No retrieved passage qualified as supporting evidence." in search.advice
    assert "No retrieved passage qualified as supporting evidence." in evidence.advice


def test_a40_recall_search_applies_gate_mode(opener, monkeypatch, capsys) -> None:
    """A40: `recall search` with `RECALL_ANSWERABILITY_JUDGE_MODE=gate` withholds hits the judge
    says do not state the answer and prints the judge's reason, after ONE judge call.
    red_proofs.toml#answerability-gate-reaches-cli"""
    _stub_cli_search(monkeypatch, GATE)
    fake = opener('{"stated": false, "confidence": 90}')
    try:
        search_cmd._cmd_search(_cli_args())
    except SystemExit as exc:
        assert exc.code == EXIT_ABSTAINED, "a search the gate left with no ok hit must exit as an abstention"
    assert len(fake.bodies) == 1, f"{len(fake.bodies)} judge calls"
    assert NOT_STATED_REASON in capsys.readouterr().out, "recall search answered from withheld hits"


SOURCE_POLICY = SourceSecurityPolicy((SourceRule("notes"),))


@pytest.mark.parametrize("env", [ON, GATE], ids=["annotate", "gate"])
@pytest.mark.parametrize(
    "caller", [None, AccessContext("alice", "t")], ids=["unidentified", "no-egress"],
)
def test_a41_a_policy_keeps_passages_from_the_judge_without_egress(opener, env, caller) -> None:
    """A41: with a source policy, a caller who may not send content off the host is answered on the
    threshold alone: nothing reaches the judge, and the reply says the evidence is not checked.
    red_proofs.toml#answerability-judge-ignores-caller-egress-bundle and
    red_proofs.toml#answerability-judge-ignores-caller-egress-gate"""
    not_stated = '{"stated": false, "confidence": 90}'
    fake = opener(not_stated, not_stated)
    search, evidence = _both(["ok", "ok"], env=env, security_policy=SOURCE_POLICY, access_context=caller)
    assert fake.bodies == [], f"{len(fake.bodies)} judge calls carried passages off the host"
    for reply in (search, evidence):
        assert (reply.query_support.status, reply.answer_check) == ("not_checked", "unconfirmed")
        assert "answerability_judge" not in reply.stage_ms, "the reply times a judge that never ran"
    assert [hit.verdict for hit in search.hits] == ["ok", "ok"] and evidence.decision == "answer"


@pytest.mark.parametrize("env", [ON, GATE], ids=["annotate", "gate"])
def test_a42_a_policy_lets_a_caller_with_egress_be_judged(opener, env) -> None:
    """A42: red_proofs.toml#answerability-judge-refuses-every-policy-caller"""
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    caller = AccessContext("alice", "t", egress_allowed=True)
    search, evidence = _both(["ok", "ok"], env=env, security_policy=SOURCE_POLICY, access_context=caller)
    assert len(fake.bodies) == 2, f"{len(fake.bodies)} judge calls for two retrievals"
    assert search.query_support.status == evidence.query_support.status == "stated"


@pytest.mark.parametrize("env", [ON, GATE], ids=["annotate", "gate"])
def test_a43_recall_search_asks_the_operator_context_before_judging(opener, monkeypatch, capsys, env) -> None:
    """A43: with a source policy, `recall search` sends passages to the judge only under
    `RECALL_EGRESS_ALLOWED=1`. red_proofs.toml#answerability-judge-ignores-cli-egress"""
    _stub_cli_search(monkeypatch, env, SOURCE_POLICY)
    monkeypatch.delenv("RECALL_EGRESS_ALLOWED", raising=False)
    fake = opener('{"stated": true, "confidence": 90}', '{"stated": true, "confidence": 90}')
    search_cmd._cmd_search(_cli_args())
    assert fake.bodies == [], "recall search sent passages off the host without egress permission"
    assert "query support: stated" not in capsys.readouterr().out
    monkeypatch.setenv("RECALL_EGRESS_ALLOWED", "1")
    search_cmd._cmd_search(_cli_args())
    assert len(fake.bodies) == 1 and "query support: stated" in capsys.readouterr().out


@pytest.mark.parametrize("env", [ON, GATE], ids=["annotate", "gate"])
def test_a44_a_caller_that_did_not_pass_the_configured_policy_is_not_judged(opener, env) -> None:
    """A44: with `RECALL_SOURCE_POLICY_FILE` set, a caller that did not pass the configured policy
    sends nothing to the judge; without the variable both tools are judged.
    red_proofs.toml#answerability-judge-ignores-unapplied-policy"""
    def ask(settings):
        fake = opener(*['{"stated": true, "confidence": 90}'] * 2)
        replies = _both(["ok", "ok"], env=settings)
        return len(fake.bodies), [reply.query_support.status for reply in replies]

    assert ask(env) == (2, ["stated", "stated"]), "without a policy both tools must reach the judge"
    calls, statuses = ask({**env, "RECALL_SOURCE_POLICY_FILE": "policy.json"})
    assert calls == 0, f"{calls} judge calls carried passages past a policy the caller did not pass"
    assert statuses == ["not_checked", "not_checked"]


@pytest.mark.parametrize(
    ("changed", "warnings"),
    [
        pytest.param({}, 1, id="stdio-policy-judge"),
        pytest.param({"RECALL_ANSWERABILITY_JUDGE_MODE": "gate"}, 1, id="stdio-policy-gate"),
        pytest.param({"RECALL_SOURCE_POLICY_FILE": ""}, 0, id="no-policy"),
        pytest.param({"RECALL_ANSWERABILITY_JUDGE": "0"}, 0, id="judge-off"),
        pytest.param({"RECALL_TRANSPORT": "streamable-http"}, 0, id="http"),
    ],
)
def test_a45_a_stdio_server_warns_once_that_a_policy_keeps_the_judge_off(
    tmp_path, monkeypatch, changed, warnings
) -> None:
    """A45: a server whose judge can never run says so once at startup, naming both variables.

    red_proofs.toml#stdio-judge-warning-never-logged, #stdio-judge-warning-ignores-the-transport,
    #stdio-judge-warning-ignores-the-policy, #stdio-judge-warning-ignores-the-switch,
    #stdio-judge-warning-overstates-egress-setting"""
    policy = tmp_path / "policy.json"
    policy.write_text('{"default_deny": true, "rules": []}', encoding="utf-8")
    settings = Settings.from_env({
        **ON, "RECALL_SOURCE_POLICY_FILE": str(policy), "RECALL_EMBEDDER": "hashing",
        "RECALL_DSN": "sqlite:///" + (tmp_path / "memory.db").as_posix(),
        "RECALL_ENV": "development", "RECALL_INDEX_MODE": "legacy", "RECALL_EMBED_CACHE": "off",
        "RECALL_LITE_AUTO_REFRESH": "0", "RECALL_INDEX_ROOT": str(tmp_path), **changed,
    })
    logged: list[str] = []
    monkeypatch.setattr(
        server_lifespan._log, "warning", lambda message, *args, **_: logged.append(message % args))

    async def serve() -> None:
        async with server_lifespan._make_lifespan(None, settings=settings)(None):
            pass

    asyncio.run(serve())
    found = [line for line in logged if "RECALL_ANSWERABILITY_JUDGE" in line]
    assert len(found) == warnings, f"expected {warnings} startup warning(s) about the judge, got {logged}"
    for line in found:
        assert "RECALL_SOURCE_POLICY_FILE" in line and "query_support" in line and "not_checked" in line
        assert "RECALL_EGRESS_ALLOWED cannot enable the judge for stdio callers" in line, (
            "the warning must scope the effect of RECALL_EGRESS_ALLOWED to the stdio judge"
        )
        assert "When a response includes query_support" in line, (
            "the warning must describe query_support only for responses that include it"
        )
