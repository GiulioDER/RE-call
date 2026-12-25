"""Replay receipts and erasure: none that names an erased id is left, whenever it is written.

A receipt holds the answer of `recall_apply_fact`, whose fact, event and evidence card ids hash the
fact's value, or of a tool whose answer names memos.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import recall.memory_lifecycle
from recall import cli
from recall.embeddings import HashingEmbedder
from recall.fact_ledger import fact_erasure_lock
from recall.index import Indexer, IndexStats
from recall.lite import LiteStore
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController, decision_payload
from recall.types import AtomicFact, Chunk
from recall_mcp import indexing, server_facts, server_ingest, server_reasoning, stale_reports_api
from recall.application.models import IndexResult
from recall.memory_lifecycle import forget_memory, withdraw_memory
from recall.memory_lifecycle_results import AmbiguousReference
from recall_mcp.auth import SCOPE_WRITE
from recall_mcp.limits import IdempotencyResultMissing
from recall_mcp.server_common import _record_mutation_result
from recall_mcp.settings import bootstrap_settings
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import DIM, DOOR, GEN, Backend, _redactor, backend as backend
from tests.test_mcp_auth_hunt_regressions import _authenticated, _IdempotentLimiter, _Registry, _run, _Token

KEY = "r1"


def _tenant_erase(backend: Backend) -> None:
    _redactor(backend).redact(everything=True, reason="tenant_erase")


def _forget(backend: Backend) -> None:
    assert forget_memory(backend.store, ["a.md"]).facts_redacted == 1


def _apply(backend: Backend, fact: AtomicFact = DOOR, request_id: str = KEY) -> dict[str, object]:
    card = evidence_card(fact, tenant=backend.tenant, generation=GEN, chunk="chunk-a.md", source="a.md")
    backend.cards.put((card,))
    return decision_payload(ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="receipt-test",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id)))


class _Limiter:
    """The Redis side of a mutation: what was cached, and which reservations were released."""

    def __init__(self, *, down: bool = False) -> None:
        self.down = down
        self.cached: list[str] = []
        self.released: list[str] = []

    async def store_idempotency_result(self, _tenant: str, _key: str, result: str, **_: object) -> None:
        self.cached.append(result)

    async def release_idempotency_reservation(self, _tenant: str, key: str) -> None:
        if self.down:
            raise ConnectionError("redis is down")
        self.released.append(key)


def _call_tool(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, between: Callable[[], object] = lambda: None,
    *, decide: Callable[[Backend], dict[str, object]] = _apply, limiter: _Limiter | None = None,
) -> tuple[dict[str, Any], _Limiter]:
    """`recall_apply_fact` as the server registers it; `between` runs once the fact is committed and
    before the tool records its receipt."""
    limiter = limiter or _Limiter()
    state = {"store": backend.store, "embedder": None, "limiter": limiter, "settings": bootstrap_settings({})}
    tools: dict[str, Any] = {}

    def tool(*, name: str, **_: object) -> Callable[[Any], Any]:
        return lambda function: tools.setdefault(name, function)

    async def require_mutation(*_args: object, **_kwargs: object) -> tuple[Any, None]:
        return backend.store, None

    def applied(*_args: object, **_kwargs: object) -> dict[str, object]:
        payload = decide(backend)
        between()
        return payload

    monkeypatch.setattr(server_facts, "apply_fact_memory", applied)
    deps = SimpleNamespace(
        require_mutation=require_mutation, record_mutation_result=_record_mutation_result,
        state=lambda _ctx: state, access_context=lambda *_: None,
    )
    server_facts._register_recall_apply_fact(cast(Any, SimpleNamespace(tool=tool)), cast(Any, deps))
    answer = asyncio.run(tools["recall_apply_fact"](
        namespace=DOOR.namespace, subject=DOOR.subject, predicate=DOOR.predicate, object=DOOR.object,
        evidence_card_ids=[], request_id=KEY, ctx=None,
    ))
    return json.loads(answer), limiter


@pytest.mark.parametrize("erase", [_tenant_erase, _forget], ids=["tenant-erase", "forget"])
def test_an_erase_before_the_receipt_is_written_leaves_no_receipt(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, erase: Callable[[Backend], None]
) -> None:
    """A fact is erased between its commit and its receipt: the caller gets the answer, no receipt and
    no cached copy names the erased ids, and the key is released so that the request can be sent again
    (`red_proofs.toml#receipt-of-an-erased-fact-is-unchecked`,
    `red_proofs.toml#receipt-of-an-erased-fact-is-stored`,
    `red_proofs.toml#receipt-of-an-erased-fact-is-stored-lite`)."""
    backend.remember("a.md", "door_code: 4512")

    answer, limiter = _call_tool(backend, monkeypatch, lambda: erase(backend))

    assert answer["allowed"] is True
    stored = backend.store.get_operation_receipt(KEY)
    assert stored is None, f"a receipt names the erased fact: {stored}"
    assert limiter.cached == [], f"the replay cache names the erased fact: {limiter.cached}"
    assert limiter.released == [KEY], "the request cannot be sent again"


def test_an_applied_fact_keeps_its_receipt(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no erase the receipt and the cached copy are kept, and the reservation is not released
    (`red_proofs.toml#receipt-of-a-held-fact-is-dropped`)."""
    backend.remember("a.md", "door_code: 4512")

    answer, limiter = _call_tool(backend, monkeypatch)

    stored = backend.store.get_operation_receipt(KEY)
    assert answer["allowed"] is True
    assert stored is not None, "an applied fact left no receipt"
    assert json.loads(stored) == answer
    assert [json.loads(copy) for copy in limiter.cached] == [answer]
    assert limiter.released == []


def _reused(backend: Backend) -> dict[str, object]:
    assert _apply(backend)["allowed"] is True
    return _apply(backend, replace(DOOR, object="9999"))


def _reserved(backend: Backend) -> dict[str, object]:
    return _apply(backend, request_id="stated:r1")


@pytest.mark.parametrize(("decide", "code"), [
    pytest.param(_reused, "REQUEST_ID_REUSED", id="reused"),
    pytest.param(_reserved, "REQUEST_ID_RESERVED", id="reserved"),
])
def test_a_refusal_the_ledger_did_not_record_keeps_no_receipt(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, decide: Callable[[Backend], dict[str, object]], code: str
) -> None:
    """It names the refused fact's id, and no event of the request says whether that was erased
    (`red_proofs.toml#receipt-of-an-unrecorded-refusal-is-stored`)."""
    answer, limiter = _call_tool(backend, monkeypatch, decide=decide)

    assert answer["decision_code"] == code
    stored = backend.store.get_operation_receipt(KEY)
    assert stored is None, f"a receipt names a fact no event of the request holds: {stored}"
    assert (limiter.cached, limiter.released) == ([], [KEY])


def test_a_failed_release_does_not_fail_an_answered_call(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fact is committed and its receipt refused; a Redis failure then changes nothing for the
    caller (`red_proofs.toml#receipt-release-failure-fails-the-call`)."""
    backend.remember("a.md", "door_code: 4512")
    failure = None
    try:
        answer, _ = _call_tool(
            backend, monkeypatch, lambda: _tenant_erase(backend), limiter=_Limiter(down=True)
        )
    except ConnectionError as exc:
        failure = exc
    assert failure is None, f"a committed fact was reported as an error: {failure}"
    assert answer["allowed"] is True


def test_a_receipt_that_could_not_be_written_is_not_cached(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store failed before it could say whether the ids are held, so no copy names them; the key is
    released, because the ledger answers a retry (`red_proofs.toml#receipt-cached-without-the-held-check`)."""
    backend.remember("a.md", "door_code: 4512")

    def fail(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("the connection was lost")

    monkeypatch.setattr(backend.store, "record_operation_receipt", fail)
    limiter = _Limiter()
    with pytest.raises(RuntimeError, match="the connection was lost"):
        _call_tool(backend, monkeypatch, limiter=limiter)
    assert limiter.cached == [], f"an unchecked copy was cached: {limiter.cached}"
    assert limiter.released == [KEY]


def test_forget_removes_receipts_without_fact_rewrites(backend: Backend) -> None:
    """Forgetting an indexed source removes its receipt even when no fact or card cites it
    (`red_proofs.toml#receipt-only-forget-skips-cleanup-lite`,
    `red_proofs.toml#receipt-only-forget-skips-cleanup-pg`)."""
    name = "meeting.md"
    backend.remember(name)
    operation = "recall_report_use"
    forgotten = json.dumps({"used": [{"source": f"/notes/{name}"}]})
    unrelated = json.dumps({"used": [{"source": "/notes/agenda.md"}]})
    assert backend.store.record_operation_receipt("forgotten", forgotten, operation=operation)
    assert backend.store.record_operation_receipt("unrelated", unrelated, operation=operation)

    result = forget_memory(backend.store, [name])

    assert (result.chunks_removed, result.facts_redacted) == (1, 0)
    stored = backend.store.get_operation_receipt("forgotten", operation=operation)
    assert stored is None, f"the erased source still has a receipt: {stored}"
    assert backend.store.get_operation_receipt("unrelated", operation=operation) == unrelated


def test_forget_matches_whole_json_receipt_values(backend: Backend) -> None:
    """A forget treats equivalent JSON strings as equal and preserves unrelated metadata
    (`red_proofs.toml#receipt-forget-accepts-equivalent-json-spellings`,
    `red_proofs.toml#receipt-forget-ignores-json-object-keys`)."""
    name = "caf\u00e9.md"
    backend.remember(name)
    assert backend.apply(DOOR, name, "fact") == "APPLIED"
    operation = "recall_report_use"
    payloads = {
        "literal-value": json.dumps({"used": [name]}, ensure_ascii=False),
        "escaped-value": json.dumps({"used": [name]}),
        "alternate-value": r'{"used":["\u0063af\u00e9.md"]}',
        "absolute-value": json.dumps({"used": [{"source": f"/notes/{name}"}]}),
        "metadata-key": json.dumps({"labels": {name: 2}}),
        "longer-value": json.dumps({"used": [f"archive/{name}"]}),
    }
    for key, payload in payloads.items():
        assert backend.store.record_operation_receipt(key, payload, operation=operation)

    assert forget_memory(backend.store, [name]).facts_redacted == 1

    for key in ("literal-value", "escaped-value", "absolute-value", "alternate-value"):
        assert backend.store.get_operation_receipt(key, operation=operation) is None, key
    for key in ("metadata-key", "longer-value"):
        assert backend.store.get_operation_receipt(key, operation=operation) == payloads[key], key


def test_forget_matches_receipt_with_nonfinite_metadata(backend: Backend) -> None:
    """A receipt can use Python's nonfinite numbers in unrelated response metadata
    (`red_proofs.toml#receipt-forget-accepts-nonfinite-metadata`)."""
    name = "weather.md"
    backend.remember(name)
    assert backend.apply(DOOR, name, "fact") == "APPLIED"
    operation = "recall_report_use"
    payload = json.dumps({"used": [name], "scores": [float("nan"), float("inf"), float("-inf")]})
    legacy = f"Archived response for {json.dumps(name)} (score unavailable: NaN)"
    assert backend.store.record_operation_receipt("scores", payload, operation=operation)
    assert backend.store.record_operation_receipt("legacy", legacy, operation=operation)

    assert forget_memory(backend.store, [name]).facts_redacted == 1

    assert backend.store.get_operation_receipt("legacy", operation=operation) == legacy
    assert backend.store.get_operation_receipt("scores", operation=operation) is None


@requires_db
def test_no_receipt_of_a_fact_is_written_while_an_erase_runs(
    monkeypatch: pytest.MonkeyPatch, make_store: Callable[[int], Any]
) -> None:
    """An erase that has not committed has already chosen the receipts it deletes, and its new ids
    are not visible: a receipt written then would survive it
    (`red_proofs.toml#receipt-written-during-an-erase`)."""
    import psycopg

    store = make_store(DIM)
    pg = Backend("pg", store, store.tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=store.tenant))
    with psycopg.connect(TEST_DSN) as eraser:
        answer, limiter = _call_tool(pg, monkeypatch, lambda: eraser.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (fact_erasure_lock(pg.tenant),)
        ))
    assert answer["allowed"] is True
    stored = store.get_operation_receipt(KEY)
    assert stored is None, f"a receipt was written while an erase ran: {stored}"
    assert limiter.released == [KEY]


STALE_TEXT = "the door code of the depot is 4512"
CURRENT_TEXT = "the door code of the depot is 9999"
MEMO = "notes/a.md"
#: Each tool whose answer names memos, with its arguments in a store holding notes/a.md and notes/b.md.
NAMING_TOOLS: dict[str, dict[str, Any]] = {
    "recall_report_use": {"task": "open the depot", "effect": "helped", "used": [MEMO]},
    "recall_report_stale": {
        "stale_source": MEMO, "replacing_source": "notes/b.md",
        "stale_quote": STALE_TEXT, "current_quote": CURRENT_TEXT,
    },
    "recall_index": {"path": "."},
    "recall_ingest": {"files": [{"name": "c.md", "content_base64": "Yw=="}]},
}
report_tools = pytest.mark.parametrize("name", ["recall_report_use", "recall_report_stale"])
index_tools = pytest.mark.parametrize("name", ["recall_index", "recall_ingest"])
by_either_spelling = pytest.mark.parametrize("spelling", ["source", "file"])


def _index_file(backend: Backend, root: Path, file: str, text: str) -> None:
    """A memo as an index of `root` leaves it: a file there, stored under its absolute path."""
    path = root / file
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    backend.store.upsert(
        [Chunk(f"chunk-{file}", str(path), text, {"file": file})], [[1.0] + [0.0] * (DIM - 1)]
    )


def _forget_memo(backend: Backend, root: Path, spelling: str) -> None:
    """Forget `MEMO` by its stored source or by the root-relative file a search shows."""
    named = str(root / MEMO) if spelling == "source" else MEMO
    assert forget_memory(backend.store, [named]).chunks_removed == 1


def _call_naming_tool(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str,
    between: Callable[[], object] = lambda: None, *, forgotten: bool = False, limiter: _Limiter | None = None,
    prepare: Callable[[], object] = lambda: None,
) -> tuple[dict[str, Any], str | None, _Limiter]:
    """One tool of `NAMING_TOOLS` as the server registers it, with its answer, receipt and limiter;
    `between` runs once its work is committed and before it records its receipt. With `forgotten`,
    `MEMO` was forgotten before the call; `prepare` runs last before it."""
    _index_file(backend, tmp_path, MEMO, STALE_TEXT)
    _index_file(backend, tmp_path, "notes/b.md", CURRENT_TEXT)
    if forgotten:
        _forget_memo(backend, tmp_path, "file")
    prepare()
    limiter = limiter or _Limiter()
    state = {
        "store": backend.store, "embedder": None, "limiter": limiter,
        "settings": bootstrap_settings({"RECALL_INDEX_ROOT": str(tmp_path)}),
    }
    tools: dict[str, Any] = {}

    def tool(*, name: str, **_: object) -> Callable[[Any], Any]:
        return lambda function: tools.setdefault(name, function)

    async def require_mutation(*_args: object, **_kwargs: object) -> tuple[Any, None]:
        return backend.store, None

    async def no_debit(*_args: object) -> None:
        return None

    def then_between(function: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: object, **kwargs: object) -> Any:
            result = function(*args, **kwargs)
            between()
            return result
        return run

    def indexed(*_args: object, **_kwargs: object) -> IndexResult:
        committed = cast(Any, SimpleNamespace(tenant=backend.tenant, held_supersessions=list))
        return indexing._index_receipt(committed, HashingEmbedder(dim=DIM), {}, IndexStats(files=1, chunks=1), None)

    found = [AmbiguousReference(memo=MEMO, reference="old.md")]
    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", lambda _store, **_kwargs: found)
    monkeypatch.setattr(server_reasoning, "report_use", then_between(server_reasoning.report_use))
    monkeypatch.setattr(server_reasoning, "report_stale", then_between(server_reasoning.report_stale))
    monkeypatch.setattr(server_ingest, "index_memory", then_between(indexed))
    monkeypatch.setattr(server_ingest, "stage_uploads", lambda *_args: ("job", tmp_path, 1))
    monkeypatch.setattr(server_ingest, "ingest_into_serving_store", then_between(indexed))
    monkeypatch.setattr(server_ingest, "_debit_ingest_bytes", no_debit)
    mcp = cast(Any, SimpleNamespace(tool=tool))
    deps = cast(Any, SimpleNamespace(
        require_mutation=require_mutation, record_mutation_result=_record_mutation_result, assistant=None,
        state=lambda _ctx: state, access_context=lambda *_args, **_kwargs: None,
        current_tenant=lambda _state: backend.tenant,
    ))
    server_reasoning._register_report_use(mcp, deps)
    server_reasoning._register_report_stale(mcp, deps)
    server_ingest._register_recall_index(mcp, deps)
    server_ingest._register_recall_ingest(mcp, deps)
    answer = asyncio.run(tools[name](**NAMING_TOOLS[name], ctx=None, idempotency_key=KEY))
    return json.loads(answer), backend.store.get_operation_receipt(KEY, operation=name), limiter


@by_either_spelling
@report_tools
def test_a_forget_before_the_receipt_is_written_leaves_no_receipt_naming_the_memo(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, spelling: str
) -> None:
    """A memo is forgotten, by either of its names, between a report's commit and its receipt: the
    caller gets the answer, no receipt and no cached copy names the memo, and the key is released
    (CCA SEC-003 of run 20261219T175109Z, SEC-001 of run 20261222T142114Z;
    `red_proofs.toml#receipt-naming-a-forgotten-memo-is-stored`,
    `red_proofs.toml#receipt-naming-a-forgotten-memo-is-stored-lite`)."""
    answer, stored, limiter = _call_naming_tool(
        backend, monkeypatch, tmp_path, name, lambda: _forget_memo(backend, tmp_path, spelling)
    )

    if name == "recall_report_stale":
        assert answer["recorded_in"] == ["sidecar", "audit_ledger"], answer
    assert stored is None, f"a receipt names the forgotten memo: {stored}"
    assert limiter.cached == [], f"the replay cache names the forgotten memo: {limiter.cached}"
    assert limiter.released == [KEY], "the request cannot be sent again"


@by_either_spelling
def test_a_forget_deletes_the_receipt_of_a_report_the_queue_named(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str
) -> None:
    """The local queue names a memo by its file, and a forget deletes receipts by its stored source, so
    a report recorded in both places carries both (CCA SEC-001 of run 20261222T142114Z;
    `red_proofs.toml#receipt-of-a-queued-report-lacks-the-stored-sources`)."""
    answer, stored, _ = _call_naming_tool(backend, monkeypatch, tmp_path, "recall_report_stale")
    assert answer["recorded_in"] == ["sidecar", "audit_ledger"], answer
    assert (answer["stale_source"], answer["replacing_source"]) == (MEMO, "notes/b.md")
    assert stored is not None, "a report of two held memos left no receipt"

    _forget_memo(backend, tmp_path, spelling)

    left = backend.store.get_operation_receipt(KEY, operation="recall_report_stale")
    assert left is None, f"the forgotten memo still has a receipt: {left}"


quoted_memos = pytest.mark.parametrize(("field", "file", "quote"), [
    pytest.param("stale_quote", MEMO, STALE_TEXT, id="stale"),
    pytest.param("current_quote", "notes/b.md", CURRENT_TEXT, id="replacing"),
])


@quoted_memos
def test_a_report_only_the_queue_took_does_not_name_a_stored_source(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, file: str, quote: str
) -> None:
    """A memo edited after its index: the queue finds the quote in the file, and the ledger's refusal
    names the memo as the caller did, since the receipt check is given no stored source (CCA ENV-002 of
    run 20261222T172209Z; `red_proofs.toml#stale-report-refusal-names-the-stored-source`)."""
    def edited_since() -> None:
        _index_file(backend, tmp_path, file, "an older text of this memo, without the quote")
        (tmp_path / file).write_text(quote, encoding="utf-8")

    answer, stored, _ = _call_naming_tool(
        backend, monkeypatch, tmp_path, "recall_report_stale", prepare=edited_since
    )

    source = str(tmp_path / file)
    assert source in backend.store.source_content_hashes() and source != file, "the two names do not differ"
    assert answer["recorded_in"] == ["sidecar"], answer
    assert source not in answer["audit_ledger"], f"the answer names a stored source: {answer}"
    assert f"{field} is not verbatim in {file} as search served it" in answer["audit_ledger"]
    assert stored is not None, "a report the queue took left no receipt"
    assert json.loads(stored) == answer


@quoted_memos
def test_a_quote_that_cannot_be_checked_is_refused_by_the_name_given(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, file: str, quote: str
) -> None:
    """No file for the queue, and a store that cannot show the memo's text
    (`red_proofs.toml#stale-report-unchecked-refusal-names-the-stored-source`)."""
    def unreadable() -> None:
        (tmp_path / file).unlink()
        read = stale_reports_api.served_text
        monkeypatch.setattr(stale_reports_api, "served_text", lambda store, source: (
            None if source == str(tmp_path / file) else read(store, source)
        ))

    with pytest.raises(ToolError) as refused:
        _call_naming_tool(backend, monkeypatch, tmp_path, "recall_report_stale", prepare=unreadable)

    reason = json.loads(str(refused.value))["reason"]
    assert reason == f"{field} cannot be checked against the served text of {file} on this server"


@pytest.mark.parametrize("forgotten", ["never", "before-call", "before-receipt"])
@index_tools
def test_an_index_receipt_does_not_name_the_ambiguous_references(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, forgotten: str
) -> None:
    """They are named by file and as authored, spellings a forget does not delete by: the answer lists
    them and its receipt does not, so it is kept whenever the declaring memo was forgotten (CCA SEC-001
    and DAT-002 of run 20261222T142114Z; `red_proofs.toml#receipt-of-recall-index-names-its-references`,
    `red_proofs.toml#receipt-of-recall-ingest-names-its-references`). The fresh answer gives rewrite
    guidance (`red_proofs.toml#receipt-message-points-at-a-dropped-list`) and the stored message
    reports the write status."""
    def between() -> None:
        if forgotten == "before-receipt":
            _forget_memo(backend, tmp_path, "file")

    answer, stored, limiter = _call_naming_tool(
        backend, monkeypatch, tmp_path, name, between, forgotten=forgotten == "before-call"
    )

    assert answer["ambiguous_references"] == [{"memo": MEMO, "reference": "old.md"}]
    assert stored is not None, "an index left no receipt"
    assert "a.md" not in stored and "old.md" not in stored, f"the receipt names a memo: {stored}"
    assert json.loads(stored) == {
        **answer,
        "message": "Indexed 1 chunk(s) from 1 file(s) into memory.",
        "ambiguous_references": [],
    }
    assert " 1 supersedes reference(s) name more than one memo;" in answer["message"], answer["message"]
    assert "ambiguous_references" not in answer["message"], f"the receipt points at a list it lacks: {stored}"
    assert limiter.cached == [stored]
    assert limiter.released == []


@report_tools
def test_a_receipt_naming_a_memo_indexed_again_is_kept(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """A memo forgotten once and indexed again is held, so the receipt naming it is kept
    (`red_proofs.toml#receipt-naming-a-memo-indexed-again-is-dropped`,
    `red_proofs.toml#receipt-naming-a-memo-indexed-again-is-dropped-lite`)."""
    _index_file(backend, tmp_path, MEMO, STALE_TEXT)
    _forget_memo(backend, tmp_path, "file")

    answer, stored, limiter = _call_naming_tool(backend, monkeypatch, tmp_path, name)

    assert stored is not None, "a receipt naming a memo the store holds was dropped"
    assert json.loads(stored) == answer
    assert [json.loads(copy) for copy in limiter.cached] == [answer]
    assert limiter.released == []


@by_either_spelling
def test_a_receipt_naming_a_memo_withdrawn_after_its_prune_is_refused(
    backend: Backend, tmp_path: Path, spelling: str
) -> None:
    """A pruned memo that left a supersession record can still be withdrawn, though it has no rows left
    (CCA SEC-001 of run 20261222T142114Z;
    `red_proofs.toml#receipt-naming-a-withdrawn-pruned-memo-is-stored`)."""
    indexer = Indexer(backend.store, HashingEmbedder(dim=DIM))
    memo = tmp_path / "new.md"
    memo.write_text("---\nsupersedes: old.md\n---\n# New\n\n" + CURRENT_TEXT, encoding="utf-8")
    for file in ("old.md", "b.md", "c.md"):
        (tmp_path / file).write_text(f"# {file}\n\n{STALE_TEXT}", encoding="utf-8")
    indexer.index_path(tmp_path)
    source = str(memo.resolve())
    memo.unlink()
    assert indexer.index_path(tmp_path).deleted == 1
    result = json.dumps({"used": [source], "wrong": []})
    assert backend.store.record_operation_receipt("pruned", result, held_sources=[source]) is True

    named = source if spelling == "source" else "new.md"
    assert withdraw_memory(backend.store, [named]).sources_withdrawn == [named]

    stored = backend.store.record_operation_receipt(KEY, result, held_sources=[source])
    assert stored is False, "a receipt naming the withdrawn memo was stored"


def _lost_connection(*_args: object, **_kwargs: object) -> bool:
    raise RuntimeError("the connection was lost")


@report_tools
def test_a_report_whose_receipt_could_not_be_written_keeps_its_reservation(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """A retry would record a use report a second time, so the key stays reserved. A stale report follows
    the same rule, although a retry adds it no second ledger row that day. No unchecked copy names the
    memo (CCA BUG-002 of run 20261222T142114Z;
    `red_proofs.toml#receipt-failure-caches-a-report`,
    `red_proofs.toml#receipt-failure-releases-a-report`)."""
    monkeypatch.setattr(backend.store, "record_operation_receipt", _lost_connection)
    limiter = _Limiter()
    with pytest.raises(RuntimeError, match="the connection was lost"):
        _call_naming_tool(backend, monkeypatch, tmp_path, name, limiter=limiter)
    assert limiter.cached == [], f"an unchecked copy was cached: {limiter.cached}"
    assert limiter.released == [], "the key of a report that may be recorded was released"


@report_tools
def test_a_retry_of_a_report_whose_receipt_failed_records_nothing_more(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """The retry reaches the server's own authorization with the key still reserved
    (CCA BUG-002 of run 20261222T142114Z; `red_proofs.toml#receipt-failure-releases-a-report`)."""
    _index_file(backend, tmp_path, MEMO, STALE_TEXT)
    _index_file(backend, tmp_path, "notes/b.md", CURRENT_TEXT)
    pending: set[str] = set()
    recorded: list[object] = []

    class Registry(_Registry):
        def get(self, tenant: str) -> Any:
            return backend.store

    class Limiter(_IdempotentLimiter):
        async def check(self, tenant: str, key: str, cost: float = 1.0, **kwargs: Any) -> None:
            request = kwargs.get("idempotency_key")
            if request in pending:
                raise IdempotencyResultMissing(request)
            if request:
                pending.add(request)

        async def release_idempotency_reservation(self, tenant: str, idempotency_key: str) -> None:
            pending.discard(idempotency_key)

    append = backend.store.append_audit_event

    def counted(event: object, *args: Any, **kwargs: Any) -> Any:
        recorded.append(event)
        return append(event, *args, **kwargs)

    monkeypatch.setattr(backend.store, "append_audit_event", counted)
    state = {**_authenticated(Registry(), Limiter()), "store": backend.store}
    token = _Token([SCOPE_WRITE], backend.tenant)
    with monkeypatch.context() as fault:
        fault.setattr(backend.store, "record_operation_receipt", _lost_connection)
        with pytest.raises(RuntimeError, match="the connection was lost"):
            _run(name, state, fault, token, idempotency_key=KEY, **NAMING_TOOLS[name])
    assert len(recorded) == 1, "the report was not committed before its receipt failed"

    retried = json.loads(_run(name, state, monkeypatch, token, idempotency_key=KEY, **NAMING_TOOLS[name]))

    assert len(recorded) == 1, f"the retry recorded the report again: {recorded}"
    assert retried["status"] == "reconciliation_required"


def test_a_receipt_naming_a_memo_never_indexed_is_kept(backend: Backend) -> None:
    """A stale report can name files the local queue read and the store never held
    (`red_proofs.toml#receipt-naming-a-memo-never-indexed-is-dropped`,
    `red_proofs.toml#receipt-naming-a-memo-never-indexed-is-dropped-lite`)."""
    result = json.dumps({"stale_source": "loose.md"})
    stored = backend.store.record_operation_receipt(KEY, result, held_sources=["loose.md"])
    assert stored is True, "a receipt naming a memo no forget recorded was dropped"
    assert backend.store.get_operation_receipt(KEY) == result


@requires_db
@pytest.mark.parametrize("backend", ["pg"], indirect=True)
def test_no_receipt_naming_a_memo_is_written_while_an_erase_runs(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An erase that has not committed has already chosen the receipts it deletes
    (`red_proofs.toml#receipt-written-during-an-erase`)."""
    import psycopg

    with psycopg.connect(TEST_DSN) as eraser:
        _, stored, limiter = _call_naming_tool(backend, monkeypatch, tmp_path, "recall_report_use", lambda: eraser.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (fact_erasure_lock(backend.tenant),)
        ))
    assert stored is None, f"a receipt was written while an erase ran: {stored}"
    assert limiter.released == [KEY]


def test_a_tenant_erase_with_nothing_to_redact_deletes_the_receipts(backend: Backend) -> None:
    """A tenant whose values are already erased, or that never had one, still loses every receipt
    (`red_proofs.toml#fact-ledger-empty-erase-keeps-the-delivery-error`,
    `red_proofs.toml#tenant-erase-with-an-empty-plan-keeps-receipts-lite`)."""
    _tenant_erase(backend)
    backend.store.record_operation_receipt(KEY, json.dumps({"files": 1}), operation="recall_index")

    report = _redactor(backend).redact(everything=True, reason="tenant_erase")

    stored = backend.store.get_operation_receipt(KEY)
    assert stored is None, f"a tenant erase left a receipt: {stored}"
    assert (report.receipts_deleted, report.facts_redacted) == (1, 0)


def test_a_tenant_erase_reaches_receipts_in_a_file_without_fact_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lite file that only ever indexed holds receipts and no fact table
    (`red_proofs.toml#lite-provenance-erase-skips-a-file-with-only-receipts`,
    `red_proofs.toml#provenance-erase-preview-counts-receipts`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM) as store:
        store.record_operation_receipt(KEY, json.dumps({"files": 1}), operation="recall_index")

    erase = ["--dsn", f"sqlite:///{path.as_posix()}", "provenance", "erase"]
    cli.main(erase)
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True
    assert "receipts_deleted" not in preview, "a preview that did not read the receipts counts them"
    cli.main([*erase, "--yes"])

    report = json.loads(capsys.readouterr().out)
    with LiteStore(path, dim=DIM) as store:
        stored = store.get_operation_receipt(KEY)
    assert stored is None, f"a tenant erase left a receipt: {stored}"
    assert report["receipts_deleted"] == 1, report
