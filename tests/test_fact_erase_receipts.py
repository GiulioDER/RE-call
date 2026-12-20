"""Replay receipts and erasure: none that names an erased id is left, whenever it is written.

A receipt holds the answer of `recall_apply_fact`, whose fact, event and evidence card ids hash the
fact's value.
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

from recall import cli
from recall.fact_ledger import fact_erasure_lock
from recall.lite import LiteStore
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController, decision_payload
from recall.types import AtomicFact
from recall_mcp import server_facts
from recall.memory_lifecycle import forget_memory
from recall_mcp.server_common import _record_mutation_result
from recall_mcp.settings import bootstrap_settings
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import DIM, DOOR, GEN, Backend, _redactor, backend as backend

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
