"""MCP provenance and fact projection application boundary."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from recall import eval_clock
from recall.evidence import cards_from_trusted_result
from recall.fact_ledger import PostgresFactLedger
from recall.fact_retraction import served_sources
from recall.frontmatter import validity_bounds
from recall.generations import NoActiveGeneration
from recall.provenance_cards import PostgresEvidenceCardStore
from recall_mcp.evidence_cards import register_evidence_cards  # re-exported
from recall.provenance_controller import (
    ControllerDecision,
    EvidenceCardResolver,
    FactApplicationRequest,
    FactLedger,
    ProvenanceController,
    current_fact_listing,
    listing_payload,
    source_digest,
)
from recall.trust_policy import TrustPolicy
from recall.types import AtomicFact, Chunk, EvidenceCard
from recall_mcp.settings import runtime_environment

if TYPE_CHECKING:
    from recall.lite import LiteStore
    from recall.embeddings import Embedder
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore

FACT_WRITE_DSN_ENV = "RECALL_FACT_WRITE_DSN"


def _fact_write_dsn(store: PgVectorStore) -> str:
    """Resolve the isolated controller DSN, falling back for legacy single-role installs."""
    configured = runtime_environment().get(FACT_WRITE_DSN_ENV)
    return configured.strip() if configured and configured.strip() else store.dsn


def _fact_backends(store: PgVectorStore | LiteStore) -> tuple[FactLedger, EvidenceCardResolver]:
    """The ledger and card store for `store`: the lite file's own, or the PostgreSQL ones.

    A lite file serves one local client, so `RECALL_FACT_WRITE_DSN` (a separate controller role
    on PostgreSQL) has nothing to name there and is not read.
    """
    from recall.lite import LiteStore

    if isinstance(store, LiteStore):
        from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger

        return LiteFactLedger(store), LiteEvidenceCardStore(store)
    return (
        PostgresFactLedger(_fact_write_dsn(store), tenant_id=store.tenant),
        PostgresEvidenceCardStore(store.dsn, tenant_id=store.tenant),
    )


@contextmanager
def _applied_generation(store: PgVectorStore) -> Iterator[str]:
    """Pin the generation one fact application reads, and name it.

    `GenerationStore.generation_id` asks the database for the active pointer unless a snapshot pins
    it, and the steps of one application read it apart: the controller's binding, the fresh search
    (`_retrieve_trusted` takes its own snapshot), `served_sources` and the card revalidation reads.
    A promotion landing in between refused a valid fresh card as `GENERATION_MISMATCH`, or recorded
    a fact under one generation after checking its content in another (CCA audit of PR 852).
    Entering the store's own snapshot first makes every later read reuse this pin, as
    `recall_mcp.retrieval._searched_generation` does for one search.

    Only a generation store is entered. A lite store's `snapshot()` is a read transaction rolled
    back on exit, which would hold its lock around the fact ledger's writes on the same connection,
    and the legacy store has no snapshot; both answer their constant identity as before.
    """
    from recall.generation_store import GenerationStore

    if isinstance(store, GenerationStore):
        with store.snapshot() as generation_id:
            yield str(generation_id)
        return
    yield store.generation_id


@contextmanager
def _read_generation(store: PgVectorStore) -> Iterator[str | None]:
    """Pin the generation one current-facts read checks against, and name it, or None.

    The stated-fact checks of `served_sources` pin their lookups to the generation they began on,
    and the reply names a generation: read apart, a promotion between them named one generation
    and listed another's facts (CCA deferred pass over PR 946, DAT-001). On a generation store
    with nothing promoted the ledger still answers, tenant scoped, so the read runs unpinned and
    names no generation. Other stores answer their constant identity, as `_applied_generation`.
    """
    from recall.generation_store import GenerationStore

    if isinstance(store, GenerationStore):
        with ExitStack() as stack:
            try:
                generation_id: str | None = str(stack.enter_context(store.snapshot()))
            except NoActiveGeneration:
                generation_id = None
            yield generation_id
        return
    try:
        identity: str | None = store.generation_id
    except NoActiveGeneration:
        identity = None
    yield identity


def _require_access_context(
    store: PgVectorStore,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    """Refuse a policy-governed fact call whose access context does not name the store's tenant."""
    if security_policy is None:
        return
    if access_context is None or access_context.tenant != store.tenant:
        raise PermissionError("a matching source access context is required for facts")


def _readable_whole(policy: SourceSecurityPolicy, context: AccessContext, name: str) -> bool:
    """Whether the caller may read memo `name` whole: allowed, with no redaction. Structured
    values cannot safely be projected through a text redaction rule, so a redacted memo neither
    lists nor supports a fact (one rule for applying and listing, 2026-11-05 deferred pass,
    CODE-005)."""
    decision = policy.decide(name, context)
    return decision.allowed and not decision.redactions


def _chunk_digest(chunk: Chunk) -> str:
    """The chunk's declared content hash, else the digest of its text."""
    metadata = chunk.metadata or {}
    declared = metadata.get("content_hash") or metadata.get("source_digest")
    return str(declared) if isinstance(declared, str) and declared else source_digest(chunk.text)


def _metadata_links(
    graph: Mapping[str, object], metadata: Mapping[str, object], key: str
) -> tuple[str, ...]:
    """The distinct nonempty names a chunk links under `key`, graph block first."""
    raw_values = [graph.get(key, metadata.get(key, ()))]
    if key == "authored_supersedes":
        raw_values.append(metadata.get("supersedes"))
    values: list[str] = []
    for raw in raw_values:
        if isinstance(raw, str):
            raw = (raw,)
        if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
            values.extend(item for item in raw if isinstance(item, str) and item)
    return tuple(dict.fromkeys(values))


def _revalidated_card(card: EvidenceCard, chunk: Chunk | None) -> EvidenceCard | None:
    """`card` restated from its chunk as served now, or None when the chunk no longer supports one."""
    if chunk is None:
        return None
    metadata = chunk.metadata or {}
    try:
        valid_from, valid_until = validity_bounds(metadata)
    except ValueError:
        return None
    graph = metadata.get("recall_graph", {})
    if not isinstance(graph, Mapping):
        graph = {}
    raw_facts = graph.get("facts", metadata.get("facts", ()))
    structured_facts: list[AtomicFact] = []
    if isinstance(raw_facts, Sequence) and not isinstance(raw_facts, (str, bytes, bytearray)):
        for item in raw_facts:
            if isinstance(item, Mapping):
                try:
                    structured_facts.append(AtomicFact.from_payload(item))
                except (TypeError, ValueError, KeyError):
                    return None

    source = metadata.get("file") or chunk.source
    if not isinstance(source, str) or not source:
        return None
    return replace(
        card,
        card_id="",
        source=source,
        source_digest=_chunk_digest(chunk),
        valid_from=valid_from,
        valid_until=valid_until,
        structured_facts=tuple(structured_facts),
        supersession_links=_metadata_links(graph, metadata, "authored_supersedes"),
        contradiction_links=_metadata_links(graph, metadata, "authored_contradicts"),
        support_refs=_metadata_links(graph, metadata, "support_refs"),
    )


def _decision_payload(decision: ControllerDecision) -> dict[str, object]:
    """The MCP reply for one controller decision."""
    return {
        "allowed": decision.allowed,
        "decision_code": str(decision.code),
        "request_id": decision.request_id,
        "fact_id": decision.fact_id,
        "retried": decision.retried,
        "detail": decision.detail,
        "event_id": decision.event.event_id if decision.event else None,
        "evidence_card_ids": [card.card_id for card in decision.cards],
    }


def apply_fact_memory(
    store: PgVectorStore,
    embedder: Embedder,
    *,
    claim: Mapping[str, object],
    evidence_card_ids: Sequence[str],
    request_id: str,
    writer: str,
    policy: TrustPolicy | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> dict[str, object]:
    """Apply one structured fact through the external provenance controller.

    With a source policy the caller's access context must name this store's tenant, as for
    `current_facts_memory`, or the call raises `PermissionError` before anything is read; a card
    is then the caller's to cite only when its memo is readable whole (`_readable_whole`)."""
    _require_access_context(store, security_policy, access_context)
    fact = AtomicFact.from_payload(dict(claim))
    request = FactApplicationRequest(fact, tuple(evidence_card_ids), request_id)
    ledger, card_store = _fact_backends(store)
    chunks: dict[str, Chunk | None] = {}

    def chunk_for(card: EvidenceCard) -> Chunk | None:
        """The card's chunk, read once per controller pass: the controller revalidates a card and
        then checks its digest, and both ask for the same chunk under the pass's erasure lock."""
        if card.chunk_id not in chunks:
            chunks[card.chunk_id] = store.chunk_by_id(card.chunk_id)
        return chunks[card.chunk_id]

    def revalidate_card(card: EvidenceCard) -> EvidenceCard | None:
        return _revalidated_card(card, chunk_for(card))

    def current_digest(card: EvidenceCard) -> str | None:
        chunk = chunk_for(card)
        return None if chunk is None else _chunk_digest(chunk)

    def fresh_search(_fact: AtomicFact, _request: FactApplicationRequest) -> Sequence[str]:
        from recall_mcp.retrieval import _retrieve_trusted

        # The second pass runs under its own erasure lock, after a forget may have erased a chunk
        # the first pass read.
        chunks.clear()
        query = f"{_fact.subject} {_fact.predicate} {json.dumps(_fact.object, ensure_ascii=False)}"
        retrieval = _retrieve_trusted(
            store,
            embedder,
            query,
            None,
            k=10,
            calibration=None,
            policy=policy,
            security_policy=security_policy,
            access_context=access_context,
        )
        cards = cards_from_trusted_result(retrieval.result)
        register_evidence_cards(cards, store=store)
        return tuple(card.card_id for card in cards)

    card_permitted = None
    if security_policy is not None:
        assert access_context is not None
        source_policy, context = security_policy, access_context

        def card_permitted(card: EvidenceCard) -> bool:
            return _readable_whole(source_policy, context, card.source)

    with _applied_generation(store) as generation_id:
        controller = ProvenanceController(
            tenant_id=store.tenant,
            generation_id=generation_id,
            cards=card_store,
            ledger=ledger,
            source_digest_for=current_digest,
            card_revalidator=revalidate_card,
            fresh_search=fresh_search,
            writer=writer,
            # Strict: a stated fact whose content cannot be checked must refuse the write, not
            # drop out of the conflict set (`served_sources`).
            served_sources=served_sources(store, strict=True),
            card_permitted=card_permitted,
        )
        cards_read = (
            card_store.one_connection()
            if isinstance(card_store, PostgresEvidenceCardStore)
            else nullcontext()
        )
        with cards_read:
            decision = controller.apply_fact(request)
    return _decision_payload(decision)


def current_facts_memory(
    store: PgVectorStore, *, as_of: datetime | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> dict[str, object]:
    """Return the ledger's deterministic current fact projection for this tenant.

    A fact none of whose memos the store serves now (deleted, pruned, or left out of the active
    generation) is not listed, and is listed again when a memo returns
    (`recall.fact_retraction`). A fact lists its memos in `sources`. Facts that conflict, with no
    supersession between their memos, are listed under `contested` and not under `facts`
    (`recall.provenance_controller.split_contested`).

    `served_state` says how far the answer was checked against what the store serves: `ok`,
    `degraded` when a lookup failed (each named in `served_lookups_failed`: a failed `presence` or
    `supersession` check hides nothing it would have hidden, a failed `admission` or `content`
    check lists no stated fact), or `unchecked` for a store with no lookup, read as the ledger
    alone. Added for review of PR 946, so a client can tell a quiet answer from an incomplete one.
    """
    _require_access_context(store, security_policy, access_context)
    instant = as_of or eval_clock.now() or datetime.now(UTC)
    failures: list[str] = []
    with _read_generation(store) as generation_id:
        served = served_sources(store, failures=failures)
        ledger = _fact_backends(store)[0]
        # The listing rule and its payload are shared with `recall provenance current`
        # (`recall.provenance_controller.current_fact_listing`), so the two cannot disagree.
        events, evidence = current_fact_listing(ledger, store.tenant, instant, served)
    permitted = None
    if security_policy is not None:
        assert access_context is not None
        policy, context = security_policy, access_context

        def permitted(name: str) -> bool:
            return _readable_whole(policy, context, name)

    return {
        "tenant_id": store.tenant,
        "generation_id": generation_id,
        "as_of": instant.isoformat(),
        **listing_payload(events, evidence, permitted),
        "served_state": "unchecked" if served is None else ("degraded" if failures else "ok"),
        "served_lookups_failed": list(failures),
    }
