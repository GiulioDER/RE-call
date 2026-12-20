"""Provenance and fact projection operations for CLI and MCP."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from recall import eval_clock
from recall.evidence import _evidence_links, cards_from_trusted_result, evidence_source_digest
from recall.fact_ledger import PostgresFactLedger
from recall.fact_observations import (
    Observation,
    ObservationStore,
    PostgresObservationStore,
    SQLiteObservationStore,
)
from recall.fact_probes import (
    LOCAL_PROBE_KEY_ENV,
    PROBE_MIN_INTERVAL_S,
    PROBE_REGISTRY_ENV,
    ProbeError,
    ProbeKeyReadError,
    ProbeRegistryReadError,
    capture,
    load_registry,
    read_key,
    verify_signed,
)
from recall.fact_projection import fact_conflict_key
from recall.fact_retraction import FACT_WRITE_DSN_ENV as FACT_WRITE_DSN_ENV
from recall.fact_retraction import (
    fact_backend_for,
    fact_write_dsn_for,
    fact_write_targets,
    served_sources,
)
from recall.frontmatter import validity_bounds
from recall.generations import NoActiveGeneration
from recall.observability import get_logger
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import (
    EvidenceCardResolver,
    FactApplicationRequest,
    FactLedger,
    ProvenanceController,
    current_fact_listing,
    decision_payload,
    erasure_lock_for,
    listing_payload,
)
from recall.trust_policy import TrustPolicy
from recall.types import AtomicFact, Chunk, EvidenceCard
from recall.application.evidence_cards import register_evidence_cards  # re-exported
from recall._env import runtime_environment

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite import LiteStore
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore

_log = get_logger("provenance")

#: This server process: one stdio client session, recorded on the observations it captures.
_SESSION_ID = f"proc_{uuid.uuid4().hex}"


def _fact_write_dsn(store: PgVectorStore) -> str:
    """Return the validated controller DSN, falling back for legacy single-role installs."""
    return fact_write_dsn_for(store.dsn, runtime_environment())


@lru_cache(maxsize=32)
def _fact_backend_dsns(serving_dsn: str, controller_dsn: str) -> tuple[str, str]:
    return fact_write_targets(serving_dsn, {FACT_WRITE_DSN_ENV: controller_dsn})


def _fact_backends(
    store: PgVectorStore | LiteStore,
) -> tuple[FactLedger, EvidenceCardResolver, ObservationStore]:
    """The ledger, card store and observation table (`recall.fact_observations`) for `store`:
    the lite file's own, or the PostgreSQL ones, the observations written through the controller
    role as the ledger is.

    A lite file serves one local client, so `RECALL_FACT_WRITE_DSN` (a separate controller role
    on PostgreSQL) has nothing to name there and is not read.
    """
    from recall.lite import LiteStore

    if isinstance(store, LiteStore):
        from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger

        return LiteFactLedger(store), LiteEvidenceCardStore(store), SQLiteObservationStore(store)
    controller_dsn, serving_dsn = _fact_backend_dsns(
        store.dsn, runtime_environment().get(FACT_WRITE_DSN_ENV, "").strip()
    )
    return (
        fact_backend_for(store, PostgresFactLedger, controller_dsn),
        fact_backend_for(store, PostgresEvidenceCardStore, serving_dsn),
        fact_backend_for(store, PostgresObservationStore, controller_dsn),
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
    `recall.application.retrieval._searched_generation` does for one search.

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
        source_digest=evidence_source_digest(chunk),
        valid_from=valid_from,
        valid_until=valid_until,
        structured_facts=tuple(structured_facts),
        supersession_links=_evidence_links(graph, metadata, "authored_supersedes"),
        contradiction_links=_evidence_links(graph, metadata, "authored_contradicts"),
        support_refs=_evidence_links(graph, metadata, "support_refs"),
    )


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
    ledger, card_store, observations = _fact_backends(store)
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
        return None if chunk is None else evidence_source_digest(chunk)

    def fresh_search(_fact: AtomicFact, _request: FactApplicationRequest) -> Sequence[str]:
        from recall.application.trusted_retrieval import _retrieve_trusted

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
        register_evidence_cards(cards, store=store, controller_ledger=ledger)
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
            served_sources=served_sources(store, strict=True, env=runtime_environment()),
            card_permitted=card_permitted,
            observations=lambda fact: observations.rows(fact_conflict_key(fact)),
        )
        cards_read = (
            card_store.one_connection()
            if isinstance(card_store, PostgresEvidenceCardStore)
            else nullcontext()
        )
        with cards_read:
            decision = controller.apply_fact(request)
    return decision_payload(decision)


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
        served = served_sources(store, failures=failures, env=runtime_environment())
        ledger, _cards, observation_rows = _fact_backends(store)
        latest: dict[str, datetime] = {}
        events, evidence = current_fact_listing(ledger, store.tenant, instant, served, latest)
        observations = observation_rows.rows()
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
        **listing_payload(events, evidence, permitted, observations, latest),
        "served_state": "unchecked" if served is None else ("degraded" if failures else "ok"),
        "served_lookups_failed": list(failures),
    }


def observe_fact_memory(
    store: PgVectorStore,
    *,
    probe_id: str = "",
    signed: str = "",
    writer: str,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> dict[str, object]:
    """Record one captured observation and check the facts of its key.

    With `probe_id` the server runs the probe the operator registered under that id
    (`RECALL_PROBE_REGISTRY`) and records it as `captured-server`. With `signed` it records the
    `captured-local` observation `recall observe` measured on the owner's workstation, once it
    verifies under `RECALL_LOCAL_PROBE_KEY_FILE` (`recall.fact_probes.verify_signed`). Either way
    the probe, its parser, its fact key and its value are never the caller's. The answer names the
    observation and, for its key, the facts it fits (`fits`) and the ones it or an earlier live
    observation refutes (`refuted`), as `recall_current_facts` lists them now. An observation that
    is not for this tenant, comes from a probe that ran in the last minute, or could not be
    measured, parsed or verified records nothing and says why under `error`.
    """
    _require_access_context(store, security_policy, access_context)
    now = eval_clock.now() or datetime.now(UTC)
    cooldown = timedelta(seconds=PROBE_MIN_INTERVAL_S)
    try:
        ledger, _cards, observations = _fact_backends(store)
        measured = _measured(
            store, observations, probe_id=probe_id, signed=signed, writer=writer, now=now, cooldown=cooldown,
        )
        since = measured.recorded_at - cooldown
        on_postgres = isinstance(observations, PostgresObservationStore)
        with erasure_lock_for(ledger, shared=True) if on_postgres else nullcontext():
            rows = observations.rows(measured.key)
            if any(row.observation_id == measured.observation_id for row in rows):
                raise ProbeError(f"observation {measured.observation_id} is already recorded")
            if any(row.probe == measured.probe and row.recorded_at > since for row in rows):
                raise ProbeError(f"probe {measured.probe!r} ran less than {PROBE_MIN_INTERVAL_S} s ago")
            observation = observations.append(measured)
    except ProbeError as exc:
        return {"recorded": False, "probe": probe_id or None, "error": str(exc)}
    listing = current_facts_memory(
        store, as_of=observation.recorded_at, security_policy=security_policy, access_context=access_context
    )

    def of_key(name: str) -> list[dict[str, Any]]:
        entries = cast(list[dict[str, Any]], listing[name])
        return [entry for entry in entries if _keyed(entry, observation.key)]

    return {
        "recorded": True,
        "observation": observation.to_payload(),
        "fits": of_key("facts"),
        "refuted": of_key("refuted"),
        "contested": of_key("contested"),
    }


def _measured(
    store: PgVectorStore, observations: ObservationStore, *,
    probe_id: str, signed: str, writer: str, now: datetime, cooldown: timedelta,
) -> Observation:
    """The observation `probe_id` measures here, or the one `signed` carries; exactly one."""
    if bool(probe_id) == bool(signed):
        raise ProbeError("name exactly one of probe and signed")
    environment = runtime_environment()
    if signed:
        key_path = environment.get(LOCAL_PROBE_KEY_ENV, "").strip()
        if not key_path:
            raise ProbeError(f"no local probe key: {LOCAL_PROBE_KEY_ENV} is not set on this server")
        try:
            key_bytes = read_key(key_path)
        except ProbeKeyReadError as exc:
            raise ProbeError("local probe key cannot be used") from exc
        observation = verify_signed(signed, key_bytes, now=now)
        if observation.tenant_id != store.tenant:
            raise ProbeError(f"the signed observation is for tenant {observation.tenant_id!r}")
        return replace(observation, writer=writer, session_id=_SESSION_ID, recorded_at=now)
    path = environment.get(PROBE_REGISTRY_ENV, "").strip()
    if not path:
        raise ProbeError(f"no probe registry: {PROBE_REGISTRY_ENV} is not set on this server")
    try:
        probe = load_registry(path).get(probe_id)
    except ProbeRegistryReadError as exc:
        raise ProbeError("probe registry cannot be read") from exc
    except ProbeError as exc:
        # The registry holds every tenant's probes, and this answer goes to the client of one.
        _log.warning("probe registry refused: %s", exc)
        raise ProbeError("probe registry is malformed; the server's log names the entry") from exc
    if probe is None or probe.tenant != store.tenant:
        raise ProbeError(f"probe {probe_id!r} is not registered for tenant {store.tenant!r}")
    key = fact_conflict_key(AtomicFact(probe.namespace, probe.subject, probe.predicate, None, probe.context))
    if not observations.reserve_probe(probe.id, key, cooldown=cooldown):
        raise ProbeError(f"probe {probe.id!r} ran less than {PROBE_MIN_INTERVAL_S} s ago")
    try:
        captured_at = eval_clock.now() or datetime.now(UTC)
        return capture(probe, now=captured_at, writer=writer, session_id=_SESSION_ID)
    except ProbeError as exc:
        raise ProbeError("probe measurement failed") from exc


def _keyed(entry: Mapping[str, Any], key: str) -> bool:
    """Whether a listing entry (a fact, or a contested group of values) is about conflict `key`."""
    payloads = [entry["fact"]] if "fact" in entry else [value["fact"] for value in entry["values"]]
    return any(
        payload is not None and fact_conflict_key(AtomicFact.from_payload(payload)) == key
        for payload in payloads
    )
