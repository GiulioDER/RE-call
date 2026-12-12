"""Facts a memo states in its own frontmatter reach the fact ledger when the store indexes it.

A memo may carry ``recall_graph: {"facts": [{"subject": ..., "predicate": ..., "object": ...}]}``.
Until this module the only way such a fact became current was `recall_apply_fact`, which needs
evidence cards from a trusted search that carry exactly that fact: a chain agents were measured
not to complete. Here the server records the fact itself, after the write that indexed the memo,
with a card built from the memo's own chunk (`stated_card`).

Recording is an observation ("memo M, with content hash h, stated F"), appended once per
(memo, content, fact) (`stated_request_id`). Whether the fact is CURRENT is decided at read time
from what the store serves (`recall.provenance_controller.card_liveness`): an edit, a supersession,
an absence and a disagreement are states that reverse with the store's content; only forget and
gc retract.

Who may state facts is the operator's decision, by location, never the memo's (`StatingRule`):
the memo is written by whoever's trust is in question. On PostgreSQL stating is opt-in: a
promote, a rollback and an index of the legacy table record facts only where the operator names
places (`GenerationManager.record_stated_facts`). The design record (2026-10-15) is private.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from recall.evidence import _evidence_links
from recall.frontmatter import GRAPH_KEY, holds_nonfinite, validity_bounds
from recall.observability import get_logger
from recall.provenance_controller import (
    RETRACTION_REQUEST_PREFIX,
    STATED_POLICY_VERSION,
    STATED_REQUEST_PREFIX,
    STATED_TRUST_STATE,
    STATED_WRITER,
    DecisionCode,
    ProvenanceController,
    erasure_lock_for,
    fact_identity,
)
from recall.source_identity import source_identity as document_source_identity
from recall.types import AtomicFact, Chunk, EvidenceCard
from recall.uploads import (  # the source-location helpers, shared with dependency invalidation
    _fold,
    _location,
    _runs_through_uploads,
)

__all__ = [
    "STATED_FACT_SOURCES_ENV",
    "StatedFactsReport",
    "StatingRule",
    "memo_facts",
    "reconcile_stated_facts",
    "stated_card",
    "stated_marker",
    "stated_request_id",
    "stating_rule",
]

_log = get_logger("stated_facts")

#: Where memos may state facts, comma or space separated; `none` turns stating off. On a lite store
#: a prefix names a stored, root-relative name; on PostgreSQL it names a place: a URI, an absolute
#: path, or a path under RECALL_INDEX_ROOT. Unset, a lite store states from the folders its
#: refresh follows and PostgreSQL states nothing.
STATED_FACT_SOURCES_ENV = "RECALL_STATED_FACT_SOURCES"

#: Statements recorded per hold of the erasure lock (`_reconcile`), each chunk checking again which
#: memos are still served. On PostgreSQL a forget therefore waits at most this many appends. On lite
#: every production caller (index, refresh, the MCP index path) already holds the file's write lane
#: across the whole reconcile, and the lane is reentrant, so releasing it per chunk frees nothing: a
#: forget there still waits for the whole run (2026-11-05 audit, ENV-001).
_STATED_LOCK_CHUNK = 100

#: Seconds one hold of the erasure lock may run before it is released after the statement in
#: hand, whatever is left of its chunk. Measured on 2026-11-05: in the ledger's replay mode an
#: append decodes the whole ledger, and a fit of the per-append cost (0.56 s at 1,000 events to
#: 14.5 s at 32,000; slope about 452 us per event, intercept about -0.37 s) reaches 3 s, so 100
#: statements reach a forget's `ERASURE_LOCK_WAIT_S` (300 s), from about 7,500 events. On
#: PostgreSQL a forget now waits at most about this long plus one append, plus the hold's
#: served-memo check and card writes, which count against the budget (owner decision 2026-11-05,
#: PERF-002). On lite the caller's reentrant write lane is held across the whole run, so a forget
#: there still waits for all of it (see `_STATED_LOCK_CHUNK`). A hold always processes at least
#: one statement (records, refuses or drops it), so a reconcile whose appends each outlast the
#: budget still finishes, one statement per hold.
_STATED_LOCK_SECONDS = 30.0
_STATED_RULE_MARKER_KEY = "stated_rule_marker"


def _under(path: Path, root: Path) -> bool:
    # Matches a source against configured stating prefixes; no file is read.
    # ast-grep-ignore: containment-via-confined
    return path == root or path.is_relative_to(root)


@dataclass(frozen=True)
class StatingRule:
    """Which memos may state facts: the operator's prefixes, else the folders a refresh follows.

    On a lite store `prefixes` match a memo's stored name (`metadata.file`, relative to the store's
    key root) on a path boundary, so `memos` admits `memos/x.md` and not `memos2/x.md`. On
    PostgreSQL (`by_source`) they match the memo's SOURCE, its absolute location: a stored name
    there is relative to whatever path a caller indexed, or to a manifest's common directory, so
    the same prefix would admit different folders depending on how a memo arrived (review of PR B,
    2026-10-16). `roots` match the absolute source too. An upload staged by `recall_ingest` never
    states, whatever any of them says: its text came from outside.

    An upload is recognised by where it is staged, structurally: a memo whose stored name or
    unquoted source runs through `uploads/<tenant>/` is one. The test needs no environment on
    purpose. The first version derived the uploads folder from RECALL_INDEX_ROOT, and a refresh run
    without the server's environment, or a caller passing an env of its own, did not recognise it,
    so an upload's facts became current (security review, 2026-10-15). A memo folder a person
    happens to keep at `uploads/<tenant>/` is treated as uploads too: it fails closed.
    """

    prefixes: tuple[str, ...] = ()
    roots: tuple[Path, ...] = ()
    tenant: str | None = None
    by_source: bool = False

    def admits(self, name: str, source: str) -> bool:
        location = _location(source)
        if self.tenant is not None and (
            _runs_through_uploads(Path(name).parts, self.tenant)
            or _runs_through_uploads(Path(location).parts, self.tenant)
        ):
            return False
        if self.by_source:
            return any(location == prefix or location.startswith(prefix + "/") for prefix in self.prefixes)
        if self.prefixes:
            return any(name == prefix or name.startswith(prefix + "/") for prefix in self.prefixes)
        return any(_under(Path(location), root) for root in self.roots)


def _source_prefixes(parts: Sequence[str], values: Mapping[str, str]) -> tuple[str, ...]:
    """PostgreSQL prefixes as locations. A relative one is resolved under RECALL_INDEX_ROOT and
    dropped when that is unset: a relative place with no root names nothing, so it admits nothing."""
    index_root = values.get("RECALL_INDEX_ROOT", "").strip()

    def local(path: Path) -> str:
        # A file URI and an absolute path name one folder alike: resolved, symlinks followed.
        resolved = path.resolve().as_posix().rstrip("/")
        named = _fold(path.absolute().as_posix()).rstrip("/")
        if os.path.normcase(resolved) != os.path.normcase(named):
            # Memos stored under the link's own path then state nothing, silently, so say which
            # path is used (CCA CODE-008, owner decision 2026-11-18: warn, do not widen).
            _log.warning(
                "%s prefix %s resolves to %s, which is the path it is matched on: memos stored "
                "under %s state no facts", STATED_FACT_SOURCES_ENV, named, resolved, named,
            )
        return resolved

    resolved: list[str] = []
    for part in parts:
        if "://" in part:
            location = _location(part)
            # A file URI names a local path; any other scheme is an object store key, kept as is.
            resolved.append(location.rstrip("/") if "://" in location else local(Path(location)))
        elif Path(part).is_absolute():
            resolved.append(local(Path(part)))
        elif index_root:
            # Only the root is resolved; the part below it is folded lexically, as `_location`
            # folds a stored source, so a symlink inside the part neither admits its target nor
            # stops admitting the memos stored under the link's own path.
            resolved.append(_fold((Path(index_root).resolve() / part.replace("\\", "/").strip("/")).as_posix()))
    return tuple(dict.fromkeys(prefix for prefix in resolved if prefix))


def stating_rule(
    store: object,
    *,
    roots: Sequence[Path] | None = None,
    env: Mapping[str, str] | None = None,
) -> StatingRule | str:
    """The rule for `store`, or the reason none of its memos states facts.

    A lite store states, by default, from the folders its refresh follows. A PostgreSQL store
    (generation or legacy) states only from the places the operator names: a tenant there can
    hold documents, so nothing states until somebody says which memos may.
    """
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if not isinstance(store, (LiteStore, PgVectorStore)):
        return "stated facts are recorded on a lite or PostgreSQL store only"
    values = os.environ if env is None else env
    raw = values.get(STATED_FACT_SOURCES_ENV, "").strip()
    if raw.lower() == "none":
        return f"{STATED_FACT_SOURCES_ENV}=none"
    parts = [part for part in raw.replace(",", " ").split() if part.strip("/\\")]
    if not isinstance(store, LiteStore):
        if not parts:
            return f"{STATED_FACT_SOURCES_ENV} is unset, and a PostgreSQL tenant states nothing by default"
        located = _source_prefixes(parts, values)
        if not located:
            return (
                f"{STATED_FACT_SOURCES_ENV} names no place on PostgreSQL: give URIs, absolute paths, "
                "or paths under RECALL_INDEX_ROOT"
            )
        return StatingRule(prefixes=located, tenant=store.tenant, by_source=True)
    if parts:
        prefixes = tuple(dict.fromkeys(
            part.replace("\\", "/").strip("/") for part in parts if part.replace("\\", "/").strip("/")
        ))
        if prefixes:
            return StatingRule(prefixes=prefixes, tenant=store.tenant)
    if roots is None:
        from recall.lite.refresh import read_state

        roots = [Path(str(root)) for root in read_state(store.path).get("roots") or ()]
    if not roots:
        return f"no memo folder is refreshed and {STATED_FACT_SOURCES_ENV} is unset"
    return StatingRule(roots=tuple(Path(root).resolve() for root in roots), tenant=store.tenant)


def memo_facts(chunk: Chunk) -> tuple[tuple[AtomicFact, ...], int]:
    """The facts `chunk`'s memo states, each given its memo's window where it names none, and
    how many could not be read.

    A fact that names no `valid_from` or `valid_until` takes its memo's, so the ledger agrees with
    search's `expired` and `not_yet_valid` verdicts. A malformed `recall_graph` line counts once;
    each fact that does not parse, or whose value is not JSON (a NaN or Infinity, which the
    frontmatter parser stores as a `NONFINITE_KEY` marker), counts once.
    """
    metadata = chunk.metadata or {}
    graph = metadata.get(GRAPH_KEY)
    if not isinstance(graph, Mapping) or "__parse_error__" in graph:
        return (), 1
    raw = graph.get("facts", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return (), 1
    try:
        start, end = validity_bounds(metadata)
    except ValueError:
        return (), max(len(raw), 1)
    facts: dict[str, AtomicFact] = {}
    malformed = 0
    for item in raw:
        if not isinstance(item, Mapping) or holds_nonfinite(item):
            malformed += 1
            continue
        try:
            fact = AtomicFact.from_payload(item)
            fact = replace(fact, valid_from=fact.valid_from or start, valid_until=fact.valid_until or end)
            identity = fact_identity(fact)  # canonical JSON refuses NaN and unsupported values
        except (TypeError, ValueError, KeyError):
            malformed += 1
            continue
        facts.setdefault(identity, fact)
    return tuple(facts.values()), malformed


def stated_card(
    tenant: str, generation_id: str, chunk: Chunk, name: str, facts: tuple[AtomicFact, ...]
) -> EvidenceCard | None:
    """The card a memo's statement cites: its first chunk, its content hash, its own links.

    None when the chunk carries no `content_hash`, since liveness keys on it. Raises ValueError
    for a memo whose window is inverted (the card refuses it).
    """
    metadata = chunk.metadata or {}
    digest = metadata.get("content_hash")
    if not isinstance(digest, str) or not digest:
        return None
    raw_graph = metadata.get(GRAPH_KEY)
    graph: Mapping[str, object] = raw_graph if isinstance(raw_graph, Mapping) else {}
    start, end = validity_bounds(metadata)
    return EvidenceCard(
        card_id="",
        chunk_id=chunk.id,
        source=name,
        source_digest=digest,
        valid_from=start,
        valid_until=end,
        first_indexed_at=None,
        indexed_at=None,
        tenant_id=tenant,
        generation_id=generation_id,
        pipeline_fingerprint=None,
        corpus_fingerprint=None,
        calibration_id=None,
        calibration_status="not_applicable",
        trust_state=STATED_TRUST_STATE,
        verdict="unverified",
        confidence=1.0,
        rank=1,
        supersession_links=_evidence_links(graph, metadata, "authored_supersedes"),
        contradiction_links=_evidence_links(graph, metadata, "authored_contradicts"),
        support_refs=_evidence_links(graph, metadata, "support_refs"),
        structured_facts=facts,
    )


def stated_marker(
    store: object,
    *,
    roots: Sequence[Path] | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """What a refresh records about the rule its reconcile ran under.

    The lite refresh skips an unchanged folder without running anything, so without this a store
    upgraded with its memos in place, or a rule widened, would record nothing until some memo
    changed. A refresh that finds a different marker treats the folder as changed.
    """
    rule = stating_rule(store, roots=roots, env=env)
    digest = hashlib.sha256(repr(rule).encode("utf-8")).hexdigest()[:16]
    return f"{STATED_POLICY_VERSION}:{digest}"


def stated_request_id(
    tenant: str,
    name: str,
    content_hash: str,
    fact: AtomicFact,
    source_identity: str | None = None,
) -> str:
    """One request per (memo, content, fact), ever: the generation is left out on purpose, so a
    re-run, an unchanged re-index and a new generation of the same content append nothing.

    `source_identity` distinguishes stores that expose the same relative name for different
    origins. Omitting it preserves the original public helper result for callers that do not have
    a source identity.
    """
    if source_identity is None:
        key = f"{tenant}\0{name}\0{content_hash}\0{fact_identity(fact)}"
    else:
        key = f"{tenant}\0{name}\0{content_hash}\0{source_identity}\0{fact_identity(fact)}"
    return STATED_REQUEST_PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


@dataclass
class StatedFactsReport:
    """One reconcile: whether it ran, and what it appended. `facts_stated` -1 is a failed append."""

    enabled: bool
    reason: str
    memos_read: int = 0
    facts_stated: int = 0
    facts_duplicate: int = 0
    facts_malformed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        if not self.enabled:
            return f"off: {self.reason}"
        if self.facts_stated < 0:
            return f"FAILED: {self.reason}"
        return (
            f"{self.facts_stated} new, {self.facts_duplicate} repeated, "
            f"{self.facts_malformed} malformed, from {self.memos_read} memo(s)"
        )

    def render(self) -> str:
        return f"stated facts {self.summary()}"


def _admitted_memos(
    store: Any, rule: StatingRule, *, sources: Sequence[str] | None = None
) -> list[tuple[str, Chunk]]:
    """`(name, first chunk)` of every served memo with a `recall_graph` the rule admits, by name."""
    chosen: dict[str, tuple[int, str, Chunk]] = {}
    if sources is not None:
        # Ordinary indexing supplies only sources it replaced. A source-level read avoids
        # transferring and decoding every row in the tenant for one changed file.
        chunks = (chunk for source in sources for chunk in store.chunks_for_source(source))
    else:
        # Initial backfill, a changed rule, and callers without an index delta must examine the
        # whole served store. Nothing here reads chunk text, so metadata-only readers are used.
        reader = getattr(store, "_iter_chunks_with_times", None)
        chunks = (c for c, _t in reader(1000, include_text=False)) if callable(reader) else store.iter_chunks()
    for chunk in chunks:
        metadata = chunk.metadata or {}
        graph = metadata.get(GRAPH_KEY)
        if graph is None or (
            isinstance(graph, Mapping) and "facts" not in graph and "__parse_error__" not in graph
        ):
            continue
        file = metadata.get("file")
        name = file if isinstance(file, str) and file else chunk.source
        if not rule.admits(name, chunk.source):
            continue
        ordinal = metadata.get("ord")
        position = ordinal if isinstance(ordinal, int) else 0
        held = chosen.get(chunk.source)
        if held is None or position < held[0]:
            chosen[chunk.source] = (position, name, chunk)
    return sorted(
        ((name, chunk) for _position, name, chunk in chosen.values()),
        key=lambda item: (item[0], item[1].source),
    )


def _read_stated_rule_marker(store: Any) -> str | None:
    """Read the last fully reconciled rule marker, or None when this store predates it."""
    from recall.lite import LiteStore

    if isinstance(store, LiteStore):
        rows = store._metadata_values(
            "SELECT value FROM meta WHERE key = ?", (_STATED_RULE_MARKER_KEY,)
        )
        return str(rows[0][0]) if rows else None
    tenant = getattr(store, "tenant", None)
    query = getattr(store, "_with_retry", None)
    if not isinstance(tenant, str) or not callable(query):
        return None
    try:
        row = query(
            lambda conn: conn.execute(
                "SELECT stated_rule_marker FROM recall_tenant_state WHERE tenant_id = %s",
                (tenant,),
            ).fetchone()
        )
    except Exception as exc:  # BROAD-CATCH: fail-open  # a missing marker only triggers a full scan
        # Older legacy-table installs have no generation state table/column. Keep correctness by
        # using the full scan until their migration is applied; other database failures still
        # propagate through the normal reconcile failure report.
        if getattr(exc, "sqlstate", None) in {"42P01", "42703"}:
            return None
        raise
    return str(row[0]) if row and row[0] is not None else None


def _write_stated_rule_marker(store: Any, marker: str) -> None:
    """Persist a completed rule scan. Marker failures only lose the optimization, not facts."""
    from recall.lite import LiteStore

    try:
        if isinstance(store, LiteStore):
            with store._write():
                store._conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (_STATED_RULE_MARKER_KEY, marker),
                )
            return
        tenant = getattr(store, "tenant", None)
        query = getattr(store, "_with_retry", None)
        if not isinstance(tenant, str) or not callable(query):
            return
        query(
            lambda conn: conn.execute(
                "INSERT INTO recall_tenant_state (tenant_id, stated_rule_marker) VALUES (%s, %s) "
                "ON CONFLICT (tenant_id) DO UPDATE SET stated_rule_marker = EXCLUDED.stated_rule_marker",
                (tenant, marker),
            )
        )
    except Exception as exc:  # BROAD-CATCH: fail-open  # a failed marker write only loses the optimization
        # This marker is only a scan optimization. If it cannot be saved, the next call safely
        # repeats a full scan rather than skipping any source.
        if getattr(exc, "sqlstate", None) in {"42P01", "42703"}:
            return
        _log.warning("stated facts rule marker could not be stored: %s", exc)


def reconcile_stated_facts(
    store: Any,
    *,
    roots: Sequence[Path] | None = None,
    env: Mapping[str, str] | None = None,
    write_env: Mapping[str, str] | None = None,
    changed_sources: Sequence[str] | None = None,
) -> StatedFactsReport:
    """Record, once, every fact an admitted memo of `store` states. Never raises: the write that
    called it has already succeeded, and a failure is reported in the result instead.

    `changed_sources` is the indexer's source delta (updated and pruned URIs). It narrows ordinary
    index and Lite refresh runs only when the persisted marker matches this rule. Omit it for
    generation activation, initial backfill, and any caller that needs the full-store scan.

    `env` is where the stating rule is read, and it should be the process environment, because the
    same rule is applied again whenever facts are read. `write_env` is where the controller role's
    RECALL_FACT_WRITE_DSN is read, which an MCP entry point passes as its runtime environment
    (secrets included), the way `recall_apply_fact` and forget resolve it.
    """
    try:
        rule = stating_rule(store, roots=roots, env=env)
        if isinstance(rule, str):
            return StatedFactsReport(False, rule)
        marker = stated_marker(store, roots=roots, env=env)
        sources = changed_sources
        if changed_sources is not None and _read_stated_rule_marker(store) != marker:
            # First backfill and any rule change can admit unchanged sources, so only these
            # cases retain the full-store scan.
            sources = None
        report = _reconcile(store, rule, write_env, sources=sources)
        if report.facts_stated >= 0 and report.facts_malformed == 0:
            _write_stated_rule_marker(store, marker)
        return report
    except Exception as exc:  # BROAD-CATCH: fail-open  # the index that called this succeeded
        _log.warning(
            "recording stated facts for tenant %r failed: %s", getattr(store, "tenant", "?"), exc
        )
        return StatedFactsReport(True, f"{type(exc).__name__}: {exc}", facts_stated=-1)


def _fact_stores(store: Any, write_env: Mapping[str, str] | None = None) -> tuple[Any, Any]:
    """The ledger and card store `recall_apply_fact` uses for `store`: a lite file's own, or
    PostgreSQL's, whose ledger is written through the controller role (`fact_ledger_for`)."""
    from recall.lite import LiteStore

    if isinstance(store, LiteStore):
        from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger

        return LiteFactLedger(store), LiteEvidenceCardStore(store)
    from recall.fact_retraction import fact_ledger_for
    from recall.provenance_cards import PostgresEvidenceCardStore

    return fact_ledger_for(store, write_env), PostgresEvidenceCardStore(store.dsn, tenant_id=store.tenant)


def _current_request_ids(events: Sequence[Any]) -> tuple[set[str], set[str]]:
    """`(known, removed)`: the request ids the ledger holds, and those whose assertion gc retracted.

    gc retracts, for good, a fact whose memos no generation holds (SOURCE_REMOVED, PR 933). The
    same memo coming back byte for byte computes the same request id, which then counted as known,
    so its facts never returned. A request whose assertion gc retracted is recorded again under a
    derived id (`_next_request_id`). A forget that erases a value replaces the request ids of the
    events holding it with random ones (`recall.fact_redaction`), so a forgotten memo indexed again
    byte for byte (lite and the legacy table allow it; production's tombstone does not) states
    those facts again, with its chunks. A fact another memo still supports keeps its value and its
    request ids, so the same re-index records nothing for it until that value is erased.
    """
    retraction_prefix = RETRACTION_REQUEST_PREFIX
    removed_events = {
        event.request_id[len(retraction_prefix):]
        for event in events
        if event.event_type == "retracted"
        and event.decision_code == DecisionCode.SOURCE_REMOVED
        and event.request_id.startswith(retraction_prefix)
    }
    known = {event.request_id for event in events}
    removed = {
        event.request_id for event in events
        if event.event_type == "asserted" and event.event_id in removed_events
    }
    return known, removed


def _next_request_id(request_id: str, removed: set[str]) -> str:
    """The request id a statement records under now: its own, or, after each gc retraction, the
    next derived one. Deterministic, so a re-run after a return records nothing twice."""
    while request_id in removed:
        request_id = STATED_REQUEST_PREFIX + hashlib.sha256(f"{request_id}\0again".encode()).hexdigest()[:32]
    return request_id


def _reconcile(
    store: Any,
    rule: StatingRule,
    write_env: Mapping[str, str] | None = None,
    *,
    sources: Sequence[str] | None = None,
) -> StatedFactsReport:
    report = StatedFactsReport(True, "")
    generation_id = store.generation_id
    cards, pending, source_of = _build_stated_requests(store, rule, generation_id, report, sources)
    if not pending:
        report.reason = "no admitted memo states a fact"
        return report
    ledger, card_store = _fact_stores(store, write_env)
    events = ledger.events
    known, removed = _current_request_ids(events)
    legacy_card_ids = {
        (event.request_id, card.chunk_id, card.source_digest)
        for event in events
        for card in event.evidence_cards
    }
    todo = [
        (fact, card, rid)
        for fact, card, request_id, legacy_request_id in pending
        if (rid := _next_request_id(request_id, removed)) not in known
        and not (
            legacy_request_id in known
            and legacy_request_id not in removed
            and (legacy_request_id, card.chunk_id, card.source_digest) in legacy_card_ids
        )
    ]
    if not todo:
        # Nothing to write, so nothing to order against a forget: taking the lock here opened a
        # PostgreSQL connection on every no-op reconcile, and one waiting behind a forget reported
        # the reconcile failed (2026-11-05 deferred pass, BUG-003).
        report.reason = "every stated fact is already recorded"
        return report
    # A forget that ran after the memos were read erased their request ids, so their facts would
    # read as new and be recorded again. The statements go in chunks of `_STATED_LOCK_CHUNK`; each
    # chunk drops what is no longer served and, from that check to its last write, holds the
    # ledger's erasure lock shared, which a forget holds exclusively
    # (`recall.fact_ledger.PostgresFactLedger.erasure_lock`): a forget either runs before a
    # chunk, which then sees its memos gone, or waits for it, and retracts what it wrote. Held
    # for a whole first activation (one connection per append), the lock made a forget wait for
    # all of it and give up after `ERASURE_LOCK_WAIT_S`, with every fact application queued
    # behind that forget (owner decision 2026-11-05, PERF-002). A chunk also ends early once its
    # hold has run `_STATED_LOCK_SECONDS`; what it did not reach goes into the next hold, which
    # checks again what is served.
    dropped = 0
    taken = 0  # statements of `todo` handed to a hold so far
    carry: list[tuple[AtomicFact, EvidenceCard, str]] = []  # what the last hold did not reach
    while carry or taken < len(todo):
        processed = taken - len(carry)
        # A cursor into `todo`, not re-slicing what remains: that copied the whole remainder per
        # hold, quadratic in a large first activation (2026-11-05 audit, PERF-001).
        batch = carry + todo[taken:taken + _STATED_LOCK_CHUNK - len(carry)]
        taken += len(batch) - len(carry)
        try:
            with erasure_lock_for(ledger, shared=True):
                deadline = time.monotonic() + _STATED_LOCK_SECONDS
                batch_dropped, carry = _record_statements(
                    store, generation_id, report, ledger, card_store, batch, cards, source_of, deadline
                )
            if len(carry) >= len(batch):
                # Every hold must take at least one statement, or this loop never ends; the rule
                # lives in `_record_statements`, and this keeps a break of it from spinning
                # (2026-11-05 audit, CODE-001).
                raise RuntimeError("a hold of the erasure lock processed no statement")
            dropped += batch_dropped
        except Exception as exc:  # BROAD-CATCH: error-translation
            if processed == 0:
                raise  # nothing was written: the caller reports it as before
            # Earlier holds are recorded; the failure must not read as "nothing was written",
            # which the caller's fresh report said (2026-11-05 audit, BUG-001). A re-run records
            # the rest: request ids make every statement idempotent.
            _log.warning(
                "recording stated facts for tenant %r failed after %d statement(s): %s",
                store.tenant, processed, exc,
            )
            report.facts_stated = -1
            report.reason = (
                f"{type(exc).__name__}: {exc}; {processed} statement(s) were processed before "
                f"it (at least {processed - dropped} recorded); a re-run records the rest"
            )
            return report
        if report.facts_stated < 0:
            return report
    recorded = len(todo) - dropped
    report.reason = (
        f"recorded {recorded} statement(s)"
        if recorded
        else f"{dropped} statement(s) dropped: their memos are no longer served"
    )
    return report


def _build_stated_requests(
    store: Any,
    rule: StatingRule,
    generation_id: str,
    report: StatedFactsReport,
    sources: Sequence[str] | None,
) -> tuple[list[EvidenceCard], list[tuple[AtomicFact, EvidenceCard, str, str]], dict[str, str]]:
    """Build cards and both current and legacy request IDs for served stated facts."""
    memos = _admitted_memos(store, rule, sources=sources)
    report.memos_read = len(memos)
    cards: list[EvidenceCard] = []
    pending: list[tuple[AtomicFact, EvidenceCard, str, str]] = []
    source_of: dict[str, str] = {}
    for name, chunk in memos:
        # One memo's failure is that memo's, never the store's: an error nobody anticipated (a
        # RecursionError from JSON nested deeper than a recursive walk survives) counts it
        # malformed and the rest are still recorded.
        try:
            facts, malformed = memo_facts(chunk)
            report.facts_malformed += malformed
            if not facts:
                continue
            try:
                card = stated_card(store.tenant, generation_id, chunk, name, facts)
            except ValueError:
                card = None
            if card is None:
                report.facts_malformed += len(facts)
                continue
            identity = document_source_identity(chunk.source, name)
            source_key = f"{identity.root or ''}\0{identity.file}"
            requests = [
                (
                    fact,
                    card,
                    stated_request_id(
                        store.tenant, name, card.source_digest, fact, source_identity=source_key
                    ),
                    stated_request_id(store.tenant, name, card.source_digest, fact),
                )
                for fact in facts
            ]
        except Exception as exc:  # BROAD-CATCH: fail-open  # this memo is skipped and counted
            _log.warning("skipping the facts memo %r states: %s: %s", name, type(exc).__name__, exc)
            report.facts_malformed += 1
            continue
        cards.append(card)
        source_of[card.card_id] = chunk.source
        pending.extend(requests)
    return cards, pending, source_of



def _record_statements(
    store: Any,
    generation_id: str,
    report: StatedFactsReport,
    ledger: Any,
    card_store: Any,
    todo: list[tuple[AtomicFact, EvidenceCard, str]],
    cards: list[EvidenceCard],
    source_of: dict[str, str],
    deadline: float,
) -> tuple[int, list[tuple[AtomicFact, EvidenceCard, str]]]:
    """Record `todo` (one chunk) once its memos are known still served, under the caller's
    erasure lock, counting into `report`. Returns how many were dropped because their memo is no
    longer served, and the statements not reached because the hold passed `deadline`
    (`time.monotonic`) after at least one was processed. A refusal sets `report.facts_stated` to
    -1 and its reason, and stops.

    `generation_id` is the one the cards were built with, read before the lock: on lite a forget
    the lock waited for changes the store's generation (its fingerprint), and a controller built
    on the new one refused every card of the old (2026-11-04 audit, DAT-004).
    """
    from recall.fact_retraction import FACT_WRITE_DSN_ENV
    from recall.lite import LiteStore

    gone = _vanished(store, {source_of[card.card_id] for _fact, card, _rid in todo}, generation_id)
    before = len(todo)
    todo = [item for item in todo if source_of[item[1].card_id] not in gone]
    dropped = before - len(todo)
    if not todo:
        return dropped, []
    # Only the cards a new statement cites: a card's id includes its generation, so putting every
    # admitted memo's card on each activation filled an append-only table with cards nothing cites.
    cited = {card.card_id for _fact, card, _rid in todo}
    card_store.put(card for card in cards if card.card_id in cited)
    controller = ProvenanceController(
        tenant_id=store.tenant,
        generation_id=generation_id,
        cards=card_store,
        ledger=ledger,
        writer=STATED_WRITER,
    )
    for position, (fact, card, request_id) in enumerate(todo):
        if position and time.monotonic() >= deadline:
            return dropped, todo[position:]
        decision = controller.apply_stated(fact, card, request_id)
        if decision.code == DecisionCode.APPLIED:
            report.facts_stated += 1
        elif decision.code == DecisionCode.DUPLICATE:
            report.facts_duplicate += 1
        else:
            report.facts_stated = -1
            report.reason = f"{decision.code} {decision.detail}".strip()
            hint = "" if isinstance(store, LiteStore) else (
                f"; on PostgreSQL the ledger is appended through the controller role, so set "
                f"{FACT_WRITE_DSN_ENV} to its DSN"
            )
            _log.warning(
                "recording stated facts for tenant %r failed: %s; nothing more was recorded%s",
                store.tenant, report.reason, hint,
            )
            break
    return dropped, []


def _vanished(store: Any, sources: set[str], generation_id: str) -> set[str]:
    """The `sources` the store no longer holds a chunk of.

    A store that can say which sources the reconcile's own generation still holds
    (`GenerationStore.sources_in_generation`, an index probe) is asked first; only the sources it
    does not find go to the full resolver, which reads every generation, the adopted legacy table
    and the manifest. Asked for every source of every chunk of a first activation, that resolver
    scanned the tenant's chunk rows once per chunk (2026-11-05 deferred pass, PERF-001). A source
    the generation holds is one the resolver finds too, so the answer is unchanged.
    """
    if not sources:
        return set()
    probe = getattr(store, "sources_in_generation", None)
    present = probe(generation_id, sorted(sources)) if callable(probe) else set()
    rest = sources - present
    found = store.sources_for_identifiers(sorted(rest)) if rest else {}
    return {source for source in rest if not found.get(source)}
