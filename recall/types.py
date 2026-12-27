from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, get_args

from recall.support_model import AnswerCheck, CalibrationCoverage, QuerySupport, answer_check

IMAGE_RECORD_TYPE = "image"

Authority = Literal[
    "policy",
    "user_confirmed_decision",
    "tool_observation",
    "model_inference",
    "unknown",
]

DecisionState = Literal["supported", "corpus_gap", "no_supporting_evidence", "out_of_scope"]

DependencyCause = Literal[
    "superseded",
    "expired",
    "not_yet_valid",
    "not_yet_known",
    "invalid",
    "ambiguous",
    "unresolved",
    "cycle",
]


@dataclass(frozen=True)
class InvalidationReason:
    dependency: str
    cause: DependencyCause
    path: tuple[str, ...]
    authority: Authority = "unknown"
    generation: str | None = None
    as_of: datetime | None = None
    known_as_of: datetime | None = None

    def bounded_path(self, limit: int = 16) -> tuple[str, ...]:
        return self.path[:limit]


def _utc_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _invalid_validity_window(start: datetime | None, end: datetime | None) -> bool:
    if start is None or end is None:
        return False
    if start.utcoffset() is None or end.utcoffset() is None:
        return start >= end
    utc_origin = datetime.min.replace(tzinfo=UTC)
    return start - utc_origin >= end - utc_origin


#: How many values a fact's predicate holds at once: ``single`` (a new value contradicts the old),
#: ``set`` (a second email is a second email) or ``event`` (a second visit is a second visit).
FactCardinality = Literal["single", "set", "event"]
#: The same values as a tuple, derived from the type so the two cannot drift (2026-10-21 audit,
#: CODE-005).
FACT_CARDINALITIES: tuple[FactCardinality, ...] = get_args(FactCardinality)


def fact_cardinality(value: object) -> FactCardinality | None:
    """`value` as a `FactCardinality` (None stays None), refusing anything else."""
    if value is None:
        return None
    for cardinality in FACT_CARDINALITIES:
        if value == cardinality:
            return cardinality
    raise ValueError(f"cardinality must be one of {', '.join(FACT_CARDINALITIES)}")


def _nfc(value: Any) -> Any:
    """Normalise strings to NFC, rebuilding mappings as dicts and preserving lists and tuples."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        normalized: dict[Any, Any] = {}
        for key, item in value.items():
            normalized_key = _nfc(key)
            if normalized_key in normalized:
                raise ValueError("fact mapping keys collide after NFC normalization")
            normalized[normalized_key] = _nfc(item)
        return normalized
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_nfc(item) for item in value)
    return value


def source_content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

#: Trust verdict for a retrieved hit. Only ``ok`` hits should be relied on.
#: ``ambiguous_supersession``: a supersession edge points at this memory's basename, but the
#: corpus carries that basename in more than one directory. Which document the author meant is
#: unanswerable, so the hit fails closed rather than being served with a guessed successor — or,
#: worse, as healthy because the edge was quietly dropped.
#: `not_yet_known` is the TRANSACTION-time verdict and the only one on that axis. The other
#: temporal verdicts (`expired`, `not_yet_valid`) are VALID-time: they say when a fact was true.
#: `not_yet_known` says the memory had not been written yet, which is a different question and the
#: one a "what did we know on Tuesday" query is actually asking. See `recall.trust.evaluate`.
#: `unverified` is the DEGRADED-mode verdict and carries no trust claim at all. It is not a
#: weaker `ok`: it says the trust gate never ran, because development mode retrieved without a
#: certified threshold. It exists so a degraded hit cannot be mistaken for a judged one — the
#: alternative, reusing `low_confidence`, would have made "we measured this and it scored badly"
#: indistinguishable from "nobody measured anything". Strict mode never produces it.
Verdict = Literal[
    "ok",
    "superseded",
    "expired",
    "not_yet_valid",
    "not_yet_known",
    "low_confidence",
    "invalid_metadata",
    "ambiguous_supersession",
    "unverified",
    "dependency_invalidated",
    #: the question names a term (an identifier, a code, a capitalised name) that occurs nowhere
    #: in this memory, so no hit can be about its subject however well it scores. See
    #: `recall.unknown_terms`.
    "unknown_term",
    #: the answerability judge read the top hits and said they do not state the answer to the
    #: question. Only `RECALL_ANSWERABILITY_JUDGE_MODE=gate` gives it. See `recall.answerability`.
    "not_stated",
]

#: The chunk metadata key the code chunker writes: a list of ``[source_start, source_end,
#: text_offset]``, one per run of the source the chunk holds, saying that
#: ``text[text_offset : text_offset + source_end - source_start]`` is that run. A code chunk can
#: be several runs, a class's lines with its methods' lines taken out, so it has no single
#: ``text_start`` and ``text_end``. Offsets index the text `recall.index.code_pieces` chunked.
TEXT_SPANS_KEY = "text_spans"


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


#: How far, in ordinals, an `ordinal` neighbour may sit from the seed: the resolver
#: (`recall.related.trusted_related`) and every store's bounded `related_chunks` read it. It lives
#: here, not in `recall.related`, so the stores can import it without the resolver's dependencies
#: (the `aml-depends-only-on-the-core` import contract).
ORDINAL_WINDOW = 2


def metadata_ordinal(metadata: dict[str, Any]) -> int | None:
    """A chunk's ordinal from its metadata: an integer `ord`, never a boolean; the one reader of it
    for the related reads and the lite dashboard (CCA CODE-006)."""
    value = metadata.get("ord")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_iso_time(value: object) -> datetime | None:
    """An ISO timestamp as a fact, a card or a ledger stores it (`Z` read as UTC), or None for None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("a stored timestamp must be an ISO string")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass(frozen=True)
class AtomicFact:
    """A structured, single claim that a deterministic controller can authorize."""

    namespace: str
    subject: str
    predicate: str
    object: Any
    context: dict[str, Any] = field(default_factory=dict)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    #: The fact's own `FACT_CARDINALITIES` value; None defers to its predicate's
    #: (`recall.provenance_controller.predicate_cardinality`). Recorded in the payload only when
    #: set, so every fact that declares none keeps the identity it always had.
    cardinality: FactCardinality | None = None

    def __post_init__(self) -> None:
        # NFC at construction, so every comparison sees one spelling: the identity and the
        # conflict key already compared NFC forms, and `facts_conflict` compared the raw strings,
        # so an NFD subject shared a key with its NFC twin and never conflicted with it.
        for name in ("namespace", "subject", "predicate"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, unicodedata.normalize("NFC", value.strip()))
        object.__setattr__(self, "object", _nfc(self.object))
        object.__setattr__(self, "context", _nfc(dict(self.context)))
        fact_cardinality(self.cardinality)
        valid_from = _utc_datetime(self.valid_from)
        valid_until = _utc_datetime(self.valid_until)
        object.__setattr__(self, "valid_from", valid_from)
        object.__setattr__(self, "valid_until", valid_until)
        if _invalid_validity_window(valid_from, valid_until):
            raise ValueError("valid_until must be after valid_from")

    def to_payload(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "context": self.context,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_until": self.valid_until.isoformat() if self.valid_until else None,
            **({"cardinality": self.cardinality} if self.cardinality is not None else {}),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "AtomicFact":
        if not isinstance(payload, Mapping):
            raise ValueError("structured fact must be an object")
        from recall.jsonb_values import decode_jsonb
        payload = decode_jsonb(payload)
        return cls(
            namespace=payload.get("namespace", "memory"),
            subject=payload["subject"],
            predicate=payload["predicate"],
            object=payload.get("object"),
            context=dict(payload.get("context") or {}),
            valid_from=parse_iso_time(payload.get("valid_from")),
            valid_until=parse_iso_time(payload.get("valid_until")),
            cardinality=fact_cardinality(payload.get("cardinality")),
        )


def authored_facts(raw: object) -> tuple[AtomicFact, ...]:
    """The well-formed facts of a memo's `recall_graph` metadata, which is stored as written.

    Skipped: a fact that does not parse (no subject, a bad date), and one whose value has no canonical
    bytes, such as an escaped lone surrogate, because no card, ledger event or graph node can hold a
    fact without an identity. One malformed fact must not fail the call that returns its chunk.
    """
    from recall.evidence_identity import fact_identity
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    facts: list[AtomicFact] = []
    for item in raw:
        if isinstance(item, Mapping):
            try:
                fact = AtomicFact.from_payload(item)
                fact_identity(fact)
            except (TypeError, ValueError, KeyError):
                continue
            facts.append(fact)
    return tuple(facts)


def _is_trusted_calibration(
    calibration_status: str, calibration_id: str | None, trust_state: str
) -> bool:
    return (
        calibration_status == "certified"
        and calibration_id is not None
        and trust_state == "trusted"
    )


@dataclass(frozen=True)
class EvidenceCard:
    """Immutable server-created evidence projection used by the provenance controller."""

    card_id: str
    chunk_id: str
    source: str
    source_digest: str
    valid_from: datetime | None
    valid_until: datetime | None
    first_indexed_at: datetime | None
    indexed_at: datetime | None
    tenant_id: str
    generation_id: str
    pipeline_fingerprint: str | None
    corpus_fingerprint: str | None
    calibration_id: str | None
    calibration_status: str
    trust_state: str
    #: A stored card can hold a verdict this release does not define (a newer release's): it is
    #: kept as written, declared unknown, and never trusted (`recall.provenance_controller.stored_verdict`).
    verdict: Verdict
    confidence: float
    rank: int
    supersession_links: tuple[str, ...] = ()
    contradiction_links: tuple[str, ...] = ()
    support_refs: tuple[str, ...] = ()
    structured_facts: tuple[AtomicFact, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not self.chunk_id or not self.source or not self.source_digest:
            raise ValueError("evidence card source identity is incomplete")
        if self.rank < 1:
            raise ValueError("evidence card rank must be positive")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("evidence card confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", float(self.confidence))
        valid_from = _utc_datetime(self.valid_from)
        valid_until = _utc_datetime(self.valid_until)
        object.__setattr__(self, "valid_from", valid_from)
        object.__setattr__(self, "valid_until", valid_until)
        first_indexed_at = _utc_datetime(self.first_indexed_at)
        indexed_at = _utc_datetime(self.indexed_at)
        object.__setattr__(self, "first_indexed_at", first_indexed_at)
        object.__setattr__(self, "indexed_at", indexed_at)
        if _invalid_validity_window(valid_from, valid_until):
            raise ValueError("evidence card validity window is invalid")
        from recall.evidence_identity import card_payload, card_id_for_payload
        expected = card_id_for_payload(card_payload(self))
        if not self.card_id:
            object.__setattr__(self, "card_id", expected)
        elif self.card_id != expected:
            raise ValueError("evidence card id does not match its canonical content")

    def to_payload(self) -> dict[str, Any]:
        from recall.evidence_identity import card_payload
        payload = card_payload(self)
        payload["card_id"] = self.card_id
        for key in ("valid_from", "valid_until", "first_indexed_at", "indexed_at"):
            value = payload[key]
            payload[key] = value.isoformat() if isinstance(value, datetime) else None
        return payload

    @property
    def calibrated(self) -> bool:
        return _is_trusted_calibration(
            self.calibration_status, self.calibration_id, self.trust_state
        )

    @property
    def has_usable_support(self) -> bool:
        """Whether this card can support a deterministic structured fact application."""
        identifiers = (self.card_id, self.chunk_id, self.source, self.source_digest)
        return bool(self.structured_facts) and all(
            isinstance(value, str) and bool(value.strip()) for value in identifiers
        )

    @property
    def trusted_for_application(self) -> bool:
        """Whether this card is trusted and usable at the structured write boundary."""
        return (
            self.has_usable_support
            and self.trust_state == "trusted"
            and self.verdict == "ok"
            and self.calibrated
        )


#: The keys a redacted card keeps (`recall.fact_redaction`): its identity, its memo's name, and
#: which redaction erased the rest. Migration 0029's triggers admit exactly this shape, and
#: `tests/test_cca_hunt_storage_core.py` pins it to that migration and to every writer.
REDACTED_CARD_KEYS = ("card_id", "generation_id", "redacted", "redaction_id", "source", "tenant_id")
#: The keys a redacted fact payload keeps: the fresh fact id its events pair on, and the redaction.
#: A forget's marker of a fact that supersedes another may add the window keys
#: (`recall.fact_events.REDACTED_WINDOW_KEYS`). Migration 0043's ledger trigger admits exactly this
#: shape, and the same test file pins both constants to it, and the window keys to the lite trigger.
REDACTED_FACT_KEYS = ("fact_id", "redacted", "redaction_id")


def is_redaction_marker(value: object) -> bool:
    """Whether a stored fact or card payload is one `recall.fact_redaction` wrote in its place."""
    return isinstance(value, Mapping) and value.get("redacted") is True


def fact_redaction_marker(fact_id: str, redaction_id: str) -> dict[str, Any]:
    """The payload that stands in for a fact a redaction erased; its keys are `REDACTED_FACT_KEYS`."""
    return {"fact_id": fact_id, "redacted": True, "redaction_id": redaction_id}


def redacted_card_marker(
    card_id: str, redaction_id: str, *, generation_id: object, source: object, tenant_id: object,
) -> dict[str, Any]:
    """The payload that stands in for an erased card, with the keys migration 0029 admits."""
    values = {
        "card_id": card_id,
        "generation_id": generation_id,
        "redacted": True,
        "redaction_id": redaction_id,
        "source": source,
        "tenant_id": tenant_id,
    }
    return {key: values[key] for key in REDACTED_CARD_KEYS}


@dataclass(frozen=True)
class RedactedEvidenceCard(EvidenceCard):
    """A card whose content a redaction erased: the memo's name and the card's place remain.

    Its id is a fresh random one, not a hash of content it no longer holds, so the content check
    `EvidenceCard` makes is skipped. It supports no fact, is never live, and serializes back to
    the marker it was read from.
    """

    redaction_id: str = ""

    def __post_init__(self) -> None:
        if not self.card_id or not self.redaction_id:
            raise ValueError("a redacted evidence card needs its id and its redaction id")

    def to_payload(self) -> dict[str, Any]:
        return redacted_card_marker(
            self.card_id,
            self.redaction_id,
            generation_id=self.generation_id,
            source=self.source,
            tenant_id=self.tenant_id,
        )

    @classmethod
    def from_marker(cls, payload: Mapping[str, Any]) -> RedactedEvidenceCard:
        return cls(
            card_id=str(payload["card_id"]),
            chunk_id="redacted",
            source=str(payload["source"]),
            source_digest="redacted",
            valid_from=None,
            valid_until=None,
            first_indexed_at=None,
            indexed_at=None,
            tenant_id=str(payload["tenant_id"]),
            generation_id=str(payload["generation_id"]),
            pipeline_fingerprint=None,
            corpus_fingerprint=None,
            calibration_id=None,
            calibration_status="redacted",
            trust_state="redacted",
            verdict="unverified",
            confidence=0.0,
            rank=1,
            redaction_id=str(payload["redaction_id"]),
        )


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    #: LAST write. What "how fresh is this corpus" means; staleness reports on this.
    indexed_at: datetime | None = None
    #: FIRST write, preserved across re-indexing. This is the transaction-time axis: `known_as_of`
    #: asks what we HELD at an instant, and a memo edited yesterday was still held last month.
    #: Using `indexed_at` for that made a re-indexed memory read `not_yet_known` for every past
    #: instant. `None` on stores predating the column, and then treated as visible, not hidden.
    first_indexed_at: datetime | None = None
    #: Structural relatedness is not a dense cosine and must not be exposed as one.
    score_kind: Literal["dense_cosine", "structural"] = "dense_cosine"


#: A search-time step over the fused ranking (``recall.compiled_graph.search``), applied by
#: ``HybridRetriever`` before the cut to k: query vector and ranked hits in, ranked hits out.
GraphTransform = Callable[[list[float], list[ScoredChunk]], list[ScoredChunk]]


@dataclass(frozen=True)
class StalenessReport:
    stale: bool
    newest_indexed_at: datetime | None
    age: timedelta | None
    max_age: timedelta


@dataclass(frozen=True)
class RetrievalDiagnostics:
    """Non-content metadata for one retrieval execution."""

    embedding_profile: str = "legacy"
    retrieval_profile: str = "legacy"
    index_generation: str = "legacy"
    candidate_pool_size: int = 20
    reranking_ran: bool = False
    stage_ms: dict[str, float] = field(default_factory=dict)
    max_dense_score: float | None = None
    #: `checked`, `unavailable` (the store cannot answer a vocabulary question), `disabled`
    #: (RECALL_UNKNOWN_TERM_GATE=0), or `not_run` (a path that never reached the gate).
    unknown_term_check: str = "not_run"
    unknown_terms: tuple[str, ...] = ()
    #: Why an active atomic rescue was not applied under RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip:
    #: `missing`, `lineage`, `damaged` or `uncalibrated`; empty when it was applied or not asked for.
    atomic_rescue_skipped: str = ""
    #: The compiled graph step on this search (`recall.compiled_graph.search`): `active:promoted=N`,
    #: `shadow:would_promote=N`, or `skipped:` and the reason; empty when it is off.
    compiled_graph: str = ""
    #: The ids ranked below the returned k, in rank order: retrieved, then cut (`recall.delivery`).
    rank_cut_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[ScoredChunk]
    gap_warning: bool
    staleness: StalenessReport
    diagnostics: RetrievalDiagnostics = field(default_factory=RetrievalDiagnostics)


@dataclass(frozen=True)
class Provenance:
    """Where a memory came from and when it entered the index."""

    source: str
    file: str | None
    ord: int | None
    indexed_at: datetime | None
    first_indexed_at: datetime | None = None


@dataclass(frozen=True)
class Validity:
    """A memory's validity window and supersession status."""

    valid_from: datetime | None
    valid_until: datetime | None
    #: When superseded, the deepest member of the chain that is valid at the evaluation
    #: instant (`recall.supersession.successor_path`), which is the terminal successor when every
    #: window is unknown; an absolute source for a path two roots hold.
    superseded_by: str | None
    #: The memories that claim to replace this one while a person has not approved the claim
    #: (`recall.supersession_hold`). They change no verdict.
    held_superseded_by: tuple[str, ...] = ()
    #: For a `not_yet_valid` memory: some successor is valid during part of its period
    #: (`recall.supersession.superseded_during`). It changes no verdict.
    superseded_in_period: bool = False
    #: For a `not_yet_valid` memory, under dependency enforcement: "invalid" when its own source or
    #: a prerequisite is found invalid now, other than by not having started
    #: (`recall.dependency_invalidation.DependencyProjection.bad_now`); else "unchecked" when it
    #: declares dependencies, until its state and theirs when the period starts are read
    #: (`recall.trust.check_upcoming_prerequisites` clears that one). It changes no verdict.
    prerequisite_doubt: Literal["invalid", "unchecked"] | None = None


@dataclass(frozen=True)
class TrustedHit:
    """A retrieved chunk annotated with everything needed to decide whether to trust it."""

    chunk: Chunk
    cosine: float
    confidence: float
    verdict: Verdict
    provenance: Provenance
    validity: Validity
    authority: Authority = "unknown"
    dependencies: tuple[str, ...] = ()
    invalidation: InvalidationReason | None = None
    score_kind: str | None = None
    #: Request-local triples of authored spelling, claimant key, and retrieved target chunk ID.
    _held_reference_matches: tuple[tuple[str, str, str], ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class TrustedResult:
    """Trust-evaluated retrieval: hits ordered valid-first, plus the abstention decision."""

    query: str
    hits: list[TrustedHit]  # verdict-ok hits first (original order kept within each group)
    abstained: bool
    reason: str  # non-empty only when abstained
    gap_warning: bool
    staleness: StalenessReport
    decision_state: DecisionState | None = None
    diagnostics: RetrievalDiagnostics = field(default_factory=RetrievalDiagnostics)
    calibration_id: str | None = None
    calibration_status: str = "missing"
    tenant_id: str | None = None
    generation_id: str | None = None
    pipeline_fingerprint: str | None = None
    corpus_fingerprint: str | None = None
    query_set_digest: str | None = None
    #: `trusted` | `degraded`. Carried IN BAND rather than derived, because every adapter that
    #: rebuilds a result from its parts (LangChain documents, LlamaIndex nodes, the MCP JSON) has
    #: to move it explicitly, and a derived property would silently reset to the safe-looking
    #: value on the far side of any boundary that drops metadata. `refused` never appears here:
    #: a strict refusal raises `TrustRefusal` and produces no result object at all.
    trust_state: str = "trusted"
    #: The stable `TrustFailureCode` value when degraded, else None. See `recall.trust_policy`.
    failure_code: str | None = None

    query_support: QuerySupport = field(default_factory=QuerySupport)
    #: The chunk ids `query_support` judged, in citation order: a bundle keeps the verdict only
    #: when it cites exactly these (`recall.evidence.build_evidence_bundle`).
    query_support_chunk_ids: tuple[str, ...] = ()
    calibration_coverage: CalibrationCoverage = field(default_factory=CalibrationCoverage)
    score_threshold: float | None = None

    @property
    def answer_check(self) -> AnswerCheck:
        """Advisory answerability signal for the citable hits (`recall.support`).

        Derived, not carried, because both inputs (`query_support`, `calibration_coverage`) are
        already carried in band by every adapter that rebuilds a result.
        """
        has_answer = not self.abstained and any(hit.verdict == "ok" for hit in self.hits)
        return answer_check(has_answer, self.query_support, self.calibration_coverage)

    @property
    def calibrated(self) -> bool:
        """True only for a certified artifact exactly bound to this generation.

        Three independent conditions, all required. `trust_state` is in the conjunction on
        purpose: a degraded result that somehow carried a certified status and an artifact id
        would otherwise report as calibrated, which is precisely the failure this session exists
        to make unrepresentable.
        """
        return _is_trusted_calibration(
            self.calibration_status, self.calibration_id, self.trust_state
        )
