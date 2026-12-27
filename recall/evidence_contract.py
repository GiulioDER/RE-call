"""Data contracts and structural validation for evidence-backed answers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

from recall.errors import RecallError
from recall.types import CalibrationCoverage, DecisionState, EvidenceCard, QuerySupport


@dataclass(frozen=True)
class EvidenceItem:
    chunk_id: str
    text: str
    source: str
    ordinal: int | None
    indexed_at: datetime | None
    valid_from: datetime | None
    valid_until: datetime | None
    cosine: float
    confidence: float
    verdict: Literal["ok"] = "ok"
    authority: str = "unknown"
    #: The date format `recall.sqlite_rules.verify_sqlite_rules` observed in the queried SQLite
    #: snapshot. It travels apart from `text`, so a note cannot pass its own words off as one.
    snapshot_format: str | None = None
    #: The real dates behind the relative ones in `text` (`recall.relative_dates.served_dates`), apart
    #: from `text` because the source does not state them. None unless the caller asked for them.
    dates: dict[str, object] | None = None


@dataclass(frozen=True)
class Exclusion:
    """A hit an evidence stage left out, with the reason it did."""

    chunk_id: str
    reason: str


#: Whether a bundle may be answered from; the decoder in `recall.reasoning_response` reads it.
BundleDecision = Literal["answer", "abstain"]
#: The trust state a bundle and a reasoning response carry.
TrustState = Literal["trusted", "degraded", "refused"]


@dataclass(frozen=True)
class EvidenceBundle:
    query: str
    decision: BundleDecision
    reason_code: str | None
    decision_state: DecisionState
    calibrated: bool
    stale: bool
    embedding_profile: str
    retrieval_profile: str
    index_generation: str
    items: tuple[EvidenceItem, ...]
    #: `trusted` | `degraded`, carried IN BAND for the same reason the framework adapters carry it
    #: on every document: a bundle is handed to a generator on its own, and a caller reconstructing
    #: it from parts would otherwise lose the one fact that decides whether to rely on the answer.
    #:
    #: A degraded bundle CAN be non-empty, and that is the correction this field exists to make
    #: representable. `recall.trust` degrades in two shapes and only one of them blanks the
    #: verdicts: with no calibration at all every verdict becomes `unverified`, so nothing is
    #: citable and the bundle comes back empty. But when the CALLER supplied an explicit
    #: uncertified `Calibration` under a development policy, the verdicts `evaluate` computed are
    #: deliberately left alone — `ok` survives, the hits are citable, and `trust_state` is the only
    #: thing that still says the gate could not certify them. Strict mode, the production default,
    #: refuses that case before it reaches here.
    trust_state: str = "trusted"
    #: The stable `TrustFailureCode` value when degraded, else None. See `recall.trust_policy`.
    failure_code: str | None = None
    cards: tuple[EvidenceCard, ...] = ()
    query_support: QuerySupport = field(default_factory=QuerySupport)
    calibration_coverage: CalibrationCoverage = field(default_factory=CalibrationCoverage)
    #: Exclusions grouped by the step that left each hit out. Snapshot verification
    #: appends `snapshot_rule:<status>` reasons after the bundle builder's exclusions.
    excluded: tuple[Exclusion, ...] = ()


@dataclass(frozen=True)
class AnswerEnvelope:
    answer: str | None
    citations: tuple[str, ...]
    insufficient_evidence: bool
    #: Only the ``dated-premise`` profile sets it: that the question assumes something the evidence
    #: shows is no longer current, and what the evidence says instead. None everywhere else.
    premise_correction: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: tuple[str, ...] = ()


class EvidenceValidationError(ValueError, RecallError):
    """A generator returned malformed or structurally unsupported output."""


def normalize_citations(envelope: AnswerEnvelope) -> AnswerEnvelope:
    """Collapse repeated citations, deterministically, without minting an identifier.

    A generator that cites the same chunk twice has produced a redundant answer, not an unsound
    one, and refusing it would discard a correct answer over formatting. Normalisation is
    first-occurrence order preserving and idempotent, and the result's citation set is a SUBSET of
    the input's: this function can only ever remove, so no identifier it returns is one the
    generator did not emit. That is the property that matters — a normaliser allowed to invent an
    id could satisfy `validate_answer` by fabricating the very thing being checked.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for citation in envelope.citations:
        if citation not in seen:
            seen.add(citation)
            unique.append(citation)
    if len(unique) == len(envelope.citations):
        return envelope
    # `replace`, not a rebuild from three fields, so a premise correction survives normalisation.
    return replace(envelope, citations=tuple(unique))


def validate_answer(envelope: AnswerEnvelope, bundle: EvidenceBundle) -> ValidationResult:
    """Validate shape and citation identity. STRUCTURAL ONLY.

    What this checks: the envelope's shape, that an answer carries at least one citation, that
    every citation resolves to a chunk id in ``bundle``, and that the insufficient-evidence claim
    is consistent with the bundle it answers.

    What this does **not** check, and must never be read as checking: whether a cited passage
    entails, supports, or is even topically related to the answer text. A valid result means the
    answer is well-formed and every identifier in it exists — nothing about whether the answer is
    true. Nothing in this library checks entailment, and a structural pass that implied it would
    be the most expensive kind of wrong answer this library can produce.
    """
    errors: list[str] = []
    if bundle.decision == "abstain" and not envelope.insufficient_evidence:
        errors.append("an abstained evidence bundle requires insufficient_evidence=true")
    if envelope.insufficient_evidence:
        if envelope.answer not in (None, ""):
            errors.append("an insufficient evidence response cannot contain an answer")
        if envelope.citations:
            errors.append("an insufficient evidence response cannot contain citations")
    else:
        if bundle.decision != "answer":
            errors.append("an answer requires an answerable evidence bundle")
        if not envelope.answer or not envelope.answer.strip():
            errors.append("an answer response requires non-empty answer text")
        if not envelope.citations:
            errors.append("an answer requires at least one citation")
    known = {item.chunk_id for item in bundle.items}
    if len(set(envelope.citations)) != len(envelope.citations):
        errors.append("citations must not be duplicated")
    unknown = sorted(set(envelope.citations) - known)
    if unknown:
        errors.append("unknown citation ids: " + ", ".join(unknown))
    return ValidationResult(valid=not errors, errors=tuple(errors))


def parse_answer_envelope(value: str | dict[str, object] | AnswerEnvelope) -> AnswerEnvelope:
    """Parse a strict answer envelope, rejecting added fields and coercion."""
    if isinstance(value, AnswerEnvelope):
        if value.premise_correction is not None:
            raise EvidenceValidationError("premise_correction requires the dated-premise profile")
        return value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except json.JSONDecodeError as exc:
            raise EvidenceValidationError("generator output is not valid JSON") from exc
    else:
        raw = value
    if not isinstance(raw, dict):
        raise EvidenceValidationError("generator output must be an object")
    expected = {"answer", "citations", "insufficient_evidence"}
    if set(raw) != expected:
        raise EvidenceValidationError("generator output fields do not match the answer envelope")
    answer = raw["answer"]
    citations = raw["citations"]
    insufficient = raw["insufficient_evidence"]
    if answer is not None and not isinstance(answer, str):
        raise EvidenceValidationError("answer must be a string or null")
    if (not isinstance(citations, list)
            or any(not isinstance(citation, str) for citation in citations)):
        raise EvidenceValidationError("citations must be an array of strings")
    if not isinstance(insufficient, bool):
        raise EvidenceValidationError("insufficient_evidence must be a boolean")
    return AnswerEnvelope(answer, tuple(citations), insufficient)


def parse_premise_answer_envelope(value: str | dict[str, object] | AnswerEnvelope) -> AnswerEnvelope:
    """The ``dated-premise`` envelope: the three keys plus ``premise_correction``, strictly typed.

    One omission is accepted: the three keys alone read as ``premise_correction: null``, because a
    reader with nothing to correct left the fourth key out in 5 of 12 rows of SP-2's smoke. Any
    other key set is refused, as `parse_answer_envelope` refuses one. An empty correction is null.
    """
    if isinstance(value, AnswerEnvelope):
        return value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except json.JSONDecodeError as exc:
            raise EvidenceValidationError("generator output is not valid JSON") from exc
    else:
        raw = value
    if not isinstance(raw, dict):
        raise EvidenceValidationError("generator output must be an object")
    fields = set(raw)
    if fields not in ({"answer", "citations", "insufficient_evidence"},
                      {"answer", "citations", "insufficient_evidence", "premise_correction"}):
        raise EvidenceValidationError("generator output fields do not match the premise answer envelope")
    correction = raw.get("premise_correction")
    if correction is not None and not isinstance(correction, str):
        raise EvidenceValidationError("premise_correction must be a string or null")
    base = parse_answer_envelope({key: raw[key] for key in ("answer", "citations", "insufficient_evidence")})
    return replace(base, premise_correction=correction if correction and correction.strip() else None)


def ground_premise_correction(envelope: AnswerEnvelope, notice: Sequence[str]) -> tuple[AnswerEnvelope, bool]:
    """Cite the structural notice for a correction the reader left uncited; True when it did.

    SP-2 measured why this exists: with no notice the reader wrote corrections that cited nothing
    and were all refused (1/400 stale premises passed); with the notice supplying the citations,
    149/400. The notice names the successor's evidence, which is exactly what a correction of a
    superseded premise rests on. Without a notice nothing is added and validation refuses it.
    """
    if envelope.premise_correction and not envelope.citations and notice:
        return replace(envelope, citations=tuple(notice)), True
    return envelope, False


def validate_premise_answer(envelope: AnswerEnvelope, bundle: EvidenceBundle) -> ValidationResult:
    """`validate_answer`'s rules, except that a correction must cite and may accompany an abstention.

    STRUCTURAL ONLY, like `validate_answer`: identifiers resolve; nothing checks that the cited
    items support the correction.
    """
    if envelope.premise_correction is None:
        return validate_answer(envelope, bundle)
    errors: list[str] = []
    if bundle.decision != "answer":
        errors.append("a premise correction requires an answerable evidence bundle")
    if not envelope.citations:
        errors.append("a premise correction requires at least one citation")
    if envelope.insufficient_evidence:
        if envelope.answer not in (None, ""):
            errors.append("an insufficient evidence response cannot contain an answer")
    elif not envelope.answer or not envelope.answer.strip():
        errors.append("an answer response requires non-empty answer text")
    if len(set(envelope.citations)) != len(envelope.citations):
        errors.append("citations must not be duplicated")
    unknown = sorted(set(envelope.citations) - {item.chunk_id for item in bundle.items})
    if unknown:
        errors.append("unknown citation ids: " + ", ".join(unknown))
    return ValidationResult(valid=not errors, errors=tuple(errors))
