"""Automatic calibration for a `LiteStore`: certified trust with no labelled query file.

The hosted upload path already proved the chain (`recall_mcp.desktop_ingest._certify_upload`,
memo `the-hosted-ingest-path-auto-calibrates`): generate a labelled query set from the corpus
itself (`recall.wizard.queryset.generate_offline`, no model, no network), measure each query's
exact best cosine (`recall.calibration_sampling.measure_top_cosines` over `LiteStore.top_cosine`), and
fit with the shared `recall.calibration.from_samples`. Nothing here is a second implementation of
a rule: the query generator, the measurement and the fit are the ones the Postgres path uses, and
the result is the same `CalibrationArtifactV2`, checksummed, so `trusted_search` consumes it
unchanged through `LiteStore.resolve_calibration`.

What differs is only where it lives: one SQLite table instead of `recall_calibrations`, and the
corpus fingerprint is a digest of the stored chunks (ids, text and vectors) rather than a generation's.

**A changed corpus re-verifies its threshold instead of refitting it** (`carry_forward`). A fit
stores what it was measured on: its labelled questions, their vectors and the corpus by source.
When the corpus changes, those vectors are re-scored against it (no embedding, so it costs
milliseconds rather than the seconds a fit costs) and the FIXED threshold is judged on the fresh
scores by the rule the Postgres carry-forward applies
(`recall.calibration_v2.judge_inherited_threshold`): it must still certify AND decide each class
within `DEFAULT_MAX_CARRY_FORWARD_ERROR`. The exact semantics, which every caller and the trust
gate see through `resolve`:

| corpus delta from the fit | re-verification | resolves | refit |
|---|---|---|---|
| any | fails, or impossible | `stale`: strict search refuses | needed now |
| up to `DEFAULT_MAX_CORPUS_DELTA` (0.25) | passes | `certified`, carried | none |
| above that, up to `MAX_BRIDGE_CORPUS_DELTA` (0.75) | passes | `certified`, carried | due |
| above `MAX_BRIDGE_CORPUS_DELTA` | not tried | `stale`: strict search refuses | needed now |

So a calibration that failed re-verification is never served, whatever the delta, and the delta
decides only how far the labelled questions are trusted to speak for the questions nobody
labelled. `ensure_calibrated` performs a due or needed refit inline by default. With
`background=True` (the MCP write path) it runs in a background thread, so the write returns at
once. A store whose fit did not certify is refitted only once it has grown or shrunk by a quarter
of the chunks that fit measured, so a corpus that does not separate is not refitted on every write. Meanwhile the
carried calibration serves only while it still re-verifies, which `resolve` re-checks on every
corpus change. Carried calibrations are never stored as calibrations: each is recomputed from the
fit and its evidence, and `ensure_calibrated` records the lineage as a `calibration_carried_forward`
audit event, so the newest stored calibration is always a FIT.

Why the delta is not the alarm: measured over 57 snapshots of three real corpora, a frozen
threshold first exceeded the 0.10 error bound at a corpus delta of 0.945, and a delta-only rule at
0.25 would have demanded 56 recalibrations of which 5 were needed. What moves is false confirm,
tracking growth, which the re-verification measures directly.

A corpus too small to produce a query set (about 21 chunks, memo `the-certifying-floor-is-21-chunks`)
has no calibration at all and resolves `missing`, with the reason in plain words.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, cast

from recall.calibration import from_samples
from recall.calibration_v2 import (
    DEFAULT_MAX_CARRY_FORWARD_ERROR,
    DEFAULT_MAX_CORPUS_DELTA,
    CalibrationArtifactV2,
    CalibrationError,
    CalibrationResolution,
    CalibrationStatus,
    InheritedThresholdVerdict,
    QuerySetChanged,
    canonical_query_set,
    carried_provenance,
    corpus_delta,
    judge_inherited_threshold,
    require_distinct_scored_queries,
    stored_query_set,
)
from recall.embedding_core import embed_query, embedding_profile, profile_lineage_mismatch
from recall.calibration_sampling import measure_top_cosines
from recall.lineage import canonical_json, canonical_sha256
from recall.lite.store import LiteStoreError
from recall.calibration_near_miss import describe as describe_near_miss
from recall.calibration_near_miss import UNAVAILABLE_MESSAGE, coverage_summary, fit_coverage
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite.store import CorpusSnapshot, LiteStore

CREATED_BY = "recall-lite"
_PLACEHOLDER_CHECKSUM = "0" * 64
_log = get_logger("lite.calibration")

#: Past this corpus delta from the fit, a carried threshold is no longer served at all, however
#: well it re-verifies. Between `DEFAULT_MAX_CORPUS_DELTA` (where a refit becomes due) and this, the
#: carried calibration bridges the refit, so a write that crosses the refit line does not turn
#: strict search off while the refit runs.
#:
#: 0.75 is a ceiling, not a measured safe distance. Over 57 snapshots of three real corpora
#: (2026-08-21) a frozen threshold first exceeded its error bound at a delta of 0.945 (`docs`), and
#: the memory corpus never crossed it across deltas up to 0.778; one embedder, generated queries.
#: It bounds only how long a store with no refit landing (a writer that never calls
#: `ensure_calibrated`, or writes outpacing the refit) keeps answering from a threshold it did not
#: fit; re-verification still decides at every delta below it.
#:
#: Widened from 0.50 on 2026-10-12. At 0.50 the bridge from a fit at N memos closed at 2N, which on
#: a young store is narrower than the writes a background refit takes to land: measured at one
#: write per 0.3 s against an 8 s refit, a fit at 33 memos was due at 45 and closed at 67, and 1 to 5
#: writes left strict search refusing before the next refit landed. At 0.75 it closes at 4N.
MAX_BRIDGE_CORPUS_DELTA = 0.75

#: Fits a background refit may run in a row while the newest fit still does not cover the corpus.
_MAX_REFIT_ATTEMPTS = 3


@dataclass(frozen=True)
class CarryForward:
    """What `carry_forward` found: a certified carried artifact, or why there is none."""

    #: The fit's threshold bound to the corpus as it is now; None when it may not be served.
    artifact: CalibrationArtifactV2 | None
    reason: str
    #: True when the fit should be replaced: the corpus moved past `DEFAULT_MAX_CORPUS_DELTA`, or
    #: the threshold may not be served at all.
    refit_due: bool
    #: The fit the threshold comes from, when there is one.
    origin: CalibrationArtifactV2 | None = None
    #: Delta counts and per-class error rates, as a carried artifact's provenance records them.
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationOutcome:
    """What `auto_calibrate` did: the status the store now resolves to, and why in plain words."""

    status: CalibrationStatus
    reason: str
    artifact: CalibrationArtifactV2 | None = None


def pipeline_fingerprint(model: str, dimension: int) -> str:
    """The lite pipeline's identity: the store kind and the embedder that fills it."""
    return canonical_sha256({"store": "recall-lite", "embedder": {"model": model, "dimension": dimension}})


class _RecordingEmbedder:
    """Passes queries through to `embed_query(inner, ...)` and keeps each vector, in order.

    Lets a fit measure with `measure_top_cosines`, the one sampling rule every calibration uses,
    and keep the vectors it embedded for `carry_forward` without embedding anything twice.
    """

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.vectors: list[list[float]] = []

    def embed_query(self, text: str) -> list[float]:
        vector = embed_query(self._inner, text)
        self.vectors.append(vector)
        return vector

    def embed(self, texts: list[str]) -> list[list[float]]:  # not reached: embed_query is preferred
        return [self.embed_query(text) for text in texts]


class _StoredQueryEmbedder:
    """Answers each labelled question with the vector stored at fit time: re-scoring embeds nothing."""

    def __init__(self, name: str, dim: int, vectors: Mapping[str, list[float]]) -> None:
        self.name = name
        self.dim = dim
        self._vectors = vectors

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]

    def embed(self, texts: list[str]) -> list[list[float]]:  # not reached: embed_query is preferred
        return [self._vectors[text] for text in texts]


def source_digests(rows: Sequence[tuple[str, str, str]]) -> dict[str, str]:
    """`{source: digest of its (chunk id, text)}` from `(source, id, text)` rows.

    Ids and texts only, unlike `corpus_digest`, which since PR 896's audit also hashes the stored
    vectors: a source digest is the unit `corpus_delta` counts (which memos changed), and every fit
    stores the manifest it was measured on, so this must stay the function those manifests were
    written with. (Restack fix: the two PRs met here, and the pair rows would not unpack as triples.)
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    for source, cid, text in rows:
        grouped.setdefault(source, []).append((cid, text))
    return {source: _text_digest(chunks) for source, chunks in grouped.items()}


def _text_digest(rows: list[tuple[str, str]]) -> str:
    """sha256 over ids and text hashes, sorted by id: `corpus_digest` before vectors joined it."""
    outer = hashlib.sha256()
    for cid, text in sorted(rows):
        outer.update(cid.encode("utf-8"))
        outer.update(b"\x00")
        outer.update(hashlib.sha256(text.encode("utf-8")).digest())
    return outer.hexdigest()


def _query_set(texts: list[str]) -> tuple[list[dict[str, Any]] | None, str]:
    """`_query_set_for` from the hosted path: the default size, then the certification floor."""
    from recall.wizard.queryset import DEFAULT_PER_CLASS, MIN_PER_CLASS, QuerySetError, canonicalize, generate_offline

    last = ""
    # Sorted by content: `texts` come in chunk id order, and a chunk id hashes the file's path, so
    # the sample (and the threshold) would otherwise depend on where the memos live.
    ordered = sorted(texts)
    for per_class in (DEFAULT_PER_CLASS, MIN_PER_CLASS):
        try:
            return canonicalize(generate_offline(ordered, per_class=per_class)), ""
        except QuerySetError as exc:
            last = str(exc)
    return None, last


def artifact_from_json(raw: str) -> CalibrationArtifactV2:
    """Rebuild a stored artifact and verify its checksum, as `import_bundle` does."""
    values = json.loads(raw)
    values["separability_ci"] = tuple(values["separability_ci"])
    artifact = CalibrationArtifactV2(**values)
    artifact.verify_checksum()
    return artifact


def artifact_to_json(artifact: CalibrationArtifactV2) -> str:
    payload = artifact.immutable_payload()
    payload["lifecycle_state"] = artifact.lifecycle_state
    payload["checksum"] = artifact.checksum
    return canonical_json(payload).decode("utf-8")


def _manifest_objects(sources: Mapping[str, str]) -> list[dict[str, str]]:
    return [{"uri": uri, "sha256": digest} for uri, digest in sources.items()]


def _identity(model: object, dimension: object) -> tuple[str, int]:
    return str(model), int(cast("Any", dimension))


class CarrySource(Protocol):
    """The store reads `carry_forward` makes: a `LiteStore`, or doctor's read-only stand-in."""

    @property
    def tenant(self) -> str: ...

    def latest_calibration_json(self) -> str | None: ...

    def calibration_evidence(self, calibration_id: str) -> tuple[str, bytes, str] | None: ...

    def corpus_fingerprint(self) -> str: ...

    def embedding_fingerprints(self) -> frozenset[str | None]: ...

    def source_manifest(self) -> dict[str, str]: ...

    def lite_generation_id(self) -> str: ...

    def top_cosine(self, vector: list[float]) -> float: ...


#: What reading a stored artifact raises when the row does not verify.
ARTIFACT_READ_ERRORS = (CalibrationError, ValueError, KeyError, TypeError)


def _used_by_fit(embedder: Embedder, fit: CalibrationArtifactV2, fit_identity: tuple[str, int]) -> bool:
    return _identity(embedder.name, embedder.dim) == fit_identity and profile_lineage_mismatch(
        embedder, fit.embedder_identity.get("profile_id"), fit.embedder_identity.get("profile_fingerprint")
    ) is None


def carry_forward(
    store: CarrySource,
    fit: CalibrationArtifactV2 | None = None,
    *,
    embedder: Embedder | None = None,
    now: datetime | None = None,
    max_corpus_delta: float = DEFAULT_MAX_CORPUS_DELTA,
    max_error: float = DEFAULT_MAX_CARRY_FORWARD_ERROR,
) -> CarryForward:
    """Re-verify the newest fit's FIXED threshold on the corpus as it is now, without refitting.

    The fit's own labelled questions are re-scored against the current corpus from the vectors
    stored with it, and the threshold is judged on those fresh scores by
    `judge_inherited_threshold`, the rule the Postgres carry-forward applies. The delta is measured
    from the FIT's corpus, by source, not summed over steps: the fit's source manifest is kept with
    it, so the chain is never longer than one step and its drift is exact. See the module docstring
    for what each outcome resolves to.

    `embedder`, when given, must be the one the fit used (a threshold binds to one model). Read
    paths pass none: the trust gate compares the runtime embedder with the stored one itself.
    """
    if fit is None:
        raw = store.latest_calibration_json()
        if raw is None:
            return CarryForward(None, "no calibration has been fitted yet", refit_due=True)
        fit = artifact_from_json(raw)
    origin = fit

    def refuse(reason: str, provenance: Mapping[str, Any] | None = None) -> CarryForward:
        return CarryForward(None, reason, refit_due=True, origin=origin, provenance=dict(provenance or {}))

    if fit.carry_forward is not None:
        return refuse("a carried calibration is not carried again; it is refitted")
    if not fit.certified:
        return refuse("the last fit did not certify, so it has no threshold to carry")
    width = _fit_width(fit)
    if width is None:
        return refuse("the fit records no usable embedding width, so it cannot be shown to be any model's")
    fit_identity = (str(fit.embedder_identity.get("model")), width)
    if embedder is not None and not _used_by_fit(embedder, fit, fit_identity):
        return refuse("the embedder is not the one the fit used, and a threshold binds to one model")
    if fitted_for_another_profile(store.embedding_fingerprints(), fit):
        return refuse("the current vectors and previous calibration use different embedding profiles")
    evidence = _stored_evidence(store, fit, fit_identity[1])
    if isinstance(evidence, str):
        return refuse(evidence)
    labels, vectors, fitted_sources = evidence
    fingerprint = store.corpus_fingerprint()
    delta = corpus_delta(_manifest_objects(fitted_sources), _manifest_objects(store.source_manifest()))
    moved = float(delta["corpus_delta"])
    changes = (
        f"{delta['sources_added']} added, {delta['sources_removed']} removed, "
        f"{delta['sources_modified']} modified of {delta['sources_union']} sources"
    )
    if moved > MAX_BRIDGE_CORPUS_DELTA:
        return refuse(
            f"the memory changed by {moved:.0%} of its sources since the fit ({changes}), past the "
            f"{MAX_BRIDGE_CORPUS_DELTA:.0%} a carried threshold may span",
            delta,
        )
    by_text = {
        str(entry["query"]): row.tolist()
        for entry, row in zip(labels, vectors.reshape(len(labels), fit_identity[1]), strict=True)
    }
    scorer = _StoredQueryEmbedder(fit_identity[0], fit_identity[1], by_text)
    answerable, unanswerable = measure_top_cosines(cast("Any", store), cast("Any", scorer), list(labels))
    if store.corpus_fingerprint() != fingerprint:
        return refuse("the memory changed while its calibration was being re-verified", delta)
    try:
        verdict = judge_inherited_threshold(fit, answerable, unanswerable, max_error=max_error)
    except CalibrationError as exc:
        return refuse(f"the fit's threshold cannot be judged on the memory as it is now: {exc}", delta)
    provenance = {
        # Measured from the fit itself, not summed over steps: there is only ever one step.
        **carried_provenance(
            fit,
            verdict,
            delta,
            cumulative_corpus_delta=moved,
            max_corpus_delta=max_corpus_delta,
            max_error=max_error,
        ),
        "max_bridge_corpus_delta": MAX_BRIDGE_CORPUS_DELTA,
        "refit_due": moved > max_corpus_delta,
    }
    if not verdict.certified:
        return refuse(f"the fit's threshold does not pass on the memory as it is now: {verdict.reason}", provenance)
    artifact = _carried_artifact(store, fit, verdict, fingerprint, answerable, unanswerable, provenance, now)
    errors = verdict.errors
    return CarryForward(
        artifact,
        f"carried forward: the memory changed by {moved:.1%} of its sources since the fit ({changes}) and "
        f"the fit's threshold {fit.threshold:.4f} still decides its test questions (false abstain "
        f"{errors['false_abstain_rate']:.1%}, false confirm {errors['false_confirm_rate']:.1%})",
        refit_due=moved > max_corpus_delta,
        origin=fit,
        provenance=provenance,
    )


def _stored_evidence(
    store: CarrySource, fit: CalibrationArtifactV2, width: int
) -> tuple[tuple[dict[str, Any], ...], Any, dict[str, Any]] | str:
    """The fit's kept test questions, their vectors and its source manifest, or why they do not read."""
    stored = store.calibration_evidence(fit.calibration_id)
    if stored is None:
        return "this calibration was fitted before its test questions were kept, so it is refitted"
    import numpy as np

    try:
        labels = stored_query_set(json.loads(stored[0]), fit.query_set_digest)
        vectors: Any = np.frombuffer(stored[1], dtype=np.float32)
        if vectors.size != len(labels) * width:
            return "the stored test-question vectors do not match the questions"
        fitted_sources = json.loads(stored[2])
        if not isinstance(fitted_sources, dict):
            return "the stored source manifest does not read"
    except QuerySetChanged:
        return "the stored test questions no longer match the calibration's digest"
    except (CalibrationError, ValueError, TypeError) as exc:
        return f"the stored evidence does not read: {exc}"
    return labels, vectors, fitted_sources


def _carried_artifact(
    store: CarrySource,
    fit: CalibrationArtifactV2,
    verdict: InheritedThresholdVerdict,
    fingerprint: str,
    answerable: list[float],
    unanswerable: list[float],
    provenance: dict[str, Any],
    now: datetime | None,
) -> CalibrationArtifactV2:
    """The carried artifact `carry_forward` returns for a threshold that still passes."""
    runtime = verdict.runtime
    draft = CalibrationArtifactV2(
        # One id per (fit, corpus), so every process serving this corpus names the same calibration.
        calibration_id="cal_" + canonical_sha256({"carried_from": fit.calibration_id, "corpus": fingerprint})[:32],
        tenant_id=store.tenant,
        generation_id=store.lite_generation_id(),
        embedder_identity=dict(fit.embedder_identity),
        pipeline_fingerprint=fit.pipeline_fingerprint,
        corpus_fingerprint=fingerprint,
        query_set_digest=fit.query_set_digest,
        threshold=runtime.threshold,
        scale=runtime.scale,
        separability=verdict.separability,
        separability_ci=verdict.separability_ci,
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        certified=True,
        certification_reason=runtime.certification_reason,
        lifecycle_state="published",
        created_at=(now or datetime.now(UTC)).isoformat(),
        created_by=CREATED_BY,
        scores={"answerable": answerable, "unanswerable": unanswerable},
        checksum=_PLACEHOLDER_CHECKSUM,
        carry_forward=provenance,
    )
    return dataclasses.replace(draft, checksum=canonical_sha256(draft.immutable_payload()))


def _fit_width(fit: CalibrationArtifactV2) -> int | None:
    """The width `fit` records, or None when it records none or one that is not a positive
    integer. The one reading of a fit's width, for `fitted_for_another_model` and `carry_forward`
    (CCA CODE-001): such a fit cannot be shown to be any model's, so neither may trust it."""
    try:
        # `.get` is `Any | None` to mypy; a None width raises TypeError here, which is the point.
        width = int(cast("Any", fit.embedder_identity.get("dimension")))
    except (TypeError, ValueError):
        return None
    return width if width >= 1 else None


def bound_from_meta(meta: Mapping[str, Any]) -> tuple[str, int] | None:
    """The `(model, dimension)` a store's meta binds it to, or None before a model is recorded.

    The one reading of the binding: `LiteStore.bound_embedder` (search) and `inspect_lite_file`
    (`recall doctor`) both call it, so they cannot disagree (CCA CODE-001). A width that does not
    parse reads as -1, which no fit recorded with its width matches, so a hand-edited value fails
    closed instead of raising."""
    if "embedder_model" not in meta:
        return None
    try:
        width = int(meta.get("embedder_dimension", -1))
    except (TypeError, ValueError):
        width = -1
    return str(meta["embedder_model"]), width


def fitted_for_another_model(bound: tuple[str, int] | None, fit: CalibrationArtifactV2) -> bool:
    """True when `fit` was fitted for another model than `bound`, the `(model, dimension)` the store
    is bound to (None before one is) (CCA STAKES-001).

    A switch rebinds the store to the model that re-embedded it even when its refit saved no fit,
    so the newest fit can be the old model's. The trust gate checks the runtime embedder against
    the binding only, and read paths carry a fit forward with no embedder, so without this the old
    model's threshold would decide the new model's answers. `recall doctor` asks it too, so its
    report and search agree on such a fit.

    A fit that records no width, or one that is not a positive integer, cannot be shown to be the
    bound model's, so it counts as another model's: it neither matches the -1 an unparseable bound
    width reads as nor raises (CCA CODE-002, BUG-003)."""
    if bound is None:
        return False
    width = _fit_width(fit)
    return width is None or bound != (str(fit.embedder_identity.get("model")), width)


def fitted_for_another_profile(fingerprints: frozenset[str | None], fit: CalibrationArtifactV2) -> bool:
    """A partially rebuilt or mixed corpus cannot share a calibrated threshold."""
    expected = fit.embedder_identity.get("profile_fingerprint")
    profile_id = fit.embedder_identity.get("profile_id")
    if expected is None:
        return profile_id is not None or any(fingerprints)
    return (
        not isinstance(profile_id, str) or not profile_id or not isinstance(expected, str)
        or not expected or fingerprints != {expected}
    )


def vectors_match_embedding(fingerprints: frozenset[str | None], embedder: Embedder) -> bool:
    """Keep the legacy fallback only when no vectors carry a recorded embedding fingerprint."""
    return not any(fingerprints) or fingerprints == {embedding_profile(embedder).fingerprint()}


def _fitted_for_another_model(store: LiteStore, fit: CalibrationArtifactV2) -> bool:
    return fitted_for_another_model(store.bound_embedder(), fit) or fitted_for_another_profile(
        store.embedding_fingerprints(), fit
    )


def resolve(store: LiteStore) -> CalibrationResolution:
    """The newest calibration, judged against the corpus as it is now.

    `missing` when none was ever stored; `uncertified` when it was fitted to this corpus and did
    not separate; `certified` when it was fitted to this corpus, or when the corpus changed and its
    threshold re-verifies on it (`carry_forward`, with the carried artifact); else `stale`.
    Only a certified resolution carries the artifact, so no other state can lend its threshold.
    """
    raw = store.latest_calibration_json()
    if raw is None:
        return CalibrationResolution(CalibrationStatus.MISSING)
    artifact = artifact_from_json(raw)
    if _fitted_for_another_model(store, artifact):
        return CalibrationResolution(CalibrationStatus.STALE)
    if artifact.corpus_fingerprint != store.corpus_fingerprint():
        carried = carry_forward(store, artifact)
        if carried.artifact is None:
            return CalibrationResolution(CalibrationStatus.STALE)
        return CalibrationResolution(CalibrationStatus.CERTIFIED, carried.artifact)
    if not artifact.certified:
        return CalibrationResolution(CalibrationStatus.UNCERTIFIED)
    return CalibrationResolution(CalibrationStatus.CERTIFIED, artifact)


def _coverage_note(
    store: LiteStore,
    snapshot: CorpusSnapshot,
    embedder: Embedder,
    calibration_id: str,
    threshold: float,
    texts: list[str],
    labels: Sequence[Mapping[str, Any]],
) -> str:
    """Report near-miss coverage at the fitted threshold, never fed back into the fit or the
    certified decision. See `recall.near_miss` for why the two are kept apart."""
    try:
        report = fit_coverage(cast("Any", snapshot), embedder, threshold, texts, labels)
        store.save_near_miss_coverage(calibration_id, report)
        return "; " + describe_near_miss(report)
    except Exception as exc:  # BROAD-CATCH: fail-open
        # The fit is already saved. Optional diagnostics cannot withdraw it, and
        # provider errors may carry private input or credentials, so log only type.
        _log.warning("Optional near-miss coverage unavailable (%s)", type(exc).__name__)
        return "; " + UNAVAILABLE_MESSAGE


def auto_calibrate(
    store: LiteStore,
    embedder: Embedder,
    *,
    now: datetime | None = None,
    queries: Sequence[Mapping[str, Any]] | None = None,
    snapshot: CorpusSnapshot | None = None,
) -> CalibrationOutcome:
    """Fit a calibration to the corpus as it is now and store it, certified or not.

    `queries` is a labelled set (`{"query", "answerable"}` entries) to fit on instead of the
    questions generated from the corpus; it is checked and canonicalised like any stored set.

    The fit reads one frozen `LiteStore.calibration_snapshot()` throughout and binds to that snapshot's
    fingerprint, so a write that lands while it runs (a background refit beside a server that keeps
    indexing) neither mixes two corpora into one fit nor wastes it: the stored fit then reads as a
    changed corpus, which `carry_forward` re-verifies like any other.
    """
    snapshot = snapshot if snapshot is not None else store.calibration_snapshot()
    model, dimension = str(embedder.name), int(embedder.dim)
    identity: dict[str, Any] = {"model": model, "dimension": dimension}
    fingerprints = snapshot.embedding_fingerprints
    if not vectors_match_embedding(fingerprints, embedder):
        return CalibrationOutcome(
            CalibrationStatus.STALE,
            "Memory contains vectors from a different or unknown embedding profile. Refresh all indexed folders.",
        )
    if any(fingerprints):
        profile = embedding_profile(embedder)
        identity.update(profile_id=profile.profile_id, profile_fingerprint=profile.fingerprint())
    sources = snapshot.source_manifest()
    texts = snapshot.texts()
    entries, why = ([dict(q) for q in queries], "") if queries is not None else _query_set(texts)
    if entries is None:
        return CalibrationOutcome(
            CalibrationStatus.MISSING,
            f"Trusted answers turn on once memory holds enough text to test itself: {len(texts)} "
            f"chunk(s) now ({why}). Add a few more memos.",
        )
    labels, query_digest = canonical_query_set(entries)
    # The PostgreSQL fit's rule too: one query twice is one cosine counted twice. The generated set
    # is deduplicated by query already (`recall.wizard.queryset.canonicalize`), so this refuses only
    # a supplied set, at the same point `canonical_query_set` refuses an identical entry.
    require_distinct_scored_queries(labels)
    recorder = _RecordingEmbedder(embedder)
    # Duck-typed as everywhere else: the scorer needs only `top_cosine`, which the snapshot has.
    answerable, unanswerable = measure_top_cosines(cast("Any", snapshot), cast("Any", recorder), list(labels))
    fingerprint = snapshot.fingerprint
    runtime = from_samples(str(embedder.name), answerable, unanswerable)
    if runtime.separability is None or runtime.separability_ci is None:
        return CalibrationOutcome(CalibrationStatus.UNCERTIFIED, "both kinds of test question are needed to calibrate")
    certified = runtime.certified is True
    draft = CalibrationArtifactV2(
        calibration_id="cal_" + uuid.uuid4().hex,
        tenant_id=store.tenant,
        generation_id=snapshot.generation_id,
        embedder_identity=identity,
        pipeline_fingerprint=pipeline_fingerprint(model, dimension),
        corpus_fingerprint=fingerprint,
        query_set_digest=query_digest,
        threshold=runtime.threshold,
        scale=runtime.scale,
        separability=runtime.separability,
        separability_ci=runtime.separability_ci,
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        certified=certified,
        certification_reason=runtime.certification_reason,
        lifecycle_state="published" if certified else "rejected",
        created_at=(now or datetime.now(UTC)).isoformat(),
        created_by=CREATED_BY,
        scores={"answerable": answerable, "unanswerable": unanswerable},
        checksum=_PLACEHOLDER_CHECKSUM,
    )
    artifact = dataclasses.replace(draft, checksum=canonical_sha256(draft.immutable_payload()))
    import numpy as np

    # Only a certified fit is ever carried forward, so only its evidence is ever read.
    evidence = (
        artifact.calibration_id,
        canonical_json(list(labels)).decode("utf-8"),
        np.asarray(recorder.vectors, dtype=np.float32).tobytes(),
        canonical_json(sources).decode("utf-8"),
    ) if certified else None
    published = store.save_calibration(
        artifact_to_json(artifact),
        created_at=artifact.created_at,
        model=model,
        dimension=dimension,
        evidence=evidence,
        uncertified_chunks=None if certified else snapshot.count(),
        snapshot=snapshot,
    )
    if not published:
        current = resolve(store)
        return CalibrationOutcome(current.status, "a corpus deletion or embedding change overtook this fit", current.artifact)
    coverage = "" if runtime.threshold is None else _coverage_note(
        store, snapshot, embedder, artifact.calibration_id, float(runtime.threshold), texts, labels
    )
    if certified:
        return CalibrationOutcome(
            CalibrationStatus.CERTIFIED,
            f"certified on {len(answerable)} answerable and {len(unanswerable)} unanswerable test questions "
            f"(separability {runtime.separability:.3f}){coverage}",
            artifact,
        )
    return CalibrationOutcome(
        CalibrationStatus.UNCERTIFIED, f"calibration did not certify: {runtime.certification_reason}{coverage}"
    )


def _record_carry(store: LiteStore, carried: CarryForward) -> None:
    """The carry's lineage in the audit ledger: carried calibrations are never stored themselves."""
    origin, keys = carried.origin, ("corpus_delta", "false_abstain_rate", "false_confirm_rate", "refit_due")
    if origin is None or not origin.certified:
        return
    payload: dict[str, Any] = {"parent_calibration_id": origin.calibration_id}
    payload.update({key: carried.provenance[key] for key in keys if key in carried.provenance})
    if carried.artifact is not None:
        store.append_audit_event(
            "calibration_carried_forward",
            {"calibration_id": carried.artifact.calibration_id, **payload},
            generation_id=carried.artifact.generation_id,
            actor=CREATED_BY,
            event_id="evt_carry_" + carried.artifact.calibration_id,
        )
    else:
        store.append_audit_event(
            "calibration_carry_forward_refused",
            {**payload, "reason": carried.reason},
            generation_id=store.lite_generation_id(),
            actor=CREATED_BY,
        )


def _uncertified_refit_waits(store: LiteStore, fit: CalibrationArtifactV2) -> bool:
    """True while `fit` did not certify and the corpus has not grown or shrunk by
    `DEFAULT_MAX_CORPUS_DELTA` of the chunks it measured (CCA PERF-001).

    Without this an uncertified store refitted on every write, a full fit each time, and kept every
    fit as a row. The same quarter that makes a certified fit's refit due bounds how often a store
    that does not separate is retried, so its fits grow with the log of its size. A shrink counts
    too (owner decision 2026-11-18, CCA NUM-001): a forget can remove the memos that kept the fit
    from separating, and growth alone would hold the store stale until it outgrew its old size. A
    fit for another model, or one recorded before the count was kept, is refitted as before.
    """
    if fit.certified or _fitted_for_another_model(store, fit):
        return False
    measured = store.uncertified_fit_chunks()
    return measured is not None and abs(store.count() - measured) < measured * DEFAULT_MAX_CORPUS_DELTA


def ensure_calibrated(
    store: LiteStore,
    embedder: Embedder,
    *,
    background: bool = False,
    env: Mapping[str, str] | None = None,
    snapshot: CorpusSnapshot | None = None,
) -> CalibrationOutcome:
    """Keep a calibration in force after a write: carry it forward when it re-verifies, else refit.

    Never fitted: fit now, inline, whatever `background` says (the first fit, below or at the
    certifying floor, behaves as it always has). Unchanged since the fit: keep it; a fit that did
    not certify is not retried on the same corpus, because the query set and the measurement are
    deterministic, nor on a changed one until it has grown or shrunk by a quarter
    (`_uncertified_refit_waits`).
    Changed: `carry_forward`. A carry within `DEFAULT_MAX_CORPUS_DELTA` is the whole answer and
    costs no embedding. A due refit (past that delta), or a needed one (the carry failed, or the
    fit never certified), runs inline by default; with `background=True` it runs in a background
    thread (`schedule_refit`) and this returns at once, with the carried calibration in force when
    it re-verified and `stale` (strict search refuses) when it did not.
    """
    if not vectors_match_embedding(store.embedding_fingerprints(), embedder):
        return CalibrationOutcome(CalibrationStatus.STALE, "The runtime embedder does not match the stored vectors")
    raw = store.latest_calibration_json()
    if raw is None:
        return auto_calibrate(store, embedder, snapshot=snapshot)
    try:
        fit = artifact_from_json(raw)
    except ARTIFACT_READ_ERRORS as exc:
        # A newest row this release cannot read (written by a newer one, or damaged) has no
        # threshold to keep, and refitting is the way out: the new fit becomes the newest row.
        _log.warning("the newest lite calibration does not verify (%s); refitting", type(exc).__name__)
        return auto_calibrate(store, embedder, snapshot=snapshot)
    incompatible = _fitted_for_another_model(store, fit)
    if not incompatible and fit.corpus_fingerprint == store.corpus_fingerprint():
        if fit.certified:
            return CalibrationOutcome(CalibrationStatus.CERTIFIED, "already certified for this corpus", fit)
        # A fit recorded before the count was kept is refitted at the next change (CCA CODE-009).
        when = (
            "when memory next changes"
            if store.uncertified_fit_chunks() is None
            else f"once it has grown or shrunk by {DEFAULT_MAX_CORPUS_DELTA:.0%}"
        )
        return CalibrationOutcome(
            CalibrationStatus.UNCERTIFIED, f"this corpus was calibrated and did not certify; it is refitted {when}"
        )
    if _uncertified_refit_waits(store, fit):
        return CalibrationOutcome(
            CalibrationStatus.STALE,
            "the last fit did not certify, so strict search refuses; it is refitted once memory has grown or "
            f"shrunk by {DEFAULT_MAX_CORPUS_DELTA:.0%}",
        )
    carried = (
        CarryForward(None, "the current vectors and previous calibration use different embedding profiles", refit_due=True)
        if incompatible else carry_forward(store, fit, embedder=embedder)
    )
    _record_carry(store, carried)
    if carried.artifact is not None and not carried.refit_due:
        return CalibrationOutcome(CalibrationStatus.CERTIFIED, carried.reason, carried.artifact)
    if background:
        schedule_refit(store, embedder, env=env)
        if carried.artifact is not None:
            return CalibrationOutcome(
                CalibrationStatus.CERTIFIED, carried.reason + "; a refit is due and is running in the background", carried.artifact
            )
        return CalibrationOutcome(
            CalibrationStatus.STALE,
            f"{carried.reason}; strict search refuses until the refit running in the background lands",
        )
    return auto_calibrate(store, embedder, snapshot=snapshot)


@dataclass(frozen=True)
class _UpkeepRequest:
    """One write's background upkeep, with the store, embedder and environment it was asked with."""

    store: LiteStore
    embedder: Embedder
    #: The environment of the write, which the atomic rescue build reads (`recall.lite.atomic`).
    env: Mapping[str, str] | None
    #: The whole `recall.lite.upkeep.after_write` an erasure owes, not only a due refit.
    full: bool = False

    def covers(self, other: _UpkeepRequest) -> bool:
        """True when running this request does everything `other` asks: the same model and
        environment (so the same rescue mode and artifact root), and a refit asks less than a full
        upkeep."""
        def settings(request: _UpkeepRequest) -> tuple[object, ...]:
            env = None if request.env is None else sorted(request.env.items())
            return str(request.embedder.name), int(request.embedder.dim), env

        return (self.full or not other.full) and settings(self) == settings(other)


@dataclass
class _RefitJob:
    thread: threading.Thread | None = None
    #: Requests that landed while this job ran, run in order after it, none covering another.
    pending: list[_UpkeepRequest] = field(default_factory=list)
    finished: bool = False
    outcome: CalibrationOutcome | None = None
    error: str | None = None


_REFIT_LOCK = threading.Lock()
_REFITS: dict[str, _RefitJob] = {}


def _refit_key(store: LiteStore) -> str:
    return str(store.path.resolve())


def _refit_wanted(store: LiteStore) -> bool:
    """True while a refit is due: the newest fit no longer covers the corpus, and is not an
    uncertified fit still waiting for its corpus to grow or shrink (`_uncertified_refit_waits`)."""
    raw = store.latest_calibration_json()
    if raw is None:
        return True
    try:
        fit = artifact_from_json(raw)
    except ARTIFACT_READ_ERRORS:
        return True
    if _fitted_for_another_model(store, fit):
        return True
    if fit.corpus_fingerprint == store.corpus_fingerprint() or _uncertified_refit_waits(store, fit):
        return False
    carried = carry_forward(store, fit)
    return carried.artifact is None or carried.refit_due


def _refit(request: _UpkeepRequest, job: _RefitJob) -> None:
    from recall.lite.writer_lock import lite_lane

    for _attempt in range(_MAX_REFIT_ATTEMPTS):
        # `_REFIT_LOCK` dedupes refits inside one process; the file's `refit` lane does it
        # across processes (two MCP servers writing one store). It is coalescing and skips
        # rather than raises: a refit already QUEUED will see this write when it starts, and a
        # lane that cannot be had leaves the store carried or stale until the next write, never
        # wrong. The re-check inside the lane is what stops a refit that waited behind another
        # process's fit from fitting the same corpus again.
        with lite_lane(request.store.path, lane="refit", purpose="calibrate", coalesce=True, on_busy="skip") as ticket:
            if ticket is None or not _refit_wanted(request.store):
                return
            job.outcome = _fit_and_build(request.store, request.embedder, env=request.env)


def _upkeep(request: _UpkeepRequest, job: _RefitJob) -> None:
    from recall.lite.upkeep import after_write

    done = after_write(request.store, request.embedder, env=request.env, write_env=request.env, erasure=True)
    if done.calibration is not None:
        job.outcome = done.calibration
    if done.failure is not None:
        stage, error = done.failure
        job.error = f"{stage}: {type(error).__name__}"
        _log.warning("background upkeep of %s failed: %s", request.store.path, job.error)


def _run_requests(job: _RefitJob, request: _UpkeepRequest | None) -> None:
    try:
        while request is not None:
            try:
                (_upkeep if request.full else _refit)(request, job)
            except Exception as exc:  # BROAD-CATCH: fail-closed  # a failed refit leaves the store stale, never wrong
                job.error = type(exc).__name__
                _log.warning("background calibration refit of %s failed: %s", request.store.path, job.error)
            with _REFIT_LOCK:
                # Taken under the lock that `_schedule` queues under, so a request is either seen
                # here or starts a new job: never lost between the two.
                request = job.pending.pop(0) if job.pending else None
                job.finished = request is None
    finally:
        with _REFIT_LOCK:
            job.finished = True


def _schedule(request: _UpkeepRequest) -> bool:
    key = _refit_key(request.store)
    with _REFIT_LOCK:
        job = _REFITS.get(key)
        if job is not None and not job.finished:
            if not any(queued.covers(request) for queued in job.pending):
                job.pending[:] = [queued for queued in job.pending if not request.covers(queued)]
                job.pending.append(request)
            return False
        job = _RefitJob()
        job.thread = threading.Thread(
            target=_run_requests, args=(job, request), name="recall-lite-refit", daemon=True
        )
        _REFITS[key] = job
        job.thread.start()
    return True


def schedule_refit(store: LiteStore, embedder: Embedder, *, env: Mapping[str, str] | None = None) -> bool:
    """Refit `store` in a background thread; False when one is already running for its file.

    A running job is not doubled: the request waits behind it, with its own embedder and `env`,
    and runs unless a request already waiting does everything it asks (`_UpkeepRequest.covers`).
    A refit fits again (up to `_MAX_REFIT_ATTEMPTS` in a row) while the newest fit no longer covers
    the corpus. The thread is a daemon, so a process that exits mid-fit stores nothing, and the next
    write schedules again. `env` is the environment of the write that scheduled it: the refit's
    atomic rescue build reads it (`recall.lite.atomic`), as the write's own build did.
    """
    return _schedule(_UpkeepRequest(store, embedder, env))


def schedule_upkeep(store: LiteStore, embedder: Embedder, *, env: Mapping[str, str] | None = None) -> bool:
    """Run the whole `recall.lite.upkeep.after_write` for `store` in the background thread
    `schedule_refit` uses, for a write that must not wait for the provider (an MCP erasure, which
    stores its receipt and releases its lane first). A refit already waiting with the same embedder
    and `env` is folded into it; one with other settings still runs after it."""
    return _schedule(_UpkeepRequest(store, embedder, env, full=True))


def wait_for_refit(store: LiteStore, timeout: float | None = None) -> CalibrationOutcome | None:
    """Wait for `store`'s background refit, if any, and return its last outcome (None if none ran)."""
    with _REFIT_LOCK:
        job = _REFITS.get(_refit_key(store))
    if job is None or job.thread is None:
        return None
    job.thread.join(timeout)
    return job.outcome


def status_report(store: LiteStore) -> dict[str, object]:
    """`recall_calibration_status` for a lite store: the newest calibration and what it means now."""
    resolution = resolve(store)
    raw = store.latest_calibration_json()
    latest = artifact_from_json(raw) if raw is not None else None
    report: dict[str, object] = {
        "tenant": store.tenant,
        "store": "lite",
        "generation_id": store.lite_generation_id(),
        "status": resolution.status.value,
    }
    if latest is None:
        report["message"] = "No calibration yet: indexing fits one once memory holds enough text to test itself."
        return report
    carried = (
        carry_forward(store, latest)
        if not _fitted_for_another_model(store, latest) and latest.corpus_fingerprint != store.corpus_fingerprint()
        else None
    )
    coverage_report, coverage_message = coverage_summary(store.near_miss_coverage, latest.calibration_id)
    if resolution.status is CalibrationStatus.STALE and _uncertified_refit_waits(store, latest):
        # Indexing does not refit here (`ensure_calibrated`), so it is not offered (CCA DOC-001).
        message = (
            "The memory changed since this calibration was fitted, and that fit did not certify, so strict "
            f"search refuses; indexing refits it once memory has grown or shrunk by {DEFAULT_MAX_CORPUS_DELTA:.0%}, "
            "and recall_calibration_run fits it now."
        )
    elif resolution.status is CalibrationStatus.STALE:
        message = (
            "The memory changed since this calibration was fitted and its threshold is not carried forward "
            f"({carried.reason if carried else 'no carry was possible'}); recall_index or "
            "recall_calibration_run refits it."
        )
    elif carried is not None and carried.artifact is not None:
        message = f"The memory changed since this calibration was fitted; {carried.reason}."
    else:
        message = str(latest.certification_reason or "") + "; " + coverage_message
    report.update(
        {
            "calibration_id": latest.calibration_id,
            "threshold": latest.threshold,
            "separability": latest.separability,
            "separability_ci": list(latest.separability_ci),
            "n_answerable": latest.n_answerable,
            "n_unanswerable": latest.n_unanswerable,
            "certified": latest.certified,
            "created_at": latest.created_at,
            "fitted_generation_id": latest.generation_id,
            "near_miss_coverage": coverage_report,
            "message": message,
        }
    )
    if carried is not None and carried.artifact is not None:
        keys = (
            "corpus_delta",
            "sources_added",
            "sources_removed",
            "sources_modified",
            "false_abstain_rate",
            "false_confirm_rate",
            "refit_due",
            "refit_threshold",
        )
        # The fit's separability is above; the carried one is re-measured on the corpus as it is
        # now, and is the figure `recall doctor` shows for the calibration in force.
        report["carried_forward"] = {
            "calibration_id": carried.artifact.calibration_id,
            "separability": carried.artifact.separability,
            "separability_ci": list(carried.artifact.separability_ci),
            **{key: carried.provenance.get(key) for key in keys},
        }
    return report


def run_report(
    store: LiteStore,
    embedder: Embedder,
    generation_id: str | None = None,
    queries: Sequence[Mapping[str, Any]] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """`recall_calibration_run` for a lite store: fit now, store it, and report.

    A lite calibration that certifies is in force at once; there is no draft to publish, because
    there is one corpus and nothing else it could be bound to. The fit's atomic rescue artifact is
    built from `env`, the server's runtime environment, as its search reads it.
    """
    if generation_id is not None and generation_id != store.lite_generation_id():
        raise LiteStoreError(
            f"generation {generation_id!r} is not this lite store's corpus ({store.lite_generation_id()}); "
            "a lite store calibrates the corpus it holds now"
        )
    snapshot = store.calibration_snapshot()
    outcome = auto_calibrate(store, embedder, queries=queries, snapshot=snapshot)
    from recall.lite.atomic import ensure_rescue_artifact

    atomic: dict[str, object] = {}
    try:
        ensure_rescue_artifact(store, embedder, env=env, snapshot=snapshot)
    except Exception as exc:  # BROAD-CATCH: fail-open  # the fit above is stored and in force, so the run reports it; the next write or refresh builds the artifact again
        # A raise here reported a failed run for a calibration already in force, and a retry stored
        # another fit (CCA STAKES-002). The type only: this answer reaches an MCP client.
        _log.warning("atomic rescue build after the calibration run of %s failed: %s", store.path, exc)
        atomic = {"atomic": f"atomic rescue artifact not built: {type(exc).__name__}"}
    return {**status_report(store), "outcome": outcome.status.value, "message": outcome.reason, **atomic}


def _fit_and_build(
    store: LiteStore,
    embedder: Embedder,
    *,
    queries: Sequence[Mapping[str, Any]] | None = None,
    env: Mapping[str, str] | None = None,
) -> CalibrationOutcome:
    """`auto_calibrate`, then the atomic rescue artifact its new calibration id names.

    A background refit goes through here. A write builds after its own bookkeeping instead
    (`recall.lite.refresh`), and `run_report` after the fit it reports.
    """
    snapshot = store.calibration_snapshot()
    outcome = auto_calibrate(store, embedder, queries=queries, snapshot=snapshot)
    from recall.lite.atomic import ensure_rescue_artifact

    ensure_rescue_artifact(store, embedder, env=env, snapshot=snapshot)
    return outcome


def corpus_digest(rows: list[tuple[str, str, bytes]]) -> str:
    """sha256 over ids, text hashes and stored vector hashes, sorted by id."""
    return _digest_in_order(
        (cid, hashlib.sha256(text.encode("utf-8")).digest(), hashlib.sha256(embedding).digest())
        for cid, text, embedding in sorted(rows)
    )


def corpus_digest_hashed(rows: Iterable[tuple[str, bytes, bytes]]) -> str:
    """`corpus_digest` from `(id, sha256 of the text, sha256 of the vector)`, for a reader that has
    streamed the rows once and kept only their hashes (CCA PERF-002). The same digest for the same
    rows, since chunk ids are unique."""
    return _digest_in_order(sorted(rows))


def _digest_in_order(hashed: Iterable[tuple[str, bytes, bytes]]) -> str:
    outer = hashlib.sha256()
    for cid, text_hash, vector_hash in hashed:
        outer.update(cid.encode("utf-8"))
        outer.update(b"\x00")
        outer.update(text_hash)
        outer.update(vector_hash)
    return outer.hexdigest()
