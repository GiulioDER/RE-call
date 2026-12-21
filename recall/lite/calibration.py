"""Automatic calibration for a `LiteStore`: certified trust with no labelled query file.

The hosted upload path already proved the chain (`recall_mcp.desktop_ingest._certify_upload`,
memo `the-hosted-ingest-path-auto-calibrates`): generate a labelled query set from the corpus
itself (`recall.calibration_queryset.generate_offline`, no model, no network), measure each query's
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
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from recall.lite.calibration_serving import (
    ARTIFACT_READ_ERRORS as ARTIFACT_READ_ERRORS,
    MAX_BRIDGE_CORPUS_DELTA as MAX_BRIDGE_CORPUS_DELTA,
    CarryForward as CarryForward,
    CarrySource as CarrySource,
    _carried_artifact as _carried_artifact,
    _fit_width as _fit_width,
    _fitted_for_another_model as _fitted_for_another_model,
    _identity as _identity,
    _manifest_objects as _manifest_objects,
    _stored_evidence as _stored_evidence,
    _text_digest as _text_digest,
    _used_by_fit as _used_by_fit,
    artifact_from_json as artifact_from_json,
    artifact_to_json as artifact_to_json,
    bound_from_meta as bound_from_meta,
    carry_forward as carry_forward,
    corpus_digest as corpus_digest,
    corpus_digest_hashed as corpus_digest_hashed,
    fitted_for_another_model as fitted_for_another_model,
    fitted_for_another_profile as fitted_for_another_profile,
    pipeline_fingerprint as pipeline_fingerprint,
    resolve as resolve,
    source_digests as source_digests,
    vectors_match_embedding as vectors_match_embedding,
)

from recall.calibration import from_samples
from recall.calibration_v2 import (
    DEFAULT_MAX_CORPUS_DELTA,
    CalibrationArtifactV2,
    CalibrationStatus,
    canonical_query_set,
    require_distinct_scored_queries,
)
from recall.embedding_core import embed_query, embedding_profile
from recall.calibration_sampling import measure_top_cosines
from recall.lineage import canonical_json, canonical_sha256
from recall.errors import LiteStoreError
from recall.calibration_near_miss import describe as describe_near_miss
from recall.calibration_near_miss import UNAVAILABLE_MESSAGE, coverage_summary, fit_coverage
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite.store import CorpusSnapshot, LiteStore

CREATED_BY = "recall-lite"
_PLACEHOLDER_CHECKSUM = "0" * 64
_log = get_logger("lite.calibration")

#: Fits a background refit may run in a row while the newest fit still does not cover the corpus.
_MAX_REFIT_ATTEMPTS = 3


@dataclass(frozen=True)
class CalibrationOutcome:
    """What `auto_calibrate` did: the status the store now resolves to, and why in plain words."""

    status: CalibrationStatus
    reason: str
    artifact: CalibrationArtifactV2 | None = None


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


def _query_set(texts: list[str]) -> tuple[list[dict[str, Any]] | None, str]:
    """`_query_set_for` from the hosted path: the default size, then the certification floor."""
    from recall.calibration_queryset import (
        DEFAULT_PER_CLASS,
        MIN_PER_CLASS,
        QuerySetError,
        canonicalize,
        generate_offline,
    )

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
    # is deduplicated by query already (`recall.calibration_queryset.canonicalize`), so this refuses only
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
    full: Callable[[_UpkeepRequest, _RefitJob], None] | None = None

    def covers(self, other: _UpkeepRequest) -> bool:
        """True when running this request does everything `other` asks: the same model and
        environment (so the same rescue mode and artifact root), and a refit asks less than a full
        upkeep."""
        def settings(request: _UpkeepRequest) -> tuple[object, ...]:
            env = None if request.env is None else sorted(request.env.items())
            return str(request.embedder.name), int(request.embedder.dim), env

        return (self.full is not None or other.full is None) and settings(self) == settings(other)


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


def _run_requests(job: _RefitJob, request: _UpkeepRequest | None) -> None:
    try:
        while request is not None:
            try:
                (request.full or _refit)(request, job)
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
