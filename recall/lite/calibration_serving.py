"""Read and re-verify the calibration that serves a Lite corpus."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, cast

from recall.calibration_v2 import (
    DEFAULT_MAX_CARRY_FORWARD_ERROR,
    DEFAULT_MAX_CORPUS_DELTA,
    CalibrationArtifactV2,
    CalibrationError,
    CalibrationResolution,
    CalibrationStatus,
    InheritedThresholdVerdict,
    QuerySetChanged,
    carried_provenance,
    corpus_delta,
    judge_inherited_threshold,
    stored_query_set,
)
from recall.embedding_core import embedding_profile, profile_lineage_mismatch
from recall.calibration_sampling import measure_top_cosines
from recall.lineage import canonical_json, canonical_sha256
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.embeddings import Embedder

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

def generation_id_for(fingerprint: str) -> str:
    """The lite generation id of a corpus fingerprint, in the place a Postgres generation id goes."""
    return "lite-" + fingerprint[:16]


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

def pipeline_fingerprint(model: str, dimension: int) -> str:
    """The lite pipeline's identity: the store kind and the embedder that fills it."""
    return canonical_sha256({"store": "recall-lite", "embedder": {"model": model, "dimension": dimension}})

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


class _CalibrationSource(CarrySource, Protocol):
    """The store operations used to resolve the current calibration."""

    def bound_embedder(self) -> tuple[str, int] | None: ...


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


def _fitted_for_another_model(store: _CalibrationSource, fit: CalibrationArtifactV2) -> bool:
    return fitted_for_another_model(store.bound_embedder(), fit) or fitted_for_another_profile(
        store.embedding_fingerprints(), fit
    )


def resolve(store: _CalibrationSource) -> CalibrationResolution:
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
