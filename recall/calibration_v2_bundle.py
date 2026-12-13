"""Files and labelled evidence for calibration bundle exchange."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from recall.calibration_v2_artifact import ARTIFACT_VERSION, CalibrationBindingError
from recall.calibration_v2_bounds import _require_bundle_field_types
from recall.lineage import canonical_json, canonical_sha256


def canonical_query_set(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], str]:
    """Normalise a labelled query set and return it with its content digest.

    The canonical form keeps only `query`, `answerable`, and (when present) a sorted,
    deduplicated `relevant_ids`, sorted by each entry's canonical JSON, so the same labels in
    any order and with any extra keys canonicalise identically. A duplicate labelled query is
    refused rather than deduplicated, because two copies of one label would silently weight it.
    Only an identical ENTRY is refused here; a fit also applies `require_distinct_scored_queries`,
    which refuses the same query repeated with different `relevant_ids` or labels.
    The returned digest is `canonical_sha256` of the canonical entries and is what is stored as
    an artifact's `query_set_digest`, so `resolve` and `carry_forward` can detect a stored set
    that no longer matches the evidence a threshold was fitted on.
    """
    normalised: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        query = entry.get("query")
        answerable = entry.get("answerable")
        if not isinstance(query, str) or not query.strip() or not isinstance(answerable, bool):
            raise CalibrationBindingError(
                f"query set entry {index} requires a non-empty query and boolean answerable"
            )
        item: dict[str, Any] = {"query": query, "answerable": answerable}
        if "relevant_ids" in entry:
            relevant = entry["relevant_ids"]
            if not isinstance(relevant, list) or not all(isinstance(v, str) for v in relevant):
                raise CalibrationBindingError(f"query set entry {index} has invalid relevant_ids")
            item["relevant_ids"] = sorted(set(relevant))
        normalised.append(item)
    if not normalised:
        raise CalibrationBindingError("query set must not be empty")
    normalised.sort(key=canonical_json)
    keys = [canonical_json(item) for item in normalised]
    if len(keys) != len(set(keys)):
        raise CalibrationBindingError("query set contains a duplicate labelled query")
    value = tuple(normalised)
    return value, canonical_sha256(list(value))


def require_distinct_scored_queries(labels: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a labelled set that repeats a query the scorer would score twice.

    `canonical_query_set` refuses an identical ENTRY, but `relevant_ids` is part of an entry and
    the scorer (`measure_top_cosines`) never reads it: two entries that differ only there, or in
    their answerable label, are the same cosine counted twice. Twenty such copies of one query
    per class would clear the certification sample floor on two queries' evidence, and one query
    labelled both ways is evidence nobody should fit on.

    Applied in `calibrate` and in the lite fit (`recall.lite.calibration.auto_calibrate`),
    whatever the set's origin: a new one, or a stored one when drift's unattended refit passes
    the parent's set back in, which then ends `failed` with this reason.
    It is not applied inside `canonical_query_set`, which also re-canonicalises stored sets on
    the serving path (`resolve_within`), where refusing would be a resolution error instead of
    a refused fit.
    """
    seen: dict[str, bool] = {}
    for item in labels:
        query = str(item["query"])
        if query in seen:
            label = (
                "with contradictory answerable labels"
                if seen[query] != bool(item["answerable"])
                else "with different relevant_ids"
            )
            raise CalibrationBindingError(
                f"query set repeats the query {query!r} {label}; the scorer would count one "
                f"cosine twice, so keep one entry per query"
            )
        seen[query] = bool(item["answerable"])


def load_query_set(path: str | Path) -> tuple[tuple[dict[str, Any], ...], str]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationBindingError(f"cannot read labelled query set {path}: {exc}") from exc
    if not isinstance(raw, list) or not all(isinstance(item, Mapping) for item in raw):
        raise CalibrationBindingError("labelled query set must be a JSON array of objects")
    return canonical_query_set(raw)


def write_calibration_bundle(payload: dict[str, Any], path: str | Path) -> Path:
    """Seal `payload` with its `bundle_checksum` and write it as canonical JSON.

    The one bundle format: `CalibrationRepository.export_bundle` and the lite store's export use it.
    """
    from recall.atomic_write import atomic_publish_bytes

    payload["bundle_checksum"] = canonical_sha256(payload)
    target = Path(path)
    atomic_publish_bytes(target, canonical_json(payload) + b"\n")
    return target


def read_calibration_bundle(path: str | Path) -> tuple[Any, bytes]:
    """Decode a bundle, retaining its raw bytes for legacy imports."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise CalibrationBindingError(f"cannot read calibration bundle {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        # ValueError, not only JSONDecodeError: bytes that are not UTF-8 raise
        # UnicodeDecodeError, which is a ValueError and not a JSONDecodeError.
        raise CalibrationBindingError(f"invalid calibration JSON: {exc}") from exc
    return data, raw


def validate_calibration_bundle(
    data: Mapping[str, Any],
    *,
    labels: Sequence[Mapping[str, Any]] | None,
    tenant_id: str,
) -> tuple[Mapping[str, Any], tuple[dict[str, Any], ...], str]:
    """Validate bundle form and operator labels before any generation lookup or scoring."""
    supplied = data.get("bundle_checksum")
    unsigned = {key: value for key, value in data.items() if key != "bundle_checksum"}
    if supplied != canonical_sha256(unsigned):
        raise CalibrationBindingError("calibration bundle checksum mismatch")
    artifact_raw = data.get("artifact")
    query_raw = data.get("query_set")
    if not isinstance(artifact_raw, Mapping) or not isinstance(query_raw, list):
        raise CalibrationBindingError("calibration bundle is malformed")
    if not all(isinstance(item, Mapping) for item in query_raw):
        raise CalibrationBindingError("bundle is malformed: query_set must hold objects")
    version = artifact_raw.get("artifact_version", 0)
    if type(version) is not int or version != ARTIFACT_VERSION:
        raise CalibrationBindingError("unsupported calibration artifact version")
    _require_bundle_field_types(artifact_raw)
    _bundle_labels, digest = canonical_query_set(query_raw)
    if digest != artifact_raw.get("query_set_digest"):
        raise CalibrationBindingError("imported query set digest does not match artifact")
    # Before any connection or embedding call, so a bundle whose labels the operator did not
    # supply costs nothing.
    if labels is None:
        raise CalibrationBindingError(
            "importing a calibration needs your own labelled query set (`--labels FILE`): a "
            "bundle's labels are not evidence, because whoever wrote it chose which queries "
            "count as answerable"
        )
    operator_labels, operator_digest = canonical_query_set(labels)
    if operator_digest != digest:
        raise CalibrationBindingError(
            f"your labelled query set ({operator_digest}) is not the one this bundle was "
            f"fitted on ({digest}); import only a calibration fitted on labels you hold"
        )
    require_distinct_scored_queries(operator_labels)
    if artifact_raw.get("tenant_id") != tenant_id:
        raise CalibrationBindingError("imported calibration belongs to another tenant")
    return artifact_raw, operator_labels, digest
