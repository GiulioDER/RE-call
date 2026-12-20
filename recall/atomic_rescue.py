"""Atomic rescue ranking and artifact compatibility imports."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping
from pathlib import Path

from recall.atomic_artifact import clear_atomic_rescue_artifact_cache as _clear_artifact_cache
from recall.atomic_artifact import (
    ARTIFACT_FILES as ARTIFACT_FILES,
    ATOMIC_RESCUE_SCHEMA_VERSION as ATOMIC_RESCUE_SCHEMA_VERSION,
    AtomicRescueArtifact as AtomicRescueArtifact,
    AtomicRescueArtifactError as AtomicRescueArtifactError,
    AtomicRescueLineageError as AtomicRescueLineageError,
    AtomicRescueView as AtomicRescueView,
    AtomicRescueWhenMissing as AtomicRescueWhenMissing,
    _ARTIFACT_CACHE_MAX_ENTRIES as _ARTIFACT_CACHE_MAX_ENTRIES,
    _artifact_member as _artifact_member,
    _artifact_views as _artifact_views,
    _atomic_artifact_corpus_fingerprint as _atomic_artifact_corpus_fingerprint,
    _atomic_artifact_path_component as _atomic_artifact_path_component,
    _atomic_numpy as _atomic_numpy,
    _cached_artifact as _cached_artifact,
    _integer as _integer,
    _load_atomic_rescue_artifact as _load_atomic_rescue_artifact,
    _make_staging_directory as _make_staging_directory,
    _manifest_stamp as _manifest_stamp,
    _matrix_stamp as _matrix_stamp,
    _release_load_lock as _release_load_lock,
    _resident_bytes as _resident_bytes,
    _sha256 as _sha256,
    _string as _string,
    _validated_matrix as _validated_matrix,
    _write_durable as _write_durable,
    artifact_names_any as artifact_names_any,
    atomic_rescue_when_missing as atomic_rescue_when_missing,
    evict_atomic_rescue_artifacts as evict_atomic_rescue_artifacts,
    load_atomic_rescue_artifact as load_atomic_rescue_artifact,
    read_atomic_rescue_manifest as read_atomic_rescue_manifest,
    remove_artifact_directories as remove_artifact_directories,
    require_atomic_dependency as require_atomic_dependency,
    rescue_parents as rescue_parents,
    resolve_atomic_rescue_manifest as resolve_atomic_rescue_manifest,
    write_atomic_rescue_artifact as write_atomic_rescue_artifact,
)
from recall.atomic_rescue_ranking import (
    ATOMIC_RESCUE_BLAS_THREADS as ATOMIC_RESCUE_BLAS_THREADS,
    ATOMIC_RESCUE_PLACEMENTS,
    RESCUE_PROTECTED_TOP as RESCUE_PROTECTED_TOP,
    AtomicRescueSelection,
    AtomicRescueSelectionError,
    GatedAtomicRescueSelection,
    atomic_rescue_reference_parity,
    insert_atomic_rescue_dense,
    insert_atomic_rescue_fused,
    insert_gated_atomic_rescue_dense,
    insert_view_gated_atomic_rescue_dense,
    place_atomic_selection_dense,
    place_atomic_selection_fused,
    select_atomic_rescue,
    select_gated_atomic_rescue,
    select_view_gated_atomic_rescue,
)
from recall.digests import is_sha256_hex


# Keyed by path and stamped with the SHA256 of the receipt's bytes. A stat stamp missed a rewrite
# of the same size within one mtime tick (BUG-002); the owner chose the hash on 2026-11-06.
_EXPECTATION_CACHE: dict[Path, tuple[str, Mapping[str, tuple[str, int, float]]]] = {}
_EXPECTATION_CACHE_LOCK = threading.Lock()


def clear_atomic_rescue_artifact_cache() -> None:
    """Clear the loaded artifact and expectation caches."""
    _clear_artifact_cache()
    with _EXPECTATION_CACHE_LOCK:
        _EXPECTATION_CACHE.clear()


def atomic_rescue_expectation_parity(
    path: str | Path,
    *,
    query: str,
    selection: AtomicRescueSelection,
) -> tuple[bool, bool]:
    """Compare a selection with a private benchmark receipt without exposing either value.

    The receipt is JSON ``{"schema_version": 1, "rows": {<sha256>: {"source": str,
    "parent_ordinal": int, "score": float}}}``, keyed by the lower-case SHA256 hex of the UTF-8
    query. Returns ``(identity_matches, score_matches)``: whether ``(source, parent_ordinal)``
    matches the row, and whether the score equals it exactly.
    """

    resolved = Path(path).expanduser().resolve()
    try:
        payload = resolved.read_bytes()
    except OSError as exc:
        raise AtomicRescueArtifactError("atomic rescue expectation artifact is unreadable") from exc
    stamp = hashlib.sha256(payload).hexdigest()
    with _EXPECTATION_CACHE_LOCK:
        cached = _EXPECTATION_CACHE.get(resolved)
        expectations = cached[1] if cached is not None and cached[0] == stamp else None
        if expectations is None:
            try:
                decoded = json.loads(payload.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise AtomicRescueArtifactError(
                    "atomic rescue expectation artifact is unreadable"
                ) from exc
            rows = decoded.get("rows") if isinstance(decoded, dict) else None
            if (
                not isinstance(decoded, dict)
                or decoded.get("schema_version") != 1
                or not isinstance(rows, dict)
            ):
                raise AtomicRescueArtifactError(
                    "atomic rescue expectation artifact schema is unsupported"
                )
            parsed: dict[str, tuple[str, int, float]] = {}
            for query_digest, row in rows.items():
                if (
                    not isinstance(query_digest, str)
                    or not is_sha256_hex(query_digest)
                    or not isinstance(row, dict)
                ):
                    raise AtomicRescueArtifactError(
                        "atomic rescue expectation row is malformed"
                    )
                source = row.get("source")
                ordinal = row.get("parent_ordinal")
                score = row.get("score")
                if (
                    not isinstance(source, str)
                    or not source
                    or isinstance(ordinal, bool)
                    or not isinstance(ordinal, int)
                    or ordinal < 0
                    or isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(float(score))
                ):
                    raise AtomicRescueArtifactError(
                        "atomic rescue expectation row is malformed"
                    )
                parsed[query_digest] = source, ordinal, float(score)
            expectations = parsed
            _EXPECTATION_CACHE[resolved] = (stamp, expectations)
    query_digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
    expected = expectations.get(query_digest)
    if expected is None:
        raise AtomicRescueArtifactError("atomic rescue expectation lacks the query")
    return (
        (selection.source, selection.parent_ordinal) == expected[:2],
        selection.score == expected[2],
    )


__all__ = [
    "ATOMIC_RESCUE_PLACEMENTS",
    "ATOMIC_RESCUE_SCHEMA_VERSION",
    "AtomicRescueArtifact",
    "AtomicRescueArtifactError",
    "AtomicRescueLineageError",
    "AtomicRescueSelection",
    "AtomicRescueSelectionError",
    "AtomicRescueView",
    "AtomicRescueWhenMissing",
    "GatedAtomicRescueSelection",
    "artifact_names_any",
    "atomic_rescue_when_missing",
    "clear_atomic_rescue_artifact_cache",
    "evict_atomic_rescue_artifacts",
    "atomic_rescue_expectation_parity",
    "atomic_rescue_reference_parity",
    "insert_atomic_rescue_dense",
    "insert_atomic_rescue_fused",
    "insert_gated_atomic_rescue_dense",
    "insert_view_gated_atomic_rescue_dense",
    "load_atomic_rescue_artifact",
    "place_atomic_selection_dense",
    "place_atomic_selection_fused",
    "read_atomic_rescue_manifest",
    "remove_artifact_directories",
    "require_atomic_dependency",
    "rescue_parents",
    "resolve_atomic_rescue_manifest",
    "select_atomic_rescue",
    "select_gated_atomic_rescue",
    "select_view_gated_atomic_rescue",
    "write_atomic_rescue_artifact",
]
