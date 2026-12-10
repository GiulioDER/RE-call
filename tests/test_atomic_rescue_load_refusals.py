"""Characterisation of every refusal `recall.atomic_rescue._load_atomic_rescue_artifact` makes
after the manifest's own fields pass: the metadata file, its views, the matrix file and the
manifest counts.

Each case writes a valid artifact, damages one member on disk and re-signs it in the manifest
where the case needs the damage to pass the digest check, then pins what loading it reports.
The outcome is recorded as a string rather than asserted with `pytest.raises`, so a mutation that
lets the artifact load, or raises another error, fails in the test's own assertion.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from recall.atomic_rescue import (
    clear_atomic_rescue_artifact_cache,
    load_atomic_rescue_artifact,
    write_atomic_rescue_artifact,
)


def _unit_rows(rows: int, dtype: str = "float32") -> np.ndarray:
    matrix = np.zeros((rows, 4), dtype=dtype)
    for index in range(rows):
        matrix[index, index % 4] = 1.0
    return matrix


def _artifact(root: Path) -> Path:
    clear_atomic_rescue_artifact_cache()
    return write_atomic_rescue_artifact(
        root,
        matrix=_unit_rows(2),
        views=[
            {"chunk_id": "a", "source": "a.md", "parent_ordinal": 0, "view_ordinal": 0},
            {"chunk_id": "b", "source": "b.md", "parent_ordinal": 0, "view_ordinal": 0},
        ],
        generation_id="generation",
        calibration_id="calibration",
        pipeline_fingerprint="pipeline",
        corpus_fingerprint="corpus",
        embedding_profile="test-profile",
        embedding_fingerprint="fingerprint",
        ordinary_chunk_count=2,
        source_commit="0123456789abcdef",
    )


def _member(manifest: Path, field: str) -> Path:
    return manifest.with_name(json.loads(manifest.read_text(encoding="utf-8"))[field])


def _resign(manifest: Path, **fields: object) -> None:
    """Record each member's current digest, and any other field given, in the manifest."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for name in ("matrix", "metadata"):
        member = manifest.with_name(payload[f"{name}_file"])
        payload[f"{name}_sha256"] = hashlib.sha256(member.read_bytes()).hexdigest()
    payload.update(fields)
    manifest.write_text(json.dumps(payload) + "\n", encoding="utf-8", newline="\n")


def _metadata(views: object, schema_version: int = 1) -> Callable[[Path], None]:
    def damage(manifest: Path) -> None:
        payload = {"schema_version": schema_version, "views": views}
        _member(manifest, "metadata_file").write_text(json.dumps(payload), encoding="utf-8")
        _resign(manifest)

    return damage


def _views(manifest: Path) -> list[object]:
    return list(json.loads(_member(manifest, "metadata_file").read_text(encoding="utf-8"))["views"])


def _unsigned_metadata(manifest: Path) -> None:
    metadata = _member(manifest, "metadata_file")
    metadata.write_text(metadata.read_text(encoding="utf-8") + " ", encoding="utf-8")


def _metadata_bytes(manifest: Path) -> None:
    _member(manifest, "metadata_file").write_bytes(b"{")
    _resign(manifest)


def _schema(manifest: Path) -> None:
    _metadata(_views(manifest), schema_version=2)(manifest)


def _matrix(write: Callable[[Path], None]) -> Callable[[Path], None]:
    def damage(manifest: Path) -> None:
        write(_member(manifest, "matrix_file"))
        _resign(manifest)

    return damage


def _counts(manifest: Path) -> None:
    _resign(manifest, view_count=3)


CASES: dict[str, Callable[[Path], None]] = {
    "metadata_digest": _unsigned_metadata,
    "metadata_unreadable": _metadata_bytes,
    "metadata_schema": _schema,
    "views_not_a_list": _metadata({"a": 1}),
    "view_not_an_object": _metadata(["view"]),
    "no_views": _metadata([]),
    "matrix_unreadable": _matrix(lambda path: path.write_bytes(b"not a numpy file")),
    "matrix_float64": _matrix(lambda path: np.save(path, _unit_rows(2, "float64"))),
    "matrix_shape": _matrix(lambda path: np.save(path, _unit_rows(3))),
    "manifest_counts": _counts,
}

EXPECTED = {
    "metadata_digest": "AtomicRescueArtifactError: atomic rescue metadata digest mismatch",
    "metadata_unreadable": "AtomicRescueArtifactError: atomic rescue metadata is unreadable",
    "metadata_schema": "AtomicRescueArtifactError: atomic rescue metadata schema is unsupported",
    "views_not_a_list": "AtomicRescueArtifactError: atomic rescue metadata lacks views",
    "view_not_an_object": "AtomicRescueArtifactError: atomic rescue view must be an object",
    "no_views": "AtomicRescueArtifactError: atomic rescue artifact has no views",
    "matrix_unreadable": "AtomicRescueArtifactError: atomic rescue matrix is unreadable",
    "matrix_float64": (
        "AtomicRescueArtifactError: atomic rescue matrix must be two dimensional float32"
    ),
    "matrix_shape": "AtomicRescueArtifactError: atomic rescue matrix shape mismatch",
    "manifest_counts": (
        "AtomicRescueArtifactError: atomic rescue manifest counts disagree with metadata"
    ),
}


def _outcome(manifest: Path) -> str:
    clear_atomic_rescue_artifact_cache()
    try:
        artifact = load_atomic_rescue_artifact(manifest)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        clear_atomic_rescue_artifact_cache()
    return f"loaded {artifact.view_count} views"


def test_the_undamaged_artifact_loads(tmp_path: Path) -> None:
    """Control: every damaged case below starts from an artifact that loads."""
    assert _outcome(_artifact(tmp_path / "artifact")) == "loaded 2 views"


@pytest.mark.parametrize("case", list(CASES))
def test_a_damaged_member_is_refused_with_its_own_reason(tmp_path: Path, case: str) -> None:
    """One ledger row per case.

    red_proofs.toml#atomic-rescue-load-metadata-digest-unchecked
    red_proofs.toml#atomic-rescue-load-metadata-json-error-escapes
    red_proofs.toml#atomic-rescue-load-metadata-schema-two-accepted
    red_proofs.toml#atomic-rescue-load-views-not-a-list-unchecked
    red_proofs.toml#atomic-rescue-load-view-not-an-object-unchecked
    red_proofs.toml#atomic-rescue-load-no-views-unchecked
    red_proofs.toml#atomic-rescue-load-matrix-value-error-escapes
    red_proofs.toml#atomic-rescue-load-matrix-dtype-unchecked
    red_proofs.toml#atomic-rescue-load-matrix-shape-unchecked
    red_proofs.toml#atomic-rescue-load-manifest-view-count-unchecked
    """
    manifest = _artifact(tmp_path / "artifact")
    CASES[case](manifest)

    assert _outcome(manifest) == EXPECTED[case]
