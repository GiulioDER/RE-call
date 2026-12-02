"""Generation-bound atomic fact rescue artifacts and exact candidate selection.

The module deliberately imports NumPy only while an explicitly configured artifact is loaded.
An ordinary RE-call process with atomic rescue disabled therefore keeps its original import,
allocation, and request cost surface.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import threading
import time
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from recall.atomic_write import _flush_directory
from recall.embeddings import Embedder, embedding_profile, embedding_profile_id
from recall.lineage import is_sha256_hex
from recall.errors import RecallError
from recall.types import ScoredChunk, TrustedResult, metadata_ordinal


ATOMIC_RESCUE_SCHEMA_VERSION = 1


class AtomicRescueArtifactError(ValueError, RecallError):
    """The configured atomic rescue artifact is absent, malformed, or stale."""


AtomicRescueWhenMissing = Literal["refuse", "skip"]


def atomic_rescue_when_missing(source: Mapping[str, str]) -> AtomicRescueWhenMissing:
    """Parse `RECALL_ATOMIC_RESCUE_WHEN_MISSING`; unset means refuse, else refuse or skip.

    The one parser: MCP startup validation (`recall_mcp.settings`), the search path, the startup
    warning and the CLI's publish report all call it, so a value the server starts with is read
    the same way everywhere and a misspelling is refused wherever it is read.
    """
    selected = source.get("RECALL_ATOMIC_RESCUE_WHEN_MISSING", "refuse").strip().lower()
    if selected == "refuse":
        return "refuse"
    if selected == "skip":
        return "skip"
    raise AtomicRescueArtifactError("RECALL_ATOMIC_RESCUE_WHEN_MISSING must be refuse or skip")


class AtomicRescueLineageError(AtomicRescueArtifactError):
    """The artifact is valid but does not match the serving lineage."""


class AtomicRescueSelectionError(RuntimeError, RecallError):
    """A valid artifact could not produce a bounded rescue selection."""


@dataclass(frozen=True)
class AtomicRescueView:
    """The nontext identity of one embedded atomic view."""

    chunk_id: str
    source: str
    parent_ordinal: int
    view_ordinal: int


@dataclass(frozen=True)
class AtomicRescueSelection:
    """One exact nonexcluded parent selected from the atomic matrix."""

    chunk_id: str
    source: str
    parent_ordinal: int
    view_ordinal: int
    score: float


@dataclass(frozen=True)
class AtomicRescueArtifact:
    """A validated immutable matrix and its generation-bound parent identities."""

    manifest_path: Path
    generation_id: str
    calibration_id: str
    pipeline_fingerprint: str
    corpus_fingerprint: str
    embedding_profile: str
    embedding_fingerprint: str
    dimension: int
    ordinary_chunk_count: int
    views: tuple[AtomicRescueView, ...]
    matrix: Any
    parent_codes: Any
    code_by_chunk_id: Mapping[str, int]
    matrix_sha256: str
    metadata_sha256: str
    source_commit: str
    constructed_at: str
    load_ms: float
    resident_memory_delta_bytes: int

    @property
    def view_count(self) -> int:
        return len(self.views)

    @property
    def parent_count(self) -> int:
        return len(self.code_by_chunk_id)

    def assert_compatible(
        self,
        *,
        result: TrustedResult,
        embedder: Embedder,
    ) -> None:
        """Refuse an artifact that does not describe the current serving lineage."""

        self.assert_lineage(
            generation_id=result.generation_id,
            calibration_id=result.calibration_id,
            pipeline_fingerprint=result.pipeline_fingerprint,
            corpus_fingerprint=result.corpus_fingerprint,
            embedder=embedder,
        )

    def assert_lineage(
        self,
        *,
        generation_id: str | None,
        calibration_id: str | None,
        pipeline_fingerprint: str | None,
        corpus_fingerprint: str | None,
        embedder: Embedder,
    ) -> None:
        """Refuse active use unless every serving identity matches the artifact."""

        expected = {
            "generation_id": generation_id,
            "calibration_id": calibration_id,
            "pipeline_fingerprint": pipeline_fingerprint,
            "corpus_fingerprint": corpus_fingerprint,
            "embedding_profile": embedding_profile_id(embedder),
            "embedding_fingerprint": embedding_profile(embedder).fingerprint(),
            "dimension": int(embedder.dim),
        }
        actual = {
            "generation_id": self.generation_id,
            "calibration_id": self.calibration_id,
            "pipeline_fingerprint": self.pipeline_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "embedding_profile": self.embedding_profile,
            "embedding_fingerprint": self.embedding_fingerprint,
            "dimension": self.dimension,
        }
        mismatches = [name for name, value in expected.items() if actual[name] != value]
        if mismatches:
            raise AtomicRescueLineageError(
                "atomic rescue artifact lineage mismatch: " + ", ".join(mismatches)
            )


def _atomic_artifact_path_component(value: str, name: str) -> str:
    """Return one registry component, rejecting traversal on either host platform."""

    if (
        not value
        or "/" in value
        or "\\" in value
        or Path(value).name != value
        or value in {".", ".."}
    ):
        raise AtomicRescueArtifactError(
            f"atomic rescue {name} is not a path segment"
        )
    return value


def _atomic_artifact_corpus_fingerprint(value: str) -> str:
    """Return a canonical SHA256 fingerprint safe for one registry component."""

    if not is_sha256_hex(value):
        raise AtomicRescueArtifactError(
            "atomic rescue corpus fingerprint is not a lower case SHA256 digest"
        )
    return value


def resolve_atomic_rescue_manifest(
    root: str | Path,
    generation_id: str,
    *,
    scope_id: str | None = None,
    corpus_fingerprint: str | None = None,
) -> Path:
    """Resolve one generation manifest, optionally within one opaque corpus scope."""

    generation_id = _atomic_artifact_path_component(generation_id, "generation id")
    if (scope_id is None) != (corpus_fingerprint is None):
        raise AtomicRescueArtifactError(
            "atomic rescue scope and corpus fingerprint must be configured together"
        )
    resolved_root = Path(root).expanduser().resolve()
    scope_root = resolved_root
    if scope_id is not None and corpus_fingerprint is not None:
        scope_id = _atomic_artifact_path_component(scope_id, "scope id")
        scope_root = (resolved_root / scope_id).resolve()
        if scope_root.parent != resolved_root:
            raise AtomicRescueArtifactError("atomic rescue scope escapes artifact root")
        corpus_fingerprint = _atomic_artifact_corpus_fingerprint(corpus_fingerprint)
    generation_root = (scope_root / generation_id).resolve()
    if generation_root.parent != scope_root:
        raise AtomicRescueArtifactError("atomic rescue generation escapes artifact root")
    artifact_root = generation_root
    if corpus_fingerprint is not None:
        artifact_root = (generation_root / corpus_fingerprint).resolve()
        if artifact_root.parent != generation_root:
            raise AtomicRescueArtifactError("atomic rescue corpus fingerprint escapes generation root")
    manifest = (artifact_root / "manifest.json").resolve()
    if manifest.parent != artifact_root:
        raise AtomicRescueArtifactError("atomic rescue manifest escapes generation root")
    return manifest


_ARTIFACT_CACHE_MAX_ENTRIES = 2
# Keyed by path and stamped with the SHA256 of the manifest's bytes, because a damaged artifact, or
# one at the old `<generation_id>` key, is removed and written again at the same path
# (`recall.generation_rescue`): a path-only key served every other process the replaced artifact
# until it restarted (CCA BUG-001, DOC-005).
_ARTIFACT_CACHE: OrderedDict[Path, tuple[str, AtomicRescueArtifact]] = OrderedDict()
#: How long a failed verification is answered from memory for the same manifest and matrix file.
#: Under RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip a damaged artifact was hashed in full on every search
#: until it was rebuilt (CCA PERF-006); bounded, so a failure that was transient clears by itself.
_FAILED_LOAD_TTL_S = 60.0
_FAILED_LOADS: dict[Path, tuple[tuple[str, tuple[int, int] | None], float, str]] = {}
_ARTIFACT_CACHE_LOCK = threading.Lock()
_ARTIFACT_LOAD_LOCKS: dict[Path, threading.Lock] = {}
# Upper bound on the matrix bytes one load-time validation step reads at once, and so on the
# temporaries it builds. 16 MiB is 4,096 rows of a 1024-dimension float32 matrix.
_VALIDATION_BLOCK_BYTES = 16 * 1024 * 1024
_SELECTION_LOCK = threading.Lock()

#: BLAS threads for one view-matrix product. The product is memory-bound, so extra threads mostly
#: wait, and under a CPU quota they exhaust the period's budget and stall until the next one.
#: Measured 2026-09-23 on the serving host with a 76,572 x 1024 float32 matrix on a loaded 12-core host: twelve
#: OpenBLAS threads under a 150% quota gave p95 201.8 ms, two gave 54.9, and two with no quota 38.6.
ATOMIC_RESCUE_BLAS_THREADS = 2
_THREADPOOL_CONTROLLER: Any = None
# The limit is process-wide and restores what it saved on exit, so two overlapping limits can
# restore out of order and leave the pool pinned. Not every caller holds `_SELECTION_LOCK`.
_BLAS_LIMIT_LOCK = threading.Lock()


def _view_scores(artifact: "AtomicRescueArtifact", query: Any) -> Any:
    """Score every view against a normalised query with a bounded BLAS thread pool."""

    global _THREADPOOL_CONTROLLER
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError as exc:  # pragma: no cover
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc
    with _BLAS_LIMIT_LOCK:
        if _THREADPOOL_CONTROLLER is None:
            _THREADPOOL_CONTROLLER = ThreadpoolController()
        with _THREADPOOL_CONTROLLER.limit(limits=ATOMIC_RESCUE_BLAS_THREADS, user_api="blas"):
            return artifact.matrix @ query


# Keyed by path and stamped with the SHA256 of the receipt's bytes. A stat stamp missed a rewrite
# of the same size within one mtime tick (BUG-002); the owner chose the hash on 2026-11-06.
_EXPECTATION_CACHE: dict[Path, tuple[str, Mapping[str, tuple[str, int, float]]]] = {}
_EXPECTATION_CACHE_LOCK = threading.Lock()


def clear_atomic_rescue_artifact_cache() -> None:
    """Clear the process cache for isolated tests."""

    with _ARTIFACT_CACHE_LOCK:
        _ARTIFACT_CACHE.clear()
        _FAILED_LOADS.clear()
    with _EXPECTATION_CACHE_LOCK:
        _EXPECTATION_CACHE.clear()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resident_bytes() -> int:
    """Return current Linux resident bytes when available, otherwise zero."""

    try:
        resident_pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        sysconf = getattr(os, "sysconf", None)
        if sysconf is None:
            return 0
        return resident_pages * int(sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        return 0


def _artifact_member(root: Path, raw: object, field: str) -> Path:
    if (
        not isinstance(raw, str)
        or not raw
        or "/" in raw
        or "\\" in raw
        or Path(raw).name != raw
    ):
        raise AtomicRescueArtifactError(f"atomic rescue {field} must be a local filename")
    path = (root / raw).resolve()
    if path.parent != root:
        raise AtomicRescueArtifactError(f"atomic rescue {field} escapes the artifact directory")
    return path


def _string(payload: Mapping[str, object], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise AtomicRescueArtifactError(f"atomic rescue manifest lacks {name}")
    return value


def _integer(payload: Mapping[str, object], name: str, *, minimum: int = 1) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AtomicRescueArtifactError(f"atomic rescue manifest has invalid {name}")
    return value


def read_atomic_rescue_manifest(path: Path) -> dict[str, object]:
    """Read the manifest without loading the matrix or view metadata."""
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AtomicRescueArtifactError("atomic rescue manifest is unreadable") from exc
    if not isinstance(decoded, dict):
        raise AtomicRescueArtifactError("atomic rescue manifest must be a JSON object")
    if decoded.get("schema_version") != ATOMIC_RESCUE_SCHEMA_VERSION:
        raise AtomicRescueArtifactError("atomic rescue manifest schema is unsupported")
    return decoded


def _load_atomic_rescue_artifact(path: Path) -> AtomicRescueArtifact:
    started = time.perf_counter()
    resident_before = _resident_bytes()
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover, exercised in a minimal package smoke test
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc
    # numpy is a core dependency, so only this probe finds a missing [atomic] extra at load,
    # rather than on every search once the artifact has loaded.
    try:
        import threadpoolctl  # noqa: F401
    except ImportError as exc:
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc

    decoded = read_atomic_rescue_manifest(path)
    # Every manifest scalar is checked before the matrix is hashed: a refused artifact is never
    # cached, so a late refusal would cost every query the whole cold load.
    manifest_strings = {
        name: _string(decoded, name)
        for name in (
            "generation_id",
            "calibration_id",
            "pipeline_fingerprint",
            "corpus_fingerprint",
            "embedding_profile",
            "embedding_fingerprint",
            "source_commit",
            "constructed_at",
        )
    }
    dimension = _integer(decoded, "dimension")
    view_count = _integer(decoded, "view_count")
    parent_count = _integer(decoded, "parent_count")
    ordinary_chunk_count = _integer(decoded, "ordinary_chunk_count")

    root = path.parent.resolve()
    matrix_path = _artifact_member(root, decoded.get("matrix_file"), "matrix_file")
    metadata_path = _artifact_member(root, decoded.get("metadata_file"), "metadata_file")
    matrix_digest = _string(decoded, "matrix_sha256")
    metadata_digest = _string(decoded, "metadata_sha256")
    try:
        if _sha256(matrix_path) != matrix_digest:
            raise AtomicRescueArtifactError("atomic rescue matrix digest mismatch")
        if _sha256(metadata_path) != metadata_digest:
            raise AtomicRescueArtifactError("atomic rescue metadata digest mismatch")
    except OSError as exc:
        raise AtomicRescueArtifactError("atomic rescue artifact member is unreadable") from exc

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AtomicRescueArtifactError("atomic rescue metadata is unreadable") from exc
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise AtomicRescueArtifactError("atomic rescue metadata schema is unsupported")
    raw_views = metadata.get("views")
    if not isinstance(raw_views, list):
        raise AtomicRescueArtifactError("atomic rescue metadata lacks views")

    views: list[AtomicRescueView] = []
    code_by_chunk_id: dict[str, int] = {}
    identity_by_chunk_id: dict[str, tuple[str, int]] = {}
    parent_codes: Any = np.empty(len(raw_views), dtype=np.int32)
    for index, raw_view in enumerate(raw_views):
        if not isinstance(raw_view, dict):
            raise AtomicRescueArtifactError("atomic rescue view must be an object")
        chunk_id = _string(raw_view, "chunk_id")
        source = _string(raw_view, "source")
        parent_ordinal = _integer(raw_view, "parent_ordinal", minimum=0)
        view_ordinal = _integer(raw_view, "view_ordinal", minimum=0)
        identity = (source, parent_ordinal)
        previous_identity = identity_by_chunk_id.setdefault(chunk_id, identity)
        if previous_identity != identity:
            raise AtomicRescueArtifactError(
                "atomic rescue parent identities disagree with chunk ids"
            )
        code = code_by_chunk_id.setdefault(chunk_id, len(code_by_chunk_id))
        parent_codes[index] = code
        views.append(
            AtomicRescueView(chunk_id, source, parent_ordinal, view_ordinal)
        )
    if not views:
        raise AtomicRescueArtifactError("atomic rescue artifact has no views")
    if len({(view.source, view.parent_ordinal) for view in views}) != len(code_by_chunk_id):
        raise AtomicRescueArtifactError("atomic rescue parent identities disagree with chunk ids")

    try:
        # Memory-mapped and read-only: every serving process maps the same file, so the page
        # cache holds one copy however many MCP processes load it. np.load refuses pickled
        # objects by default, which this binary matrix never needs.
        matrix = np.load(matrix_path, mmap_mode="r")
    except (OSError, ValueError) as exc:
        raise AtomicRescueArtifactError("atomic rescue matrix is unreadable") from exc
    if not isinstance(matrix, np.ndarray):
        # An .npz member loads as an open archive, not an array.
        close = getattr(matrix, "close", None)
        if callable(close):
            close()
        raise AtomicRescueArtifactError("atomic rescue matrix is unreadable")
    if matrix.dtype != np.dtype("float32") or matrix.ndim != 2:
        raise AtomicRescueArtifactError("atomic rescue matrix must be two dimensional float32")
    if matrix.shape != (len(views), dimension):
        raise AtomicRescueArtifactError("atomic rescue matrix shape mismatch")
    # Checked in row blocks, never over the whole matrix at once. `np.linalg.norm(matrix, axis=1)`
    # builds a float32 square as large as the matrix and `np.isfinite(matrix)` a bool array a
    # quarter of its size, and this loader runs in every serving process on its first search: on
    # the 2026-10-01 memory corpus the norm's 328 MB temporary on top of the 328 MB mapping was 86%
    # of memray's peak heap, in a 102 MB to 817 MB first-search peak. The two passes stay separate
    # so a matrix with both faults still reports the non-finite one, as the unblocked checks did.
    rows_per_block = max(1, _VALIDATION_BLOCK_BYTES // max(1, matrix.shape[1] * matrix.itemsize))
    for start in range(0, matrix.shape[0], rows_per_block):
        if not np.all(np.isfinite(matrix[start : start + rows_per_block])):
            raise AtomicRescueArtifactError("atomic rescue matrix contains nonfinite values")
    for start in range(0, matrix.shape[0], rows_per_block):
        norms = np.linalg.norm(matrix[start : start + rows_per_block], axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
            raise AtomicRescueArtifactError("atomic rescue matrix rows are not normalized")
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)

    if view_count != len(views) or parent_count != len(code_by_chunk_id):
        raise AtomicRescueArtifactError("atomic rescue manifest counts disagree with metadata")
    load_ms = (time.perf_counter() - started) * 1000.0
    resident_after = _resident_bytes()
    return AtomicRescueArtifact(
        manifest_path=path,
        generation_id=manifest_strings["generation_id"],
        calibration_id=manifest_strings["calibration_id"],
        pipeline_fingerprint=manifest_strings["pipeline_fingerprint"],
        corpus_fingerprint=manifest_strings["corpus_fingerprint"],
        embedding_profile=manifest_strings["embedding_profile"],
        embedding_fingerprint=manifest_strings["embedding_fingerprint"],
        dimension=dimension,
        ordinary_chunk_count=ordinary_chunk_count,
        views=tuple(views),
        matrix=matrix,
        parent_codes=parent_codes,
        code_by_chunk_id=code_by_chunk_id,
        matrix_sha256=matrix_digest,
        metadata_sha256=metadata_digest,
        source_commit=manifest_strings["source_commit"],
        constructed_at=manifest_strings["constructed_at"],
        load_ms=load_ms,
        resident_memory_delta_bytes=max(0, resident_after - resident_before),
    )


def load_atomic_rescue_artifact(path: str | Path) -> AtomicRescueArtifact:
    """Load and validate an artifact, caching the two most recently used."""

    resolved = Path(path).expanduser().resolve()
    stamp = _manifest_stamp(resolved)
    with _ARTIFACT_CACHE_LOCK:
        cached = _cached_artifact(resolved, stamp)
        if cached is not None:
            return cached
        load_lock = _ARTIFACT_LOAD_LOCKS.setdefault(resolved, threading.Lock())
    # The load runs outside the cache lock, so a hit on another, cached artifact never waits
    # behind it; the per-path lock still makes concurrent callers of one path share a load.
    with load_lock:
        with _ARTIFACT_CACHE_LOCK:
            cached = _cached_artifact(resolved, stamp)
            if cached is not None:
                return cached
        files = (stamp, _matrix_stamp(resolved)) if stamp is not None else None
        with _ARTIFACT_CACHE_LOCK:
            failed = _FAILED_LOADS.get(resolved)
        if files is not None and failed is not None and failed[0] == files and time.monotonic() < failed[1]:
            with _ARTIFACT_CACHE_LOCK:
                _release_load_lock(resolved, load_lock)
            raise AtomicRescueArtifactError(failed[2])
        try:
            loaded = _load_atomic_rescue_artifact(resolved)
        except BaseException as exc:
            with _ARTIFACT_CACHE_LOCK:
                # Only a failure of the content: one that a read raised (a scanner or another
                # process holding the file) may clear on the next search, and is not remembered.
                if files is not None and isinstance(exc, AtomicRescueArtifactError) and not isinstance(exc.__cause__, OSError):
                    _FAILED_LOADS[resolved] = (files, time.monotonic() + _FAILED_LOAD_TTL_S, str(exc))
                _release_load_lock(resolved, load_lock)
            raise
        with _ARTIFACT_CACHE_LOCK:
            _FAILED_LOADS.pop(resolved, None)
            # Stamped with the bytes read before the load: a manifest replaced in between only
            # costs the next call a reload.
            _ARTIFACT_CACHE[resolved] = (stamp or "", loaded)
            _ARTIFACT_CACHE.move_to_end(resolved)
            while len(_ARTIFACT_CACHE) > _ARTIFACT_CACHE_MAX_ENTRIES:
                # Drop only the cache reference; in-flight callers still own their mappings.
                _ARTIFACT_CACHE.popitem(last=False)
            _release_load_lock(resolved, load_lock)
        return loaded


def _release_load_lock(resolved: Path, load_lock: threading.Lock) -> None:
    """Forget a path's load lock once its load is done; the caller holds the cache lock."""

    if _ARTIFACT_LOAD_LOCKS.get(resolved) is load_lock:
        del _ARTIFACT_LOAD_LOCKS[resolved]


def _matrix_stamp(resolved: Path) -> tuple[int, int] | None:
    """The size and modification time of the manifest's matrix, so a repaired matrix under an
    unchanged manifest is verified again rather than refused from memory."""

    try:
        stat = (resolved.parent / "matrix.npy").stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _manifest_stamp(resolved: Path) -> str | None:
    """The SHA256 of the manifest's bytes, or None when it cannot be read (the load then reports why)."""

    try:
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    except OSError:
        return None


def _cached_artifact(resolved: Path, stamp: str | None) -> AtomicRescueArtifact | None:
    """The cached artifact for ``resolved`` if its manifest is still ``stamp``, marked most recently
    used; the caller holds the lock."""

    entry = _ARTIFACT_CACHE.get(resolved)
    if entry is None or stamp is None or entry[0] != stamp:
        return None
    _ARTIFACT_CACHE.move_to_end(resolved)
    return entry[1]


#: How many distinct dense parents a rescue may never displace: it places its parent at the rank
#: after them, so a corpus of this many chunks or fewer has nothing to rescue (CCA CODE-015).
RESCUE_PROTECTED_TOP = 5


def _protected_parent_ids(dense: Sequence[ScoredChunk]) -> list[str]:
    """The five distinct dense parents a rescue may never displace."""

    if len(dense) < RESCUE_PROTECTED_TOP:
        raise AtomicRescueSelectionError("atomic rescue requires five dense candidates")
    ids = [hit.chunk.id for hit in dense[:RESCUE_PROTECTED_TOP]]
    if len(set(ids)) != RESCUE_PROTECTED_TOP:
        raise AtomicRescueSelectionError("atomic rescue dense prefix repeats a parent")
    return ids


def _query_view_scores(np: Any, artifact: AtomicRescueArtifact, query_vector: Sequence[float]) -> Any:
    """Every view's cosine with one admitted query vector."""

    query: Any = np.asarray(query_vector, dtype=np.float32).astype(np.float64)
    if query.ndim != 1 or query.shape[0] != artifact.dimension:
        raise AtomicRescueSelectionError("atomic rescue query dimension mismatch")
    norm = float(np.linalg.norm(query))
    if not math.isfinite(norm) or norm == 0.0:
        raise AtomicRescueSelectionError("atomic rescue query has nonfinite or zero norm")
    scores = _view_scores(artifact, np.ascontiguousarray(query / norm, dtype=np.float32))
    if not np.all(np.isfinite(scores)):
        raise AtomicRescueSelectionError("atomic rescue produced nonfinite scores")
    return scores


def _excluded_views(np: Any, artifact: AtomicRescueArtifact, chunk_ids: Sequence[str]) -> Any:
    """A mask of every view whose parent is one of ``chunk_ids``."""

    excluded: Any = np.zeros(artifact.view_count, dtype=np.bool_)
    for chunk_id in chunk_ids:
        code = artifact.code_by_chunk_id.get(chunk_id)
        if code is not None:
            excluded |= artifact.parent_codes == code
    return excluded


def select_atomic_rescue(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
) -> AtomicRescueSelection:
    """Select one exact winner while bounding concurrent matrix CPU contention."""

    with _SELECTION_LOCK:
        return _select_atomic_rescue_unlocked(artifact, query_vector, dense)


def _select_atomic_rescue_unlocked(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
) -> AtomicRescueSelection:
    """Select the exact best atomic parent outside the first five dense parents."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc
    dense_ids = _protected_parent_ids(dense)
    scores = _query_view_scores(np, artifact, query_vector)
    valid = ~_excluded_views(np, artifact, dense_ids)
    if not np.any(valid):
        raise AtomicRescueSelectionError("atomic rescue has no parent outside dense top five")
    best_score = np.max(scores[valid])
    tied = np.flatnonzero(valid & (scores == best_score))
    winner = min(
        (int(index) for index in tied),
        key=lambda index: (
            artifact.views[index].source,
            artifact.views[index].parent_ordinal,
            artifact.views[index].view_ordinal,
        ),
    )
    view = artifact.views[winner]
    return AtomicRescueSelection(
        view.chunk_id,
        view.source,
        view.parent_ordinal,
        view.view_ordinal,
        float(scores[winner]),
    )


def atomic_rescue_reference_parity(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
    selection: AtomicRescueSelection,
) -> tuple[bool, bool]:
    """Compare the fast selection with a deterministic same-vector full sort.

    Returns ``(identity_matches, score_matches)``: whether the selection's ``(source,
    parent_ordinal, view_ordinal)`` is the full sort's winner, and whether its score equals that
    winner's score exactly (the same float32 product, so no tolerance applies).
    """

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc
    dense_ids = _protected_parent_ids(dense)
    scores = _query_view_scores(np, artifact, query_vector)

    # Excluded by chunk id with a full sort, not through the selectors' parent-code mask, so the
    # oracle stays an independent check of the selection; only input validation is shared.
    excluded = set(dense_ids)
    order = sorted(
        range(artifact.view_count),
        key=lambda index: (
            -float(scores[index]),
            artifact.views[index].source,
            artifact.views[index].parent_ordinal,
            artifact.views[index].view_ordinal,
        ),
    )
    for index in order:
        view = artifact.views[index]
        if view.chunk_id in excluded:
            continue
        return (
            (selection.source, selection.parent_ordinal, selection.view_ordinal)
            == (view.source, view.parent_ordinal, view.view_ordinal),
            selection.score == float(scores[index]),
        )
    raise AtomicRescueSelectionError("atomic rescue has no parent outside dense top five")


def insert_atomic_rescue_dense(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
) -> list[ScoredChunk]:
    """Move the exact atomic winner to dense rank six and retain every other parent."""

    selection = select_atomic_rescue(artifact, query_vector, dense)
    return place_atomic_selection_dense(selection, dense, hit_loader)


def place_atomic_selection_dense(
    selection: AtomicRescueSelection,
    dense: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
) -> list[ScoredChunk]:
    """Place an already selected parent at dense rank six, whatever store selected it.

    A selection whose parent is already in the dense top five leaves the ranking unchanged, as
    the fused placement does, rather than listing that parent twice.
    """

    if any(hit.chunk.id == selection.chunk_id for hit in dense[:5]):
        return list(dense)
    rescue = hit_loader(selection.chunk_id, selection.score)
    if rescue is None or rescue.chunk.id != selection.chunk_id:
        raise AtomicRescueSelectionError("atomic rescue selected parent is unavailable")
    later = [hit for hit in dense[5:] if hit.chunk.id != selection.chunk_id]
    return [*dense[:5], rescue, *later]


ATOMIC_RESCUE_PLACEMENTS = ("dense", "fused")


def insert_atomic_rescue_fused(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
    ranked: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
) -> list[ScoredChunk]:
    """Place the exact atomic winner at FINAL rank six, after fusion, leaving the top five fixed.

    ``insert_atomic_rescue_dense`` inserts at dense rank six before fusion, where the rescued
    parent receives a full fusion vote and can climb into the final top five, including rank one.
    Measured on C8/CAMBench 2026-09-22 and 2026-09-23: that placement lost 2 of 34 task prompts at
    exact rank one. Inserting after fusion keeps the final top five byte-identical by construction.
    The selection itself is unchanged: the winner is chosen from the unmodified dense ranking,
    excluding the dense top-five parents.
    """

    selection = select_atomic_rescue(artifact, query_vector, dense)
    return place_atomic_selection_fused(selection, ranked, hit_loader)


def place_atomic_selection_fused(
    selection: AtomicRescueSelection,
    ranked: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
) -> list[ScoredChunk]:
    """Place an already selected parent at final rank six, leaving the fused top five fixed."""

    protected = list(ranked[:5])
    if any(hit.chunk.id == selection.chunk_id for hit in protected):
        return list(ranked)
    rescue = next((hit for hit in ranked if hit.chunk.id == selection.chunk_id), None)
    if rescue is None:
        rescue = hit_loader(selection.chunk_id, selection.score)
    if rescue is None or rescue.chunk.id != selection.chunk_id:
        raise AtomicRescueSelectionError("atomic rescue selected parent is unavailable")
    later = [hit for hit in ranked[5:] if hit.chunk.id != selection.chunk_id]
    return [*protected, rescue, *later]


@dataclass(frozen=True)
class GatedAtomicRescueSelection:
    """A rescue admitted by a gate, with the evidence for admitting it.

    Both gates return it. From the window-rank gate, ``probe_index`` is the winning probe and
    ``margin`` the view score minus that probe's ``gate_rank``-th dense window score. From the
    view gate, ``probe_index`` is always 0 and ``margin`` the view score minus the weakest best
    view score among the protected parents. The two margins are on different scales.
    """

    selection: AtomicRescueSelection
    probe_index: int
    margin: float


def select_gated_atomic_rescue(
    artifact: AtomicRescueArtifact,
    probes: Sequence[tuple[Sequence[float], Sequence[ScoredChunk]]],
    protected: Sequence[ScoredChunk],
    *,
    gate_rank: int = 5,
) -> GatedAtomicRescueSelection | None:
    """Admit the best atomic parent only when it beats a whole window under the same vector.

    ``protected`` is the served query's dense ranking; its first five parents are never
    rescued. Each probe is one query vector (the query itself, then any decomposed
    sub-questions) with that vector's own dense ranking. For every probe the best view outside
    the protected parents is compared with the probe's ``gate_rank``-th best whole window, and
    the probe with the largest non-negative margin wins. Comparing a view only against windows
    scored by the same vector keeps the gate free of cross-query score comparisons.

    Returns None when no probe clears its gate, which callers must treat as "leave the dense
    ranking unchanged", not as a failure.
    """

    with _SELECTION_LOCK:
        return _select_gated_unlocked(artifact, probes, protected, gate_rank=gate_rank)


def _select_gated_unlocked(
    artifact: AtomicRescueArtifact,
    probes: Sequence[tuple[Sequence[float], Sequence[ScoredChunk]]],
    protected: Sequence[ScoredChunk],
    *,
    gate_rank: int,
) -> GatedAtomicRescueSelection | None:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise AtomicRescueArtifactError(
            "atomic rescue requires the recall-rag[atomic] optional dependency"
        ) from exc
    if not probes:
        raise AtomicRescueSelectionError("gated atomic rescue requires at least one probe")
    if gate_rank < 1:
        raise AtomicRescueSelectionError("gated atomic rescue gate rank must be positive")
    protected_ids = _protected_parent_ids(protected)
    valid = ~_excluded_views(np, artifact, protected_ids)
    if not np.any(valid):
        raise AtomicRescueSelectionError("atomic rescue has no parent outside dense top five")

    best: tuple[float, int, int, float] | None = None  # margin, probe, view index, score
    for probe_index, (vector, dense) in enumerate(probes):
        if len(dense) < gate_rank:
            raise AtomicRescueSelectionError("gated atomic rescue probe lacks its gate window")
        # A NaN gate score makes a NaN margin, which neither beats nor loses to anything, so it
        # would hold `best` and pass the refusal below: the gate cannot decide, so refuse.
        if not math.isfinite(float(dense[gate_rank - 1].score)):
            raise AtomicRescueSelectionError("gated atomic rescue gate score is nonfinite")
        scores = _query_view_scores(np, artifact, vector)
        best_score = np.max(scores[valid])
        tied = np.flatnonzero(valid & (scores == best_score))
        winner = min(
            (int(index) for index in tied),
            key=lambda index: (
                artifact.views[index].source,
                artifact.views[index].parent_ordinal,
                artifact.views[index].view_ordinal,
            ),
        )
        margin = float(best_score) - float(dense[gate_rank - 1].score)
        if best is None or margin > best[0]:
            best = (margin, probe_index, winner, float(best_score))
    assert best is not None
    margin, probe_index, winner, score = best
    if margin < 0.0:
        return None
    view = artifact.views[winner]
    return GatedAtomicRescueSelection(
        AtomicRescueSelection(
            view.chunk_id, view.source, view.parent_ordinal, view.view_ordinal, score
        ),
        probe_index,
        margin,
    )


def insert_gated_atomic_rescue_dense(
    artifact: AtomicRescueArtifact,
    probes: Sequence[tuple[Sequence[float], Sequence[ScoredChunk]]],
    dense: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
    *,
    gate_rank: int = 5,
) -> tuple[list[ScoredChunk], GatedAtomicRescueSelection | None]:
    """Insert an admitted rescue at dense rank six; return the ranking unchanged otherwise."""

    gated = select_gated_atomic_rescue(artifact, probes, dense, gate_rank=gate_rank)
    if gated is None:
        return list(dense), None
    return place_atomic_selection_dense(gated.selection, dense, hit_loader), gated


def select_view_gated_atomic_rescue(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
) -> GatedAtomicRescueSelection | None:
    """Admit the best outside view only if it matches like the protected parents' own views.

    The window-rank gate compares a short view with a 160-word window, and short texts score
    systematically higher under the same query, so it admitted about 99% of probes (measured
    2026-09-22). This gate compares views with views: the reference is the weakest of the
    protected parents' best view scores, so a rescue is admitted only when its best fact matches
    the query at least as well as the facts already in the protected top five do. Protected
    parents without views do not contribute; if none has a view there is no like-for-like
    reference and the rescue is refused. None means leave the dense ranking unchanged.
    """

    with _SELECTION_LOCK:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise AtomicRescueArtifactError(
                "atomic rescue requires the recall-rag[atomic] optional dependency"
            ) from exc
        protected_ids = _protected_parent_ids(dense)
        scores = _query_view_scores(np, artifact, query_vector)
        excluded: Any = np.zeros(artifact.view_count, dtype=np.bool_)
        protected_best: list[float] = []
        for chunk_id in protected_ids:
            code = artifact.code_by_chunk_id.get(chunk_id)
            if code is None:
                continue
            mask = artifact.parent_codes == code
            excluded |= mask
            protected_best.append(float(np.max(scores[mask])))
        valid = ~excluded
        if not protected_best or not np.any(valid):
            return None
        reference = min(protected_best)
        best_score = np.max(scores[valid])
        tied = np.flatnonzero(valid & (scores == best_score))
        winner = min(
            (int(index) for index in tied),
            key=lambda index: (
                artifact.views[index].source,
                artifact.views[index].parent_ordinal,
                artifact.views[index].view_ordinal,
            ),
        )
        margin = float(best_score) - reference
        if margin < 0.0:
            return None
        view = artifact.views[winner]
        return GatedAtomicRescueSelection(
            AtomicRescueSelection(
                view.chunk_id, view.source, view.parent_ordinal, view.view_ordinal, float(best_score)
            ),
            0,
            margin,
        )


def insert_view_gated_atomic_rescue_dense(
    artifact: AtomicRescueArtifact,
    query_vector: Sequence[float],
    dense: Sequence[ScoredChunk],
    hit_loader: Callable[[str, float], ScoredChunk | None],
) -> tuple[list[ScoredChunk], GatedAtomicRescueSelection | None]:
    """Insert a view-gated rescue at dense rank six; return the ranking unchanged otherwise."""

    gated = select_view_gated_atomic_rescue(artifact, query_vector, dense)
    if gated is None:
        return list(dense), None
    return place_atomic_selection_dense(gated.selection, dense, hit_loader), gated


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


def write_atomic_rescue_artifact(
    directory: str | Path,
    *,
    matrix: Any,
    views: Sequence[Mapping[str, object]],
    generation_id: str,
    calibration_id: str,
    pipeline_fingerprint: str,
    corpus_fingerprint: str,
    embedding_profile: str,
    embedding_fingerprint: str,
    ordinary_chunk_count: int,
    source_commit: str,
) -> Path:
    """Write a new immutable artifact directory and return its manifest path.

    Each view is a mapping with a non-empty string ``chunk_id`` and ``source`` and
    non-negative integer ``parent_ordinal`` and ``view_ordinal``; one ``chunk_id`` has one
    ``(source, parent_ordinal)``, and row ``i`` of ``matrix`` is view ``i``'s unit vector. Every
    identity argument must be a non-empty string and ``ordinary_chunk_count`` at least 1. The
    staged directory is loaded with the serving loader before it is renamed into place, so an
    artifact the loader would refuse is never published (the target path would otherwise stay
    taken until removed by hand). Members and directories are fsynced before and after the
    rename.
    """

    import numpy as np

    root = Path(directory).resolve()
    if root.exists():
        raise FileExistsError(f"atomic rescue artifact directory already exists: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = _make_staging_directory(root)
    try:
        values = np.ascontiguousarray(matrix, dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[0] != len(views)
            or values.shape[1] < 1
            or not np.all(np.isfinite(values))
            or not np.allclose(np.linalg.norm(values, axis=1), 1.0, rtol=0.0, atol=1e-4)
        ):
            raise AtomicRescueArtifactError("atomic rescue build matrix violates loader invariants")
        matrix_path = staging / "matrix.npy"
        metadata_path = staging / "views.json"
        manifest_path = staging / "manifest.json"
        with matrix_path.open("wb") as handle:
            np.save(handle, values, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        metadata = {"schema_version": 1, "views": list(views)}
        _write_durable(
            metadata_path,
            json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n",
        )
        parent_count = len({str(view["chunk_id"]) for view in views})
        manifest = {
            "schema_version": ATOMIC_RESCUE_SCHEMA_VERSION,
            "generation_id": generation_id,
            "calibration_id": calibration_id,
            "pipeline_fingerprint": pipeline_fingerprint,
            "corpus_fingerprint": corpus_fingerprint,
            "embedding_profile": embedding_profile,
            "embedding_fingerprint": embedding_fingerprint,
            "dimension": int(values.shape[1]),
            "ordinary_chunk_count": ordinary_chunk_count,
            "view_count": len(views),
            "parent_count": parent_count,
            "matrix_file": matrix_path.name,
            "metadata_file": metadata_path.name,
            "matrix_sha256": _sha256(matrix_path),
            "metadata_sha256": _sha256(metadata_path),
            "source_commit": source_commit,
            "constructed_at": datetime.now(UTC).isoformat(),
        }
        _write_durable(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        # The loader's refusal is the publication gate. Its mapping of the matrix is released
        # before the rename, which Windows refuses while a member is mapped.
        staged = _load_atomic_rescue_artifact(manifest_path)
        del staged
        _flush_directory(staging)
        os.replace(staging, root)
        _flush_directory(root.parent)
        return root / "manifest.json"
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _make_staging_directory(root: Path) -> Path:
    """A new, uniquely named sibling of ``root``, created with the mode a plain mkdir gives.

    ``tempfile.mkdtemp`` makes it 0700, which a serving process running as another user could
    not read once it is renamed into place; ``os.mkdir`` applies the umask without reading it.
    """

    for _ in range(100):
        candidate = root.parent / f".{root.name}.{secrets.token_hex(8)}"
        try:
            os.mkdir(candidate)
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(f"no free staging directory name beside {root}")


def _write_durable(path: Path, text: str) -> None:
    """Write UTF-8 text with LF line ends and fsync it before returning."""

    with path.open("wb") as handle:
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def require_atomic_dependency() -> None:
    """Refuse a build without `threadpoolctl`: the loader needs it too, so without it every active
    search would refuse. Checked before any view is embedded."""
    try:
        import threadpoolctl  # noqa: F401
    except ImportError as exc:
        raise AtomicRescueArtifactError(
            'atomic rescue requires the atomic optional dependency: pip install "recall-rag[atomic]"'
        ) from exc


def rescue_parents(chunks: Iterable[Any]) -> list[tuple[str, str, int, str]]:
    """The parents an artifact is assembled from, ``(chunk id, source, ordinal, text)`` in source
    and ordinal order; refuses a chunk without an integer `ord`. Shared by both builders."""
    parents: list[tuple[str, str, int, str]] = []
    for chunk in chunks:
        ordinal = metadata_ordinal(chunk.metadata)
        if ordinal is None:
            raise AtomicRescueArtifactError(f"chunk {chunk.id} has no integer ord, so it cannot be a rescue parent")
        parents.append((chunk.id, chunk.source, ordinal, chunk.text))
    parents.sort(key=lambda item: (item[1], item[2]))
    return parents


#: The files `write_atomic_rescue_artifact` publishes in an artifact's directory, for every reader
#: that checks an artifact is complete (`recall.lite.atomic` too, CCA CODE-003).
ARTIFACT_FILES = frozenset({"manifest.json", "views.json", "matrix.npy"})


def artifact_names_any(directory: Path, sources: set[str]) -> bool:
    """Whether the artifact in `directory` names one of `sources` in its `views.json`.

    True as well when its `views.json` cannot be read and the directory holds nothing but artifact
    files: such an artifact can never serve, since the loader verifies it, and it may still hold
    the matrix of the forgotten chunks, as a removal Windows left half done does (CCA STAKES-005).
    Anything else in it means it is not an artifact, so a forged root or generation id cannot make
    a forget remove an unrelated directory (CCA SEC-002).
    """
    if not directory.is_dir():
        return False
    try:
        views = json.loads((directory / "views.json").read_text(encoding="utf-8"))["views"]
        return any(isinstance(view, dict) and view.get("source") in sources for view in views)
    except (OSError, ValueError, KeyError, TypeError):
        try:
            names = {entry.name for entry in directory.iterdir()}
        except OSError:
            return False
        return bool(names) and names <= ARTIFACT_FILES


def evict_atomic_rescue_artifacts(directories: Sequence[Path]) -> None:
    """Drop this process's cached artifacts that live under `directories`, and only those.

    The cache maps each artifact's matrix, and Windows refuses to delete a mapped file, so a
    directory is evicted before it is removed. Clearing the whole cache instead made the next search
    reload and re-hash the artifact still serving.
    """

    resolved = [Path(directory).expanduser().resolve() for directory in directories]
    with _ARTIFACT_CACHE_LOCK:
        # Not an access decision: it picks which cache keys (manifest paths `load_atomic_rescue_artifact`
        # already resolved) to drop, and reads no file. `within` would resolve them again and refuse a
        # UNC root, leaving its entries cached and its directory undeletable on Windows.
        # ast-grep-ignore: containment-via-confined
        for path in [path for path in _ARTIFACT_CACHE if any(path.is_relative_to(d) for d in resolved)]:
            del _ARTIFACT_CACHE[path]
        # The same cache-key selection, for the remembered failures (CCA PERF-006).
        # ast-grep-ignore: containment-via-confined
        for path in [path for path in _FAILED_LOADS if any(path.is_relative_to(d) for d in resolved)]:
            del _FAILED_LOADS[path]


def remove_artifact_directories(directories: Sequence[Path], root: Path) -> int:
    """Remove the artifact `directories` that exist, returning how many; raises when one is left,
    which happens on Windows while a process has its matrix open."""
    doomed = [entry for entry in directories if entry.is_dir()]
    if doomed:
        evict_atomic_rescue_artifacts(doomed)
    for entry in doomed:
        shutil.rmtree(entry, ignore_errors=True)
    left = [entry.name for entry in doomed if entry.exists()]
    if left:
        raise AtomicRescueArtifactError(
            f"atomic rescue artifact(s) {', '.join(left)} under {root} could not be removed while a "
            "process has their matrix open"
        )
    return len(doomed)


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
