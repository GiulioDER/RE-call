"""What a lite store file holds, read without writing anything.

`LiteStore` creates its schema when it opens a file, which is right for indexing and searching and
wrong for a diagnostic: `recall doctor` promises to write nothing, and a doctor that creates the
file it was asked about has changed the answer. This opens the file read-only (`mode=ro`), reads
its identity, size and newest calibration, and judges that calibration against the corpus the
same way `recall.lite.calibration.resolve` does, including the carry-forward a changed corpus gets
(`recall.lite.calibration.carry_forward`, run here over `_ReadOnlyCorpus`), so the doctor and the
dashboard report the calibration search actually serves.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from recall.calibration_v2 import CalibrationStatus
from recall.lite.store import LATEST_CALIBRATION_ORDER, SCHEMA_VERSION, generation_id_for

__all__ = ["LiteFileReport", "inspect_lite_file"]


@dataclass(frozen=True)
class LiteFileReport:
    path: Path
    exists: bool
    tenant: str | None = None
    dim: int | None = None
    chunks: int = 0
    sources: int = 0
    calibration: CalibrationStatus = CalibrationStatus.MISSING
    threshold: float | None = None
    separability: float | None = None
    error: str | None = None
    fingerprint: str = ""  # `corpus_digest` of the rows, as `LiteStore.corpus_fingerprint` computes it
    embedder_model: str | None = None
    #: The spec setup resolved the embedder from (`LiteStore.record_embedder_spec`); None for a
    #: store built before setup recorded it.
    embedder_spec: str | None = None
    #: The RECALL_EMBED_PROFILE recorded with the spec ("" for none); None before it was recorded.
    embedder_profile: str | None = None
    calibrated_at: str | None = None
    #: The corpus delta from the fit when the calibration in force was carried forward to this
    #: corpus rather than fitted on it; None for a fitted one.
    carried_delta: float | None = None
    #: The model the newest fit was made for, when it is STALE because the store is now bound to
    #: another one (an embedder switch whose refit saved nothing); None for any other status.
    stale_for_model: str | None = None
    #: STALE because the newest fit did not certify and the corpus has not yet grown or shrunk
    #: enough for indexing to refit it (`recall.lite.calibration._uncertified_refit_waits`).
    uncertified_waiting: bool = False
    first_indexed_at: str | None = None
    newest_indexed_at: str | None = None

    @property
    def generation_id(self) -> str:
        """The id `LiteStore.lite_generation_id` gives this corpus."""
        return generation_id_for(self.fingerprint)


class _ReadOnlyCorpus:
    """The few `LiteStore` reads `carry_forward` makes, answered from a read-only connection."""

    def __init__(
        self, conn: sqlite3.Connection, tenant: str, dim: int, rows: list[Any], fingerprint: str, latest: str, meta: dict[str, Any]
    ) -> None:
        self._conn, self.tenant, self._dim = conn, tenant, dim
        self._rows, self._fingerprint, self._latest, self._meta = rows, fingerprint, latest, meta

    # The three reads `_uncertified_refit_waits` makes, so doctor judges the wait as indexing does.
    def count(self) -> int:
        return len(self._rows)

    def uncertified_fit_chunks(self) -> int | None:
        from recall.lite.store import _UNCERTIFIED_FIT_CHUNKS

        value = self._meta.get(_UNCERTIFIED_FIT_CHUNKS)
        return None if value is None else int(value)

    def bound_embedder(self) -> Any:
        from recall.lite.calibration import bound_from_meta

        return bound_from_meta(self._meta)

    def latest_calibration_json(self) -> str:
        return self._latest

    def corpus_fingerprint(self) -> str:
        return self._fingerprint

    def lite_generation_id(self) -> str:
        return generation_id_for(self._fingerprint)

    def embedding_fingerprints(self) -> frozenset[str | None]:
        rows = self._conn.execute("SELECT DISTINCT json_extract(metadata, '$.lite_embedding_fingerprint') FROM chunks")
        return frozenset(value if isinstance(value, str) and value else None for (value,) in rows)

    def source_manifest(self) -> dict[str, str]:
        from recall.lite.calibration import source_digests

        return source_digests([(str(r[2]), str(r[0]), str(r[1])) for r in self._rows])

    def calibration_evidence(self, calibration_id: str) -> tuple[str, bytes, str] | None:
        try:
            row = self._conn.execute(
                "SELECT queries, vectors, sources FROM calibration_evidence WHERE calibration_id = ?", (calibration_id,)
            ).fetchone()
        except sqlite3.OperationalError:  # a file written before the table existed
            return None
        return (str(row[0]), bytes(row[1]), str(row[2])) if row else None

    @cached_property
    def _vectors(self) -> Any:
        import numpy as np

        # The embeddings already read with the rows, not a second full read of every blob.
        vectors: Any = np.zeros((len(self._rows), self._dim), dtype=np.float32)
        for i, row in enumerate(self._rows):
            vectors[i] = np.frombuffer(row[3], dtype=np.float32)
        from recall.lite.store import _normalize

        return _normalize(vectors)  # the store's own float64 normalisation, so doctor and store agree

    def top_cosine(self, vector: list[float]) -> float:
        import numpy as np

        if not len(self._vectors):
            return 0.0
        from recall.lite.store import _normalize

        q: Any = np.asarray(vector, dtype=np.float32)
        return float((self._vectors @ _normalize(q)).max())


def lite_file_meta(path: str | Path, *, require_corpus: bool = False) -> dict[str, str] | None:
    """A lite file's `meta` table, read over a read-only connection; None when it has none.

    For a command that needs only the width or the tenant: `inspect_lite_file` also reads and
    hashes every chunk and verifies the latest calibration, and opening a `LiteStore` would write
    a lite schema into a file that is not one. Use require_corpus before opening a file for
    a metadata-only CLI read. The core schema and identity suffice for older Lite files.
    """
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        if require_corpus:
            conn.execute("BEGIN")
        meta = {str(key): str(value) for key, value in conn.execute("SELECT key, value FROM meta")}
        if not require_corpus:
            return meta
        dim = int(meta.get("dim", "0"))
        if dim < 1 or meta.get("dim") != str(dim) or not meta.get("tenant"):
            return None
        if meta.get("schema_version") != SCHEMA_VERSION:
            return None
        if conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ('meta', 'chunks')"
        ).fetchone() != (2,):
            return None
        conn.execute(
            "SELECT rowid, id, source, text, metadata, embedding, indexed_at, first_indexed_at "
            "FROM chunks LIMIT 0"
        )
        return meta
    except (sqlite3.Error, ValueError):
        return None
    finally:
        conn.close()


def _chunk_rows(conn: sqlite3.Connection, include_timestamps: bool) -> list[tuple]:
    if include_timestamps:
        return conn.execute("SELECT id, text, source, embedding, first_indexed_at, indexed_at FROM chunks").fetchall()
    return conn.execute("SELECT id, text, source, embedding FROM chunks").fetchall()


def inspect_lite_file(path: str | Path, *, include_timestamps: bool = False) -> LiteFileReport:
    """Read `path` as a lite store, read-only; an unreadable file is reported, never raised."""
    from recall.lite.calibration import (
        _uncertified_refit_waits,
        artifact_from_json,
        bound_from_meta,
        carry_forward,
        fitted_for_another_model,
        fitted_for_another_profile,
    )
    from recall.lite.store import corpus_fingerprint_of

    target = Path(path)
    if not target.exists():
        return LiteFileReport(target, exists=False)
    try:
        conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return LiteFileReport(target, exists=True, error=f"{type(exc).__name__}: {exc}")
    report = LiteFileReport(target, exists=True)
    try:
        # One read transaction for every read below, the stand-in's included: separate statements
        # would each see their own snapshot, and a write between them would have the calibration
        # judged against a corpus that never existed.
        conn.execute("BEGIN")
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        # Corpus and calibration errors do not invalidate identity already read from meta.
        tenant = meta.get("tenant")
        report = replace(
            report,
            tenant=tenant if isinstance(tenant, str) and tenant else None,
            embedder_model=meta.get("embedder_model"),
            embedder_spec=meta.get("embedder_spec"),
            embedder_profile=meta.get("embedder_profile"),
        )
        rows = _chunk_rows(conn, include_timestamps)
        latest = conn.execute(f"SELECT payload FROM calibrations {LATEST_CALIBRATION_ORDER} LIMIT 1").fetchone()  # noqa: S608  # a module constant
    except sqlite3.Error as exc:
        conn.close()
        return replace(report, error=f"not a lite store ({type(exc).__name__}: {exc})")
    try:
        dim = int(meta["dim"])
        if dim < 1:
            raise ValueError("embedding width must be positive")
    except (KeyError, TypeError, ValueError) as exc:
        conn.close()
        return replace(report, error=f"invalid embedding width metadata: {exc}")
    status, threshold, separability, calibrated_at, carried_delta = CalibrationStatus.MISSING, None, None, None, None
    stale_for_model: str | None = None
    uncertified_waiting = False
    # The store's identity since PR 896's audit: ids, texts AND stored vectors (restack fix; a
    # pair digest here would never equal `LiteStore.corpus_fingerprint` and read as stale). The
    # store's own definition, so the two cannot drift apart (CCA CODE-002).
    fingerprint = corpus_fingerprint_of((str(r[0]), str(r[1]), bytes(r[3])) for r in rows)
    try:
        if latest is not None:
            try:
                artifact = artifact_from_json(str(latest[0]))
            except Exception as exc:  # BROAD-CATCH: fail-open  # a tampered artifact is reported, not raised
                return replace(report, error=f"the stored calibration does not verify: {exc}")
            threshold, separability, calibrated_at = artifact.threshold, artifact.separability, artifact.created_at
            bound = bound_from_meta(meta)
            corpus = _ReadOnlyCorpus(
                conn, str(meta.get("tenant", "")), dim, rows, fingerprint, str(latest[0]), meta
            )
            model_mismatch = fitted_for_another_model(bound, artifact)
            if model_mismatch or fitted_for_another_profile(
                corpus.embedding_fingerprints(), artifact
            ):
                # Search refuses such a fit (`recall.lite.calibration.resolve`); the report must not
                # call it current, and says which model it was fitted for (CCA DOC-001).
                status = CalibrationStatus.STALE
                if model_mismatch:
                    stale_for_model = str(artifact.embedder_identity.get("model"))
            elif artifact.corpus_fingerprint != fingerprint:
                status = CalibrationStatus.STALE
                carried = carry_forward(corpus, artifact)
                if carried.artifact is not None:
                    status, separability = CalibrationStatus.CERTIFIED, carried.artifact.separability
                    carried_delta = float(carried.provenance["corpus_delta"])
                else:
                    uncertified_waiting = _uncertified_refit_waits(corpus, artifact)  # type: ignore[arg-type]  # the reads it makes
            elif not artifact.certified:
                status = CalibrationStatus.UNCERTIFIED
            else:
                status = CalibrationStatus.CERTIFIED
    except sqlite3.Error as exc:
        return replace(report, error=f"not a lite store ({type(exc).__name__}: {exc})")
    finally:
        conn.close()
    return replace(
        report,
        dim=dim,
        chunks=len(rows),
        sources=len({r[2] for r in rows}),
        first_indexed_at=min((row[4] for row in rows), default=None) if include_timestamps else None,
        newest_indexed_at=max((row[5] for row in rows), default=None) if include_timestamps else None,
        calibration=status,
        threshold=threshold,
        separability=separability,
        fingerprint=fingerprint,
        calibrated_at=calibrated_at,
        carried_delta=carried_delta,
        stale_for_model=stale_for_model,
        uncertified_waiting=uncertified_waiting,
    )
