"""`LiteStore`'s calibration records and embedder binding: storing a fit with its evidence, the
near-miss coverage measured with it, the embedder spec the store was built with, and the reads of
each.

A mixin of `recall.lite.store.LiteStore`, split out as a pure move. Resolving which calibration is
in force (`LiteStore.resolve_calibration`) stays on the store, because it hands the whole store to
`recall.lite.calibration.resolve`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

from recall.lite.store_schema import _LAST_SOURCE_DELETION as _LAST_SOURCE_DELETION

if TYPE_CHECKING:
    from recall.lite.store import CorpusSnapshot

#: The order that makes the first `calibrations` row the one in force, shared by every reader
#: (the store, `recall.lite.inspect`) so the doctor reports the calibration search serves.
LATEST_CALIBRATION_ORDER = "ORDER BY created_at DESC, rowid DESC"

#: The `meta` key holding how many chunks the newest uncertified fit measured: what
#: `recall.lite.calibration` waits on before refitting a store that did not certify (CCA PERF-001).
_UNCERTIFIED_FIT_CHUNKS = "uncertified_fit_chunks"


class LiteCalibrationMixin:
    if TYPE_CHECKING:  # what this mixin uses of the store it is mixed into
        _conn: sqlite3.Connection

        def _write(self) -> AbstractContextManager[None]: ...

        def _metadata_values(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]: ...

        def calibration_binding_matches(self, snapshot: CorpusSnapshot, model: str, dimension: int) -> bool: ...

    def save_calibration(
        self,
        payload: str,
        *,
        created_at: str,
        model: str,
        dimension: int,
        evidence: tuple[str, str, bytes, str] | None = None,
        uncertified_chunks: int | None = None,
        snapshot: CorpusSnapshot | None = None,
    ) -> bool:
        """Append a fit and its evidence atomically. Return False if its snapshot was overtaken.

        `uncertified_chunks` is the chunk count an uncertified fit measured, kept as
        `uncertified_fit_chunks` once this fit is the one in force. It is read only while the fit
        in force did not certify, so a certified fit leaves it as it was.

        `evidence` is `(calibration_id, queries JSON, query vectors as float32 bytes, sources JSON)`;
        together or not at all, so a calibration never names evidence that was not written.
        Identity metadata follows the timestamp-selected row.

        A deletion invalidates a snapshot even if a source with the same name returns. A changed
        embedding binding also invalidates a fit for the previous binding. Other corpus writes
        can still be carried forward. The check and the retirement of old evidence share the
        publication transaction.
        """
        with self._write():
            if snapshot is not None:
                deleted = self._metadata_values("SELECT value FROM meta WHERE key = ?", (_LAST_SOURCE_DELETION,))
                if deleted and snapshot.revision < int(deleted[0][0]):
                    return False
                if not self.calibration_binding_matches(snapshot, model, dimension):
                    return False
            if evidence is not None and self._conn.execute(
                "SELECT 1 FROM json_each(?) AS fitted WHERE fitted.key NOT IN (SELECT source FROM chunks) LIMIT 1",
                (evidence[3],),
            ).fetchone():
                return False
            inserted = self._conn.execute("INSERT INTO calibrations(created_at, payload) VALUES (?, ?)", (created_at, payload))
            if evidence is not None:
                self._conn.execute(
                    "INSERT OR REPLACE INTO calibration_evidence(calibration_id, queries, vectors, sources) "
                    "VALUES (?, ?, ?, ?)",
                    evidence,
                )
            selected = self._conn.execute(f"SELECT rowid FROM calibrations {LATEST_CALIBRATION_ORDER} LIMIT 1").fetchone()  # noqa: S608  # a module constant
            if selected is not None and selected[0] == inserted.lastrowid:
                self._conn.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [("embedder_model", model), ("embedder_dimension", str(dimension))],
                )
                self._conn.execute(
                    "DELETE FROM calibration_evidence WHERE calibration_id IS NOT ?",
                    (None if evidence is None else evidence[0],),
                )
                if uncertified_chunks is not None:
                    self._conn.execute(
                        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (_UNCERTIFIED_FIT_CHUNKS, str(uncertified_chunks)),
                    )
        return True

    def uncertified_fit_chunks(self) -> int | None:
        """The chunk count the newest uncertified fit measured, None if none was recorded."""
        rows = self._metadata_values("SELECT value FROM meta WHERE key = ?", (_UNCERTIFIED_FIT_CHUNKS,))
        return int(rows[0][0]) if rows else None

    def save_near_miss_coverage(self, calibration_id: str, report: dict[str, Any]) -> None:
        """Keep the near-miss coverage measured with a calibration (`recall.near_miss`), by its id."""
        payload = json.dumps({"calibration_id": calibration_id, **report}, sort_keys=True)
        with self._write():
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('near_miss_coverage', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (payload,),
            )

    def record_embedder_spec(
        self, spec: str, *, profile: str | None = None, model: str | None = None, dimension: int | None = None
    ) -> None:
        """Keep the spec of the embedder that built the store (`fastembed`, `voyage:<model>`), so a
        run with no `--embedder` resolves the same one. Setup writes it, and so do a refresh or an
        index that switches, rebinds or adopts; index, refresh, search, forget and withdraw read it.
        `embedder_model` alone cannot serve: it is the model's own name, which
        `recall.embeddings.resolve_embedder` does not accept.

        `model` and `dimension` are those of the embedder that just re-embedded the store. They
        replace a model an earlier calibration recorded, even when this run's refit saved none (a
        corpus below the calibration floor): the vectors are that model's now, and a binding left
        naming the old one refused the next plain refresh. A store never calibrated keeps no model.

        `profile` is the RECALL_EMBED_PROFILE the embedder was built under ("" for none), which
        outranks the spec when an embedder is built, so a guard compares both (CCA SEC-001).
        """
        if (model is None) != (dimension is None):
            # One without the other wrote the text "None" as the width, which every later binding
            # read fails to parse (CCA DAT-002).
            raise ValueError("record_embedder_spec takes model and dimension together")
        with self._write():
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('embedder_spec', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (spec,),
            )
            if profile is not None:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('embedder_profile', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (profile,),
                )
            if model is not None:
                self._conn.executemany(
                    "UPDATE meta SET value = ? WHERE key = ?",
                    [(model, "embedder_model"), (str(dimension), "embedder_dimension")],
                )

    def bound_embedder(self) -> tuple[str, int] | None:
        """The `(model, dimension)` the binding names (`embedder_model`), or None before one is.

        Read from meta, never through `generation_binding()`, which resolves the calibration and
        so would call back into the resolver that asks this."""
        from recall.lite.calibration_serving import bound_from_meta

        return bound_from_meta(dict(self._metadata_values(
            "SELECT key, value FROM meta WHERE key IN ('embedder_model', 'embedder_dimension')"
        )))

    def calibration_evidence(self, calibration_id: str) -> tuple[str, bytes, str] | None:
        """`(queries JSON, vectors, sources JSON)` stored with `calibration_id`, or None."""
        rows = self._metadata_values(
            "SELECT queries, vectors, sources FROM calibration_evidence WHERE calibration_id = ?", (calibration_id,)
        )
        return (str(rows[0][0]), bytes(rows[0][1]), str(rows[0][2])) if rows else None

    def near_miss_coverage(self, calibration_id: str) -> dict[str, Any] | None:
        """The coverage stored with `calibration_id`, or None when it belongs to another fit."""
        rows = self._metadata_values("SELECT value FROM meta WHERE key = 'near_miss_coverage'")
        if not rows:
            return None
        report = json.loads(str(rows[0][0]))
        return report if report.get("calibration_id") == calibration_id else None

    def _latest_calibration(self) -> tuple[int, str] | None:
        rows = self.calibration_rows(limit=1)
        return rows[0] if rows else None

    def calibration_rows(
        self, *, calibration_id: str | None = None, limit: int | None = None
    ) -> list[tuple[int, str]]:
        """Stored calibrations as `(rowid, payload)`, in the order the store serves them: the first
        row of the whole table is the one in force. `calibration_id` keeps the rows whose payload
        names it (a payload that is not JSON names nothing)."""
        sql = "SELECT rowid, payload FROM calibrations"
        params: list[Any] = []
        if calibration_id is not None:
            sql += " WHERE json_valid(payload) AND json_extract(payload, '$.calibration_id') = ?"
            params.append(calibration_id)
        sql += f" {LATEST_CALIBRATION_ORDER}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [(int(rowid), str(payload)) for rowid, payload in self._metadata_values(sql, params)]

    def latest_calibration_json(self) -> str | None:
        latest = self._latest_calibration()
        return latest[1] if latest else None
