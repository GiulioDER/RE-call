"""Batch behavior for tenant-scoped query-review writes."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from recall.cli_commands.query_review import ArchivedCall, Review, _import, _record


class _Result:
    def __init__(self, *, rows=(), rowcount=0):
        self._rows = list(rows)
        self.rowcount = rowcount

    def fetchall(self):
        return self._rows


class _Cursor:
    def __init__(self, *, inserted=None):
        self.executemany_calls = []
        self.execute_calls = []
        self.rowcount = 0
        self.inserted = inserted
        self._execute_count = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def executemany(self, query, params_seq):
        rows = list(params_seq)
        self.executemany_calls.append((query, rows))
        self.rowcount = len(rows) if self.inserted is None else self.inserted

    def execute(self, query, params):
        self.execute_calls.append((query, params))
        self._execute_count += 1
        self.rowcount = int(self.inserted is None or self._execute_count <= self.inserted)


class _Connection:
    def __init__(self, available_ids=(), *, inserted=None):
        self.available_ids = list(available_ids)
        self.calls = []
        self.insert_cursor = _Cursor(inserted=inserted)
        self.inserted = inserted
        self.insert_attempts = 0

    def execute(self, query, params):
        self.calls.append((query, params))
        if "SELECT d.event_id" in str(query):
            return _Result(rows=[{"event_id": event_id} for event_id in self.available_ids])
        self.insert_attempts += 1
        inserted = self.inserted is None or self.insert_attempts <= self.inserted
        return _Result(rowcount=int(inserted))

    def cursor(self):
        return self.insert_cursor


def test_record_batches_review_inserts():
    """red_proofs.toml#query-review-record-batches-inserts"""
    entries = [
        Review(
            event_id=f"decision-{number}",
            label="answerable",
            review_ref=f"review-{number}",
            call_ref=f"call-{number}",
            corpus_ref=f"corpus-{number}",
            evidence_refs=[f"chunk-{number}"],
        )
        for number in range(2)
    ]
    conn = _Connection(entry.event_id for entry in entries)

    accepted = _record(conn, "tenant", "reviewer", entries)
    assert len(conn.insert_cursor.executemany_calls) == 1
    assert conn.insert_cursor.execute_calls == []
    assert len(conn.insert_cursor.executemany_calls[0][1]) == 2
    assert len(conn.calls) == 1  # availability check only
    assert accepted == 2


def test_import_batches_eligible_archive_inserts_and_counts_conflicts():
    """red_proofs.toml#query-review-import-batches-inserts"""
    observed_at = datetime.now(UTC) - timedelta(days=1)
    entries = [
        ArchivedCall(
            row_ref=f"archive-{number}",
            observed_at=observed_at,
            client="codex",
            query=f"Question {number}?",
            k=5,
        )
        for number in range(2)
    ]
    conn = _Connection(inserted=1)

    inserted = _import(conn, SimpleNamespace(tenant="tenant", retention_days=30), "archive", entries)
    assert len(conn.insert_cursor.executemany_calls) == 1
    assert conn.insert_cursor.execute_calls == []
    assert len(conn.insert_cursor.executemany_calls[0][1]) == 2
    assert inserted == 1
