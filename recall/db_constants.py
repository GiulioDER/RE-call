"""Storage constants shared by the store, the schema migrator and the installers.

A leaf: it imports nothing from the storage layer, so `recall.schema` and the installers can
name the default table and tenant without loading psycopg. `recall.store` re-exports every
name.
"""

from __future__ import annotations

import math
import os

from recall.observability import get_logger

_log = get_logger("store")

#: Tenant assigned to rows written before tenancy existed, and the default for a
#: single-tenant deployment — so an upgrade changes nothing for an existing install.
DEFAULT_TENANT = "default"
#: Default table name. Named rather than repeated as a literal so a caller that needs to pass it
#: explicitly (see `recall_mcp.stores`) cannot drift from the constructor's default.
DEFAULT_TABLE = "chunks"
#: Global sidecar holding learned sparse vectors for every chunk table. See migration 0012 for why
#: it is global rather than per-target. Without a foreign key to the chunk table, erasure must
#: explicitly clean this table before the learned sparse path can be enabled in production.
SPARSE_TABLE = "recall_sparse_v1"
#: Postgres session variable the row-level-security policy reads. A custom GUC (it must contain
#: a dot) set per connection, so the policy compares against the connection's own tenant.
TENANT_GUC = "recall.tenant_id"

#: How long schema DDL may WAIT FOR A LOCK before giving up (ms). Read only by
#: `recall.schema.apply_migrations` (`recall schema apply`, the setup, quickstart and headless
#: wizards, and the `ensure_schema` and `migrate_schema` store wrappers) and by
#: `recall.schema.compact_tables` (`recall schema compact`). The enterprise control plane's own
#: migrations (`recall.control_plane.ControlPlane.apply_migrations`) do not read it. Not a bound on
#: the work (the HNSW build is deliberately unbounded, see `apply_migrations`), only on queueing.
#: Short on purpose: waiting on a lock is never progress, and a fast failure is diagnosable where
#: an indefinite stall is not. A timeout is not retried: the command fails and the operator re-runs
#: it. Overridable because it can refuse where the previous code waited: `0` restores the old
#: unbounded wait.
DEFAULT_SCHEMA_LOCK_TIMEOUT_MS = 5000
#: PostgreSQL stores `lock_timeout` as a signed 32-bit int; anything larger is a parameter error.
_PG_MAX_INT = 2147483647


def libpq_connect_timeout(seconds: float) -> int:
    """`seconds` as libpq's `connect_timeout`: whole seconds, rounded up, so never shorter than asked.

    libpq reads zero or a negative value as no limit (psycopg substitutes 130 s), so those, NaN,
    infinity and anything that is not a number are refused. A result of 1 waits two seconds, the
    shortest wait psycopg and older libpq versions enforce.
    """
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError(f"connect_timeout_s must be a positive, finite number of seconds, got {seconds!r}")
    return math.ceil(seconds)


def _schema_lock_timeout_ms() -> int:
    """`RECALL_SCHEMA_LOCK_TIMEOUT_MS`, non-negative; anything malformed falls back to default.

    Read per call rather than at import so a long-lived process can be retuned without a reload —
    the same convention `RECALL_MAX_PRUNE_FRACTION` and `RECALL_INDEX_MAX_FILES` follow.
    """
    raw = os.environ.get("RECALL_SCHEMA_LOCK_TIMEOUT_MS")
    if raw is None:
        return DEFAULT_SCHEMA_LOCK_TIMEOUT_MS
    try:
        value = int(raw)
    except ValueError:
        _log.warning("ignoring malformed RECALL_SCHEMA_LOCK_TIMEOUT_MS=%r", raw)
        return DEFAULT_SCHEMA_LOCK_TIMEOUT_MS
    if value < 0:
        _log.warning("ignoring negative RECALL_SCHEMA_LOCK_TIMEOUT_MS=%r", raw)
        return DEFAULT_SCHEMA_LOCK_TIMEOUT_MS
    if value > _PG_MAX_INT:
        # Above PostgreSQL's integer range `SET lock_timeout` raises InvalidParameterValue, which
        # would make ensure_schema fail outright — a knob for loosening a bound must not be able
        # to break the thing it loosens. Clamped, not rejected: the intent ("effectively never")
        # is unambiguous, and 24.8 days of lock wait is indistinguishable from it.
        _log.warning(
            "clamping RECALL_SCHEMA_LOCK_TIMEOUT_MS=%r to %d (PostgreSQL integer range)",
            raw,
            _PG_MAX_INT,
        )
        return _PG_MAX_INT
    return value
