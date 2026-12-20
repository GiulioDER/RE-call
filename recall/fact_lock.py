"""The tenant-scoped advisory lock name shared by fact and receipt erasure."""
from __future__ import annotations


def fact_erasure_lock(tenant_id: str) -> str:
    """The advisory lock string that orders a tenant's fact applications against its erasures
    (`PostgresFactLedger.erasure_lock`)."""
    return f"fact-erasure\x1f{tenant_id}"
