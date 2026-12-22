"""Dashboard event rows shared by the PostgreSQL and SQLite readers."""

from typing import Any

from recall.stale_reports import STALE_REPORT_FIELDS


SEARCH_EVENTS = ("search_decision", "search_refusal")


def _search_outcome(payload: dict[str, Any], event_type: str) -> Any:
    return payload.get("outcome") or (
        "refused" if event_type == "search_refusal" else "abstained" if payload.get("abstained") else "answered"
    )


def _summarise(payload: Any, event_type: str = "search_decision") -> dict[str, Any]:
    payload = payload if isinstance(payload, dict) else {}
    hits = payload.get("hits") if isinstance(payload.get("hits"), list) else []
    outcome = _search_outcome(payload, event_type)
    return {
        "query": str(payload.get("query", "")),
        "outcome": outcome,
        "abstained": outcome == "abstained",
        "reason": payload.get("reason"),
        "trust_state": payload.get("trust_state"),
        "failure_code": payload.get("failure_code"),
        "verdict_counts": payload.get("verdict_counts") if isinstance(payload.get("verdict_counts"), dict) else {},
        "hits": [
            {
                "source": h.get("source"),
                "verdict": h.get("verdict"),
                "confidence": h.get("confidence"),
                "cosine": h.get("cosine"),
                "superseded_by": h.get("superseded_by"),
                "ord": h.get("ord"),
            }
            for h in hits
            if isinstance(h, dict)
        ],
        "k": payload.get("k"),
        "stage_ms": (payload.get("diagnostics") or {}).get("stage_ms") if isinstance(payload.get("diagnostics"), dict) else None,
    }


USE_REPORT_EVENT = "use_report"


def stale_row(event_id: Any, tenant: Any, payload: Any, created: Any) -> dict[str, Any]:
    """One `stale_report` row as the review queue reads it: the payload's fields, and where it came from."""
    payload = payload if isinstance(payload, dict) else {}
    return {"event_id": event_id, "tenant": tenant, "created_at": created, **{key: payload.get(key) for key in STALE_REPORT_FIELDS}}


def memo_row(memos: dict[str, dict[str, Any]], source: str) -> dict[str, Any]:
    """The Control page's tally for `source` in `memos`, added with every count at zero when new."""
    return memos.setdefault(source, {
        "source": source, "retrieved": 0, "first": 0, "last_retrieved": None, "ok": 0, "superseded": 0,
        "low_confidence": 0, "used": 0, "wrong": 0, "helped": 0, "no_difference": 0, "misled": 0,
        "succeeded": 0, "failed": 0, "last_reported": None,
    })
