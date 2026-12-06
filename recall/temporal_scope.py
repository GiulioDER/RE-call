"""Temporal questions are outside the image tenant's scope.

A question that asks when something happened is not answerable from a tenant that holds only
images (owner decision, 2026-12-06). `is_out_of_scope` decides it from the question's text, before
anything is embedded; a search that sends an image is never set aside. The rule is frozen: it was
measured on fresh, blindly labelled questions, and a changed rule needs a new measurement.
"""

from __future__ import annotations

import hashlib
import re
from datetime import timedelta

from recall.multimodal import MULTIMODAL_TENANT
from recall.types import StalenessReport, TrustedResult

TEMPORAL_RULE = (
    r"^\s*(when did|when was|when were|what date|what day|how long|how many (days|weeks|months|years)"
    r"|which .{0,60}(first|earlier|later|before|after)\b)|durations? .{0,10}longer|chronological order"
    r"|how long ago"
)
TEMPORAL_RULE_DIGEST = hashlib.sha256(TEMPORAL_RULE.encode()).hexdigest()

OUT_OF_SCOPE_REASON = "temporal question: outside the image tenant's scope"


def is_temporal_question(query: str) -> bool:
    """True when the question asks when something happened, by the frozen rule."""
    return re.search(TEMPORAL_RULE, query, re.IGNORECASE) is not None


def is_out_of_scope(tenant: str | None, query: str, *, asks_with_image: bool) -> bool:
    """True when a text question to the image tenant asks when something happened."""
    return tenant == MULTIMODAL_TENANT and not asks_with_image and is_temporal_question(query)


def out_of_scope_result(query: str, tenant: str | None) -> TrustedResult:
    """The result for a question set aside: no hits, no score, and the gate not consulted."""
    return TrustedResult(
        query=query,
        hits=[],
        abstained=True,
        reason=OUT_OF_SCOPE_REASON,
        gap_warning=False,
        staleness=StalenessReport(stale=False, newest_indexed_at=None, age=None, max_age=timedelta(0)),
        decision_state="out_of_scope",
        calibration_status="not_consulted",
        tenant_id=tenant,
    )
