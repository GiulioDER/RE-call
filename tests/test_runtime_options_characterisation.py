"""Characterisation of `_validate_runtime_options`, pinned before it was split into steps.

Startup reports the first invalid option it meets, so the order of the checks is behaviour: an
operator fixing one error sees the next. The chain below holds several invalid options at once and
removes them one at a time, pinning each refusal and the order they are reported in, with the
checks no other test reached among them. The values were observed on the unsplit function.
"""

from __future__ import annotations

import recall.application.textual_evidence as textual_evidence
from recall_mcp.settings import _validate_runtime_options

INVALID = {
    "RECALL_TRANSLATION_ENABLED": "maybe",
    "RECALL_RATE_LIMIT_BACKEND": "memcached",
    "RECALL_INDEX_MODE": "eager",
    "RECALL_JIRA_EXACT_ID_SOURCE_PREFIX": "file:///srv/jira",
    "RECALL_ATOMIC_RESCUE_MODE": "always",
    "RECALL_ATOMIC_RESCUE_PLACEMENT": "sparse",
    "RECALL_INDEX_MAX_FILES": "0",
    "RECALL_RATE_READ_PER_MIN": "fast",
}


def _first_refusal(env: dict[str, str]) -> str | None:
    try:
        _validate_runtime_options(env)
    except ValueError as exc:
        return str(exc)
    return None


def test_invalid_options_are_reported_one_at_a_time_in_order() -> None:
    """Each refusal names its option, and removing it reveals the next in a fixed order.

    red_proofs.toml#runtime-options-numbers-checked-first
    """
    env = dict(INVALID)
    reported = []
    for name in INVALID:
        reported.append(_first_refusal(env))
        del env[name]
    reported.append(_first_refusal(env))
    assert reported == [
        "RECALL_TRANSLATION_ENABLED='maybe' is not a boolean; expected true or false",
        "RECALL_RATE_LIMIT_BACKEND must be local, redis, or off",
        "RECALL_INDEX_MODE must be legacy or generation",
        "RECALL_JIRA_EXACT_ID_SOURCE_PREFIX needs RECALL_JIRA_EXACT_ID_BASE_URL",
        "RECALL_ATOMIC_RESCUE_MODE must be off, shadow, or active",
        "RECALL_ATOMIC_RESCUE_PLACEMENT must be dense or fused",
        "RECALL_INDEX_MAX_FILES=0 is out of range; expected >= 1",
        "RECALL_RATE_READ_PER_MIN='fast' is not a number",
        None,
    ]


def test_textual_packing_loads_its_encoding_only_when_on(monkeypatch) -> None:
    """Startup loads the token encoding when textual evidence packing is on, and only then.

    red_proofs.toml#runtime-options-packing-encoding-unchecked
    """
    loaded: list[str] = []
    monkeypatch.setattr(textual_evidence, "evidence_encoding", lambda: loaded.append("o200k_base"))
    _validate_runtime_options({})
    assert loaded == []
    _validate_runtime_options(
        {"RECALL_TEXTUAL_EVIDENCE_PACKING": "original", "RECALL_TEXTUAL_EVIDENCE_TENANT": "acme"}
    )
    assert loaded == ["o200k_base"]
