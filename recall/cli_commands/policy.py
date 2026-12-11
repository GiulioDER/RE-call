from __future__ import annotations

from recall.security_policy import load_source_policy

def _refuse_under_source_policy(command: str, reason: str) -> None:
    """Refuse `command` when a source policy is configured that `command` cannot enforce."""
    try:
        source_policy = load_source_policy()
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"{command}: cannot load source policy ({type(exc).__name__})"
        ) from exc
    if source_policy is not None:
        raise SystemExit(f"{command}: source policy is configured, but {reason}")
