"""Resolve the Claude hook configuration directory."""

import os
from pathlib import Path


def claude_config_home() -> Path:
    raw_hook_home = os.environ.get("RECALL_HOOK_CONFIG_HOME", "").strip()
    if raw_hook_home:
        return Path(raw_hook_home).expanduser()
    raw = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".claude"
