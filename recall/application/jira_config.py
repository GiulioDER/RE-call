"""Jira connector configuration and source identities."""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit


def jira_exact_id_base(value: str) -> str:
    """Validate the single configured Jira connector base, without resolving it."""
    base = value.strip().removesuffix("/")
    if base and (
        not re.fullmatch(r"https://[a-z0-9]+(?:[.-][a-z0-9]+)+(?::[0-9]{1,5})?(?:/[A-Za-z0-9_-]+)*", base)
        or "browse" in base.removeprefix("https://").split("/")[1:]
    ):
        raise ValueError("RECALL_JIRA_EXACT_ID_BASE_URL must be a canonical HTTPS Jira connector base")
    return base


def jira_exact_id_source_prefix(value: str) -> str:
    """Validate the source URI directory used by a generation-backed Jira export."""
    prefix = value.strip().rstrip("/")
    if not prefix:
        return ""
    parsed = urlsplit(prefix)
    path = unquote(parsed.path)
    if (
        not prefix.startswith(("file:///", "s3://")) or parsed.query or parsed.fragment
        or (parsed.scheme == "file" and bool(parsed.netloc))
        or (parsed.scheme == "s3" and not re.fullmatch(r"[a-z0-9.-]+", parsed.netloc))
        or not path.lstrip("/") or not path.startswith("/")
        or any(part in {".", ".."} for part in path.split("/"))
        or any(char.isspace() for char in prefix)
        or any(char in path for char in ("\\", "\0", "\r", "\n"))
    ):
        raise ValueError("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX must be a file or S3 directory URI")
    return prefix


def jira_issue_source(base: str, prefix: str, key: str) -> str:
    """The stored source of one Jira issue: the export file under `prefix`, else its browse URL."""
    return f"{prefix}/{key}.md" if prefix else f"{base}/browse/{key}"


def jira_link_follow_enabled(value: str | None) -> bool:
    """Parse `RECALL_JIRA_LINK_FOLLOW`; unset, empty or blank means off, else it must be on or off.

    The one parser: startup validation calls it too, so a value the server starts with can never
    be refused per request.
    """
    selected = (value or "").strip().casefold() or "off"
    if selected not in {"off", "on"}:
        raise ValueError("RECALL_JIRA_LINK_FOLLOW must be off or on")
    return selected == "on"
