"""Configuration and offline tokenizer loading for query-aware evidence."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recall.evidence import Tokenizer


_QUERY_AWARE_ENCODING = "o200k_base"
_TIKTOKEN_LOAD_LOCK = Lock()


@dataclass(frozen=True)
class _TokenCounter:
    encode: Callable[[str], list[int]]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


@contextmanager
def _tiktoken_cache_only(load: Any) -> Iterator[None]:
    """Refuse tiktoken's download path while an encoding loads, leaving its cache reads intact.

    tiktoken 0.14 offers no offline switch, and on a cache miss `tiktoken.load.read_file_cached`
    fetches through `read_file`, which calls `requests.get` with no timeout: a stalled proxy then
    blocks startup without bound (measured 2026-12-01).
    """
    with _TIKTOKEN_LOAD_LOCK:
        read_file: Callable[[str], bytes] = load.read_file

        def local_only(blobpath: str) -> bytes:
            if "://" in blobpath:
                raise FileNotFoundError(f"{blobpath} is not in the tiktoken cache")
            return read_file(blobpath)

        load.read_file = local_only
        try:
            yield
        finally:
            load.read_file = read_file


@cache
def _query_aware_tokenizer() -> Tokenizer:
    try:
        import tiktoken
        from tiktoken import load
    except ImportError as exc:
        raise ValueError(
            "RECALL_QUERY_AWARE_EVIDENCE requires recall-rag[evidence-packing]"
        ) from exc
    try:
        with _tiktoken_cache_only(load):
            encoding = tiktoken.get_encoding(_QUERY_AWARE_ENCODING)
    except OSError as exc:
        raise ValueError(
            f"RECALL_QUERY_AWARE_EVIDENCE could not load the {_QUERY_AWARE_ENCODING} tokenizer "
            f"from the service's TIKTOKEN_CACHE_DIR, and the server never downloads it; prewarm "
            f"it there ({exc})"
        ) from exc
    return _TokenCounter(encoding.encode_ordinary)


def query_aware_evidence_enabled(source: Mapping[str, str]) -> bool:
    """Parse `RECALL_QUERY_AWARE_EVIDENCE`; unset, empty or blank means off, else on or off.

    The one parser: startup validation calls it too, so a value the server starts with can never
    be refused per request.
    """
    selected = (source.get("RECALL_QUERY_AWARE_EVIDENCE") or "").strip().casefold() or "off"
    if selected not in {"off", "on"}:
        raise ValueError("RECALL_QUERY_AWARE_EVIDENCE must be off or on")
    return selected == "on"
