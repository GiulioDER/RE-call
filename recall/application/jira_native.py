"""Rank authorized one-hop Jira destinations for the connector's pinned generation."""
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession import store_supersession_graph
from recall.trust_gate import evaluate
from recall.trust_policy import dependency_mode_from_env
from recall.types import Chunk, RetrievalResult, ScoredChunk, TrustedHit, TrustedResult, metadata_ordinal
from recall.application.jira_config import jira_exact_id_base, jira_exact_id_source_prefix, jira_issue_source

#: An issue key as Jira writes it. The patterns below derive from it. The exact ID route in
#: `recall.application.retrieval` matches keys in any case on purpose, since users type them in any case.
KEY = re.compile(r"[A-Z][A-Z0-9]+-[0-9]+")
#: An issue key written as Jira writes it, in a query. Such a query skips link expansion, as does
#: any query the exact ID route served, whatever the case of its key.
ISSUE_REFERENCE = re.compile(rf"(?<![\w/-]){KEY.pattern}(?![\w/-])")
TITLE_NOISE = re.compile(rf"https?://\S+|\b{KEY.pattern}\b", re.IGNORECASE)
MAX_EXPORT_BYTES = 1024 * 1024
MAX_LINKS_PER_KEY = 64
MAX_SEEDS = 8
MAX_CANDIDATES = 16
MAX_DESTINATIONS = 4
DOCUMENT_CHARS = 1000
TITLE_CHARS = 160
RERANK_MODEL = "rerank-3"
RERANK_TIMEOUT_SECONDS = 0.9


_CLIENTS: dict[str, Any] = {}
_CLIENTS_LOCK = threading.Lock()


def _voyage_client(api_key: str) -> Any:
    """One client per key, so its sessions keep their connections and its host follows the key.

    No connection retries: the call runs inside the request's admission slot, so 0.9 s must bound
    one attempt rather than three.
    """
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(api_key)
        if client is None:
            from recall.embeddings import _voyage_client_class

            client = _CLIENTS[api_key] = _voyage_client_class("Native Jira link ranking")(
                api_key=api_key, timeout=RERANK_TIMEOUT_SECONDS, connection_retries=0
            )
        return client


def rank_jira_documents(query: str, docs: list[str], api_key: str) -> tuple[list[int], int]:
    """Return the Voyage `rerank-3` order of `docs` and the tokens billed.

    Raises ValueError when Voyage is unavailable or its ranking is not a permutation of `docs`.
    """
    from recall._voyage_http import VoyageError

    try:
        result = _voyage_client(api_key).rerank(query, docs, model=RERANK_MODEL, truncation=False)
    except (VoyageError, IndexError) as error:
        raise ValueError("Voyage reranking unavailable") from error
    ranked = sorted(result.results, key=lambda item: (-item.relevance_score, item.index))
    order = [item.index for item in ranked]
    tokens = result.total_tokens
    if (sorted(order) != list(range(len(docs)))
            or any(type(index) is not int for index in order)
            or any(not math.isfinite(item.relevance_score) for item in ranked)
            or type(tokens) is not int or tokens <= 0):
        raise ValueError("Invalid Voyage ranking")
    return order, tokens


Export = tuple[str, str, dict[str, list[str]]]
_EXPORTS: dict[str, tuple[tuple[Any, ...], Export | None]] = {}
_EXPORTS_LOCK = threading.Lock()


def _verified_export(env: Mapping[str, str], tenant: str, generation: str) -> Export | None:
    """The verified links export, parsed again only when the file or the request's binding changes.

    Parsing and validating it costs 6.7 ms per request at 111 KB and 51 ms at the 1 MiB cap
    (recall-lab preregistration 2026-11-28-perf002), so each path keeps its last verdict, keyed on
    the file's identity and everything else the verdict depends on.
    """
    filename = env.get("RECALL_JIRA_NATIVE_LINKS_FILE", "").strip()
    if not filename:
        return None
    try:
        stat = Path(filename).stat()
    except OSError:
        return None
    key = (stat.st_ino, stat.st_mtime_ns, stat.st_size, tenant, generation,
           env.get("RECALL_JIRA_EXACT_ID_BASE_URL", ""), env.get("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX", ""))
    with _EXPORTS_LOCK:
        cached = _EXPORTS.get(filename)
    if cached is not None and cached[0] == key:
        return cached[1]
    verified = _read_export(env, filename, tenant, generation)
    with _EXPORTS_LOCK:
        _EXPORTS[filename] = (key, verified)
    return verified


def _read_export(env: Mapping[str, str], filename: str, tenant: str, generation: str) -> Export | None:
    try:
        with Path(filename).open("rb") as stream:
            raw = stream.read(MAX_EXPORT_BYTES + 1)
        if len(raw) > MAX_EXPORT_BYTES:
            return None
        export = json.loads(raw)
        if not isinstance(export, dict) or export.get("tenant_id") != tenant or export.get("generation_id") != generation:
            return None
        base = jira_exact_id_base(export.get("site", ""))
        configured_base = jira_exact_id_base(env.get("RECALL_JIRA_EXACT_ID_BASE_URL", ""))
        prefix = jira_exact_id_source_prefix(env.get("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX", ""))
        links = export.get("links")
        if not base or (configured_base and base != configured_base) or not isinstance(links, dict):
            return None
        if any(not KEY.fullmatch(key) or not isinstance(targets, list) or len(targets) > MAX_LINKS_PER_KEY
               or any(not isinstance(target, str) or not KEY.fullmatch(target) for target in targets)
               for key, targets in links.items()):
            return None
        return base, prefix, links
    # RecursionError: an export nested past the parser's depth limit, still under the byte cap.
    except (OSError, TypeError, ValueError, AttributeError, RecursionError):
        return None


def native_jira_related(
    store: Any, result: TrustedResult, security: SourceSecurityPolicy, access: AccessContext,
    env: Mapping[str, str],
) -> tuple[list[TrustedHit], int]:
    """Keep primary retrieval intact and rerank only within a separately authorized expansion.

    Returns the ranked destination hits and the Voyage tokens billed, or `([], 0)` when nothing
    qualifies or Voyage is unavailable. Document 0 sent to Voyage is the top linking seed: it gives
    the ranking the seed's context, is ranked with the destinations, and is dropped from the result.
    """
    api_key = env.get("VOYAGE_API_KEY", "")
    if (not api_key or not access.egress_allowed or result.abstained or not result.calibrated
            or result.staleness.stale or result.tenant_id != access.tenant
            or getattr(store, "tenant", None) != access.tenant or not result.generation_id):
        return [], 0
    verified = _verified_export(env, access.tenant, result.generation_id)
    read = getattr(store, "iter_scoped_chunks", None)
    hydrate = getattr(store, "chunk_by_id", None)
    if verified is None or not callable(read) or not callable(hydrate):
        return [], 0
    base, prefix, graph = verified
    primary = {hit.chunk.source for hit in result.hits}
    support: Counter[str] = Counter()
    parents: dict[str, Chunk] = {}
    seeds: set[str] = set()
    for hit in result.hits[:MAX_SEEDS]:
        seed = hit.chunk
        if hit.verdict != "ok" or seed.source in seeds or not security.allows_stored_chunk(seed, access):
            continue
        key = seed.source.rpartition("/")[2].removesuffix(".md")
        if not KEY.fullmatch(key) or seed.source != jira_issue_source(base, prefix, key):
            continue
        seeds.add(seed.source)
        for target in set(graph.get(key, [])) - {key}:
            source = jira_issue_source(base, prefix, target)
            if source not in primary:
                support[source] += 1
                parents.setdefault(source, seed)
    sources = sorted(support, key=lambda source: (-support[source], source))[:MAX_CANDIDATES]
    if not sources:
        return [], 0
    first: dict[str, Chunk] = {}
    wanted = set(sources)
    for chunk in read(security.scope_for(access), sources=sources, include_text=False):
        if chunk.source in wanted and security.allows_stored_chunk(chunk, access):
            prior = first.get(chunk.source)
            if prior is None or (metadata_ordinal(chunk.metadata) or 0, chunk.id) < (
                metadata_ordinal(prior.metadata) or 0, prior.id
            ):
                first[chunk.source] = chunk
    eligible = []
    for source in sources:
        if source not in first:
            continue
        chunk = hydrate(first[source].id)
        if chunk is not None and chunk.source == source and security.allows_stored_chunk(chunk, access):
            eligible.append(ScoredChunk(chunk, 0.0, score_kind="structural"))
        if len(eligible) == MAX_DESTINATIONS:
            break
    if not eligible:
        return [], 0

    instant = datetime.now(UTC)
    dependency_mode = dependency_mode_from_env(env)
    projection = None
    if dependency_mode == "enforce":
        reader = getattr(store, "dependency_projection", None)
        if not callable(reader):
            return [], 0
        projection = reader(as_of=instant, known_as_of=None)
        if projection is None:
            return [], 0
    trusted = evaluate(
        RetrievalResult(result.query, eligible, False, result.staleness),
        store_supersession_graph(store), None, instant, dependency_projection=projection,
        dependency_mode=dependency_mode, record_metrics=False,
    )
    targets = [hit for hit in trusted.hits if hit.verdict == "ok"]
    if not targets:
        return [], 0
    first_seed = parents[targets[0].chunk.source]
    docs = [first_seed.text[:DOCUMENT_CHARS]]
    for hit in targets:
        parent = parents[hit.chunk.source]
        title = " ".join(TITLE_NOISE.sub(" ", parent.text.partition("\n")[0]).split())[:TITLE_CHARS]
        text = hit.chunk.text[:DOCUMENT_CHARS]
        docs.append(text + "\nLinked from retrieved issue: " + title if title else text)
    try:
        order, tokens = rank_jira_documents(result.query, docs, api_key)
    except (ImportError, ValueError, TypeError, KeyError, AttributeError):
        return [], 0
    return [targets[i - 1] for i in order if i], tokens
