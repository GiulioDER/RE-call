"""Typed configuration and the single runtime bootstrap boundary.

The MCP process receives configuration as strings, but the rest of the server should receive one
validated, immutable snapshot.  Secret resolution is deliberately owned by ``bootstrap_settings``
and never happens while this module is imported.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol
from urllib.parse import unquote, urlsplit

from recall.answer_provider import DEFAULT_ANSWER_CALLS_PER_MIN
from recall.answerability import DEFAULT_CALLS_PER_MIN as DEFAULT_JUDGE_CALLS_PER_MIN
from recall.answerability import answerability_mode, resolve_answerability_judge
from recall.multimodal import MULTIMODAL_TENANT, MultimodalTenantConfig
from recall.ops.secrets import SecretValue, aws_region
from recall.ops.secret_mapping import (  # noqa: F401  # re-exported
    SECRET_DESTINATIONS,
    secret_mapping_from_env,
)
from recall._env import (  # noqa: F401  # re-exported
    _ATOMIC_RESCUE_MODES,
    atomic_rescue_mode,
    atomic_rescue_modes_by_tenant,
    parse_generation_dense_search,
    tenant_retrieval_environment,
)
from recall.constants import (
    DEFAULT_RATE_LIMIT_KEY_PREFIX,
    DEFAULT_READ_FALLBACK_BUDGET,
    DEFAULT_REDIS_MAX_CONNECTIONS,
    DEFAULT_REDIS_TIMEOUT_SECONDS,
)
from recall.paged_evidence import paged_evidence_mode
from recall.federation import FederationConfig
from recall.reasoning_expansion import DEFAULT_EXPANSION_CALLS_PER_MIN
from recall.trust_policy import TrustPolicy, dependency_mode_from_env
from recall.vision_rerank import DEFAULT_CALLS_PER_MIN as DEFAULT_VISION_RERANK_CALLS_PER_MIN
from recall.vision_rerank import vision_reranker_for


DEFAULT_DSN = "postgresql://recall:recall@localhost:5432/recall"
DEFAULT_TABLE = "chunks"
DEFAULT_TENANT = "default"
DEFAULT_POOL_SIZE = 8
DEFAULT_MAX_TENANTS = 1000
DEFAULT_READINESS_TENANT_PROBES = 3
MAX_READINESS_TENANT_PROBES = 10
DEFAULT_STATEMENT_TIMEOUT_MS = 15_000
DEFAULT_SOURCE_CONDITIONING_SHADOW_POLICY = "alpha008"

#: Transport to serve. `stdio` is a private pipe between one client and this process: there is no
#: network listener and no remote caller to authenticate, so auth is not required there. The HTTP
#: transports open a socket, and `build_auth` refuses to start them unless an authentication
#: mechanism is configured (a static token file, or an OIDC provider). Defined here, in a leaf
#: module, so the settings validator and `server_auth` read one list instead of two copies.
Transport = Literal["stdio", "sse", "streamable-http"]
TRANSPORTS: tuple[Transport, ...] = ("stdio", "sse", "streamable-http")
HTTP_TRANSPORTS = frozenset({"streamable-http", "sse"})

@dataclass(frozen=True)
class EnvironmentSpec:
    """One documented configuration key from the canonical schema."""

    name: str
    section: str
    description: str
    default: str = ""
    secret: bool = False


# The deployable MCP surface is kept here so generated documentation and runtime names have one
# owner. Library callers may still pass an environment mapping explicitly, but every setting
# consumed by the MCP process is listed here.
_FEDERATION_DEFAULTS = FederationConfig()

ENVIRONMENT_SCHEMA: tuple[EnvironmentSpec, ...] = (
    EnvironmentSpec("RECALL_ENV", "Core runtime", "deployment environment", "development"),
    EnvironmentSpec("RECALL_DEPLOYMENT", "Core runtime", "deployment identity"),
    EnvironmentSpec("RECALL_SERVING_DSN", "Core runtime", "serving database URL", secret=True),
    EnvironmentSpec("RECALL_MIGRATION_DSN", "Core runtime", "migration database URL", secret=True),
    EnvironmentSpec("RECALL_FACT_WRITE_DSN", "Core runtime", "isolated fact write database URL", secret=True),
    EnvironmentSpec("RECALL_DSN", "Core runtime", "legacy database URL alias", secret=True),
    EnvironmentSpec("RECALL_EMBEDDER", "Core runtime", "embedding backend", "fastembed"),
    EnvironmentSpec("RECALL_EMBED_PROFILE", "Core runtime", "registered embedding profile"),
    EnvironmentSpec("RECALL_MODEL_CACHE", "Core runtime", "local model cache"),
    EnvironmentSpec("RECALL_MODEL_SHA256", "Core runtime", "local model tree digest"),
    EnvironmentSpec("RECALL_QWEN_MODEL_PATH", "Core runtime", "Qwen model path"),
    EnvironmentSpec("RECALL_TABLE", "Core runtime", "legacy table name", DEFAULT_TABLE),
    EnvironmentSpec("RECALL_TENANT", "Core runtime", "stdio tenant", DEFAULT_TENANT),
    EnvironmentSpec("RECALL_TRUST_MODE", "Core runtime", "strict or development trust gate", "strict"),
    EnvironmentSpec("RECALL_INDEX_MODE", "Core runtime", "legacy or generation", "legacy"),
    EnvironmentSpec("RECALL_INDEX_ROOT", "Core runtime", "filesystem indexing root", "."),
    EnvironmentSpec(
        "RECALL_STATED_FACT_SOURCES", "Core runtime",
        "where memos state facts: comma or space separated prefixes (lite: stored names; PostgreSQL: URIs, absolute paths with symlinks resolved, or paths under RECALL_INDEX_ROOT); unset states from a lite store's refresh folders and nothing on PostgreSQL; none disables",
    ),
    EnvironmentSpec("RECALL_INDEX_BATCH_CHUNKS", "Core runtime", "embedding batch size", "64"),
    EnvironmentSpec("RECALL_FASTEMBED_BATCH", "Core runtime", "fastembed batch size"),
    EnvironmentSpec("RECALL_EMBED_THREADS", "Core runtime", "local embedder thread cap"),
    EnvironmentSpec("RECALL_VOYAGE_TIMEOUT_SECONDS", "Core runtime", "Voyage request timeout in seconds; positive and finite", "60"),
    EnvironmentSpec("RECALL_VOYAGE_PARALLEL_REQUESTS", "Core runtime", "Voyage requests in flight per embed call; integer 1 to 16", "1"),
    EnvironmentSpec("RECALL_EMBED_CACHE", "Core runtime", "embedding cache file, unset for the platform cache directory; empty, 0, off, no, false or none disables it"),
    EnvironmentSpec("RECALL_EMBED_CACHE_MAX_MB", "Core runtime", "embedding cache vector budget in MB, least recently used evicted past it; 0 is unbounded", "512"),
    EnvironmentSpec("RECALL_MAX_PRUNE_FRACTION", "Core runtime", "maximum source prune fraction", "0.5"),
    EnvironmentSpec("RECALL_INDEX_ALLOW_CONCURRENT", "Core runtime", "1, true, yes or on disables the single writer lock; any other value keeps it"),
    EnvironmentSpec("RECALL_DEPENDENCY_INVALIDATION", "Core runtime", "dependency invalidation mode", "off"),
    EnvironmentSpec(
        "RECALL_UNKNOWN_TERM_GATE", "Retrieval",
        "global vocabulary gate (Lite and PostgreSQL generations); 0, false, no or off disables; constrained scopes and unsupported stores report unavailable",
        "1",
    ),
    EnvironmentSpec("RECALL_INDEX_MAX_FILES", "Core runtime", "maximum files per indexing request", "2000"),
    EnvironmentSpec("RECALL_INDEX_MAX_BYTES", "Core runtime", "maximum bytes per indexing request", "20000000"),
    EnvironmentSpec("RECALL_EMBED_DIMENSIONS", "Core runtime", "hosted embedding dimensions"),
    EnvironmentSpec("RECALL_ACCEPT_RESEARCH_MODEL_LICENSE", "Core runtime", "accept research model license", "0"),
    EnvironmentSpec("RECALL_ACCEPT_REMOTE_MODEL_CODE", "Core runtime", "accept remote model code", "0"),
    EnvironmentSpec("RECALL_SOURCE_POLICY_FILE", "Core runtime", "source authorization policy file"),
    EnvironmentSpec("RECALL_EVAL_CLOCK", "Core runtime", "lite only: a file holding one ISO 8601 time with an offset, read as now on every call, for evaluations that replay simulated days"),
    EnvironmentSpec("RECALL_PRINCIPAL", "Core runtime", "local source authorization principal", "cli"),
    EnvironmentSpec("RECALL_CLEARANCE", "Core runtime", "local source authorization clearance", "internal"),
    EnvironmentSpec("RECALL_EGRESS_ALLOWED", "Core runtime", "allow local source egress", "0"),
    EnvironmentSpec("RECALL_FEDERATION_MODE", "Retrieval", "off, shadow, or active specialist federation", _FEDERATION_DEFAULTS.mode),
    EnvironmentSpec("RECALL_FEDERATION_MAX_LEGS", "Retrieval", "maximum federation legs", str(_FEDERATION_DEFAULTS.max_legs)),
    EnvironmentSpec("RECALL_FEDERATION_MAX_CONCURRENCY", "Retrieval", "maximum federation workers", str(_FEDERATION_DEFAULTS.max_concurrency)),
    EnvironmentSpec("RECALL_FEDERATION_CANDIDATE_K", "Retrieval", "default candidates for federation legs without an explicit limit", str(_FEDERATION_DEFAULTS.candidate_k)),
    EnvironmentSpec("RECALL_FEDERATION_RESULT_K", "Retrieval", "maximum merged federation results", str(_FEDERATION_DEFAULTS.result_k)),
    EnvironmentSpec("RECALL_FEDERATION_PRIMARY_PREFIX", "Retrieval", "protected primary result prefix", str(_FEDERATION_DEFAULTS.primary_prefix)),
    EnvironmentSpec("RECALL_FEDERATION_RESCUE_SLOTS", "Retrieval", "maximum specialist rescue results", str(_FEDERATION_DEFAULTS.rescue_slots)),
    EnvironmentSpec("RECALL_FEDERATION_RRF_K", "Retrieval", "rank damping constant", str(_FEDERATION_DEFAULTS.rrf_k)),
    EnvironmentSpec("RECALL_FEDERATION_INVALID_LEG", "Retrieval", "omit or fail closed on an invalid leg", _FEDERATION_DEFAULTS.invalid_leg_policy),
    EnvironmentSpec("RECALL_MULTIMODAL_ENABLED", "Multimodal", "enable the isolated multimodal tenant", "0"),
    EnvironmentSpec("RECALL_MULTIMODAL_TENANT", "Multimodal", "fixed multimodal tenant", "re-call-multimodal"),
    EnvironmentSpec("RECALL_MULTIMODAL_EMBED_PROFILE", "Multimodal", "fixed multimodal embedding profile", "voyage-multimodal-3.5-v2"),
    EnvironmentSpec("RECALL_MULTIMODAL_OBJECT_ROOT", "Multimodal", "controlled original media object root"),
    EnvironmentSpec("RECALL_VISION_RERANK", "Multimodal", "OpenRouter vision model that reorders trusted image hits. Sends query text and eligible candidate images to OpenRouter. Requires OPENROUTER_API_KEY and RECALL_MULTIMODAL_OBJECT_ROOT set to a local file:// URI."),
    EnvironmentSpec("RECALL_VISION_RERANK_ORDERS", "Multimodal", "candidate orders per vision re-rank, 1 or 3", "1"),
    EnvironmentSpec("RECALL_VISION_RERANK_MAX_CALLS_PER_MIN", "Multimodal", "vision re-rank call budget", f"{DEFAULT_VISION_RERANK_CALLS_PER_MIN:g}"),
    EnvironmentSpec("RECALL_TRANSPORT", "MCP", "stdio, sse, or streamable-http", "stdio"),
    EnvironmentSpec("RECALL_HOST", "MCP", "HTTP bind host", "127.0.0.1"),
    EnvironmentSpec("RECALL_PORT", "MCP", "HTTP bind port", "8000"),
    EnvironmentSpec("RECALL_MCP_STATELESS", "MCP", "stateless HTTP sessions; boolean", "1"),
    EnvironmentSpec("RECALL_MCP_TOOLS", "MCP", "comma or space separated tool names or presets"),
    EnvironmentSpec("RECALL_ALLOWED_HOSTS", "MCP", "extra Host values (host[:port], comma separated) the HTTP transport accepts besides RECALL_AUTH_RESOURCE_URL's"),
    EnvironmentSpec("RECALL_LOG_LEVEL", "MCP", "log level", "INFO"),
    EnvironmentSpec("RECALL_LOG_FORMAT", "MCP", "text or json log format", "text"),
    EnvironmentSpec("RECALL_AUTH_MODE", "Authentication", "static or oidc"),
    EnvironmentSpec("RECALL_AUTH_TOKENS_FILE", "Authentication", "development token file"),
    EnvironmentSpec("RECALL_AUTH_ISSUER_URL", "Authentication", "protected resource issuer URL"),
    EnvironmentSpec("RECALL_AUTH_RESOURCE_URL", "Authentication", "protected resource URL"),
    EnvironmentSpec("RECALL_OIDC_ISSUER", "Authentication", "OIDC issuer URL"),
    EnvironmentSpec("RECALL_OIDC_AUDIENCE", "Authentication", "OIDC audience"),
    EnvironmentSpec("RECALL_OIDC_TENANTS", "Authentication", "OIDC tenant allowlist"),
    EnvironmentSpec("RECALL_OIDC_ALGORITHMS", "Authentication", "OIDC algorithm allowlist"),
    EnvironmentSpec("RECALL_OIDC_SUBJECT_TENANTS", "Authentication", "OIDC subject bindings"),
    EnvironmentSpec("RECALL_OIDC_SUBJECT_CLEARANCE", "Authentication", "OIDC subject source-policy clearance"),
    EnvironmentSpec("RECALL_OIDC_TRUST_TENANT_CLAIM", "Authentication", "trust IdP tenant claim"),
    EnvironmentSpec("RECALL_OIDC_JWKS_REFRESH_SECONDS", "Authentication", "OIDC JWKS refresh interval", "900"),
    EnvironmentSpec(
        "RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS",
        "Authentication",
        "OIDC maximum token lifetime in seconds; unset applies no cap",
    ),
    EnvironmentSpec("RECALL_POOL_SIZE", "Resources", "database pool size", str(DEFAULT_POOL_SIZE)),
    EnvironmentSpec("RECALL_CONNECTION_BUDGET", "Resources", "database connection budget"),
    EnvironmentSpec("RECALL_MAX_TENANTS", "Resources", "maximum provisioned tenants", str(DEFAULT_MAX_TENANTS)),
    EnvironmentSpec("RECALL_READINESS_TENANT_PROBES", "Resources", "startup tenant probes", str(DEFAULT_READINESS_TENANT_PROBES)),
    EnvironmentSpec("RECALL_STATEMENT_TIMEOUT_MS", "Resources", "database statement timeout", str(DEFAULT_STATEMENT_TIMEOUT_MS)),
    EnvironmentSpec("RECALL_RATE_LIMIT_BACKEND", "Rate limits", "local, redis, or off", "local"),
    EnvironmentSpec("RECALL_REDIS_URL", "Rate limits", "Redis URL", secret=True),
    EnvironmentSpec("RECALL_REDIS_TIMEOUT_SECONDS", "Rate limits", "Redis operation timeout", str(DEFAULT_REDIS_TIMEOUT_SECONDS)),
    EnvironmentSpec("RECALL_REDIS_MAX_CONNECTIONS", "Rate limits", "Redis connection cap", str(DEFAULT_REDIS_MAX_CONNECTIONS)),
    EnvironmentSpec("RECALL_RATE_LIMIT_KEY_PREFIX", "Rate limits", "Redis key prefix", DEFAULT_RATE_LIMIT_KEY_PREFIX),
    EnvironmentSpec("RECALL_RATE_READ_FALLBACK_BUDGET", "Rate limits", "read fallback budget", f"{DEFAULT_READ_FALLBACK_BUDGET:g}"),
    EnvironmentSpec("RECALL_RATE_READ_PER_MIN", "Rate limits", "read calls per minute", "120"),
    EnvironmentSpec("RECALL_RATE_WRITE_PER_MIN", "Rate limits", "write calls per minute", "20"),
    EnvironmentSpec("RECALL_RATE_FORGET_PER_MIN", "Rate limits", "forget calls per minute", "10"),
    EnvironmentSpec("RECALL_RATE_ADMIN_PER_MIN", "Rate limits", "admin calls per minute", "10"),
    EnvironmentSpec("RECALL_RATE_AUTH_FAILURES_PER_MIN", "Rate limits", "authentication failures per minute", "60"),
    EnvironmentSpec("RECALL_INDEX_BYTES_PER_HOUR", "Rate limits", "indexed bytes per hour", "209715200"),
    EnvironmentSpec("RECALL_AWS_REGION", "AWS", "AWS Secrets Manager region"),
    EnvironmentSpec("RECALL_AWS_SECRET_MAPPING", "AWS", "JSON map of approved secret destinations"),
    EnvironmentSpec("RECALL_SECRET_VERSION_SECRETS", "AWS", "JSON map of task tag secret ARNs"),
    EnvironmentSpec("OPENROUTER_API_KEY", "Provider credentials", "OpenRouter API key", secret=True),
    EnvironmentSpec("VOYAGE_API_KEY", "Provider credentials", "Voyage API key", secret=True),
    EnvironmentSpec("OPENAI_API_KEY", "Provider credentials", "OpenAI API key", secret=True),
    EnvironmentSpec("RECALL_REASONING_EXPANSION", "Reasoning", "enable reasoning expansion", "0"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_MODEL", "Reasoning", "reasoning expansion model"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_BASE_URL", "Reasoning", "reasoning expansion base URL"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_API_KEY", "Reasoning", "reasoning expansion API key", secret=True),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_TIMEOUT", "Reasoning", "reasoning expansion timeout", "30"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_EFFORT", "Reasoning", "reasoning expansion effort", "minimal"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_REVISION", "Reasoning", "reasoning expansion revision", "unpinned"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_COST_PER_1K_TOKENS", "Reasoning", "reasoning cost metadata"),
    EnvironmentSpec("RECALL_REASONING_EXPANSION_MAX_CALLS_PER_MIN", "Reasoning", "expansion call budget", f"{DEFAULT_EXPANSION_CALLS_PER_MIN:g}"),
    EnvironmentSpec("RECALL_REASONING_BASE_URL", "Reasoning", "legacy reasoning base URL"),
    EnvironmentSpec("RECALL_REASONING_API_KEY", "Reasoning", "legacy reasoning API key", secret=True),
    EnvironmentSpec("RECALL_REASONING_TIMEOUT", "Reasoning", "legacy reasoning timeout", "30"),
    EnvironmentSpec("RECALL_TRANSLATION_ENABLED", "Translation", "enable translation", "0"),
    EnvironmentSpec("RECALL_TRANSLATION_ENDPOINT", "Translation", "translation endpoint"),
    EnvironmentSpec("RECALL_TRANSLATION_TIMEOUT_SECONDS", "Translation", "translation timeout", "5"),
    EnvironmentSpec("RECALL_TRANSLATION_MAX_BATCH", "Translation", "translation batch size", "32"),
    EnvironmentSpec("RECALL_TRANSLATION_MAX_TEXT_CHARS", "Translation", "translation text limit", "20000"),
    EnvironmentSpec("RECALL_TRANSLATION_MAX_RESPONSE_BYTES", "Translation", "translation response limit", "2000000"),
    EnvironmentSpec("RECALL_TRANSLATION_ALLOW_HTTP", "Translation", "allow non HTTPS translation endpoint", "0"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_ENABLED", "Answer provider", "enable answer provider", "0"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_PROVIDER", "Answer provider", "answer provider", "ollama"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_MODEL", "Answer provider", "answer model"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_API_KEY", "Answer provider", "answer provider API key", secret=True),
    EnvironmentSpec("RECALL_REASONING_ANSWER_BASE_URL", "Answer provider", "answer provider base URL"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_TIMEOUT", "Answer provider", "answer provider timeout", "60"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_MAX_TOKENS", "Answer provider", "answer provider token cap", "512"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_CONTEXT_TOKENS", "Answer provider", "answer provider context token cap", "4096"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_REASONING_EFFORT", "Answer provider", "OpenRouter reasoning effort", "none"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_THINKING", "Answer provider", "answer provider thinking mode", "0"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_REVISION", "Answer provider", "answer provider revision", "unpinned"),
    EnvironmentSpec("RECALL_ANSWERABILITY_JUDGE", "Answerability judge", "send cited passages to OpenRouter for a judge's query_support verdict; needs OPENROUTER_API_KEY", "0"),
    EnvironmentSpec("RECALL_ANSWERABILITY_JUDGE_MAX_CALLS_PER_MIN", "Answerability judge", "judge call budget", f"{DEFAULT_JUDGE_CALLS_PER_MIN:g}"),
    EnvironmentSpec("RECALL_REASONING_PROOF_ENABLED", "Proof provider", "enable evidence proof mode", "0"),
    EnvironmentSpec("RECALL_REASONING_PROOF_PROVIDER", "Proof provider", "proof provider; only openrouter", "openrouter"),
    EnvironmentSpec("RECALL_REASONING_PROOF_MODEL", "Proof provider", "proof model; required when enabled"),
    EnvironmentSpec("RECALL_REASONING_PROOF_REVISION", "Proof provider", "pinned proof deployment revision; required when enabled"),
    EnvironmentSpec("RECALL_REASONING_PROOF_API_KEY", "Proof provider", "proof provider API key; OPENROUTER_API_KEY when empty", secret=True),
    EnvironmentSpec("RECALL_REASONING_PROOF_BASE_URL", "Proof provider", "proof provider base URL", "https://openrouter.ai/api/v1"),
    EnvironmentSpec("RECALL_REASONING_PROOF_TIMEOUT", "Proof provider", "proof provider timeout", "60"),
    EnvironmentSpec("RECALL_REASONING_PROOF_MAX_TOKENS", "Proof provider", "proof provider token cap", "1024"),
    EnvironmentSpec("RECALL_REASONING_PROOF_CONTEXT_TOKENS", "Proof provider", "proof provider context token cap", "4096"),
    EnvironmentSpec("RECALL_REASONING_PROOF_REASONING_EFFORT", "Proof provider", "OpenRouter reasoning effort", "none"),
    EnvironmentSpec("RECALL_REASONING_PROOF_COST_PER_1K_TOKENS", "Proof provider", "proof cost per thousand tokens"),
    EnvironmentSpec("RECALL_ROUTING_MODE", "Retrieval", "shadow or active routing", "shadow"),
    EnvironmentSpec(
        "RECALL_RETRIEVAL_PLANS_JSON",
        "Retrieval",
        "versioned request aware tenant route plans",
    ),
    EnvironmentSpec("RECALL_RETRIEVAL_PROFILE", "Retrieval", "legacy, fast, quality, or code"),
    EnvironmentSpec("RECALL_SEARCH_CONCURRENCY", "Retrieval", "retrieval concurrency"),
    EnvironmentSpec("RECALL_SEARCH_QUEUE", "Retrieval", "retrieval queue capacity"),
    EnvironmentSpec("RECALL_RERANK", "Retrieval", "enable legacy reranking"),
    EnvironmentSpec("RECALL_RERANK_MODEL", "Retrieval", "reranker model"),
    EnvironmentSpec("RECALL_RERANK_REVISION", "Retrieval", "reranker revision"),
    EnvironmentSpec("RECALL_RERANK_BATCH_SIZE", "Retrieval", "reranker batch size", "4"),
    EnvironmentSpec("RECALL_RERANK_THREADS", "Retrieval", "reranker threads", "1"),
    EnvironmentSpec("RECALL_RERANK_PATH", "Retrieval", "local reranker path"),
    EnvironmentSpec("RECALL_RERANK_SHA256", "Retrieval", "local reranker digest"),
    EnvironmentSpec("RECALL_HNSW_EF_SEARCH_MULTIPLIER", "Retrieval", "HNSW candidate widening"),
    EnvironmentSpec("RECALL_HNSW_EF_SEARCH_FILTERED", "Retrieval", "filtered HNSW search width"),
    EnvironmentSpec("RECALL_HNSW_ITERATIVE_SCAN_FILTERED", "Retrieval", "filtered HNSW iterative scan"),
    EnvironmentSpec(
        "RECALL_GENERATION_DENSE_SEARCH",
        "Retrieval",
        "generation dense search, exact or hnsw",
        parse_generation_dense_search(None),
    ),
    EnvironmentSpec("RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN", "Retrieval", "opt in calibrated graph tail replacement: off, on (0.05), or 0.05, 0.10, 0.15, 0.20", "off"),
    EnvironmentSpec("RECALL_GRAPH_PRECISION_VARIANT", "Retrieval", "graph precision evaluation variant; an unknown value refuses startup", "combined"),
    EnvironmentSpec("RECALL_GRAPH_RELATION_CONTROL", "Retrieval", "graph evaluation control: none, shuffled or removed", "none"),
    EnvironmentSpec("RECALL_GRAPH_RELATION_CONTROL_SEED", "Retrieval", "integer seed of the shuffled relation control", "20260825"),
    EnvironmentSpec("RECALL_GRAPH_HUB_DEGREE_THRESHOLD", "Retrieval", "graph hub degree threshold: 16, 32 or 64", "32"),
    EnvironmentSpec("RECALL_GRAPH_COSINE_MARGIN", "Retrieval", "legacy graph cosine margin: 0.05, 0.10, 0.15 or 0.20", "0.10"),
    EnvironmentSpec("RECALL_SOURCE_CONDITIONING_MODE", "Retrieval", "off or sampled shadow source conditioning", "off"),
    EnvironmentSpec("RECALL_SOURCE_CONDITIONING_ARTIFACT", "Retrieval", "versioned source conditioning model artifact"),
    EnvironmentSpec("RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE", "Retrieval", "deterministic shadow sampling fraction", "0"),
    EnvironmentSpec(
        "RECALL_SOURCE_CONDITIONING_SHADOW_POLICY",
        "Retrieval",
        "alpha008 or guarded spare slot shadow policy",
        DEFAULT_SOURCE_CONDITIONING_SHADOW_POLICY,
    ),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_MODE", "Retrieval", "off, sampled shadow, or active atomic rescue", "off"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", "Retrieval", "per-tenant atomic rescue mode, tenant:mode comma separated; overrides RECALL_ATOMIC_RESCUE_MODE for that tenant"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_WHEN_MISSING", "Retrieval", "refuse, or skip to answer without an active rescue whose artifact is missing, mismatched or damaged (the server then builds it)", "refuse"),
    EnvironmentSpec("RECALL_TEXTUAL_EVIDENCE_PACKING", "Retrieval", "off, original or voyage for one approved tenant", "off"),
    EnvironmentSpec("RECALL_TEXTUAL_EVIDENCE_TENANT", "Retrieval", "exact tenant approved for compact evidence"),
    EnvironmentSpec("RECALL_SEARCH_EVIDENCE", "Retrieval", "on, or off (also 0, false or no) to drop recall_search's evidence and historical fields and their citation advice", "on"),
    EnvironmentSpec("RECALL_PAGED_EVIDENCE", "Retrieval", "off, or on to return the profile's paged evidence depth for PDF and PPTX results when k is unset", "off"),
    EnvironmentSpec("RECALL_QUERY_AWARE_EVIDENCE", "Retrieval", "off, or on to enable budgeted query-aware MCP evidence packing", "off"),
    EnvironmentSpec("RECALL_REPAIR_RULES", "Retrieval", "off or shadow repair rule selection", "off"),
    EnvironmentSpec("RECALL_REPAIR_RULES_TENANT", "Retrieval", "exact tenant for repair rule shadow selection"),
    EnvironmentSpec("RECALL_JIRA_EXACT_ID_BASE_URL", "Retrieval", "Canonical HTTPS base of the Jira connector for opt-in exact issue routing"),
    EnvironmentSpec("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX", "Retrieval", "Optional file or S3 URI prefix for Jira issue exports named KEY.md"),
    EnvironmentSpec("RECALL_JIRA_LINK_FOLLOW", "Retrieval", "Enable Voyage ranked native Jira related evidence for this connector", "off"),
    EnvironmentSpec("RECALL_JIRA_NATIVE_LINKS_FILE", "Retrieval", "Generation-bound native Jira issue link export, required when link following is on"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_ARTIFACT", "Retrieval", "generation bound atomic rescue artifact manifest"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", "Retrieval", "active generation atomic rescue artifact registry"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_PLACEMENT", "Retrieval", "dense rank six before fusion, or fused rank six after it", "dense"),
    EnvironmentSpec("RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE", "Retrieval", "deterministic atomic rescue shadow sampling fraction", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_PIN", "Retrieval", "allow pinned benchmark generation", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_RETRIEVAL_LEG_AUDIT", "Retrieval", "with the benchmark pin, expose per leg retrieval candidates", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_DOCUMENT_EXPANSION_AUDIT", "Retrieval", "with the benchmark pin, run document expansion arms", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_SOURCE_ADMISSION_AUDIT", "Retrieval", "with the benchmark pin, expose the full trust pool", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_SOURCE_CONDITIONING_REUSE_AUDIT", "Retrieval", "with the benchmark pin, compare reused and repeated source conditioning traces", "0"),
    EnvironmentSpec("RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED", "Retrieval", "with the benchmark pin, expected atomic rescue selections file the shadow is checked against"),
    EnvironmentSpec("RECALL_PINNED_GENERATION_ID", "Retrieval", "pinned benchmark generation"),
    EnvironmentSpec("RECALL_ENTERPRISE_CONTROL_PLANE", "Enterprise", "enable enterprise routing", "0"),
    EnvironmentSpec("RECALL_ALLOW_INSECURE_DSN", "Security", "allow insecure database DSN", "0"),
    EnvironmentSpec("RECALL_SERVING_ENV", "Security", "serving environment identity"),
    EnvironmentSpec("RECALL_SCHEMA_LOCK_TIMEOUT_MS", "Operations", "schema lock timeout", "5000"),
    EnvironmentSpec("RECALL_DECISION_LEDGER", "Operations", "decision ledger audit", "0"),
    EnvironmentSpec("RECALL_QUERY_REVIEW_TENANTS", "Operations", "comma-separated tenant opt-in for redacted query review", ""),
    EnvironmentSpec("RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS", "Answer provider", "answer cost metadata"),
    EnvironmentSpec("RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN", "Answer provider", "answer call budget", f"{DEFAULT_ANSWER_CALLS_PER_MIN:g}"),
    EnvironmentSpec("RECALL_SHADOW_MODEL_CACHE", "Retrieval", "shadow model cache"),
    EnvironmentSpec("RECALL_SHADOW_MODEL_SHA256", "Retrieval", "shadow model digest"),
    EnvironmentSpec("RECALL_SHADOW_QWEN_MODEL_PATH", "Retrieval", "shadow Qwen model path"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_MODE", "Compiled graph", "off, shadow (report what the LLM-compiled graph would promote) or active (promote at most two linked chunks into ranks 9 and 10, and admit LLM mentions in reasoning-query graph expansion)", "off"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_MODE_BY_TENANT", "Compiled graph", "per-tenant compiled graph mode, tenant:mode comma separated; overrides RECALL_COMPILED_GRAPH_MODE for that tenant"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_ARTIFACT_ROOT", "Compiled graph", "absolute folder holding compiled graph artifacts and the compile cache; nothing is built without it"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_API_KEY", "Compiled graph", "API key of the provider that compiles sources into graph records; required for a compile", secret=True),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_MODEL", "Compiled graph", "model that compiles sources, for example openai/gpt-6-luna-pro; required, there is no default"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_BASE_URL", "Compiled graph", "OpenAI-compatible base URL of the compile provider", "https://openrouter.ai/api/v1"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_TIMEOUT", "Compiled graph", "seconds one compile request may take", "60"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_MAX_USD", "Compiled graph", "USD cap of one compile build; required, a call whose worst case does not fit is not sent"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_COST_PER_1K_INPUT", "Compiled graph", "USD per 1,000 input tokens of the compile model; required"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_COST_PER_1K_OUTPUT", "Compiled graph", "USD per 1,000 output tokens of the compile model; required"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_RESERVE_EXTRA_INPUT_TOKENS", "Compiled graph", "input tokens the compile model bills per call beyond the request itself, added to each reservation", "0"),
    EnvironmentSpec("RECALL_COMPILED_GRAPH_RESERVE_OUTPUT_TOKENS", "Compiled graph", "output tokens reserved per call; at least the request's max_tokens (2400), higher for a model that bills reasoning past it", "2400"),
)


def _int(source: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    raw = str(source.get(name, default))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name}={value} is out of range; expected {bound}")
    return value


def _bool(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = str(source.get(name, "1" if default else "0")).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean; expected true or false")


def _number(source: Mapping[str, str], name: str, default: float, *, minimum: float) -> float:
    raw = str(source.get(name, default)).strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}={value} is out of range; expected a finite number >= {minimum}")
    return value


def _number_or_off(source: Mapping[str, str], name: str, default: float) -> None:
    raw = str(source.get(name, default)).strip().lower()
    if not raw or raw in {"off", "none", "disabled"}:
        return
    _number({name: raw}, name, default, minimum=0.0)


def source_conditioning_shadow_policy(source: Mapping[str, str]) -> str:
    """`RECALL_SOURCE_CONDITIONING_SHADOW_POLICY` stripped and lower cased; unset means alpha008."""
    name = "RECALL_SOURCE_CONDITIONING_SHADOW_POLICY"
    return source.get(name, DEFAULT_SOURCE_CONDITIONING_SHADOW_POLICY).strip().lower()


def unserved_atomic_rescue_tenants(values: Mapping[str, str], served: Iterable[str]) -> list[str]:
    """The tenants `RECALL_ATOMIC_RESCUE_MODE_BY_TENANT` names that `served` does not, sorted.

    The override is an exact, case-sensitive match on the store's tenant, so a misspelt key
    leaves its tenant on the process mode with nothing else to say so.
    """
    return sorted(set(atomic_rescue_modes_by_tenant(values)) - set(served))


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


def query_aware_evidence_enabled(source: Mapping[str, str]) -> bool:
    """Parse `RECALL_QUERY_AWARE_EVIDENCE`; unset, empty or blank means off, else on or off.

    The one parser: startup validation calls it too, so a value the server starts with can never
    be refused per request.
    """
    selected = (source.get("RECALL_QUERY_AWARE_EVIDENCE") or "").strip().casefold() or "off"
    if selected not in {"off", "on"}:
        raise ValueError("RECALL_QUERY_AWARE_EVIDENCE must be off or on")
    return selected == "on"


def _validate_feature_options(source: Mapping[str, str]) -> None:
    """Route plans, federation, providers and feature switches, as a request parses them."""
    from recall.query_class import configured_routing_mode
    from recall.retrieval_plan import RetrievalPlanResolver
    from recall.source_conditioning import (
        SOURCE_CONDITIONING_SHADOW_POLICIES,
        source_conditioning_mode,
    )

    # Parse route plans at startup. A malformed plan must not survive until a request happens to
    # select it, because that would make configuration validity depend on traffic shape.
    RetrievalPlanResolver.from_env(source)
    FederationConfig.from_env(source)
    dependency_mode_from_env(source)
    resolve_answerability_judge(source)
    answerability_mode(source)
    vision_reranker_for(MULTIMODAL_TENANT, source, None)
    from recall_mcp.textual_evidence import evidence_encoding, textual_packing_config

    if textual_packing_config(source)[0] != "off":
        evidence_encoding()
    for name in (
        "RECALL_TRANSLATION_ENABLED",
        "RECALL_TRANSLATION_ALLOW_HTTP",
        "RECALL_REASONING_ANSWER_ENABLED",
        "RECALL_ENTERPRISE_CONTROL_PLANE",
        "RECALL_BENCHMARK_PIN",
        "RECALL_BENCHMARK_RETRIEVAL_LEG_AUDIT",
        "RECALL_BENCHMARK_DOCUMENT_EXPANSION_AUDIT",
        "RECALL_BENCHMARK_SOURCE_ADMISSION_AUDIT",
        "RECALL_BENCHMARK_SOURCE_CONDITIONING_REUSE_AUDIT",
        "RECALL_MULTIMODAL_ENABLED",
    ):
        _bool(source, name, False)
    if source.get("RECALL_RATE_LIMIT_BACKEND", "local").strip().lower() not in {
        "local",
        "memory",
        "in-memory",
        "redis",
        "off",
        "none",
    }:
        raise ValueError("RECALL_RATE_LIMIT_BACKEND must be local, redis, or off")
    configured_routing_mode(source)
    if source.get("RECALL_INDEX_MODE", "").strip().lower() not in {"", "legacy", "generation"}:
        raise ValueError("RECALL_INDEX_MODE must be legacy or generation")
    source_conditioning_mode(source)
    if source_conditioning_shadow_policy(source) not in SOURCE_CONDITIONING_SHADOW_POLICIES:
        raise ValueError(
            "RECALL_SOURCE_CONDITIONING_SHADOW_POLICY must be "
            + " or ".join(sorted(SOURCE_CONDITIONING_SHADOW_POLICIES))
        )
    # The request path's own parser, so startup admits exactly what a request accepts.
    paged_evidence_mode(source.get("RECALL_PAGED_EVIDENCE"))
    query_aware_evidence_enabled(source)


def _validate_source_link_options(source: Mapping[str, str]) -> None:
    """Repair rules, Jira exact ids and links, graph precision and the dense search path."""
    from recall_mcp.repair_rules import repair_rule_shadow_tenant

    repair_rule_shadow_tenant(source)
    jira_base = jira_exact_id_base(source.get("RECALL_JIRA_EXACT_ID_BASE_URL", ""))
    jira_prefix = jira_exact_id_source_prefix(source.get("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX", ""))
    if jira_prefix and not jira_base:
        raise ValueError("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX needs RECALL_JIRA_EXACT_ID_BASE_URL")
    if jira_link_follow_enabled(source.get("RECALL_JIRA_LINK_FOLLOW")) and not source.get(
        "RECALL_JIRA_NATIVE_LINKS_FILE", ""
    ).strip():
        raise ValueError("RECALL_JIRA_LINK_FOLLOW=on requires RECALL_JIRA_NATIVE_LINKS_FILE")
    from recall_mcp.semantic_graph_cache import validate_graph_precision_environment

    validate_graph_precision_environment(source)
    # Likewise for the generation store's dense path: a bad value used to pass startup and then
    # fail every search, which federation's default `omit` records only as a failed leg.
    parse_generation_dense_search(source.get("RECALL_GENERATION_DENSE_SEARCH"))


def _validate_atomic_rescue_options(source: Mapping[str, str]) -> None:
    """Atomic rescue, the compiled graph and the shadow sample rates."""
    from recall.atomic_rescue import atomic_rescue_when_missing

    atomic_mode = atomic_rescue_mode(source)
    if atomic_mode not in _ATOMIC_RESCUE_MODES:
        raise ValueError("RECALL_ATOMIC_RESCUE_MODE must be off, shadow, or active")
    tenant_modes = atomic_rescue_modes_by_tenant(source)
    from recall.compiled_graph.service import artifact_root, compiled_graph_mode

    # The request path's own parsers over the whole per-tenant map and the root, so a bad value
    # stops startup instead of failing every search.
    compiled_graph_mode(source, None)
    artifact_root(source)
    if "active" in {atomic_mode, *tenant_modes.values()} and not source.get(
        "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", ""
    ).strip():
        raise ValueError(
            "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is required when RECALL_ATOMIC_RESCUE_MODE or an "
            "entry of RECALL_ATOMIC_RESCUE_MODE_BY_TENANT is active"
        )
    if source.get("RECALL_ATOMIC_RESCUE_PLACEMENT", "dense").strip().lower() not in {
        "dense",
        "fused",
    }:
        raise ValueError("RECALL_ATOMIC_RESCUE_PLACEMENT must be dense or fused")
    atomic_rescue_when_missing(source)
    source_conditioning_sample_rate = _number(
        source,
        "RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE",
        0.0,
        minimum=0.0,
    )
    if source_conditioning_sample_rate > 1.0:
        raise ValueError(
            "RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE is out of range; "
            "expected a finite number between 0 and 1"
        )
    atomic_rescue_sample_rate = _number(
        source,
        "RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE",
        0.0,
        minimum=0.0,
    )
    if atomic_rescue_sample_rate > 1.0:
        raise ValueError(
            "RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE is out of range; "
            "expected a finite number between 0 and 1"
        )


def _validate_numeric_limits(source: Mapping[str, str]) -> None:
    """Index, translation, Redis, rerank and rate limit numbers."""
    for name, default_int in (
        ("RECALL_INDEX_MAX_FILES", 2000),
        ("RECALL_INDEX_MAX_BYTES", 20_000_000),
        ("RECALL_TRANSLATION_MAX_BATCH", 32),
        ("RECALL_TRANSLATION_MAX_TEXT_CHARS", 20_000),
        ("RECALL_TRANSLATION_MAX_RESPONSE_BYTES", 2_000_000),
        ("RECALL_REDIS_MAX_CONNECTIONS", DEFAULT_REDIS_MAX_CONNECTIONS),
        ("RECALL_RERANK_BATCH_SIZE", 4),
        ("RECALL_RERANK_THREADS", 1),
    ):
        _int(source, name, default_int, minimum=1)
    for name, default_float in (
        ("RECALL_REDIS_TIMEOUT_SECONDS", DEFAULT_REDIS_TIMEOUT_SECONDS),
        ("RECALL_RATE_READ_FALLBACK_BUDGET", DEFAULT_READ_FALLBACK_BUDGET),
        ("RECALL_REASONING_ANSWER_TIMEOUT", 60.0),
    ):
        _number(source, name, default_float, minimum=0.0)
    for name, off_default in (
        ("RECALL_RATE_READ_PER_MIN", 120.0),
        ("RECALL_RATE_WRITE_PER_MIN", 20.0),
        ("RECALL_RATE_FORGET_PER_MIN", 10.0),
        ("RECALL_RATE_ADMIN_PER_MIN", 10.0),
        ("RECALL_RATE_AUTH_FAILURES_PER_MIN", 60.0),
        ("RECALL_INDEX_BYTES_PER_HOUR", 209_715_200.0),
    ):
        _number_or_off(source, name, off_default)


def _validate_runtime_options(source: Mapping[str, str]) -> None:
    """Validate scalar MCP options before any stores, providers, or listeners are created."""
    _validate_feature_options(source)
    _validate_source_link_options(source)
    _validate_atomic_rescue_options(source)
    _validate_numeric_limits(source)


_RUNTIME_SETTINGS: ContextVar["Settings | None"] = ContextVar(
    "recall_runtime_settings", default=None
)


class _SecretResolver(Protocol):
    def resolve_env(self, mapping: Mapping[str, str]) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class Settings:
    """The immutable, validated configuration snapshot used by one server instance."""

    env: Mapping[str, str] = field(repr=False, compare=False)
    transport: str
    host: str
    port: int
    serving_dsn: str
    embedder: str
    table: str
    tenant: str
    pool_size: int
    connection_budget: int
    max_tenants: int
    readiness_tenant_probes: int
    statement_timeout_ms: int
    mcp_stateless: bool
    enterprise_control_plane: bool
    trust_policy: TrustPolicy
    aws_region: str | None
    secret_mapping: Mapping[str, str] = field(repr=False, compare=False)
    secret_versions: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    multimodal: MultimodalTenantConfig = field(default_factory=MultimodalTenantConfig)
    federation: FederationConfig = field(default_factory=FederationConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        object.__setattr__(self, "secret_mapping", MappingProxyType(dict(self.secret_mapping)))
        object.__setattr__(self, "secret_versions", MappingProxyType(dict(self.secret_versions)))

    @property
    def values(self) -> Mapping[str, str]:
        """Compatibility name for consumers that call the snapshot a values mapping."""
        return self.env

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        secret_versions: Mapping[str, str] | None = None,
    ) -> "Settings":
        source = dict(os.environ if env is None else env)
        transport = source.get("RECALL_TRANSPORT", "stdio")
        if transport not in TRANSPORTS:
            raise ValueError(
                f"RECALL_TRANSPORT={transport!r} is not a valid transport; expected stdio, sse, streamable-http"
            )
        table = source.get("RECALL_TABLE", "").strip() or DEFAULT_TABLE
        if not table.isidentifier():
            raise ValueError(f"RECALL_TABLE={table!r} is not a valid SQL identifier")
        pool_size = _int(source, "RECALL_POOL_SIZE", DEFAULT_POOL_SIZE, minimum=1)
        connection_budget = _int(source, "RECALL_CONNECTION_BUDGET", pool_size, minimum=1)
        if pool_size > connection_budget:
            raise ValueError(
                f"RECALL_POOL_SIZE={pool_size} exceeds RECALL_CONNECTION_BUDGET={connection_budget}"
            )
        secret_mapping = secret_mapping_from_env(source)
        source["RECALL_AWS_SECRET_MAPPING"] = json.dumps(secret_mapping, sort_keys=True) if secret_mapping else source.get("RECALL_AWS_SECRET_MAPPING", "")
        source["RECALL_SERVING_DSN"] = source.get("RECALL_SERVING_DSN") or source.get("RECALL_DSN", DEFAULT_DSN)
        _validate_runtime_options(source)
        return cls(
            env=source,
            transport=transport,
            host=source.get("RECALL_HOST", "127.0.0.1"),
            port=_int(source, "RECALL_PORT", 8000, minimum=1, maximum=65535),
            serving_dsn=source["RECALL_SERVING_DSN"],
            embedder=source.get("RECALL_EMBEDDER", "fastembed"),
            table=table,
            tenant=source.get("RECALL_TENANT", DEFAULT_TENANT),
            pool_size=pool_size,
            connection_budget=connection_budget,
            max_tenants=_int(source, "RECALL_MAX_TENANTS", DEFAULT_MAX_TENANTS, minimum=1),
            readiness_tenant_probes=_int(
                source,
                "RECALL_READINESS_TENANT_PROBES",
                DEFAULT_READINESS_TENANT_PROBES,
                minimum=1,
                maximum=MAX_READINESS_TENANT_PROBES,
            ),
            statement_timeout_ms=_int(
                source, "RECALL_STATEMENT_TIMEOUT_MS", DEFAULT_STATEMENT_TIMEOUT_MS, minimum=1
            ),
            mcp_stateless=_bool(source, "RECALL_MCP_STATELESS", transport in HTTP_TRANSPORTS),
            enterprise_control_plane=_bool(source, "RECALL_ENTERPRISE_CONTROL_PLANE", False),
            trust_policy=TrustPolicy.from_env(source),
            aws_region=aws_region(source),
            secret_mapping=secret_mapping,
            secret_versions=secret_versions or {},
            multimodal=MultimodalTenantConfig.from_env(source),
            federation=FederationConfig.from_env(source),
        )


def activate_runtime_settings(settings: Settings) -> Token[Settings | None]:
    """Make one immutable settings snapshot visible to nested MCP request code."""
    return _RUNTIME_SETTINGS.set(settings)


def reset_runtime_settings(token: Token[Settings | None]) -> None:
    """Restore the previous settings context after a server lifespan ends."""
    _RUNTIME_SETTINGS.reset(token)


def runtime_environment() -> Mapping[str, str]:
    """Return the active server environment, falling back to the process environment for libraries."""
    settings = _RUNTIME_SETTINGS.get()
    return settings.env if settings is not None else os.environ


def bootstrap_settings(
    env: Mapping[str, str] | None = None,
    *,
    secret_provider: _SecretResolver | None = None,
) -> Settings:
    """Resolve environment and AWS secrets exactly once for a server instance."""
    source = dict(os.environ if env is None else env)
    mapping = secret_mapping_from_env(source)
    versions: dict[str, str] = {}
    resolved: Mapping[str, SecretValue] = {}
    if mapping:
        if secret_provider is None:
            from recall.ops.secrets import AwsSecretsManagerProvider

            secret_provider = AwsSecretsManagerProvider(
                region_name=aws_region(source)
            )
        resolved = secret_provider.resolve_env(mapping)
        for destination, secret in resolved.items():
            source[destination] = secret.value
            versions[destination] = secret.version_id
    # ECS tagging is a bootstrap receipt, not configuration resolution. It is still performed once,
    # after values are resolved and before the server is assembled.
    if source.get("RECALL_SECRET_VERSION_SECRETS", "").strip():
        from recall.ops.secrets import tag_ecs_task_secret_versions

        tag_ecs_task_secret_versions(
            env=source,
            region_name=aws_region(source),
            resolved_secrets=resolved,
        )
    return Settings.from_env(source, secret_versions=versions)


def render_env_example() -> str:
    """Render the generated configuration reference from ``ENVIRONMENT_SCHEMA``."""
    lines = [
        "# BEGIN GENERATED SETTINGS, do not edit by hand",
        "# Generated from recall_mcp.settings.ENVIRONMENT_SCHEMA.",
    ]
    section = ""
    for spec in ENVIRONMENT_SCHEMA:
        if spec.section != section:
            section = spec.section
            lines.extend(["", f"# {section}"])
        value = spec.default if spec.default else ""
        lines.append(f"# {spec.name}={value:<12} # {spec.description}")
    lines.extend(["", "# END GENERATED SETTINGS"])
    return "\n".join(lines)


__all__ = [
    "ENVIRONMENT_SCHEMA",
    "SECRET_DESTINATIONS",
    "EnvironmentSpec",
    "Settings",
    "activate_runtime_settings",
    "bootstrap_settings",
    "reset_runtime_settings",
    "render_env_example",
    "secret_mapping_from_env",
    "runtime_environment",
]
