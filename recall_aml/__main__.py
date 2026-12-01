"""Production entry point for RE-call Hosted 1.0."""

from __future__ import annotations

from dataclasses import replace
import json
import logging
import os
from typing import Any, TextIO, cast

from recall.embeddings import Embedder, resolve_registered_embedder
from recall.pool import SharedPool
from recall.rerank import VoyageReranker
from recall.sparse import SpladeEncoder
from recall.store import PgVectorStore
from recall_aml.app import create_app, pool_max_size
from recall_aml.compiler import OpenAICompiler
from recall_aml.image_text import ImageTextExtractor
from recall_aml.context_overflow import ContextOverflowGuard
from recall_aml.config import (
    GENERATION_MODEL,
    HostedSettings,
    OPENROUTER_BASE_URL,
    RERANK_TIMEOUT_SECONDS,
    SPARSE_MODEL,
    VISUAL_QUERY_TIMEOUT_SECONDS,
    SPARSE_REVISION,
)
from recall_aml.embedding_lock import (
    CachedEmbedder,
    CachedMultimodalEmbedder,
    LockedEmbedder,
    LockedMultimodalEmbedder,
    embedding_call_lock,
)
from recall_aml.rerank_switch import rerank_model
from recall_aml.retrieval import HostedRetriever
from recall_aml.search_deadline import DeadlineEmbedder
from recall_aml.readiness import verify_model_readiness
from recall_aml.service import HostedService, reranker_switch
from recall_aml.storage import PgHostedRepository
from recall_aml.textual_compact import TextualCompactor
from recall_aml.multimodal import MultimodalEmbedder, VoyageMultimodalEmbedder
from recall_aml.variants import HostedVariant, variant


HOSTED_VOYAGE_PARALLEL_REQUESTS = 4


def build_openrouter_client(api_key: str, *, factory: Any = None) -> Any:
    if factory is None:
        from openai import OpenAI

        factory = OpenAI
    return factory(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        timeout=20.0,
        max_retries=0,
    )


def _resolve_hosted_embedders(
    settings: HostedSettings, behavior: HostedVariant
) -> tuple[Embedder, dict[str, Embedder]]:
    """Construct provider backed embedders while covering their live SDK probes."""
    assert settings.voyage_api_key is not None
    provider_env = {"VOYAGE_API_KEY": settings.voyage_api_key}
    if (timeout := os.environ.get("RECALL_VOYAGE_TIMEOUT_SECONDS")) is not None:
        provider_env["RECALL_VOYAGE_TIMEOUT_SECONDS"] = timeout
    # A large Add embeds thousands of windows and atomic views; sending a call's independent
    # Voyage requests four at a time changes its wall time, never a vector. The variable
    # overrides it, and 1 restores the sequential behaviour.
    provider_env["RECALL_VOYAGE_PARALLEL_REQUESTS"] = os.environ.get(
        "RECALL_VOYAGE_PARALLEL_REQUESTS", str(HOSTED_VOYAGE_PARALLEL_REQUESTS)
    )
    with embedding_call_lock(settings.embedding_lock_path):
        embedder = resolve_registered_embedder(
            behavior.embedding_profile, provider_env
        )
        specialist_embedders: dict[str, Embedder] = {}
        if behavior.context_specialist:
            context_embedder = resolve_registered_embedder(
                behavior.context_embedding_profile,
                provider_env,
            )
            # Innermost, so a refitted request still runs under the provider lock and fills the
            # cache like any other; a request Voyage accepts is sent exactly as before.
            specialist_embedders[behavior.context_embedding_profile] = ContextOverflowGuard(
                context_embedder
            )
    if settings.embedding_lock_path is not None:
        embedder = LockedEmbedder(embedder, settings.embedding_lock_path)
        specialist_embedders = {
            profile: LockedEmbedder(specialist, settings.embedding_lock_path)
            for profile, specialist in specialist_embedders.items()
        }
    if settings.embedding_cache_path is not None:
        # Keep cache hits outside the provider lock. A passage or document miss still delegates
        # through the locked inner embedder, so concurrent processes serialize those provider
        # calls without serializing local SQLite reads. A query miss is not locked
        # (``LockedEmbedder.embed_query``).
        embedder = CachedEmbedder(embedder, settings.embedding_cache_path)
        specialist_embedders = {
            profile: CachedEmbedder(specialist, settings.embedding_cache_path)
            for profile, specialist in specialist_embedders.items()
        }
    return embedder, specialist_embedders


def build_compiler(
    settings: HostedSettings, behavior: HostedVariant, *, client_factory: Any = None
) -> OpenAICompiler | None:
    """The Add-time compiler the variant asks for, or None without an OpenRouter key."""
    if not settings.openrouter_api_key:
        return None
    if behavior.anchor_compile_output != "full" and behavior.anchor_compiler_version != 3:
        raise ValueError(
            "anchor_compile_output applies to the v3 anchored compiler only; variant "
            f"{behavior.name!r} uses version {behavior.anchor_compiler_version}"
        )
    return OpenAICompiler(
        build_openrouter_client(settings.openrouter_api_key, factory=client_factory),
        prior_record_mode=behavior.anchor_prior_records,
        max_anchor_payload_chars=behavior.anchor_compile_max_payload_chars,
        anchor_output_mode=behavior.anchor_compile_output,
        max_prior_record_chars=behavior.anchor_prior_records_max_chars,
        resend_truncated=behavior.compile_resend_truncated,
    )


def build_image_text_extractor(
    settings: HostedSettings, behavior: HostedVariant, *, client_factory: Any = None
) -> ImageTextExtractor | None:
    """The MM-4 reader of images, when the variant or ``RECALL_AML_IMAGE_TEXT_BUILD`` asks for it.

    Its model is ``RECALL_AML_IMAGE_TEXT_MODEL`` if set, else the Add-time generation model;
    ``RECALL_AML_IMAGE_TEXT_PROVIDER`` pins one OpenRouter provider.
    """
    configured = os.environ.get("RECALL_AML_IMAGE_TEXT_BUILD", "").strip().lower()
    wanted = configured in {"1", "true"} or (not configured and behavior.image_text_build)
    if not wanted or not settings.openrouter_api_key:
        return None
    return ImageTextExtractor(
        build_openrouter_client(settings.openrouter_api_key, factory=client_factory),
        os.environ.get("RECALL_AML_IMAGE_TEXT_MODEL", "").strip() or GENERATION_MODEL,
        provider=os.environ.get("RECALL_AML_IMAGE_TEXT_PROVIDER", "").strip() or None,
    )


def _env_compiler(behavior: HostedVariant) -> bool:
    """Whether the Add-time compile serves: the variant's, unless ``RECALL_AML_COMPILER`` is 0.

    `HostedService` applies the same override, which can only switch the compile off; startup
    reads it here too, so a compile that is switched off is neither required (the OpenRouter key)
    nor probed (one live compile) at start. Before this, a restart with the compile off still died
    on an OpenRouter refusal.
    """
    from recall_aml.service import _env_flag

    return behavior.compiler and _env_flag("RECALL_AML_COMPILER", behavior.compiler)


def build_app(settings: HostedSettings | None = None) -> Any:
    settings = settings or HostedSettings.from_env()
    behavior = variant(settings.variant_name)
    compile_on = _env_compiler(behavior)
    if not settings.voyage_api_key:
        raise RuntimeError("VOYAGE_API_KEY is required")
    if settings.embedding_lock_path is None:
        raise RuntimeError("RECALL_AML_EMBED_LOCK_PATH is required for hosted production")
    if (compile_on or behavior.facets) and not settings.openrouter_api_key:
        raise RuntimeError(f"OPENROUTER_API_KEY is required for {behavior.name}")
    embedder, specialist_embedders = _resolve_hosted_embedders(settings, behavior)
    sparse_encoder = None
    if behavior.learned_sparse:
        import torch

        torch.set_num_threads(settings.splade_threads)
        sparse_encoder = SpladeEncoder.from_pretrained(
            SPARSE_MODEL,
            revision=SPARSE_REVISION,
            device=settings.splade_device,
        )
    pool = SharedPool(
        settings.database_url,
        min_size=1,
        max_size=pool_max_size(settings),
        statement_timeout_ms=25_000,
    )
    try:
        store = PgVectorStore(
            settings.database_url,
            embedder.dim,
            table=settings.table,
            tenant="aml_service_readiness",
            generation_id=settings.generation_id,
            shared_pool=pool,
        )
        store.check_schema()
        repository = PgHostedRepository(
            store,
            embedder,
            sparse_encoder,
            specialist_embedders=specialist_embedders,
        )
        compiler = build_compiler(settings, behavior)
        # RK-1: the model is chosen once here; whether a Search reranks is the service's switch.
        selected_rerank_model = rerank_model(os.environ)
        reranker = VoyageReranker(
            model=selected_rerank_model,
            api_key=settings.voyage_api_key,
            timeout=RERANK_TIMEOUT_SECONDS,
        )
        rerank_on = reranker_switch(behavior)
        multimodal_embedder: MultimodalEmbedder | None = (
            VoyageMultimodalEmbedder(
                settings.voyage_api_key, query_timeout=VISUAL_QUERY_TIMEOUT_SECONDS
            )
            if behavior.multimodal_native
            else None
        )
        if multimodal_embedder is not None and settings.embedding_lock_path is not None:
            multimodal_embedder = cast(
                MultimodalEmbedder,
                LockedMultimodalEmbedder(multimodal_embedder, settings.embedding_lock_path),
            )
        if multimodal_embedder is not None and settings.embedding_cache_path is not None:
            multimodal_embedder = cast(
                MultimodalEmbedder,
                CachedMultimodalEmbedder(multimodal_embedder, settings.embedding_cache_path),
            )
        readiness = verify_model_readiness(
            embedder=embedder,
            compiler=compiler,
            reranker=reranker,
            sparse_encoder=sparse_encoder,
            multimodal_embedder=multimodal_embedder,
            specialist_embedders=specialist_embedders,
            behavior=replace(behavior, compiler=compile_on, reranker=rerank_on),
        )
        # Retrievers embed queries only, and each query embedding waits at most the Search budget.
        retriever = HostedRetriever(
            DeadlineEmbedder(embedder), reranker, sparse_encoder=sparse_encoder
        )
        specialist_retrievers = {
            profile: HostedRetriever(DeadlineEmbedder(specialist), reranker)
            for profile, specialist in specialist_embedders.items()
        }
        service = HostedService(
            repository,
            compiler,
            retriever,
            context_chars=settings.context_chars,
            behavior=behavior,
            multimodal_embedder=multimodal_embedder,
            specialist_retrievers=specialist_retrievers,
            image_text_extractor=build_image_text_extractor(settings, behavior),
            rerank_model=selected_rerank_model,
            textual_compactor=(
                TextualCompactor.from_voyage(settings.voyage_api_key)
                if behavior.textual_compact else None
            ),
            model_clients_ready=all(
                readiness[name]
                for name in ("embedder_ready",)
                + (("compiler_ready",) if compile_on or behavior.facets else ())
                + (("reranker_ready",) if rerank_on else ())
                + (("sparse_ready",) if behavior.learned_sparse else ())
                + (("multimodal_ready",) if behavior.multimodal_native else ())
                + (
                    (f"specialist:{behavior.context_embedding_profile}",)
                    if behavior.context_specialist
                    else ()
                )
            ),
        )
        return create_app(settings, service, shutdown=pool.close)
    except BaseException:
        pool.close()
        raise


_RECORD_ATTRIBUTES = frozenset(
    logging.LogRecord("", logging.INFO, "", 0, "", (), None).__dict__
) | {"message", "asctime"}


class ExtraFieldsFormatter(logging.Formatter):
    """Default text format plus each record's ``extra`` fields as one JSON object.

    ``logging.basicConfig`` renders only ``levelname:name:message``, so every field passed through
    ``extra`` (latency, route, fallback flags, error class) was dropped from the journal for the
    whole official AML Multimodal run ``teval_dcc1109c4331c3e3``. The prefix is unchanged, so
    existing journal searches keep matching. A message that already ends with the identical
    serialization (``recall_aml.compiler._log_diagnostics``) is not repeated.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        line = super().formatMessage(record)
        fields = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RECORD_ATTRIBUTES and not key.startswith("_")
        }
        if not fields:
            return line
        rendered = json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)
        if record.message.endswith(rendered):
            return line
        return f"{line} {rendered}"


def configure_logging(stream: TextIO | None = None) -> None:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(ExtraFieldsFormatter(logging.BASIC_FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def main() -> None:
    import uvicorn

    from recall._env import refuse_current_directory_executables

    refuse_current_directory_executables()
    configure_logging()
    settings = HostedSettings.from_env()
    uvicorn.run(build_app(settings), host=settings.host, port=settings.port, workers=1)


if __name__ == "__main__":
    main()
