"""A LlamaIndex retriever backed by RE-call's trust layer.

``RecallRetriever`` is a drop-in ``llama_index.core`` retriever, so RE-call can be the retriever in
any LlamaIndex query engine, chat engine or agent. Like the LangChain adapter, it differs from an
ordinary vector retriever in exactly one way, and it is the whole point of RE-call:

    **When the trust layer abstains, this returns no nodes — not a best-effort neighbour.**

It runs ``trusted_search`` (verdict + confidence + provenance per hit, valid hits ordered first, an
explicit abstention when none remain) and maps the decision onto LlamaIndex's contract: an
abstention becomes an empty ``list[NodeWithScore]``, so a query engine synthesises from nothing
rather than from a stale or superseded memory. Each node carries the trust signal in
``metadata`` (``recall_verdict``, ``recall_confidence``, ``recall_cosine``, ``superseded_by`` …);
its ``score`` is the cosine similarity.

Requires LlamaIndex to be installed alongside RE-call. The ``llamaindex`` extra is a compatibility
marker and deliberately does not install LlamaIndex, because its NLTK dependency currently has no
patched release for a published security advisory::

    pip install "recall-rag[llamaindex]" "llama-index-core>=0.11"

Typical use::

    from recall.integrations.llamaindex import RecallRetriever

    retriever = RecallRetriever.from_store(store, embedder, k=5)
    nodes = retriever.retrieve("how many requests per second can a client make?")
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from recall.calibration import Calibration
from recall.embeddings import Embedder
from recall.evidence import (
    EvidenceBundle,
    EvidencePolicy,
    build_evidence_bundle,
    render_evidence_prompt,
)
from recall.integrations import (
    UNRENDERED_METADATA_KEYS,
    default_evidence_policy,
    embedding_excluded_keys,
    result_trust_metadata,
    trust_metadata,
)
from recall.rerank import Reranker
from recall.retriever import DocumentExpansionPolicy, StructuralExpansionPolicy
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.trust import marked_text, servable_hits, trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import TrustedHit, TrustedResult

try:
    from llama_index.core.callbacks import CallbackManager  # type: ignore[import-not-found,unused-ignore]
    from llama_index.core.retrievers import BaseRetriever  # type: ignore[import-not-found,unused-ignore]
    from llama_index.core.schema import (  # type: ignore[import-not-found,unused-ignore]
        NodeWithScore,
        QueryBundle,
        TextNode,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without the host framework
    raise ModuleNotFoundError(
        'RecallRetriever requires llama-index-core. Install it with: pip install '
        '"recall-rag[llamaindex]" "llama-index-core>=0.11"'
    ) from exc

#: A query -> trust-evaluated result. Injectable so the adapter is testable without a database.
SearchFn = Callable[[str], TrustedResult]


def _hit_to_node(hit: TrustedHit, result: TrustedResult | None = None) -> NodeWithScore:
    """Map one trusted hit onto a scored LlamaIndex node, carrying the trust signal in metadata.

    The chunk's own metadata is preserved; the ``recall_*`` and provenance keys are layered on top
    (and win on a collision). The node ``score`` is the cosine similarity; the calibrated trust
    confidence rides in ``metadata['recall_confidence']``.
    """
    metadata: dict[str, Any] = dict(hit.chunk.metadata)
    metadata.update(trust_metadata(hit))
    if result is not None:
        metadata.update(
            embedding_profile=result.diagnostics.embedding_profile,
            retrieval_profile=result.diagnostics.retrieval_profile,
            index_generation=result.diagnostics.index_generation,
            **result_trust_metadata(result),
        )
    node = TextNode(
        id_=hit.chunk.id,
        text=marked_text(hit),
        metadata=metadata,
        excluded_llm_metadata_keys=list(UNRENDERED_METADATA_KEYS),
        excluded_embed_metadata_keys=embedding_excluded_keys(metadata),
    )
    return NodeWithScore(node=node, score=hit.cosine)


class RecallRetriever(BaseRetriever):
    """LlamaIndex retriever that returns trust-evaluated nodes, or nothing when it abstains.

    Construct with :meth:`from_store` for the common case; the ``search_fn`` seam keeps the adapter
    independent of a live store (and trivially testable). When ``return_abstention_reason`` is set,
    an abstention yields a single empty node whose metadata carries ``recall_abstained`` and
    ``recall_reason`` instead of an empty list — for a query engine that must *say* it does not know.
    """

    def __init__(
        self,
        search_fn: SearchFn,
        *,
        return_abstention_reason: bool = False,
        include_untrusted: bool = False,
        callback_manager: CallbackManager | None = None,
    ) -> None:
        self._search_fn = search_fn
        self._return_abstention_reason = return_abstention_reason
        # Off by default — see `recall.trust.servable_hits`. `TrustedResult.hits` is `ok + rest`,
        # so forwarding it wholesale served the superseded memory this library exists to demote,
        # and only when some OTHER hit happened to be ok. When on, an untrusted node's `text`
        # carries an in-band warning: out-of-band metadata is precisely what failed here.
        self._include_untrusted = include_untrusted
        super().__init__(callback_manager=callback_manager)

    @classmethod
    def from_store(
        cls,
        store: PgVectorStore,
        embedder: Embedder,
        *,
        k: int = 5,
        source: str | None = None,
        calibration: Calibration | None = None,
        reranker: Reranker | None = None,
        return_abstention_reason: bool = False,
        include_untrusted: bool = False,
        callback_manager: CallbackManager | None = None,
        policy: TrustPolicy | None = None,
        document_expansion: DocumentExpansionPolicy | None = None,
        structural_expansion: StructuralExpansionPolicy | None = None,
        security_policy: SourceSecurityPolicy | None = None,
        access_context: AccessContext | None = None,
    ) -> RecallRetriever:
        """Build a retriever that calls :func:`recall.trust.trusted_search` on each query.

        ``store`` and ``embedder`` are captured by reference; their lifecycle is the caller's.
        ``include_untrusted`` opts a live-store retriever into serving trust-refused hits (with an
        in-band warning) — the same escape hatch the constructor exposes, reachable through the
        documented factory.
        ``document_expansion`` opts relational queries into source-scoped retrieval before the
        trust layer evaluates the complete candidate set.
        ``structural_expansion`` adds bounded ordinal neighbors and the terminal section.
        ``security_policy`` leaves out of the nodes and the evidence every source it denies to
        ``access_context``, which it requires, and turns both expansions off. Without it every
        source is searched: this factory does not read ``RECALL_SOURCE_POLICY_FILE``, since one
        process may serve several callers. Build one retriever for each caller.
        """

        def _search(query: str) -> TrustedResult:
            return trusted_search(
                store,
                embedder,
                query,
                k=k,
                source=source,
                calibration=calibration,
                reranker=reranker,
                policy=policy,
                document_expansion=document_expansion,
                structural_expansion=structural_expansion,
                security_policy=security_policy,
                access_context=access_context,
            )

        return cls(
            _search,
            return_abstention_reason=return_abstention_reason,
            include_untrusted=include_untrusted,
            callback_manager=callback_manager,
        )

    def evidence(self, query: str, *, policy: EvidencePolicy | None = None) -> EvidenceBundle:
        """The generator-neutral evidence bundle for ``query``, over the same ``search_fn``.

        Additive: ``retrieve`` / ``_retrieve`` are untouched and a caller that never asks for
        evidence sees no change. It exists because a query engine synthesises from node ``text``
        and drops the ``metadata`` the trust verdict rides in, so the boundary has to be
        reachable without going through nodes at all.

        ``include_untrusted`` is deliberately NOT honoured here — see the LangChain adapter's
        note. What may be cited is a rule, not a constructor setting.
        """
        return build_evidence_bundle(self._search_fn(query), policy or default_evidence_policy())

    def evidence_prompt(
        self, query: str, *, policy: EvidencePolicy | None = None
    ) -> tuple[str, str]:
        """The fixed system instruction and the delimited user data message for ``query``."""
        return render_evidence_prompt(self.evidence(query, policy=policy))

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        result = self._search_fn(query_bundle.query_str)
        if result.abstained:
            if self._return_abstention_reason:
                node = TextNode(
                    text="",
                    metadata={"recall_abstained": True, "recall_reason": result.reason},
                )
                return [NodeWithScore(node=node, score=0.0)]
            return []
        return [
            _hit_to_node(hit, result)
            for hit in servable_hits(result.hits, include_untrusted=self._include_untrusted)
        ]
