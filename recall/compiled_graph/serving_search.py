"""The compiled graph at search time: seeds by cosine, bounded promotion, exact order on failure.

``compiled_graph_step`` returns the transform ``HybridRetriever`` runs after fusion and the outcome
note the trust layer stamps on the result's diagnostics. In ``shadow`` the promotion is computed and
reported but the order is returned unchanged; in ``active`` at most two linked raw chunks move into
ranks 9 and 10. Search never calls a model.
"""

from __future__ import annotations

from collections.abc import Mapping

from recall.compiled_graph.config import GraphOutcome as GraphOutcome, compiled_graph_mode
from recall.embedding_core import Embedder
from recall.types import GraphTransform


def compiled_graph_step(
    store: object,
    embedder: Embedder,
    env: Mapping[str, str],
    *,
    scope_is_empty: bool,
) -> tuple[GraphTransform | None, GraphOutcome]:
    """The graph transform for this search, or None with the reason in the outcome."""
    outcome = GraphOutcome()
    tenant = getattr(store, "tenant", None)
    binding_reader = getattr(store, "generation_binding", None)
    # The trust layer serves duck-typed stores too; one without a tenant or binding has no graph.
    if not isinstance(tenant, str) or not callable(binding_reader):
        return None, outcome
    mode = compiled_graph_mode(env, tenant)
    if mode == "off":
        return None, outcome
    if not scope_is_empty:
        # A scope is a hard filter: the graph must not reach outside it.
        outcome.note = "skipped:scoped"
        return None, outcome
    from recall.compiled_graph.search_step import promotion_step

    return promotion_step(tenant, binding_reader(), embedder, env, mode=mode)
