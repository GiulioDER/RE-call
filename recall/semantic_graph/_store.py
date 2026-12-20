"""Compatibility imports for the authored graph index."""

from recall.index_graph._store import (
    _fetch_graph_rows as _fetch_graph_rows,
    _load_relation_rows as _load_relation_rows,
    delete_semantic_graph as delete_semantic_graph,
    load_semantic_graph as load_semantic_graph,
    marker_diagnostics as marker_diagnostics,
    marker_is_whole as marker_is_whole,
    read_graph_readiness as read_graph_readiness,
    write_semantic_graph as write_semantic_graph,
)
