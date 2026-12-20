"""Compatibility imports for corpus scopes and their SQL representation."""

from recall.scope_predicates import (
    FACET_METADATA_KEY,
    GROUP_SQL,
    Dimension,
    _escape_like as _escape_like,
    _like_prefix as _like_prefix,
    _normalize_path as _normalize_path,
    _source_prefix_regex_pattern as _source_prefix_regex_pattern,
    folder_of,
    group_expression,
)
from recall.source_scope import Scope, coerce_scope


__all__ = [
    "Dimension",
    "FACET_METADATA_KEY",
    "GROUP_SQL",
    "Scope",
    "coerce_scope",
    "folder_of",
    "group_expression",
]
