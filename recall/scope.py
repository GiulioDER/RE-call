"""Compatibility imports for corpus scopes and their SQL representation."""

from recall.scope_predicates import (
    FACET_METADATA_KEY,
    GROUP_SQL,
    Dimension,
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
