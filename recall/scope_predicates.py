"""Render source scope as parameter-bound SQL and normalize its path values."""
from __future__ import annotations

import posixpath
import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from recall.source_scope import Scope


#: The two structural dimensions. `folder` is derived from where the file sits, `facet` from what
#: the author declared it to be. They are independent on purpose: a memo in `python/` can be a
#: `reference`, and both facts are worth filtering on.
Dimension = Literal["folder", "facet"]

#: The frontmatter key carrying the facet. `recall.frontmatter.FACET_KEYS` decides what reaches
#: chunk metadata in the first place; this is the query-side half of the same agreement, and the
#: two must name the same key or a facet filter silently matches nothing.
FACET_METADATA_KEY = "type"

#: What a chunk's dimension value IS, in SQL, given the chunk table's alias.
#:
#: The folder expression returns ``''`` for a file at the corpus root rather than NULL, so "the
#: root folder" is a value that can be grouped and compared like any other. NULL would drop the
#: root from a GROUP BY that an operator reads as a complete inventory.
GROUP_SQL: dict[str, str] = {
    "folder": (
        "CASE WHEN position('/' in {a}.metadata->>'file') > 0 "
        "THEN regexp_replace({a}.metadata->>'file', '/[^/]*$', '') "
        "ELSE '' END"
    ),
    "facet": "lower({a}.metadata->>'" + FACET_METADATA_KEY + "')",
}


def group_expression(dimension: str, alias: str) -> str:
    """The SQL expression for `dimension`'s value, for the chunk table aliased as `alias`.

    `alias` is an identifier this package chooses (``c``, or a table name), never a caller's
    string, and it is checked anyway. `dimension` is looked up rather than formatted, so an
    unknown one raises here instead of reaching Postgres.
    """
    if not alias.isidentifier():
        raise ValueError(f"alias must be a bare identifier, got {alias!r}")
    try:
        template = GROUP_SQL[dimension]
    except KeyError:
        raise ValueError(
            f"unknown scope dimension {dimension!r}; expected one of {sorted(GROUP_SQL)}"
        ) from None
    return template.format(a=alias)


def _normalize_path(path: str) -> str:
    """`path` with posix separators and no outer slashes, the form the indexer writes."""
    return path.replace("\\", "/").strip("/")


def folder_of(file: str) -> str:
    """The folder a root-relative `file` sits in: ``'python/notes.md'`` to ``'python'``.

    A file at the root returns ``''``, matching `GROUP_SQL`. Backslashes are normalized, because
    the indexer writes posix separators (`Path.as_posix`) while a caller on Windows may well have
    assembled a path by hand, and a mismatch there addresses a folder that does not exist.
    """
    return posixpath.dirname(_normalize_path(file))


def _escape_like(value: str) -> str:
    """Escape a literal value for a SQL LIKE predicate."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _like_prefix(folder: str) -> str:
    """`folder` as a `LIKE` pattern matching everything beneath it, wildcards defused.

    ``%``, ``_`` and the escape character itself are escaped, so a folder literally named
    ``draft_1`` matches ``draft_1/...`` and NOT ``draftX1/...``. The predicate declares the escape
    character explicitly rather than relying on the server default.
    """
    return _escape_like(folder) + "/%"


def _source_prefix_regex_pattern(prefix: str) -> str:
    """Build one literal exact or descendant source regex for a policy prefix."""
    return rf"^{re.escape(_normalize_path(prefix))}(?:/.*)?$"


def scope_predicate(
    scope: Scope, alias: str, source_column: str = "source"
) -> tuple[str, dict[str, object]]:
    """``(sql, params)`` for this scope, as a fragment beginning with ``AND``.

    Returns ``("", {})`` when the scope is empty, so a caller can splice it unconditionally.
    Parameter names are prefixed ``scope_`` so they cannot collide with a caller's own.

    `source_column` exists because the two stores do not agree on the name: the legacy table
    calls it ``source`` and the generation table ``source_uri``. Only the SOURCE arm varies;
    the folder and facet arms read `metadata`, which both tables carry under the same name.
    Like `alias`, it is an identifier this package chooses and is checked as one anyway.

    `source_prefixes` are authorization prefixes. Each prefix tests the canonical metadata
    file path, falling back to the store source column for legacy rows, and uses one bound
    regular expression that matches the exact prefix or a descendant.
    """
    if not alias.isidentifier():
        raise ValueError(f"alias must be a bare identifier, got {alias!r}")
    if not source_column.isidentifier():
        raise ValueError(f"source_column must be a bare identifier, got {source_column!r}")
    clauses: list[str] = []
    params: dict[str, object] = {}

    if scope.source is not None:
        # Match the caller-facing identifier: hits surface the root-relative
        # `metadata->>'file'`, never the absolute `source` column, so a `source=` filter
        # passed back from a hit must resolve against `file`. The `source` arm keeps legacy
        # rows (no `file` metadata) and absolute-path callers working. Same rule as
        # recall_forget.
        clauses.append(
            f"({alias}.metadata->>'file' = %(scope_source)s "
            f"OR {alias}.{source_column} = %(scope_source)s)"
        )
        params["scope_source"] = scope.source

    if scope.source_prefixes is not None:
        if not scope.source_prefixes:
            clauses.append("FALSE")
        else:
            prefix_clauses: list[str] = []
            for index, prefix in enumerate(scope.source_prefixes):
                key = f"scope_source_prefix_{index}"
                prefix_clauses.append(
                    f"COALESCE(NULLIF({alias}.metadata->>'file', ''), "
                    f"{alias}.{source_column}) ~ %({key})s"
                )
                params[key] = _source_prefix_regex_pattern(prefix)
            clauses.append("(" + " OR ".join(prefix_clauses) + ")")

    if scope.security_policy_digest is not None:
        clauses.append(
            f"{alias}.metadata->>'security_policy_digest' = %(scope_security_policy_digest)s"
        )
        params["scope_security_policy_digest"] = scope.security_policy_digest

    folder = scope.normalized_folder
    if folder is not None:
        if folder == "":
            # The corpus root, and ONLY the root: a file with no separator in its path. Not
            # "everything", which is what a bare prefix match on '' would have meant.
            clauses.append(f"position('/' in {alias}.metadata->>'file') = 0")
        else:
            # A folder is not itself a chunk, so this is "at or beneath it". The equality arm
            # covers a corpus whose whole relative path happens to equal the folder name.
            clauses.append(
                f"({alias}.metadata->>'file' LIKE %(scope_folder_prefix)s ESCAPE '\\' "
                f"OR {alias}.metadata->>'file' = %(scope_folder)s)"
            )
            params["scope_folder_prefix"] = _like_prefix(folder)
            params["scope_folder"] = folder

    facet = scope.normalized_facet
    if facet is not None:
        clauses.append(f"{group_expression('facet', alias)} = %(scope_facet)s")
        params["scope_facet"] = facet

    if not clauses:
        return "", {}
    return "AND " + " AND ".join(clauses), params
