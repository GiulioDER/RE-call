"""The corpus scope shared by access policy, retrieval and stores."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from recall.scope_predicates import (
    _normalize_path as _normalize_path,
    _source_prefix_regex_pattern,
    scope_predicate,
)


@dataclass(frozen=True)
class Scope:
    """Which region of the corpus a retrieval may draw from.

    Every field is a conjunction: a scope naming both a folder and a facet matches only chunks in
    that folder that also carry that facet. Empty (`Scope()`) matches the whole tenant, which is
    what every caller that predates scoping gets.

    `source` is the pre-existing exact-match filter, carried here so one object says what a query
    is scoped to, rather than three parameters that each say part of it.
    """

    source: str | None = None
    folder: str | None = None
    facet: str | None = None
    source_prefixes: tuple[str, ...] | None = None
    security_policy_digest: str | None = None

    def __post_init__(self) -> None:
        for name in ("source", "folder", "facet"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a str or None, got {type(value).__name__}")
            if not value.strip():
                # An empty string is not "no filter". Read as one it would silently widen the
                # query to the whole corpus, which is the direction that returns a confident
                # wrong answer instead of an error. `folder=""` meaning the corpus ROOT is a real
                # request and is spelled `folder="/"`, normalized below.
                raise ValueError(
                    f"{name} was empty or whitespace; pass None for 'no filter', or "
                    f"folder='/' for the corpus root"
                )
        if self.source_prefixes is not None:
            if not isinstance(self.source_prefixes, tuple):
                raise TypeError("source_prefixes must be a tuple of strings or None")
            if any(not isinstance(value, str) or not value.strip() for value in self.source_prefixes):
                raise ValueError("source_prefixes must contain non empty strings")
        if self.security_policy_digest is not None:
            if not isinstance(self.security_policy_digest, str) or not self.security_policy_digest.strip():
                raise ValueError("security_policy_digest must be a non empty string or None")

    @property
    def is_empty(self) -> bool:
        return (
            self.source is None
            and self.folder is None
            and self.facet is None
            and self.source_prefixes is None
            and self.security_policy_digest is None
        )

    @property
    def is_source_only(self) -> bool:
        """True when nothing but `source` constrains this scope, so a bare ``source=`` says it all.

        Derived from `is_empty`, so a field added there is counted here too: a scope carrying it
        is never sent down the legacy ``source=`` call shape, which would drop it silently.
        """
        return replace(self, source=None).is_empty

    @property
    def normalized_folder(self) -> str | None:
        """`folder` with separators normalized and outer slashes removed; ``'/'`` becomes ``''``."""
        if self.folder is None:
            return None
        return _normalize_path(self.folder)

    @property
    def normalized_facet(self) -> str | None:
        """`facet` lowercased, matching the ``lower(...)`` `GROUP_SQL` applies to the stored side."""
        return None if self.facet is None else self.facet.strip().lower()

    def matches_source_policy(self, source: str, digest: object) -> bool:
        """In-memory counterpart of the stored source and policy stamp predicates."""
        return (
            (self.security_policy_digest is None or digest == self.security_policy_digest)
            and (
                self.source_prefixes is None
                or any(re.fullmatch(_source_prefix_regex_pattern(prefix), source) for prefix in self.source_prefixes)
            )
        )

    def predicate(self, alias: str, source_column: str = "source") -> tuple[str, dict[str, object]]:
        """Render this scope as a SQL condition and bound parameters."""
        return scope_predicate(self, alias, source_column)


def coerce_scope(scope: "Scope | None", source: str | None) -> Scope:
    """One scope from the two ways a caller can express one, refusing the ambiguous case.

    Every retrieval entry point kept its `source=` parameter when scoping arrived, so both forms
    reach the store. Passing both is refused rather than merged: a caller who sets
        ``scope=Scope(source='a')`` alongside ``source='b'`` has a bug, and silently picking one would
    answer from a region the caller never named.
    """
    if scope is None:
        return Scope(source=source) if source is not None else Scope()
    if source is not None:
        raise ValueError(
            "pass either scope= or source=, not both: they name the same filter, and merging "
            f"them would silently pick one (got scope.source={scope.source!r}, "
            f"source={source!r})"
        )
    return scope
