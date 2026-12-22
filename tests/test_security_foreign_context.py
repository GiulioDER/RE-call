"""One owner, `recall.security_policy.refuse_foreign_context`, refuses another tenant's caller.

Every reader that shares the check is driven through its own entry point, so a reader that stops
calling it fails here even while the shared function stays right.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from recall.application import graph_projection, semantic_graph_cache
from recall.memory_lifecycle import current_state_memory
from recall.related import trusted_related
from recall.security_policy import (
    AccessContext,
    SourceRule,
    SourceSecurityPolicy,
    refuse_foreign_context,
)
from recall.trust_policy import TrustPolicy

POLICY = SourceSecurityPolicy((SourceRule("*"),))
FOREIGN = "access context tenant does not match the serving store"
MISSING = "access_context is required when security_policy is configured"


class _Store:
    tenant = "tenant-a"
    generation_id = "gen-1"


def _current_state(**access: Any) -> None:
    current_state_memory(_Store(), **access)


def _graph(**access: Any) -> None:
    graph_projection._store_graph(_Store(), include_text=False, **access)


def _authorized_graph(**access: Any) -> None:
    graph_projection._authorized_graph(
        _Store(), SimpleNamespace(), access["security_policy"], access["access_context"]
    )


def _expansion(**access: Any) -> None:
    semantic_graph_cache._expand_semantic_graph(_Store(), None, None, None, None, **access)


def _related(**access: Any) -> None:
    trusted_related(_Store(), "seed", policy=TrustPolicy.development(), **access)


READERS = pytest.mark.parametrize(
    "reader",
    [_current_state, _graph, _authorized_graph, _expansion, _related],
    ids=["current-state", "graph", "authorized-graph", "expansion", "related"],
)


def _refusal(reader: Callable[..., None], context: AccessContext | None) -> tuple[type, str] | None:
    try:
        reader(security_policy=POLICY, access_context=context)
    except Exception as error:
        return type(error), str(error)
    return None


@READERS
def test_a_caller_from_another_tenant_is_refused(reader: Callable[..., None]) -> None:
    """red_proofs.toml#foreign-context-tenant-admitted"""
    assert _refusal(reader, AccessContext("reader", "tenant-b")) == (PermissionError, FOREIGN)


@READERS
def test_a_policy_without_a_caller_is_refused(reader: Callable[..., None]) -> None:
    """red_proofs.toml#foreign-context-missing-admitted"""
    assert _refusal(reader, None) == (ValueError, MISSING)


def test_what_the_shared_check_admits() -> None:
    """A control that passes on the four former copies too: what they admitted is still admitted."""
    refuse_foreign_context(_Store(), None, None)
    refuse_foreign_context(_Store(), None, AccessContext("reader", "tenant-b"))
    refuse_foreign_context(_Store(), POLICY, AccessContext("reader", "tenant-a"))
    refuse_foreign_context(object(), POLICY, AccessContext("reader", "tenant-b"))
