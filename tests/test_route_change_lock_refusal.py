from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from recall.control_plane import ControlPlane


def test_a_route_change_refuses_when_it_gets_no_index_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty DSN connects through the libpq environment, but `single_writer` takes no lock for it.

    red_proofs.toml#route-change-goes-on-without-its-lock
    """
    control = ControlPlane("")
    rows = [("served", "chunks_served"), ("next", "chunks_next")]
    conn = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchall=lambda: rows))
    monkeypatch.setattr(control, "_connect", lambda: nullcontext(conn))

    refusal = None
    try:
        with control._index_locks("acme", "served", "next"):
            pass
    except RuntimeError as error:
        refusal = str(error)

    assert refusal is not None, "the route change went on without the index lock"
    assert "the route of tenant 'acme' did not change" in refusal
    assert "chunks_next" in refusal
