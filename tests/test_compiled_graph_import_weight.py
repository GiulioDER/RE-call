"""A server whose compiled graph is off never loads numpy or the compiled graph artifact code.

Invariant: importing `recall_mcp.server`, validating its settings, and passing through the two
places a request asks for the compiled graph load neither while the mode is `off`, the default.
Failure mode caught: an import at the top of a module the server always loads brings both back
without any other visible effect. Each probe runs in a fresh interpreter, because this one has
already loaded them, and imports pgvector first: pgvector 0.4.0, the oldest supported version,
imports numpy itself, so only what RE-call loads beyond pgvector is counted. That the graph still
works when it is on is covered by `tests/test_compiled_graph_search.py` and
`tests/test_compiled_graph_expansion.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HEAVY = ("numpy", "recall.compiled_graph.artifact")
_STORE = (
    "from types import SimpleNamespace\n"
    "store = SimpleNamespace(tenant='t', generation_binding=lambda: {'generation_id': 'g'})\n"
)


def _heavy_modules_after(code: str) -> list[str]:
    probe = (
        "import sys, pgvector.psycopg\n"
        f"heavy = [m for m in {_HEAVY!r} if m not in sys.modules]\n"
        f"{code}\n"
        "print('loaded:', *(m for m in heavy if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=_ROOT)
    assert result.returncode == 0, result.stderr
    label, *loaded = result.stdout.split()
    assert label == "loaded:"
    return loaded


def test_importing_the_server_loads_no_artifact_code() -> None:
    """red_proofs.toml#compiled-graph-off-loaded-at-server-import"""
    assert _heavy_modules_after("import recall_mcp.server") == []


def test_validating_settings_loads_no_artifact_code() -> None:
    """red_proofs.toml#compiled-graph-off-loaded-by-settings"""
    code = "from recall_mcp.settings import _validate_atomic_rescue_options\n_validate_atomic_rescue_options({})"
    assert _heavy_modules_after(code) == []


def test_a_search_with_the_graph_off_loads_no_artifact_code() -> None:
    """red_proofs.toml#compiled-graph-off-loaded-by-search"""
    code = _STORE + (
        "from recall.compiled_graph.serving_search import compiled_graph_step\n"
        "step, outcome = compiled_graph_step(store, None, {}, scope_is_empty=True)\n"
        "assert step is None and outcome.note == ''"
    )
    assert _heavy_modules_after(code) == []


def test_an_expansion_with_the_graph_off_loads_no_artifact_code() -> None:
    """red_proofs.toml#compiled-graph-off-loaded-by-expansion"""
    code = _STORE + (
        "from recall.compiled_graph.admission import admit_llm_mentions\n"
        "graph = object()\n"
        "assert admit_llm_mentions(store, graph, None, {}, scoped=False) == (graph, frozenset())"
    )
    assert _heavy_modules_after(code) == []
