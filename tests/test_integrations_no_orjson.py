"""orjson and its fork meteorjson stay out of the lock, and the langchain integration needs neither.

Every orjson release up to 3.13.0 carries PYSEC-2026-4403, PYSEC-2026-4405 and PYSEC-2026-4406, and
meteorjson 3.13.0 carries GHSA-qqhf-38q8-r27p, GHSA-qrww-563p-hxwh and GHSA-42ff-wvjr-wm4m. Only
langsmith asks for either (meteorjson since 0.16.11), and it falls back to the standard json module
when its choice is absent. `[tool.uv] override-dependencies` in pyproject.toml keeps it out.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEVER = "sys_platform == 'never'"
EXCLUDED = ("orjson", "meteorjson")

_WITHOUT_ORJSON = """
import sys
sys.modules["orjson"] = None
sys.modules["meteorjson"] = None
from langsmith._internal import _orjson
from recall.integrations.langchain import RecallRetriever
from tests.test_integrations_langchain import _hit, _result
result = _result([_hit("rate limit is 500 rps", "rate_v2.md")])
documents = RecallRetriever(search_fn=lambda _q: result).invoke("q")
assert [d.page_content for d in documents] == ["rate limit is 500 rps"]
assert _orjson.loads(_orjson.dumps({"k": [1, 2]})) == {"k": [1, 2]}
print("ok")
"""


def test_the_lock_resolves_orjson_for_no_platform() -> None:
    """Every lock reference to orjson or meteorjson carries the never-true marker of the override.

    Red proof (the ledger mutates Python only): run against 06cea0d68's uv.lock, this test failed
    in its last assertion, langsmith's meteorjson marked platform_python_implementation.
    """
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    references = [
        (package["name"], dependency.get("marker"))
        for package in lock["package"]
        for dependency in package.get("dependencies", [])
        if dependency["name"] in EXCLUDED
    ]
    assert references, "nothing in the lock depends on either; drop the override and this test"
    assert [ref for ref in references if ref[1] != NEVER] == []


@pytest.mark.skipif(importlib.util.find_spec("langchain_core") is None, reason="needs the langchain extra")
def test_the_langchain_retriever_works_without_orjson() -> None:
    """red_proofs.toml#no-orjson-integration-import"""
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_ORJSON], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert (result.returncode, result.stdout.strip()) == (0, "ok"), result.stderr[-2000:]
