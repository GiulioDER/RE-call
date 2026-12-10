"""Characterisation of the `FastEmbedEmbedder` constructor branches no other test reached.

`FastEmbedEmbedder.__init__` was split into named steps with no change in behaviour. These tests
were written against the unsplit constructor and assert the literal values observed there: the
keyword arguments handed to fastembed, and the refusal for a profile whose declared width the
artifact does not produce. fastembed is replaced by a stand-in, so no model is loaded or
downloaded.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

import recall.embedding_providers.local as local
from recall.embedding_core import EmbeddingProfile

_BUILT: list[dict[str, Any]] = []


class _StubModel:
    """A fastembed stand-in that records how it was constructed and embeds at width 4."""

    def __init__(self, **kwargs: Any) -> None:
        _BUILT.append(kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    query_embed = embed
    passage_embed = embed


@pytest.fixture(autouse=True)
def stub_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    _BUILT.clear()
    module = types.ModuleType("fastembed")
    module.TextEmbedding = _StubModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)


def test_threads_and_providers_are_forwarded_to_fastembed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cites red_proofs.toml#fastembed-threads-not-forwarded and
    red_proofs.toml#fastembed-providers-not-forwarded."""
    monkeypatch.setattr(local, "default_fastembed_cache_dir", lambda: tmp_path / "cache")

    embedder = local.FastEmbedEmbedder(
        env={"RECALL_EMBED_THREADS": "1"}, providers=["CPUExecutionProvider"]
    )

    assert _BUILT == [
        {
            "model_name": "BAAI/bge-small-en-v1.5",
            "threads": 1,
            "cache_dir": str(tmp_path / "cache"),
            "providers": ["CPUExecutionProvider"],
        }
    ]
    assert embedder.dim == 4


def test_no_cache_dir_is_passed_when_no_default_can_be_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cites red_proofs.toml#fastembed-unnamed-default-cache-passed."""
    monkeypatch.setattr(local, "default_fastembed_cache_dir", lambda: None)

    local.FastEmbedEmbedder(env={})

    assert _BUILT == [{"model_name": "BAAI/bge-small-en-v1.5"}]


def test_a_profile_whose_width_the_artifact_does_not_produce_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cites red_proofs.toml#fastembed-declared-width-not-checked."""
    monkeypatch.setattr(local, "default_fastembed_cache_dir", lambda: tmp_path / "cache")
    identity = EmbeddingProfile(
        profile_id="width-eight-v1",
        model_name="BAAI/bge-small-en-v1.5",
        artifact_digest="sha256:" + "0" * 64,
        dimension=8,
        query_mode="query_embed",
        passage_mode="passage_embed",
    )

    try:
        local.FastEmbedEmbedder(identity=identity, env={})
    except ValueError as exc:
        message = str(exc)
    else:
        message = "built"

    assert message == (
        "profile 'width-eight-v1' declares dimension 8 but the provisioned artifact embeds at 4; "
        "this artifact is not that profile"
    )
