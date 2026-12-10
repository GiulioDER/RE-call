"""Every spelling `resolve_embedder` accepts, and the constructor call it makes for each.

The embedder a spelling builds decides the corpus lineage, so the routing table is pinned here
call for call: which constructor, with which arguments, or which registered profile. No model is
loaded and no network is touched; each constructor is replaced by a recorder.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

import recall.embeddings as embeddings
from recall.embeddings import resolve_embedder

_CLASSES = (
    "HashingEmbedder",
    "FastEmbedEmbedder",
    "PromptedSentenceTransformerEmbedder",
    "SentenceTransformerEmbedder",
    "VoyageEmbedder",
    "OpenAICompatEmbedder",
)
_ENV_KEYS = ("RECALL_EMBED_PROFILE", "VOYAGE_API_KEY", "RECALL_MULTIMODAL_ENABLED")


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def recorder(class_name: str) -> Any:
        def build(*args: Any, **kwargs: Any) -> tuple[str, ...]:
            env = kwargs.pop("env", None)
            if env is not None:
                kwargs["env"] = "source"
            calls.append((class_name, args, tuple(sorted(kwargs.items()))))
            return ("built", class_name)

        return build

    for class_name in _CLASSES:
        monkeypatch.setattr(embeddings, class_name, recorder(class_name))

    def registered(profile: str, env: Any = None) -> tuple[str, ...]:
        seen = tuple((key, env.get(key)) for key in _ENV_KEYS if env is not None and key in env)
        calls.append(("registered", (profile,), seen))
        return ("built", "registered")

    monkeypatch.setattr(embeddings, "resolve_registered_embedder", registered)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    return calls


_OPT_IN = {"RECALL_ACCEPT_RESEARCH_MODEL_LICENSE": "1", "RECALL_ACCEPT_REMOTE_MODEL_CODE": "1"}
_ROUTES = [
    ("hashing", {}, ("HashingEmbedder", (), (("dim", 64),))),
    ("hashing-64", {}, ("HashingEmbedder", (), (("dim", 64),))),
    ("hashing:64", {}, ("HashingEmbedder", (), (("dim", 64),))),
    ("fastembed", {}, ("FastEmbedEmbedder", (), (("env", "source"),))),
    (
        "fastembed:BAAI/bge-large-en-v1.5",
        {},
        ("FastEmbedEmbedder", (), (("env", "source"), ("model_name", "BAAI/bge-large-en-v1.5"))),
    ),
    (
        "st-prompted:intfloat/e5-small-v2",
        {},
        ("PromptedSentenceTransformerEmbedder", ("intfloat/e5-small-v2",), (("env", "source"),)),
    ),
    ("st:all-MiniLM-L6-v2", {}, ("SentenceTransformerEmbedder", ("all-MiniLM-L6-v2",), ())),
    (
        "sfr-code",
        _OPT_IN,
        (
            "SentenceTransformerEmbedder",
            ("Salesforce/SFR-Embedding-Code-2B_R",),
            (
                ("name", "sfr-code:Salesforce/SFR-Embedding-Code-2B_R"),
                ("revision", "c73d8631a005876ed5abde34db514b1fb6566973"),
                ("trust_remote_code", True),
            ),
        ),
    ),
    ("voyage", {"VOYAGE_API_KEY": "vk"}, ("VoyageEmbedder", (), (("api_key", "vk"),))),
    (
        "voyage:voyage-4",
        {"VOYAGE_API_KEY": "vk"},
        ("VoyageEmbedder", (), (("api_key", "vk"), ("model", "voyage-4"))),
    ),
    (
        "voyage-context",
        {"VOYAGE_API_KEY": "vk"},
        (
            "registered",
            ("voyage-context-4-v1",),
            (("RECALL_EMBED_PROFILE", "voyage-context-4-v1"), ("VOYAGE_API_KEY", "vk")),
        ),
    ),
    (
        "voyage-context:voyage-context-4",
        {},
        ("registered", ("voyage-context-4-v1",), (("RECALL_EMBED_PROFILE", "voyage-context-4-v1"),)),
    ),
    (
        "voyage-multimodal",
        {"RECALL_MULTIMODAL_ENABLED": "1"},
        (
            "registered",
            ("voyage-multimodal-3.5-v2",),
            (
                ("RECALL_EMBED_PROFILE", "voyage-multimodal-3.5-v2"),
                ("RECALL_MULTIMODAL_ENABLED", "1"),
            ),
        ),
    ),
    (
        "voyage-multimodal:voyage-multimodal-3.5",
        {"RECALL_MULTIMODAL_ENABLED": "1"},
        (
            "registered",
            ("voyage-multimodal-3.5-v2",),
            (
                ("RECALL_EMBED_PROFILE", "voyage-multimodal-3.5-v2"),
                ("RECALL_MULTIMODAL_ENABLED", "1"),
            ),
        ),
    ),
    (
        "openai",
        {"OPENAI_API_KEY": "ok"},
        (
            "OpenAICompatEmbedder",
            (),
            (
                ("api_key", "ok"),
                ("base_url", "https://api.openai.com/v1"),
                ("dimensions", None),
                ("model", "text-embedding-3-small"),
            ),
        ),
    ),
    (
        "openai:text-embedding-3-large",
        {"OPENAI_API_KEY": "ok", "RECALL_EMBED_DIMENSIONS": "256"},
        (
            "OpenAICompatEmbedder",
            (),
            (
                ("api_key", "ok"),
                ("base_url", "https://api.openai.com/v1"),
                ("dimensions", 256),
                ("model", "text-embedding-3-large"),
            ),
        ),
    ),
    (
        "openai",
        {"OPENAI_API_KEY": "ok", "OPENROUTER_API_KEY": "rk"},
        ("OpenAICompatEmbedder", (), (("api_key", "rk"), ("dimensions", None))),
    ),
    (
        "openai:openai/text-embedding-3-small",
        {"OPENROUTER_API_KEY": "rk"},
        (
            "OpenAICompatEmbedder",
            (),
            (("api_key", "rk"), ("dimensions", None), ("model", "openai/text-embedding-3-small")),
        ),
    ),
    (
        "openrouter",
        {"OPENROUTER_API_KEY": "rk"},
        (
            "OpenAICompatEmbedder",
            (),
            (
                ("api_key", "rk"),
                ("dimensions", None),
                ("model", "google/gemini-embedding-2"),
                ("name_prefix", "openrouter"),
            ),
        ),
    ),
    (
        "gemini-embedding-2",
        {"OPENROUTER_API_KEY": "rk"},
        (
            "OpenAICompatEmbedder",
            (),
            (
                ("api_key", "rk"),
                ("dimensions", None),
                ("model", "google/gemini-embedding-2"),
                ("name_prefix", "openrouter"),
            ),
        ),
    ),
    (
        "openrouter:qwen/qwen3-embedding-8b",
        {"OPENROUTER_API_KEY": "rk"},
        (
            "OpenAICompatEmbedder",
            (),
            (
                ("api_key", "rk"),
                ("dimensions", None),
                ("model", "qwen/qwen3-embedding-8b"),
                ("name_prefix", "openrouter"),
            ),
        ),
    ),
]


@pytest.mark.parametrize(
    ("name", "env", "expected"),
    _ROUTES,
    ids=[f"{i}-{re.sub('[^a-z0-9]+', '-', route[0])}" for i, route in enumerate(_ROUTES)],
)
def test_each_spelling_builds_its_pinned_embedder(
    record: list[tuple[Any, ...]], name: str, env: dict[str, str], expected: tuple[Any, ...]
) -> None:
    """Cites red_proofs.toml#resolve-embedder-openai-direct-ignores-openrouter."""
    assert resolve_embedder(name, env=dict(env)) == ("built", expected[0])
    assert record == [expected]


_PROFILE_ROUTES = [
    ("bge-small-symmetric-v1", "fastembed", {}),
    ("voyage-4-v1", "voyage", {}),
    ("voyage-context-4-v1", "voyage-context", {}),
    ("voyage-multimodal-3.5-v2", "voyage-multimodal", {"RECALL_MULTIMODAL_ENABLED": "1"}),
    ("openai-text-embedding-3-small-v1", "openai", {}),
    ("openai-text-embedding-3-small-v1", "openrouter", {}),
    ("qwen3-embedding-0.6b-384-v1", "fastembed", {}),
    ("not-a-registered-profile", "hashing", {}),
]


@pytest.mark.parametrize(
    ("profile", "name", "extra"),
    _PROFILE_ROUTES,
    ids=[f"{profile}-{name}" for profile, name, _extra in _PROFILE_ROUTES],
)
def test_a_profile_decides_the_embedder_when_the_name_matches_its_backend(
    record: list[tuple[Any, ...]], profile: str, name: str, extra: dict[str, str]
) -> None:
    """Cites red_proofs.toml#resolve-embedder-profile-ignored."""
    env = {"RECALL_EMBED_PROFILE": f"  {profile} ", **extra}
    assert resolve_embedder(name, env=env) == ("built", "registered")
    assert record == [("registered", (profile,), (("RECALL_EMBED_PROFILE", f"  {profile} "), *extra.items()))]


_REFUSALS = [
    (
        "fastembed",
        {"RECALL_EMBED_PROFILE": "voyage-4-v1"},
        "RECALL_EMBED_PROFILE='voyage-4-v1' is a voyage profile and needs RECALL_EMBEDDER=voyage",
    ),
    (
        "voyage",
        {"RECALL_EMBED_PROFILE": "openai-text-embedding-3-small-v1"},
        "RECALL_EMBED_PROFILE='openai-text-embedding-3-small-v1' is a openai-compat profile and "
        "needs RECALL_EMBEDDER=openai or RECALL_EMBEDDER=openrouter",
    ),
    (
        "voyage-multimodal",
        {"RECALL_EMBED_PROFILE": "voyage-multimodal-3.5-v2"},
        "voyage-multimodal is disabled; set RECALL_MULTIMODAL_ENABLED=1 to opt in",
    ),
    (
        "hashing-128",
        {},
        "unsupported hashing embedder: 'hashing-128' (the hashing embedder is always 64 "
        "dimensions; use hashing)",
    ),
    (
        "voyage-context:voyage-context-3",
        {},
        "unsupported Voyage Context model: 'voyage-context-3' (the registered production "
        "profile is voyage-context-4-v1)",
    ),
    ("voyage-multimodal", {}, "voyage-multimodal is disabled; set RECALL_MULTIMODAL_ENABLED=1 to opt in"),
    (
        "voyage-multimodal:voyage-multimodal-3",
        {"RECALL_MULTIMODAL_ENABLED": "1"},
        "unsupported Voyage multimodal model: 'voyage-multimodal-3' (the registered production "
        "profile is voyage-multimodal-3.5-v2)",
    ),
    (
        "nomic",
        {},
        "unknown embedder: 'nomic' (use hashing, fastembed, fastembed:<model>, st:<model>, "
        "st-prompted:<model>, sfr-code, voyage, voyage:<model>, voyage-context, "
        "voyage-context:<model>, voyage-multimodal, openai, openai:<model>, openrouter, "
        "gemini-embedding-2, or openrouter:<model>)",
    ),
]


@pytest.mark.parametrize(
    ("name", "env", "message"),
    _REFUSALS,
    ids=[f"{i}-{re.sub('[^a-z0-9]+', '-', refusal[0])}" for i, refusal in enumerate(_REFUSALS)],
)
def test_a_spelling_it_cannot_honour_is_refused_with_its_message(
    record: list[tuple[Any, ...]], name: str, env: dict[str, str], message: str
) -> None:
    """Cites red_proofs.toml#resolve-embedder-unknown-name-built-as-hashing."""
    try:
        resolve_embedder(name, env=dict(env))
    except ValueError as exc:
        assert str(exc) == message
    else:
        raise AssertionError(f"{name!r} was accepted")
    assert record == []


def test_a_local_path_shadowing_the_sfr_code_model_is_refused(
    record: list[tuple[Any, ...]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#resolve-embedder-sfr-code-shadow-ignored."""
    (tmp_path / "Salesforce" / "SFR-Embedding-Code-2B_R").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    try:
        resolve_embedder("sfr-code", env=dict(_OPT_IN))
    except ValueError as exc:
        assert str(exc) == (
            "a local path named 'Salesforce/SFR-Embedding-Code-2B_R' would shadow the pinned hub "
            "revision; move or rename that path before loading sfr-code"
        )
    else:
        raise AssertionError("a shadowing local path was loaded")
    assert record == []
