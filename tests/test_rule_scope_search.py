"""A memo's scope is stored on every chunk of the memo and returned with every search hit.

The rule and the sentence that limits it can land in different chunks, so a hit on the rule must
bring the author's scope along.

Red proofs: `red_proofs.toml#rule-scope-bad-line-stored-by-generation`,
`red_proofs.toml#rule-scope-bad-line-stored-by-index`,
`red_proofs.toml#rule-scope-first-chunk-only-in-generation`,
`red_proofs.toml#rule-scope-first-chunk-only-in-index`,
`red_proofs.toml#rule-scope-in-chunk-text`,
`red_proofs.toml#rule-scope-llamaindex-always-excluded`,
`red_proofs.toml#rule-scope-llamaindex-embedded`,
`red_proofs.toml#rule-scope-missing-from-hit`,
`red_proofs.toml#rule-scope-non-string-served`,
`red_proofs.toml#rule-scope-read-from-text-file`,
`red_proofs.toml#rule-scope-read-from-text-object`,
`red_proofs.toml#rule-scope-removal-missed`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from recall.chunking import chunk_text
from recall.cli_commands._shared import _print_result
from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.integrations import UNRENDERED_METADATA_KEYS, embedding_excluded_keys
from recall.lite.store import LiteStore
from recall.rule_scope import RULE_SCOPE_KEY
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from tests.conftest import requires_db
from tests.test_generations import (  # noqa: F401  # `manager` is a fixture, used by name
    _Embedder,
    _manifest,
    _pipeline,
    _reader,
    manager,
)
from tests.test_lite_calibration import _write_memos
from tests.test_lite_mcp import QUESTION, _serve, lite_env  # noqa: F401  # lite_env is a fixture this file requests

DIM = 64
SCOPE = "The docs monorepo only. Not for repositories whose build output sits at the top level."
RULE = "Delete the stale sitemap before publishing the handbook."
LIMIT = "None of this holds where the build output sits at the top level."
RULE_QUESTION = "delete the stale sitemap before publishing the handbook"
#: Long enough that the chunker packs it with neither the rule before it nor the limit after it.
HISTORY = " ".join(f"Incident {n} was traced to an outdated page list." for n in range(16))
BODY = f"{RULE}\n\n{HISTORY}\n\n{LIMIT}\n"
TOO_LONG = "x" * 501


def _memo(scope: str | None, body: str = BODY) -> str:
    line = "" if scope is None else f"scope: {scope}\n"
    return f"---\ntype: feedback\n{line}---\n{body}"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _lite_metadata(tmp_path: Path, folder: Path) -> list[dict[str, Any]]:
    """Index `folder` into a new lite store and return its chunks' metadata."""
    with LiteStore(tmp_path / "store" / "memory.db", dim=DIM) as store:
        Indexer(store, HashingEmbedder(dim=DIM)).index_path(folder)
        return [chunk.metadata for chunk in store.iter_chunks()]


def _generation_metadata(
    manager: Any, text: str, media_type: str = "text/markdown"  # noqa: F811  # the imported fixture
) -> list[dict[str, Any]]:
    """Build a generation from one document and return its chunks' metadata."""
    data = text.encode("utf-8")
    manifest = _manifest(manager.tenant_id, data)
    manifest = replace(
        manifest, objects=tuple(replace(entry, media_type=media_type) for entry in manifest.objects)
    )
    generation = manager.create(manifest, _pipeline("model-a")).generation_id
    manager.build(generation, _reader(manifest, data), _Embedder(1), chunk_text)
    with manager._connect() as conn:
        rows = conn.execute(
            "SELECT metadata FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, generation),
        ).fetchall()
    return [row[0] for row in rows]


def _scope_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == "recall.rule_scope"]


async def _search(call: Callable[..., Any], query: str) -> list[dict[str, Any]]:
    raw = await call("recall_search", query=query)
    assert not raw.startswith("RAISED"), raw
    return json.loads(raw)["hits"]


def _rule_hit(hits: list[dict[str, Any]]) -> dict[str, Any]:
    return next(hit for hit in hits if RULE in hit["text"])


def test_a_hit_on_the_rule_chunk_carries_the_scope(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811  # the fixture imported above
) -> None:
    folder = tmp_path / "mem"
    _write_memos(folder, 48)
    _write(folder / "sitemap.md", _memo(SCOPE))

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        await call("recall_index", path=str(folder))
        rule = _rule_hit(await _search(call, RULE_QUESTION))
        assert rule["rule_scope"] == SCOPE
        assert LIMIT not in rule["text"], "the fixture must put the rule and its limit in different chunks"
        unscoped = next(hit for hit in await _search(call, QUESTION) if "memo-007.md" in hit["source"])
        assert unscoped["rule_scope"] is None

    _serve(lite_env, body)


@requires_db
def test_the_postgres_index_stores_the_scope_on_every_chunk(tmp_path: Path, make_store: Any) -> None:
    store = make_store(DIM)
    _write(tmp_path / "sitemap.md", _memo(SCOPE))
    Indexer(store, HashingEmbedder(dim=DIM)).index_path(tmp_path)

    scopes = [chunk.metadata.get(RULE_SCOPE_KEY) for chunk in store.iter_chunks()]

    assert len(scopes) >= 3
    assert set(scopes) == {SCOPE}


@requires_db
def test_a_generation_stores_the_scope_on_every_chunk(manager: Any) -> None:  # noqa: F811  # the imported fixture
    stored = _generation_metadata(manager, _memo(SCOPE))

    assert len(stored) >= 3
    assert {metadata.get(RULE_SCOPE_KEY) for metadata in stored} == {SCOPE}


def test_a_memo_with_a_bad_scope_is_indexed_without_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "mem"
    folder.mkdir()
    _write(folder / "sitemap.md", _memo(TOO_LONG))

    with caplog.at_level(logging.WARNING, logger="recall.rule_scope"):
        stored = _lite_metadata(tmp_path, folder)

    assert len(stored) >= 3
    assert not any(RULE_SCOPE_KEY in metadata for metadata in stored)
    warnings = _scope_warnings(caplog)
    assert len(warnings) == 1 and "sitemap.md" in warnings[0] and "500" in warnings[0], warnings


@requires_db
def test_a_generation_indexes_a_memo_with_a_bad_scope_without_it(
    manager: Any, caplog: pytest.LogCaptureFixture  # noqa: F811  # the imported fixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="recall.rule_scope"):
        stored = _generation_metadata(manager, _memo(TOO_LONG))

    assert len(stored) >= 3
    assert not any(RULE_SCOPE_KEY in metadata for metadata in stored)
    warnings = _scope_warnings(caplog)
    assert len(warnings) == 1 and "memo.md" in warnings[0] and "500" in warnings[0], warnings


def test_a_text_file_has_no_scope(tmp_path: Path) -> None:
    folder = tmp_path / "mem"
    folder.mkdir()
    _write(folder / "sitemap.txt", _memo(SCOPE))

    stored = _lite_metadata(tmp_path, folder)

    assert stored and not any(RULE_SCOPE_KEY in metadata for metadata in stored)


@requires_db
def test_a_text_object_has_no_scope_in_a_generation(manager: Any) -> None:  # noqa: F811  # the imported fixture
    stored = _generation_metadata(manager, _memo(SCOPE), media_type="text/plain")

    assert stored and not any(RULE_SCOPE_KEY in metadata for metadata in stored)


def test_the_scope_changes_nothing_else(
    lite_env: dict[str, str],  # noqa: F811  # the fixture imported above
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same memos at the same paths, indexed into one store without the line and one with it."""
    folder = tmp_path / "mem"
    _write_memos(folder, 48)
    bodies = {path: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.md"))[:10]}
    bodies[folder / "sitemap.md"] = BODY

    def served(store_name: str, scope: str | None) -> tuple[list[Any], list[dict[str, Any]], set[Any]]:
        for path, text in bodies.items():
            _write(path, _memo(scope, text))
        env = {**lite_env, "RECALL_DSN": f"sqlite:///{(tmp_path / store_name / 'memory.db').as_posix()}"}
        monkeypatch.setenv("RECALL_DSN", env["RECALL_DSN"])

        async def body(state: dict[str, Any], call: Callable[..., Any]) -> tuple[Any, ...]:
            await call("recall_index", path=str(folder))
            rows = state["store"]._conn.execute("SELECT id, text, embedding FROM chunks ORDER BY id").fetchall()
            hits = [hit for query in (RULE_QUESTION, QUESTION) for hit in await _search(call, query)]
            return [tuple(row) for row in rows], hits, {hit.pop("rule_scope") for hit in hits}

        return _serve(env, body)

    rows_without, hits_without, scopes_without = served("without", None)
    rows_with, hits_with, scopes_with = served("with", SCOPE)

    assert scopes_without == {None} and SCOPE in scopes_with
    assert rows_with == rows_without
    for hit in (*hits_without, *hits_with):
        del hit["revision"], hit["indexed_at"]
    assert hits_with == hits_without


def test_a_changed_or_removed_scope_is_no_longer_served(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811  # the fixture imported above
) -> None:
    folder = tmp_path / "mem"
    _write_memos(folder, 48)
    stated = [SCOPE, "The handbook repository only.", None]

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        served = []
        for scope in stated:
            _write(folder / "sitemap.md", _memo(scope))
            await call("recall_index", path=str(folder))
            served.append(_rule_hit(await _search(call, RULE_QUESTION))["rule_scope"])
        assert served == stated

    _serve(lite_env, body)


def test_a_non_string_rule_scope_is_served_as_null(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811  # the fixture imported above
) -> None:
    folder = tmp_path / "mem"
    _write_memos(folder, 48)
    _write(folder / "sitemap.md", _memo(SCOPE))

    async def index(state: dict[str, Any], call: Callable[..., Any]) -> None:
        await call("recall_index", path=str(folder))

    async def search(state: dict[str, Any], call: Callable[..., Any]) -> None:
        assert _rule_hit(await _search(call, RULE_QUESTION))["rule_scope"] is None

    _serve(lite_env, index)
    with closing(sqlite3.connect(tmp_path / "store" / "memory.db")) as connection, connection:
        changed = connection.execute(
            "UPDATE chunks SET metadata = json_set(metadata, '$.rule_scope', json('{\"a\": 1}')) "
            "WHERE json_extract(metadata, '$.rule_scope') IS NOT NULL"
        ).rowcount
    assert changed >= 3
    _serve(lite_env, search)


def _printed(capsys: pytest.CaptureFixture[str], metadata: dict[str, Any]) -> str:
    indexed_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    hit = TrustedHit(
        chunk=Chunk(id="sitemap#0", source="memory", text=RULE, metadata=metadata),
        cosine=0.8,
        confidence=1.0,
        verdict="ok",
        provenance=Provenance(source="memory", file="sitemap.md", ord=0, indexed_at=indexed_at),
        validity=Validity(valid_from=None, valid_until=None, superseded_by=None),
    )
    _print_result(
        TrustedResult(
            query="q",
            hits=[hit],
            abstained=False,
            reason="",
            gap_warning=False,
            staleness=StalenessReport(stale=False, newest_indexed_at=None, age=None, max_age=timedelta(days=1)),
            calibration_id="cal_fixture",
            calibration_status="certified",
        )
    )
    return capsys.readouterr().out


def test_the_cli_prints_a_scope_under_its_hit(capsys: pytest.CaptureFixture[str]) -> None:
    """The scope is a line of its own after the `chunk_id=` line, whole, and only when it is a string.

    red_proofs.toml#rule-scope-cli-not-printed, red_proofs.toml#rule-scope-cli-unfiltered,
    red_proofs.toml#rule-scope-cli-non-string-printed
    """
    lines = _printed(capsys, {RULE_SCOPE_KEY: SCOPE}).splitlines()
    chunk_line = next(n for n, line in enumerate(lines) if "chunk_id=" in line)
    assert [line.strip() for line in lines[chunk_line + 1 : chunk_line + 2]] == [f"scope: {SCOPE}"]

    assert "scope: " not in _printed(capsys, {})

    escaped = _printed(capsys, {RULE_SCOPE_KEY: "docs only\x1b[2K\r"})
    assert "\x1b" not in escaped and "\r" not in escaped
    assert "scope: docs only" in escaped

    assert "scope: " not in _printed(capsys, {RULE_SCOPE_KEY: {"a": 1}})


@pytest.mark.parametrize(
    ("metadata", "excluded"),
    [
        pytest.param({"file": "a.md", RULE_SCOPE_KEY: SCOPE}, [*UNRENDERED_METADATA_KEYS, RULE_SCOPE_KEY], id="scoped"),
        pytest.param({"file": "a.md"}, [*UNRENDERED_METADATA_KEYS], id="unscoped"),
    ],
)
def test_an_adapter_leaves_the_scope_out_of_the_embedded_text(
    metadata: dict[str, object], excluded: list[str]
) -> None:
    assert embedding_excluded_keys(metadata) == excluded
