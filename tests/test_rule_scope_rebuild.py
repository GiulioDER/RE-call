"""A memo that declares a scope and was indexed before scopes were read is rebuilt once.

No other file pays for it: on the per file path only a scope moves the body hash, and a generation
build refuses stored chunks only where the reading of a key the memo declares has changed.

Red proofs: `red_proofs.toml#rule-scope-rebuild-drops-record-term`,
`red_proofs.toml#rule-scope-rebuild-every-markdown-source`,
`red_proofs.toml#rule-scope-rebuild-every-text-object`,
`red_proofs.toml#rule-scope-rebuild-ignored-by-generation`,
`red_proofs.toml#rule-scope-rebuild-ignored-by-index`,
`red_proofs.toml#rule-scope-rebuild-keeps-old-record-reading`,
`red_proofs.toml#rule-scope-rebuild-keeps-old-supersedes-reading`,
`red_proofs.toml#rule-scope-rebuild-on-any-mention`,
`red_proofs.toml#rule-scope-rebuild-plan-misses-previous-rule`,
`red_proofs.toml#rule-scope-rebuild-reuses-unread-text`,
`red_proofs.toml#rule-scope-rebuild-skips-bad-scope`.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from psycopg.types.json import Jsonb

import recall.index as index_module
from recall import index_fingerprint
from recall.embeddings import HashingEmbedder
from recall.frontmatter import RECORD_KEY, SUPERSEDES
from recall.generation_source_build import _metadata_rules_accepted
from recall.index import Indexer
from recall.index_fingerprint import _body_derivation_hash
from recall.lite.store import LiteStore
from recall.rule_scope import RULE_SCOPE_KEY
from tests.audit_memory_support import EXPECTED, MEMOS
from tests.conftest import requires_db
from tests.test_generations import (  # noqa: F401  # `manager` is a fixture, used by name
    _Embedder,
    _manifest,
    _pipeline,
    _reader,
    _ready,
    _RecordingSink,
    manager,
)

DIM = 64
PREVIOUS_SCOPE_RULE = "rule-scope-2026-12-16"
NEW_RULE = "rule-scope-2026-12-17"
RECORD_RULE = "recall-record-2026-10-21"
PRE_RECORD_RULE = "relative-file-paths-2026-08-29"

SCOPE = "The docs only"
SCOPE_LINE = f"scope: {SCOPE}"
BAD_SCOPE_LINE = f"scope: {'x' * 501}"
A_RECORD_MEMO = "RE-call__0123456789ab__BUG-001.md"
A_RECORD_LINE = next(
    line
    for line in (MEMOS / A_RECORD_MEMO).read_text(encoding="utf-8").splitlines()
    if line.startswith(RECORD_KEY)
)
BODY = "# A memo\n\nOne rule, and a scope: mentioned in its text.\n"


def _memo(*front: str) -> str:
    return "---\n" + "\n".join(front) + f"\n---\n\n{BODY}"


DECLARING = {
    "scoped.md": _memo("type: feedback", SCOPE_LINE),
    "scoped-record.md": _memo(A_RECORD_LINE, SCOPE_LINE),
    "bad-scope.md": _memo("type: feedback", BAD_SCOPE_LINE),
}
OTHERS = {
    "plain.md": _memo("type: feedback"),
    "record.md": _memo(A_RECORD_LINE),
    "successor.md": _memo("supersedes: old.md"),
    "nested.md": _memo("type: feedback", "metadata:", f"  {SCOPE_LINE}"),
    "no-front-matter.md": BODY,
    "scoped.txt": _memo(SCOPE_LINE),
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_an_unchanged_memo_gains_its_scope_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "memos"
    folder.mkdir()
    for name, text in {**DECLARING, **OTHERS}.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")

    with LiteStore(tmp_path / "store" / "memory.db", dim=DIM) as store:
        indexer = Indexer(store, HashingEmbedder(dim=DIM))
        with monkeypatch.context() as old:
            old.setattr(index_fingerprint, "_declares_scope", lambda raw: False)
            old.setattr(
                index_module,
                "admit_rule_scope",
                lambda meta, source: {k: v for k, v in meta.items() if k != RULE_SCOPE_KEY},
            )
            first = indexer.index_path(folder)
        assert first.files == len(DECLARING) + len(OTHERS)
        assert not any(RULE_SCOPE_KEY in chunk.metadata for chunk in store.iter_chunks())

        second = indexer.index_path(folder)
        assert (second.files, second.skipped) == (len(DECLARING), len(OTHERS))
        scopes = {
            Path(chunk.source).name: chunk.metadata[RULE_SCOPE_KEY]
            for chunk in store.iter_chunks()
            if RULE_SCOPE_KEY in chunk.metadata
        }
        assert scopes == {"scoped.md": SCOPE, "scoped-record.md": SCOPE}

        third = indexer.index_path(folder)
        assert (third.files, third.skipped) == (0, len(DECLARING) + len(OTHERS))


def test_an_index_replaces_an_old_scope_on_the_next_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """See red_proofs.toml#rule-scope-repair-index-reuses-old-parser."""
    memo = tmp_path / "scoped.md"
    memo.write_text(_memo("scope: [docs,", "]"), encoding="utf-8", newline="\n")
    with LiteStore(tmp_path / "memory.db", dim=DIM) as store:
        indexer = Indexer(store, HashingEmbedder(dim=DIM))
        with monkeypatch.context() as old:
            old.setattr(index_fingerprint, "METADATA_RULE_VERSION", PREVIOUS_SCOPE_RULE)
            old.setattr(
                index_module, "admit_rule_scope", lambda meta, source: {**meta, RULE_SCOPE_KEY: "[docs,"},
            )
            assert indexer.index_path(memo).files == 1
        assert [chunk.metadata[RULE_SCOPE_KEY] for chunk in store.iter_chunks()] == ["[docs,"]

        assert indexer.index_path(memo).files == 1
        assert all(RULE_SCOPE_KEY not in chunk.metadata for chunk in store.iter_chunks())
        assert indexer.index_path(memo).skipped == 1


def test_a_generation_rejects_an_old_scope_but_can_reuse_a_current_record() -> None:
    """See red_proofs.toml#rule-scope-repair-generation-reuses-old-parser."""
    scope_versions = _metadata_rules_accepted("text/markdown", _memo("scope: [docs,", "]"))
    record_versions = _metadata_rules_accepted("text/markdown", _memo(A_RECORD_LINE))
    assert PREVIOUS_SCOPE_RULE not in scope_versions
    assert PREVIOUS_SCOPE_RULE in record_versions


@pytest.mark.parametrize("name", [name for name in OTHERS if name.endswith(".md")])
def test_a_memo_without_a_scope_keeps_the_body_hash_it_had(name: str) -> None:
    raw = OTHERS[name]
    before = _sha(f"{_sha(raw)}\x00{RECORD_RULE}") if name == "record.md" else _sha(raw)
    assert _body_derivation_hash(raw, _sha(raw)) == before


def test_a_scope_adds_its_term_after_the_record_term() -> None:
    raw = DECLARING["scoped-record.md"]
    record_term = _sha(f"{_sha(raw)}\x00{RECORD_RULE}")
    assert _body_derivation_hash(raw, _sha(raw)) == _sha(f"{record_term}\x00{NEW_RULE}")


def _store_as(manager: Any, generation: str, rule: str, stale: dict[str, object]) -> None:  # noqa: F811  # the imported fixture
    """Give a generation's chunks the metadata an earlier build stored: its rule, and no scope."""
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = (metadata - %s::text) || %s::jsonb "
            "WHERE tenant_id = %s AND generation_id = %s",
            (
                RULE_SCOPE_KEY,
                Jsonb({**stale, "metadata_rule_version": rule}),
                manager.tenant_id,
                generation,
            ),
        )


def _metadata(manager: Any, generation: str) -> dict[str, Any]:  # noqa: F811  # the imported fixture
    """The metadata of the one chunk a generation holds."""
    with manager._connect() as conn:
        (row,) = conn.execute(
            "SELECT metadata FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, generation),
        ).fetchall()
    return row[0]


def _rebuild(manager: Any, manifest: Any, reader: Any, sink: Any = None) -> tuple[str, int]:  # noqa: F811  # the imported fixture
    """Build the same manifest again: the new generation, and how many sources it reused."""
    generation = manager.create(manifest, _pipeline("model-a")).generation_id
    stats = manager.build(generation, reader, _Embedder(9), lambda text: [text], progress=sink)
    manager.validate(generation)
    return generation, stats.reused_objects


@requires_db
@pytest.mark.parametrize(
    ("front", "stored_rule", "reused"),
    [
        pytest.param(SCOPE_LINE, PRE_RECORD_RULE, 0, id="scope-pre-record"),
        pytest.param(SCOPE_LINE, RECORD_RULE, 0, id="scope-record"),
        pytest.param(SCOPE_LINE, NEW_RULE, 1, id="scope-new"),
        pytest.param(BAD_SCOPE_LINE, RECORD_RULE, 0, id="bad-scope-record"),
        pytest.param(BAD_SCOPE_LINE, NEW_RULE, 1, id="bad-scope-new"),
        pytest.param(f"{A_RECORD_LINE}\n{SCOPE_LINE}", RECORD_RULE, 0, id="both-record"),
        pytest.param(f"{A_RECORD_LINE}\n{SCOPE_LINE}", NEW_RULE, 1, id="both-new"),
        pytest.param(A_RECORD_LINE, PRE_RECORD_RULE, 0, id="record-pre-record"),
        pytest.param(A_RECORD_LINE, RECORD_RULE, 0, id="record-record"),
        pytest.param(A_RECORD_LINE, NEW_RULE, 1, id="record-new"),
        pytest.param("supersedes: old.md", PRE_RECORD_RULE, 0, id="supersedes-pre-record"),
        pytest.param("supersedes: old.md", RECORD_RULE, 0, id="supersedes-record"),
        pytest.param("supersedes: old.md", NEW_RULE, 1, id="supersedes-new"),
        pytest.param("type: project", PRE_RECORD_RULE, 1, id="neither-pre-record"),
        pytest.param("type: project", RECORD_RULE, 1, id="neither-record"),
        pytest.param(f"metadata:\n  {SCOPE_LINE}", RECORD_RULE, 1, id="nested-scope-record"),
    ],
)
def test_a_generation_reuses_only_what_the_rule_cannot_change(
    manager: Any, front: str, stored_rule: str, reused: int  # noqa: F811  # the imported fixture
) -> None:
    data = _memo(front).encode("utf-8")
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    scope = _metadata(manager, first).get(RULE_SCOPE_KEY)
    if stored_rule == NEW_RULE:
        _store_as(manager, first, stored_rule, {} if scope is None else {RULE_SCOPE_KEY: scope})
    else:
        _store_as(manager, first, stored_rule, {})

    second, second_reused = _rebuild(manager, manifest, reader)
    assert second_reused == reused
    served = _metadata(manager, second)
    assert served["metadata_rule_version"] == NEW_RULE
    assert served.get(RULE_SCOPE_KEY) == (SCOPE if SCOPE_LINE in front.split("\n") else None)

    assert _rebuild(manager, manifest, reader)[1] == 1, "the source was rebuilt more than once"


@requires_db
@pytest.mark.parametrize(
    ("front", "key", "stale", "current"),
    [
        pytest.param(
            "supersedes: [a/notes.md, b/notes.md]",
            SUPERSEDES,
            "a/notes.md",
            ["a/notes.md", "b/notes.md"],
            id="supersedes",
        ),
        pytest.param(
            f"{A_RECORD_LINE}\n{A_RECORD_LINE}",
            RECORD_KEY,
            EXPECTED[A_RECORD_MEMO],
            None,
            id="record",
        ),
    ],
)
def test_a_key_whose_reading_changed_under_the_record_rule_is_read_again(
    manager: Any, front: str, key: str, stale: object, current: object  # noqa: F811  # the imported fixture
) -> None:
    """`stale` is what the code stored before #1766 (`supersedes`) and #1064 (a repeated record)."""
    data = _memo(front).encode("utf-8")
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    _store_as(manager, first, RECORD_RULE, {key: stale})

    second, _ = _rebuild(manager, manifest, reader)
    assert _metadata(manager, second).get(key) == current


@requires_db
def test_a_text_object_is_reused_whatever_its_first_lines_say(manager: Any) -> None:  # noqa: F811  # the imported fixture
    data = _memo(SCOPE_LINE).encode("utf-8")
    manifest = _manifest(manager.tenant_id, data)
    manifest = replace(
        manifest, objects=tuple(replace(entry, media_type="text/plain") for entry in manifest.objects)
    )
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    _store_as(manager, first, RECORD_RULE, {})

    assert _rebuild(manager, manifest, reader)[1] == 1


def test_a_markdown_text_not_read_yet_is_never_reused_on_a_guess() -> None:
    assert _metadata_rules_accepted("text/markdown", None) == (NEW_RULE,)


@requires_db
@pytest.mark.parametrize("stored_rule", [PRE_RECORD_RULE, RECORD_RULE, NEW_RULE])
def test_the_build_plan_counts_chunks_from_the_previous_rule_as_reusable(
    manager: Any, stored_rule: str  # noqa: F811  # the imported fixture
) -> None:
    data = _memo("type: project").encode("utf-8")
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    _store_as(manager, first, stored_rule, {})

    sink = _RecordingSink([])
    _rebuild(manager, manifest, reader, sink)
    assert sink.plan is not None
    assert (sink.plan.reusable, sink.plan.total) == (1, 1)
