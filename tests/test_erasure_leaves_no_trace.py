"""A forgotten memo leaves no byte of its text anywhere the store keeps data (M5).

Invariant: after `recall forget <source> --yes` on a lite store, a canary string that only the
forgotten memo held appears in no file under the store's directory or the memo folder's sidecars:
not in a table, a WAL frame, a freed page, an FTS segment, calibration evidence, an evidence card
or a fact value. The memo is first driven through the paths that derive data from it (indexing, the
stated-fact reconcile, a calibration fit, the semantic graph, the atomic rescue, the compiled graph,
the embedding cache, a trusted search that mints cards, a fact application).

A scan sees only what those paths built, and a vector holds no readable text. So two more things are
checked: with every memo forgotten, each table holds no row and each vector file no vector, unless
`_KEEPS_ROWS` says why; and `test_every_store_the_write_path_can_create_is_covered` reads the source
for every table and file the write path can create, and fails on one that is neither built here nor
listed with its reason in `_NOT_BUILT_TABLES` or `_FILE_WRITERS`.

Why this shape: CCA's `race` and `data-integrity` classes hold 22 confirmed P1/P2 RE-call findings
(2026-11-04) where forget left memo text behind (calibration evidence, freed pages, outbox replay,
receipts, cards) or a concurrent writer put it back. Each was fixed and tested where it was found;
nothing checked the whole store, so each new derived store was a new place to leave residue.

The negative control is the same scan before the forget: it must find the canary, or the scan is
reading the wrong files.

Scope: a lite store, the one store a test can read byte for byte; the same paths on PostgreSQL are
not covered here. It checks what forget leaves at the end, not the ordering of a writer that runs
concurrently with it.

Red proof (2026-11-05), each restored afterwards, both failing in the final `== []` assertion with
`store/memory.db` holding the canary:

- `LiteStore.delete_sources` with its `calibration_evidence` delete made a no-op (`WHERE 0 AND`):
  the fit's questions, built from the forgotten headings, stayed.
- `recall.fact_retraction`'s `redact()` returning 0 without redacting: the forgotten fact's value
  stayed in the ledger and the current-fact tables.
"""

from __future__ import annotations

import ast
import functools
import importlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from recall.cache import default_cache
from recall.compiled_graph import service
from recall.embeddings import resolve_embedder
from recall.evidence import cards_from_trusted_result
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.atomic import ensure_rescue_artifact
from recall.lite.store import LiteStoreError
from recall.lite.calibration import ensure_calibrated
from recall.application.evidence_cards import register_evidence_cards
from recall.application.retrieval import _retrieve_trusted
from tests.test_compiled_graph_lite_hooks import _cite_first_anchor, _compile_env
from tests.test_lite_atomic_rescue import _env
from tests.test_lite_calibration import _NOUNS, DIM, ContentWordEmbedder, _word
from tests.test_lite_cli import _run
from tests.test_wheel_import_closure import ROOT, _first_party, _imported_names, _module_name, _resolve

#: Its own Porter stem, and the only indexed term with its first letter: the full-text index stores
#: stems (`tokenize='porter unicode61'`), and FTS5 leaves out the prefix a term shares with the term
#: before it, so a scan for any other word can miss the index's copy.
CANARY = "xqzerasurecanark"
HASHING_DIM = resolve_embedder("hashing", env={}).dim
#: The fact the canary memo states. Its value is the canary, so every ledger row, card and current
#: fact derived from it carries the canary too.
CLAIM = {"namespace": "memory", "subject": "user", "predicate": "drink", "object": CANARY}

#: Where a write to a Lite store starts. A store added later is imported from one of these.
_WRITE_PATH = ("recall/index.py", "recall/lite/atomic.py", "recall/lite/refresh.py", "recall/memory_lifecycle.py")

#: Tables that may hold rows once every memo is forgotten. The byte scan still covers their text.
_KEEPS_ROWS = {
    "meta": "the store's own versions and settings",
    "cache_meta": "the embedding cache's schema version",
    "store_meta": "the view store's schema version",
    "calibrations": "thresholds and counts of the fit; its questions are in calibration_evidence",
    "audit_events": "names what was forgotten, so a refresh does not index the file again",
    "recall_fact_ledger_events": "append-only: the event stays and its value is redacted",
    "recall_fact_current_events": "ids and types of ledger events, never a value",
    "recall_fact_redactions": "the record of the redaction itself",
    "recall_evidence_cards": "the card stays for the ledger event that cites it, with its text redacted",
}

#: Tables the write path can create that `_derive_everything` leaves empty, and why that is enough.
_NOT_BUILT_TABLES = {
    "audit_events": "filled by the forget itself, before the final scan",
    "recall_fact_redactions": "filled by the forget itself, before the final scan",
    "pruned_supersession_holds": "file names and claim targets, never memo text",
    "recall_redaction_session": "holds a row only inside a redaction's own transaction",
    "recall_fact_current_state": "one mode flag per tenant",
    "recall_fact_probe_reservations": "a probe's name and a time",
    "recall_fact_observations": "tests/test_fact_observation_erasure.py",
    "recall_fact_materialization_outbox": "tests/test_fact_outbox_erasure.py",
    "recall_idempotency_receipts": "tests/test_fact_redaction.py",
    "recall_schema_versions": "PostgreSQL only",
    "recall_schema_migrations": "PostgreSQL only",
    "fts5_probe": "created in a :memory: database to test for FTS5",
    "temp.query_terms": "a temporary table of the question, never of a memo",
    "temp.query_vocab": "a temporary table of the question, never of a memo",
    "edits": "written by a person's edit in the dashboard, beside the memo files, which forget keeps",
    "edit_recovery": "written by a person's edit in the dashboard, beside the memo files, which forget keeps",
    "stale_reports": "written by an agent's report, beside the memo files, which forget keeps",
    "rejected_claims": "written by a person's rejection, beside the memo files, which forget keeps",
    "answers": "written by the supersession arbiter's own run, never by a write to the store",
    "extraction_entries": "written by an extraction run given a cache path, never by a write to the store",
}

#: Modules the write path reaches that write files themselves: a glob under the store's directory
#: that must match before the forget, or why the module leaves nothing of a memo in the store.
_FILE_WRITERS = {
    "recall/atomic_artifact.py": "glob:atomic/store-*/lite-*/matrix.npy",
    "recall/compiled_graph/artifact.py": "glob:compiled/tenant-*/cg-*/vectors.npy",
    "recall/compiled_graph/service.py": "glob:compiled/tenant-*/compile-cache.sqlite",
    "recall/lite/writer_lock.py": "glob:memory.db.lanes/write.seq",
    "recall/state_dir.py": "a .gitignore",
    "recall/atomic_write.py": "the helper the other writers call",
    "recall/application/memo_edit.py": "rewrites the memo file, which forget keeps",
    "recall/rewrite.py": "rewrites the memo file, which forget keeps",
    "recall/calibration.py": "thresholds and counts, never memo text",
    "recall/extraction.py": "a temporary directory removed when the conversion ends",
    "recall/generation_rescue_store.py": "PostgreSQL only",
    "recall/lite/memo_requests.py": "tests/test_memo_journal_forget_paths.py",
    "recall/lite/refresh.py": "names, sizes and times of the memo files",
    "recall/records_files.py": "the auditor brief hook's cache of the memo files, which forget keeps",
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")


def _holding_the_canary(roots: list[Path], skip: set[Path]) -> list[str]:
    """Every file under `roots`, other than `skip`, whose raw bytes hold the canary."""
    found = []
    for root in roots:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if path.resolve() in skip:
                continue
            if CANARY.encode() in path.read_bytes():
                found.append(path.relative_to(root.parent).as_posix())
    return found


def _table_rows(root: Path) -> dict[str, int]:
    """The row count of every table in every SQLite file under `root`; same-named tables add up."""
    rows: dict[str, int] = {}
    for path in (p for p in root.rglob("*") if p.is_file()):
        if path.read_bytes()[:15] != b"SQLite format 3":
            continue
        with closing(sqlite3.connect(path)) as conn:
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
                count = conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                rows[name] = rows.get(name, 0) + count
    return rows


def _writes_a_file(call: ast.Call) -> bool:
    called = ast.unparse(call.func)
    name = called.rsplit(".", 1)[-1]
    if name in {"write_text", "write_bytes"} or name.startswith(("atomic_write", "atomic_create")):
        return True
    if called in {"np.save", "np.savez", "np.savez_compressed"}:
        return True
    arguments = [*call.args, *(keyword.value for keyword in call.keywords if keyword.arg == "mode")]
    modes = [a.value for a in arguments if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return name in {"open", "fdopen"} and any(re.fullmatch(r"[wax]b?[+]?|rb?[+]b?", mode) for mode in modes)


@functools.cache
def _what_the_write_path_can_create() -> tuple[dict[str, str], set[str]]:
    """Every table declared, with the file declaring it, and every file that writes files, among the
    modules reachable by import from `_WRITE_PATH`."""
    first_party, queue = _first_party(), list(_WRITE_PATH)
    seen: set[str] = set()
    tables: dict[str, str] = {}
    writers: set[str] = set()
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        source = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        module, is_package = _module_name(ROOT / rel)
        names = [name for _, name in _imported_names(tree, module, is_package)]
        queue += [found for name in names if (found := _resolve(name, first_party))]
        for name in re.findall(r"CREATE (?:VIRTUAL )?TABLE (?:IF NOT EXISTS )?([\w.]+|{\w+})(?: USING|\s*\()", source):
            if name.startswith("{"):
                name = getattr(importlib.import_module(module), name[1:-1])
            tables[name] = rel
        if any(isinstance(node, ast.Call) and _writes_a_file(node) for node in ast.walk(tree)):
            writers.add(rel)
    return tables, writers


def _derive_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """49 memos holding the canary, one of which states a fact whose value is the canary: indexed,
    calibrated, searched into cards, and the fact applied. Returns the memo folder, the store file
    and the fact memo."""
    folder = tmp_path / "mem"
    folder.mkdir()
    # Every heading holds the canary, so the calibration fit's questions, built from headings,
    # carry it whichever memos the fit samples.
    for i in range(48):
        subject, part, crew = _word(i, 1), _NOUNS[i % len(_NOUNS)], _word(i, 2)
        # One claim, so the semantic graph holds a relation too.
        claim = "---\nsupersedes: memo-000.md\n---\n" if i == 47 else ""
        (folder / f"memo-{i:03d}.md").write_text(
            f"{claim}# The {subject} {part} {CANARY}\n\nThe {subject} {part} is serviced by the {crew} team.\n",
            encoding="utf-8",
        )
    graph = json.dumps({"facts": [CLAIM]})
    memo = folder / "user-drink.md"
    memo.write_text(
        f"---\nrecall_graph: {graph}\n---\n# The user drink {CANARY}\n\n"
        f"The user drink {CANARY}, every morning.\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "store" / "memory.db"
    store_path.parent.mkdir()
    monkeypatch.setattr(service, "urllib_transport", _cite_first_anchor)
    optional = {**_env(store_path.parent / "atomic"), **_compile_env(store_path.parent / "compiled"),
                "RECALL_EMBED_CACHE": str(store_path.parent / "embeddings.sqlite")}
    for name, value in optional.items():
        monkeypatch.setenv(name, value)
    embedder = ContentWordEmbedder()
    with LiteStore(store_path, dim=DIM) as store:
        with default_cache() as cache:
            Indexer(store, embedder, cache=cache, env={}).index_path(folder)
        ensure_calibrated(store, embedder)
        store.rebuild_semantic_graph()
        built = ensure_rescue_artifact(store, embedder)
        assert built is not None and built.manifest is not None, built
        retrieval = _retrieve_trusted(
            store, embedder, f"user drink {CANARY}", source=None, k=5, calibration=None, policy=None
        )
        cards = cards_from_trusted_result(retrieval.result)
        assert cards, "the trusted search minted no card for the canary memo"
        register_evidence_cards(cards, store=store)
        generation = store.generation_id
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "cards.json").write_text(json.dumps([c.to_payload() for c in cards]), encoding="utf-8")
    (inputs / "claim.json").write_text(json.dumps(CLAIM), encoding="utf-8")
    # `forget` imports `_make_embedder` by name, so the CLI's own copies are patched as well; without
    # it forget builds the default embedder, which needs an extra CI does not install. The copies are
    # patched first: resolving it may be its first import, which must bind the real factory, not
    # this patch (`test_the_cli_embedder_patch_does_not_outlive_the_test`).
    for module in (*_CLI_COPIES, "recall.cli_commands._shared"):
        monkeypatch.setattr(f"{module}._make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    dsn = "sqlite:///" + store_path.as_posix()
    applied = _run(["--dsn", dsn, "provenance", "apply", "--claim", str(inputs / "claim.json"),
                    "--cards", str(inputs / "cards.json"), "--request-id", "r1", "--generation", generation])
    assert json.loads(applied)["decision_code"] == "APPLIED", applied
    return folder, store_path, memo


_CLI_COPIES = ("recall.cli_commands.index_cmd", "recall.cli_commands.search_cmd", "recall.cli_commands.erasure")


def test_a_forgotten_memo_leaves_no_byte_of_its_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#erasure-trace-index-merged-before-the-deletes,
    red_proofs.toml#erasure-trace-index-terms-kept, red_proofs.toml#erasure-trace-rescue-matrix-kept,
    red_proofs.toml#erasure-trace-view-rows-kept"""
    folder, store_path, memo = _derive_everything(tmp_path, monkeypatch)
    roots = [store_path.parent, folder]
    skip = {p.resolve() for p in folder.glob("*.md")}  # the memo files themselves, which forget keeps
    assert _holding_the_canary(roots, skip), "negative control: the scan saw no canary before the forget"
    with closing(sqlite3.connect(store_path)) as conn:
        terms = {term for (term,) in conn.execute("SELECT term FROM chunks_vocab") if term[0] == CANARY[0]}
    assert terms == {CANARY}, "positive control: the index does not store the canary whole in every segment"

    dsn = "sqlite:///" + store_path.as_posix()
    sources = [str(path.resolve()) for path in sorted(folder.glob("*.md"))]
    done = _run(["--dsn", dsn, "forget", *sources, "--yes"])
    assert f"from {len(sources)} source(s)" in done, done
    with LiteStore(store_path, dim=DIM) as store:
        assert store.checkpoint()

    assert _holding_the_canary(roots, skip) == []
    rows = _table_rows(store_path.parent)
    # FTS5 and SQLite keep bookkeeping rows of their own. The scan above covers the index's text: by the
    # positive control, every segment that holds the canary holds its bytes whole.
    left = {n: c for n, c in rows.items() if c and n not in _KEEPS_ROWS and not re.match("chunks_fts_|sqlite_", n)}
    assert left == {}, "rows derived from forgotten memos are left"
    vectors = {p.relative_to(tmp_path).as_posix(): np.load(p).size for p in store_path.parent.rglob("*.npy")}
    assert not any(vectors.values()), f"vectors of forgotten memos are left: {vectors}"


def test_every_store_the_write_path_can_create_is_covered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A table or file writer added to the write path is built by `_derive_everything`, or listed
    with the reason it needs no scan.

    Failure mode: three stores were added after the scan above was written, and it passed over each
    one because nothing told it that they existed. red_proofs.toml#erasure-trace-table-unlisted,
    red_proofs.toml#erasure-trace-file-writer-unlisted
    """
    _, store_path, _ = _derive_everything(tmp_path, monkeypatch)
    rows = _table_rows(store_path.parent)
    tables, writers = _what_the_write_path_can_create()

    uncovered = {name: rel for name, rel in tables.items() if not rows.get(name) and name not in _NOT_BUILT_TABLES}
    assert uncovered == {}, "fill each table in _derive_everything, or say in _NOT_BUILT_TABLES why it needs no scan"
    assert writers - set(_FILE_WRITERS) == set(), (
        "build each module's file in _derive_everything, or say in _FILE_WRITERS why it needs no scan"
    )
    globs = {rel: how.removeprefix("glob:") for rel, how in _FILE_WRITERS.items() if how.startswith("glob:")}
    absent = [rel for rel, pattern in globs.items() if not list(store_path.parent.glob(pattern))]
    assert absent == [], "listed as built, but _derive_everything wrote no such file"


def test_the_store_lists_name_only_what_exists() -> None:
    """An entry whose table, module or cited test is gone is removed rather than kept as cover.
    red_proofs.toml#erasure-trace-list-names-a-gone-table"""
    tables, writers = _what_the_write_path_can_create()
    assert (set(_NOT_BUILT_TABLES) | set(_KEEPS_ROWS)) - set(tables) == set()
    assert set(_FILE_WRITERS) - writers == set()
    cited = [how for how in (*_NOT_BUILT_TABLES.values(), *_FILE_WRITERS.values()) if how.startswith("tests/")]
    assert [name for name in cited if not (ROOT / name).is_file()] == []


def test_the_cli_embedder_patch_does_not_outlive_the_test(tmp_path: Path) -> None:
    """Once the patches are undone, `recall --embedder hashing index` builds a hashing store again.

    Failure mode: patching `_shared` before a CLI command module was first imported let that import bind
    the patch as its own `_make_embedder`, so the undo "restored" the patch, and every later
    `--embedder hashing` in the process built this file's 2048-dimension embedder. Five tests of
    `tests/test_erasure_authorization.py` failed after this file in one serial run, opening such a
    store as the 64-dimension hashing store they had indexed; this test does what they do.
    red_proofs.toml#erasure-trace-patch-undone
    """
    (tmp_path / "patched").mkdir()
    package = importlib.import_module("recall.cli_commands")
    for module in _CLI_COPIES:
        importlib.import_module(module)
    with pytest.MonkeyPatch.context() as fresh:
        # An earlier test may already have imported them, and the defect shows only on a first
        # import, so this test imports them afresh and puts the earlier modules back when done.
        # monkeypatch resolves a dotted target through the package attribute, so both go.
        for module in _CLI_COPIES:
            fresh.delitem(sys.modules, module)
            fresh.delattr(package, module.rsplit(".", 1)[1])
        with pytest.MonkeyPatch.context() as patch:
            _derive_everything(tmp_path / "patched", patch)
        folder = tmp_path / "later"
        folder.mkdir()
        (folder / "note.md").write_text("# Note\n\nA later test's memo.\n", encoding="utf-8")
        store_path = tmp_path / "later-store" / "memory.db"
        _run(["--embedder", "hashing", "--dsn", "sqlite:///" + store_path.as_posix(), "index", str(folder)])
        try:
            with LiteStore(store_path, dim=HASHING_DIM):
                refused = ""
        except LiteStoreError as error:
            refused = str(error)
        assert refused == ""
        for module in _CLI_COPIES:
            assert sys.modules[module]._make_embedder.__name__ == "_make_embedder", module
