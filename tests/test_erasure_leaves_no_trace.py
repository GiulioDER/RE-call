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
for every table the write path can create and every function of it that writes a file by a call
`_writes_a_file` knows. It fails on a table neither built here nor listed with its reason in
`_NOT_BUILT_TABLES`, and on a function whose number of such calls is not the one in `_FILE_WRITERS`.
It counts calls; it does not read what each one writes.

Why this shape: CCA's `race` and `data-integrity` classes hold 22 confirmed P1/P2 RE-call findings
(2026-11-04) where forget left memo text behind (calibration evidence, freed pages, outbox replay,
receipts, cards) or a concurrent writer put it back. Each was fixed and tested where it was found;
nothing checked the whole store, so each new derived store was a new place to leave residue.

The negative control is the same scan before the forget: it must find the canary, or the scan is
reading the wrong files.

Scope: a lite store, the one store a test can read byte for byte; the same paths on PostgreSQL are
not covered here. It checks what forget leaves at the end, not the ordering of a writer that runs
concurrently with it. A table or file that the lists below give as not covered is outside this test.
A value a probe measured is not the memo's text, and a source forget keeps it
(`recall_fact_observations`).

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
import itertools
import json
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterator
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

#: The library's index, refresh and forget paths, and the MCP server's index and ingest tools, start
#: at one of these. A store written only from elsewhere is not seen.
_WRITE_PATH = (
    "recall/index.py", "recall/lite/atomic.py", "recall/lite/refresh.py",
    "recall/memory_lifecycle.py", "recall_mcp/server_ingest.py",
)

#: Tables that may hold rows once every memo is forgotten. The byte scan still covers their text.
_KEEPS_ROWS = {
    "meta": "the store's own versions and settings",
    "cache_meta": "a count of vector bytes written since the embedding cache's size was last checked",
    "store_meta": "the view store's schema version",
    "calibrations": "thresholds and counts of the fit; its questions are in calibration_evidence",
    "audit_events": "the audit log; its rows here are the ones `recall forget` writes: its records "
    "of the sources it was given, some of which keep a refresh from indexing the file again",
    "recall_fact_ledger_events": "append-only: the event stays and its value is redacted",
    "recall_fact_current_events": "ids and types of ledger events, never a value",
    "recall_fact_redactions": "the record of the redaction itself",
    "recall_evidence_cards": "the card stays for the ledger event that cites it, with its text redacted",
}

#: Tables the write path can create that `_derive_everything` leaves empty, and why, or that this
#: test does not cover them.
_NOT_BUILT_TABLES = {
    "audit_events": "filled by the forget itself, before the final scan; this test does not cover "
    "the log's other events",
    "recall_fact_redactions": "filled by the forget itself, before the final scan",
    "pruned_supersession_holds": "file names and claim targets, never memo text",
    "recall_redaction_session": "holds a row only inside a redaction's own transaction",
    "recall_fact_current_state": "one mode flag per tenant",
    "recall_fact_probe_reservations": "a probe's name and a time",
    "recall_fact_observations": "values a probe measured, which a source forget leaves alone "
    "(docs/PRODUCTION.md)",
    "recall_fact_materialization_outbox": "tests/test_fact_outbox_erasure.py",
    "recall_idempotency_receipts": "tests/test_fact_redaction.py",
    "recall_schema_versions": "PostgreSQL only",
    "recall_schema_migrations": "PostgreSQL only",
    "fts5_probe": "created in a :memory: database to test for FTS5",
    "temp.query_terms": "a temporary table of the question, never of a memo",
    "temp.query_vocab": "a temporary table of the question, never of a memo",
    "edits": "the dashboard's record of a person's memo edits, which this test does not cover",
    "edit_recovery": "an unfinished edit in the same record, which this test does not cover",
    "stale_reports": "claims that one memo replaces another, from an agent's report or a lite "
    "refresh, which this test does not cover",
    "rejected_claims": "written by a person's rejection, beside the memo files, which forget keeps",
    "answers": "written by the supersession arbiter's own run, never by a write to the store",
    "extraction_entries": "written by an extraction run given a cache path, never by a write to the store",
}

#: Functions the write path reaches that write files themselves, as `module::dotted name`: how many
#: calls in each write a file, and a glob under the store's directory that must match before the
#: forget, or what the function writes, when this test does not require its file to exist.
_FILE_WRITERS: dict[str, tuple[int, str]] = {
    "recall/atomic_artifact.py::write_atomic_rescue_artifact": (
        2, "glob:atomic/store-*/lite-*/matrix.npy",
    ),
    "recall/atomic_artifact.py::_write_durable": (1, "glob:atomic/store-*/lite-*/views.json"),
    "recall/compiled_graph/artifact.py::write_artifact": (
        4, "glob:compiled/tenant-*/cg-*/vectors.npy",
    ),
    "recall/compiled_graph/service.py::ensure_compiled_graph": (
        1, "the backoff file, which names the kind of stop that ended a build",
    ),
    "recall/compiled_graph/service.py::_erase_folder": (1, "the erasure epoch, a random id"),
    "recall/compiled_graph/cache.py::CompileCache.__init__": (
        1, "glob:compiled/tenant-*/compile-cache.sqlite",
    ),
    "recall/lite/writer_lock.py::_open": (
        1, "the lanes' empty lock files, and tickets of ids, process, purpose and time",
    ),
    "recall/lite/writer_lock.py::_ticket_alive": (1, "no bytes: it tests a ticket's lock"),
    "recall/lite/writer_lock.py::_next_seq": (1, "glob:memory.db.lanes/write.seq"),
    "recall/lite/writer_lock.py::_acquire": (1, "the holder's ids, process, purpose and times"),
    "recall/state_dir.py::write_ignore": (1, "a .gitignore"),
    "recall/atomic_write.py::atomic_publish_bytes": (3, "the helper the other writers call"),
    "recall/atomic_write.py::_open_output_lock": (
        1, "an empty lock file that stays beside the target",
    ),
    "recall/atomic_write.py::_manifest_output_lock": (
        1, "the same empty lock file, opened by _open_output_lock",
    ),
    "recall/atomic_write.py::_preserve_output_metadata": (
        1, "no bytes: it opens the target to read its owner, mode and attributes",
    ),
    "recall/atomic_write.py::_new_stage": (1, "an empty file, which _staged_bytes fills"),
    "recall/atomic_write.py::_staged_bytes": (1, "the helper the other writers call"),
    "recall/atomic_view_store.py::AtomicViewStore.erase_digests": (
        1, "the lock file its erasures take turns on, which holds no bytes",
    ),
    "recall/calibration_v2_bundle.py::write_calibration_bundle": (
        1, "an export to a path the caller names",
    ),
    "recall/application/memo_edit.py::EditLedger.replace": (
        2, "rewrites the memo file, for a person's edit in the dashboard",
    ),
    "recall/rewrite.py::apply_rewrite": (1, "rewrites the memo file, which forget keeps"),
    "recall/calibration.py::_write_payload": (1, "thresholds and counts, never memo text"),
    "recall/desktop/uploads.py::stage_uploads": (
        1, "a copy of each uploaded file, which this test does not cover",
    ),
    "recall/extraction.py::_bounded_office_package": (
        2, "a temporary file removed when the package is closed",
    ),
    "recall/extraction.py::_libreoffice_profile": (
        1, "a LibreOffice profile in the system temporary directory, kept for reuse and removed "
        "when the process exits",
    ),
    "recall/extraction.py::_extract_with_libreoffice": (
        2, "a temporary directory removed when the conversion ends",
    ),
    "recall/generation_rescue_store.py::build_lock": (1, "PostgreSQL only"),
    "recall/generation_rescue_store.py::set_build_backoff": (1, "PostgreSQL only"),
    "recall/image_evidence.py::_write_original": (
        1, "a remembered image's original, which this test does not cover",
    ),
    "recall/image_evidence.py::_open_original": (
        1, "no bytes: it opens an image's original to read it",
    ),
    "recall/lite/memo_requests.py::_save": (1, "tests/test_memo_journal_forget_paths.py"),
    "recall/lite/memo_requests.py::_create_exclusive": (
        2, "the memo file itself, which `recall forget` keeps",
    ),
    "recall/lite/memo_requests.py::_create": (
        2, "a staged copy published as the memo file, which `recall forget` keeps",
    ),
    "recall/lite/refresh.py::_write_state": (
        1, "the refresh's state file: a digest of the memo files' names, sizes and times, the "
        "folder paths and the last run's report",
    ),
    "recall/records_files.py::_append_cache_delta": (
        1, "the auditor brief hook's cache of the memo files, which forget keeps",
    ),
    "recall/records_files.py::_write_cache_file": (
        2, "the auditor brief hook's cache of the memo files, which forget keeps",
    ),
}

#: A table FTS5 or SQLite makes for itself; no CREATE TABLE in the source names it.
_INTERNAL_TABLE = re.compile("chunks_fts_|sqlite_")
#: The pattern reads `name` only when it is ASCII letters, digits, underscores, dots and `{...}`,
#: bare or in one pair of quotes or brackets, and `(`, AS or USING comes next. A name it does not
#: read is None.
_CREATE_TABLE = re.compile(
    r"\bCREATE\s+(?:(?:TEMP|TEMPORARY|VIRTUAL)\s+)?TABLE\b(?:\s+IF\s+NOT\s+EXISTS\b)?"
    r"\s*(?:(?P<quote>[\"'`])|(?P<bracket>\[))?"
    r"(?P<name>(?:[\w.]|{[^}]*})+"
    r"(?=(?(quote)(?P=quote)|(?(bracket)\]))(?:\s*\(|\s+(?:AS|USING)\b)))?",
    re.IGNORECASE | re.ASCII,
)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE",
        "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", "RECALL_COMPILED_GRAPH_MODE_BY_TENANT",
        "RECALL_SOURCE_POLICY_FILE",
    ):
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


#: Calls counted as writing a file whatever their arguments, by the last part of the name.
_WRITER_NAMES = {
    "write_text", "write_bytes", "tofile", "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile",
    "mkstemp", "mkdtemp", "TemporaryDirectory", "copy2", "copyfile", "copyfileobj", "copytree", "touch",
}
_WRITER_PREFIXES = ("atomic_write", "atomic_create", "atomic_publish")
#: The same, by the full name, where the last part alone is an everyday word.
_WRITER_CALLS = {"os.write", "shutil.copy", "shutil.move"}
#: Every spelling of a mode `open` accepts: one of r, w, a and x, with b or t, and +, in any order.
_MODES = {
    "".join(letters)
    for parts in itertools.product("rwax", ("", "b", "t"), ("", "+"))
    for letters in itertools.permutations("".join(parts))
}
#: The `os.open` flags that leave the file as it is.
_READ_FLAGS = {
    f"os.O_{flag}"
    for flag in ("RDONLY", "BINARY", "NOINHERIT", "NOFOLLOW", "CLOEXEC", "DIRECTORY", "NONBLOCK", "NOCTTY")
}


def _argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    named = [k.value for k in call.keywords if k.arg == keyword]
    return next(iter([*named, *call.args[position : position + 1]]), None)


def _opens_to_write(call: ast.Call, called: str) -> bool:
    """Whether an `open` or `fdopen` call has a mode that writes, or one the source does not spell out."""
    mode = _argument(call, 1, "mode")
    if called in {"open", "io.open", "fdopen", "os.fdopen"} or any(k.arg == "mode" for k in call.keywords):
        if not isinstance(mode, ast.Constant):
            return mode is not None
        spelled = [mode.value]
    else:
        # A method takes the mode first (`path.open("a")`) or after a name (`archive.open("a", "r")`).
        spelled = [a.value for a in call.args[:2] if isinstance(a, ast.Constant)]
    modes = [value for value in spelled if value in _MODES]
    return bool(modes) and not set(modes[-1]).isdisjoint("wax+")


def _writes_a_file(call: ast.Call) -> bool:
    """Whether the call counts as writing a file, by the names above and its mode or flags.

    `os.replace`, `os.rename` and `os.link` are left out because they move a file whose writing is seen,
    and `sqlite3.connect` because its tables are read from their CREATE TABLE.
    """
    called = ast.unparse(call.func)
    name = called.rsplit(".", 1)[-1]
    if name in _WRITER_NAMES or called in _WRITER_CALLS or name.startswith(_WRITER_PREFIXES):
        return True
    if called.startswith(("np.save", "numpy.save")):
        return True
    if called == "os.open":
        flags = _argument(call, 1, "flags")
        return flags is None or not set(ast.unparse(flags).split(" | ")) <= _READ_FLAGS
    if name in {"memmap", "open_memmap"}:
        mode = _argument(call, 2 if name == "memmap" else 1, "mode")
        return not (isinstance(mode, ast.Constant) and mode.value in {"r", "c", "readonly", "copyonwrite"})
    return name in {"open", "fdopen"} and _opens_to_write(call, called)


def _write_calls(node: ast.AST, scope: str = "") -> Iterator[str]:
    """The dotted name of the definition around each call under `node` that writes a file."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Call) and _writes_a_file(child):
            yield scope or "<module>"
        defines = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        yield from _write_calls(child, f"{scope}.{child.name}".lstrip(".") if defines else scope)


def _rendered(node: ast.expr) -> str:
    """The text of a string as an f-string writes it: a value in braces, a literal brace doubled."""
    if isinstance(node, ast.JoinedStr):
        return "".join(_rendered(piece) for piece in node.values)
    if isinstance(node, ast.FormattedValue):
        conversion = f"!{chr(node.conversion)}" if node.conversion != -1 else ""
        spec = f":{_rendered(node.format_spec)}" if node.format_spec else ""
        return f"{{{ast.unparse(node.value)}{conversion}{spec}}}"
    assert isinstance(node, ast.Constant)
    return str(node.value).replace("{", "{{").replace("}", "}}")


def _strings(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """The line and text of each string in `tree` but one that is a statement of its own, as a
    docstring is, with adjacent literals joined."""
    nodes = list(ast.walk(tree))
    skip = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
    joined = [node for node in nodes if isinstance(node, ast.JoinedStr)]
    skip |= {id(piece) for node in joined for piece in node.values}
    for node in nodes:
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr) or (
            isinstance(node, ast.Constant) and isinstance(node.value, str)
        ):
            yield node.lineno, _rendered(node)


def _declared_tables(tree: ast.Module, module: str) -> Iterator[tuple[int, str | None]]:
    """The line where its string starts, and the name, of each table that a string in `tree` creates.
    A name that is one plain `{CONSTANT}` is looked up in `module`; one that cannot be read is None."""
    for line, text in _strings(tree):
        for found in _CREATE_TABLE.finditer(text):
            name = found["name"]
            if name and re.fullmatch(r"{\w+}", name):
                name = getattr(importlib.import_module(module), name[1:-1], None)
            yield line, name if isinstance(name, str) and "{" not in name else None


@functools.cache
def _what_the_write_path_can_create() -> tuple[dict[str, list[str]], Counter[str]]:
    """Every table declared, with the file of each statement declaring it, and how many calls write
    a file in each function that has one, among the modules reachable by import from `_WRITE_PATH`.
    A table whose name cannot be read is entered under the file and the line where its string starts."""
    first_party, queue = _first_party(), list(_WRITE_PATH)
    seen: set[str] = set()
    tables: dict[str, list[str]] = {}
    writers: Counter[str] = Counter()
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        module, is_package = _module_name(ROOT / rel)
        names = [name for _, name in _imported_names(tree, module, is_package)]
        queue += [found for name in names if (found := _resolve(name, first_party))]
        for line, name in _declared_tables(tree, module):
            tables.setdefault(name or f"unreadable table name at {rel}:{line}", []).append(rel)
        writers.update(f"{rel}::{name}" for name in _write_calls(tree))
    return tables, writers


def _derive_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """49 memos holding the canary, one of which states a fact whose value is the canary: indexed
    through the embedding cache, calibrated, its semantic graph built, its atomic rescue built
    (`ensure_rescue_artifact` builds the compiled graph too), searched into cards, and the fact
    applied. Returns the memo folder, the store file and the fact memo."""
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
        compiled = list(store_path.parent.glob("compiled/tenant-*/cg-*/vectors.npy"))
        assert compiled, "the compiled graph was not built"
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
    _patch_cli_embedder(monkeypatch)
    dsn = "sqlite:///" + store_path.as_posix()
    applied = _run(["--dsn", dsn, "provenance", "apply", "--claim", str(inputs / "claim.json"),
                    "--cards", str(inputs / "cards.json"), "--request-id", "r1", "--generation", generation])
    assert json.loads(applied)["decision_code"] == "APPLIED", applied
    return folder, store_path, memo


_CLI_COPIES = ("recall.cli_commands.index_cmd", "recall.cli_commands.search_cmd", "recall.cli_commands.erasure")


def _patch_cli_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    # `forget` imports `_make_embedder` by name, so the CLI's own copies are patched as well; without
    # it forget builds the default embedder, which needs an extra CI does not install. The copies are
    # patched first: resolving it may be its first import, which must bind the real factory, not
    # this patch (`test_the_cli_embedder_patch_does_not_outlive_the_test`).
    for module in (*_CLI_COPIES, "recall.cli_commands._shared"):
        monkeypatch.setattr(f"{module}._make_embedder", lambda *_a, **_k: ContentWordEmbedder())


def test_a_forgotten_memo_leaves_no_byte_of_its_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#erasure-trace-compiled-graph-not-built,
    red_proofs.toml#erasure-trace-index-merged-before-the-deletes,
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
    left = {
        n: c for n, c in rows.items()
        if c and n not in _KEEPS_ROWS and not _INTERNAL_TABLE.match(n)
    }
    assert left == {}, "rows derived from forgotten memos are left"
    vectors = {p.relative_to(tmp_path).as_posix(): np.load(p).size for p in store_path.parent.rglob("*.npy")}
    assert not any(vectors.values()), f"vectors of forgotten memos are left: {vectors}"


def test_every_store_the_write_path_can_create_is_covered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A table, or a call that writes a file, added to the write path is built by
    `_derive_everything`, or listed with the reason it is not, or as not covered by this test.

    Failure mode: three stores were added after the scan above was written, and it passed over each
    one because nothing told it that they existed. red_proofs.toml#erasure-trace-table-unlisted,
    red_proofs.toml#erasure-trace-file-writer-unlisted,
    red_proofs.toml#erasure-trace-append-writer-unlisted,
    red_proofs.toml#erasure-trace-publish-writer-unlisted,
    red_proofs.toml#erasure-trace-writer-in-a-listed-module,
    red_proofs.toml#erasure-trace-second-write-in-a-listed-function,
    red_proofs.toml#erasure-trace-writer-behind-the-mcp-ingest,
    red_proofs.toml#erasure-trace-table-declared-twice,
    red_proofs.toml#erasure-trace-table-declared-twice-in-one-file,
    red_proofs.toml#erasure-trace-table-name-schema-apart,
    red_proofs.toml#erasure-trace-table-name-unreadable,
    red_proofs.toml#erasure-trace-table-name-with-a-space,
    red_proofs.toml#erasure-trace-table-unlisted-split-literal,
    red_proofs.toml#erasure-trace-table-unseen
    """
    _, store_path, _ = _derive_everything(tmp_path, monkeypatch)
    rows = _table_rows(store_path.parent)
    tables, writers = _what_the_write_path_can_create()

    uncovered = {name: files for name, files in tables.items() if not rows.get(name) and name not in _NOT_BUILT_TABLES}
    assert uncovered == {}, (
        "fill each table in _derive_everything, or say in _NOT_BUILT_TABLES why it is not filled, "
        "or that this test does not cover it; if a name is unreadable, write the statement in a "
        "form _CREATE_TABLE reads, with the name written out or as one plain {CONSTANT} of its "
        "module; if that string creates no table, reword it so that _CREATE_TABLE does not match it"
    )
    shared = {name: sorted(files) for name, files in tables.items() if len(files) > 1}
    assert shared == {
        "recall_redaction_session": ["recall/fact_ledger_local.py", "recall/fact_observations.py"],
    }, (
        "rows are counted by name, so a table with a covered table's name passes unchecked: rename "
        "the table, or list it here if the statements create one shared table"
    )
    unseen = {name for name in rows if not _INTERNAL_TABLE.match(name)} - set(tables)
    assert unseen == set(), (
        "positive control: the source scan did not see the statement that creates a built table"
    )
    listed = {where: calls for where, (calls, _) in _FILE_WRITERS.items()}
    changed = {
        where: f"{calls} calls, {listed.get(where, 0)} listed"
        for where, calls in writers.items()
        if calls != listed.get(where, 0)
    }
    assert changed == {}, (
        "build each function's file in _derive_everything, or say in _FILE_WRITERS what it "
        "writes, or that this test does not cover it"
    )
    globs = {
        where: how.removeprefix("glob:")
        for where, (_, how) in _FILE_WRITERS.items()
        if how.startswith("glob:")
    }
    absent = [key for key, pattern in globs.items() if not list(store_path.parent.glob(pattern))]
    assert absent == [], "listed as built, but _derive_everything wrote no such file"


@pytest.mark.parametrize(
    ("statement", "name"),
    [
        ("CREATE TABLE edits (a)", "edits"),
        ("create table if not exists edits(a)", "edits"),
        ("CREATE TABLE IF NOT EXISTS\n    edits (a)", "edits"),
        ("CREATE TEMP TABLE edits (a)", "edits"),
        ("CREATE TABLE edits AS SELECT 1 AS a", "edits"),
        ("CREATE VIRTUAL TABLE edits USING fts5(a)", "edits"),
        ("CREATE TABLE temp.edits (a)", "temp.edits"),
        ('CREATE TABLE "edits" (a)', "edits"),
        ("CREATE TABLE 'edits' (a)", "edits"),
        ("CREATE TABLE `edits` (a)", "edits"),
        ("CREATE TABLE [edits] (a)", "edits"),
        ("CREATE TABLE {prefix}_edits (a)", "{prefix}_edits"),
        ('CREATE TABLE "edits copies" (a)', None),
        ("CREATE TABLE edits . copies (a)", None),
        ("CREATE TABLE edits ", None),
        ('CREATE TABLE "edits"', None),
        pytest.param("CREATE TABLE edits\u00a0(a)", None, id="a no-break space after the name"),
    ],
)
def test_a_table_name_is_read_whole_or_not_at_all(statement: str, name: str | None) -> None:
    """A part of a name read as the name could be a covered table's, and the new table would pass.
    red_proofs.toml#erasure-trace-table-name-at-the-end,
    red_proofs.toml#erasure-trace-table-name-no-break-space"""
    assert [found["name"] for found in _CREATE_TABLE.finditer(statement)] == [name]


@pytest.mark.parametrize(
    ("shown", "name"),
    [
        ("{EDITS}", "edits"),
        ('"{EDITS}"', "edits"),
        ("{EDITS:_<12}", None),
        ('"{EDITS!r}"', None),
        ("{EDITS:.3}", None),
        ("{EDITS:{WIDTH}}", None),
        ('"{EDITS:{WIDTH}}"', None),
        ("{EDITS}_copies", None),
        ("{{EDITS}}", None),
    ],
)
def test_a_formatted_table_name_is_not_read_as_its_constant(
    shown: str, name: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conversion or a format spec can make another name of the constant's value, and a literal
    `{EDITS}` is a template that anything may fill.
    red_proofs.toml#erasure-trace-table-name-formatted,
    red_proofs.toml#erasure-trace-table-name-literal-brace"""
    monkeypatch.setattr(sys.modules[__name__], "EDITS", "edits", raising=False)
    tree = ast.parse(f"conn.execute(f'CREATE TABLE {shown} (a)')")
    assert [found for _, found in _declared_tables(tree, __name__)] == [name]


@pytest.mark.parametrize(
    "source",
    [
        "open(p, 'r+')", "open(p, 'rb+')", "open(p, 'r+b')", "open(p, 'r+t')",
        "open(p, 'w')", "open(p, 'wb')", "open(p, 'wt')", "open(p, 'w+')", "open(p, 'w+b')", "open(p, 'wb+')",
        "open(p, 'a')", "open(p, 'ab')", "open(p, 'at')", "open(p, 'a+')", "open(p, 'a+b')", "open(p, 'ab+')",
        "open(p, 'x')", "open(p, 'xb')", "open(p, 'xt')", "open(p, 'x+')", "open(p, 'x+b')", "open(p, 'bw')",
        "open(p, mode='r+')", "open(p, mode='rb+')", "open(p, mode='r+b')",
        "open(p, mode='w')", "open(p, mode='wb')", "open(p, mode='wt')", "open(p, mode='w+b')",
        "open(p, mode='a')", "open(p, mode='at')", "open(p, mode='a+b')",
        "open(p, mode='x')", "open(p, mode='x+b')",
        "open('r', 'a+b')", "open(p, 'a+b', opener=o)",
        "p.open('r+')", "p.open('rb+')", "p.open('r+b')", "p.open('w')", "p.open('wb')", "p.open('wt')",
        "p.open('w+b')", "p.open('a')", "p.open('at')", "p.open('a+b')", "p.open('x')", "p.open('x+b')",
        "p.open('w', -1)", "p.open('w', encoding='utf-8')",
        "p.open(mode='r+')", "p.open(mode='rb+')", "p.open(mode='r+b')", "p.open(mode='w')",
        "p.open(mode='wb')", "p.open(mode='wt')", "p.open(mode='w+b')", "p.open(mode='a')",
        "p.open(mode='at')", "p.open(mode='a+b')", "p.open(mode='x')", "p.open(mode='x+b')",
        "gzip.open(p, 'wt')", "archive.open('r', 'w')", "io.open(p, 'a+b')",
        "os.fdopen(fd, 'wb')", "os.fdopen(fd, 'w+b')", "fdopen(fd, 'a+b')", "os.fdopen(fd, mode='wt')",
        "open(p, m)", "open(p, 'rb' if r else 'wb')", "io.open(p, m)", "os.fdopen(fd, m)",
        "open(p, mode=m)", "p.open(mode=m)",
        "os.open(p, os.O_WRONLY)", "os.open(p, os.O_RDWR)", "os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)",
        "os.open(p, os.O_RDONLY | os.O_CREAT)", "os.open(p, os.O_RDONLY | os.O_TRUNC)",
        "os.open(p, os.O_RDONLY | flags)", "os.open(p, flags)", "os.open(p, flags=os.O_WRONLY)",
        "os.write(fd, data)",
        "p.write_text(t)", "p.write_bytes(b)",
        "atomic_write_bytes(p, b)", "atomic_write.atomic_write_text(p, t)", "atomic_create_bytes(p, b)",
        "atomic_publish_bytes(p, b)", "atomic_write.atomic_publish_bytes(p, b)",
        "tempfile.NamedTemporaryFile()", "NamedTemporaryFile(delete=False)", "tempfile.TemporaryFile()",
        "TemporaryFile()", "tempfile.SpooledTemporaryFile()", "SpooledTemporaryFile()", "tempfile.mkstemp()",
        "mkstemp()", "tempfile.mkdtemp()", "mkdtemp()", "tempfile.TemporaryDirectory()", "TemporaryDirectory()",
        "shutil.copy(a, b)", "shutil.copy2(a, b)", "shutil.copyfile(a, b)", "shutil.copyfileobj(a, b)",
        "shutil.copytree(a, b)", "shutil.move(a, b)",
        "copy2(a, b)", "copyfile(a, b)", "copyfileobj(a, b)", "copytree(a, b)", "p.touch()",
        "vectors.tofile(p)", "np.save(p, v)", "np.savez(p, v)", "np.savez_compressed(p, v)", "np.savetxt(p, v)",
        "numpy.save(p, v)",
        "np.memmap(p)", "np.memmap(p, 'f4', 'w+')", "np.memmap(p, mode='r+')", "np.memmap(p, mode=m)",
        "np.lib.format.open_memmap(p)", "open_memmap(p, 'w+')", "open_memmap(p, mode='w+')",
    ],
)
def test_a_call_that_writes_a_file_is_seen(source: str) -> None:
    """red_proofs.toml#erasure-trace-update-mode-reads"""
    assert _writes_a_file(ast.parse(source, mode="eval").body)


@pytest.mark.parametrize(
    "source",
    [
        "open(p)", "open(p, 'r')", "open(p, 'rb')", "open(p, 'rt')", "open(p, mode='r')", "open(p, mode='rb')",
        "open(p, encoding='utf-8')", "p.open()", "p.open('r')", "p.open('rb')", "p.open(mode='rb')",
        "io.open(p)", "os.fdopen(fd)", "os.fdopen(fd, 'rb')",
        "open('wax', 'r')", "open('w')", "open('a', 'r')", "open('a', mode='r')", "archive.open('a', 'r')",
        "archive.open('a', mode='r')", "archive.open('wax')",
        "_OPENER.open(req, timeout=t)", "Image.open(BytesIO(data))", "pdfplumber.open(x)", "source.open(probe)",
        "archive.open(name, m)",
        "os.open(p, os.O_RDONLY)", "os.open(p, os.O_RDONLY | os.O_NOFOLLOW)", "os.open(p, flags=os.O_RDONLY)",
        "os.open(p, os.O_NOFOLLOW | os.O_RDONLY | os.O_CLOEXEC)", "os.open(p, os.O_RDONLY | os.O_BINARY)",
        "os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | os.O_NOCTTY)",
        "shutil.copymode(a, b)", "shutil.copystat(a, b)", "values.copy()", "copy.copy(a)", "cursor.move(a, b)",
        "np.load(p)", "np.memmap(p, mode='r')", "np.memmap(p, 'f4', 'r')", "np.memmap(p, mode='c')",
        "np.memmap(p, mode='readonly')", "np.memmap(p, mode='copyonwrite')",
        "open_memmap(p, 'r')", "open_memmap(p, mode='c')",
        "text.replace('a', 'w')", "stream.write(data)", "p.read_text()",
        "atomic_rescue_mode(e)", "os.replace(a, b)", "os.rename(a, b)", "os.link(a, b)", "sqlite3.connect(p)",
    ],
)
def test_a_call_that_writes_no_file_is_not_reported(source: str) -> None:
    """Moves and `sqlite3.connect` are here for the reason `_writes_a_file` gives.
    red_proofs.toml#erasure-trace-path-read-as-mode"""
    assert not _writes_a_file(ast.parse(source, mode="eval").body)


def test_the_store_lists_name_only_what_exists() -> None:
    """An entry whose table, function or cited test is gone is removed rather than kept as cover.
    red_proofs.toml#erasure-trace-list-names-a-gone-table,
    red_proofs.toml#erasure-trace-list-names-a-gone-writer"""
    tables, writers = _what_the_write_path_can_create()
    assert (set(_NOT_BUILT_TABLES) | set(_KEEPS_ROWS)) - set(tables) == set()
    assert set(_FILE_WRITERS) - set(writers) == set()
    reasons = [*_NOT_BUILT_TABLES.values(), *(how for _, how in _FILE_WRITERS.values())]
    cited = [how for how in reasons if how.startswith("tests/")]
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
            _patch_cli_embedder(patch)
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
