"""`recall scopes` on a `sqlite:///` DSN, with PostgreSQL's output.

`scopes` lists what a `--folder` or `--facet` filter can match. On a lite DSN it reached
PostgreSQL and died in psycopg, and `LiteStore` had neither `scope_inventory` nor
`scope_undeclared_count`.

Invariants and the failure each one catches:
- S1 folder and facet listings print the same lines on PostgreSQL and on lite for the same memos,
  root files, nested folders and facet-less memos included.
- S2 a lite file that does not exist yet lists nothing and is not created.
- S3 the generation route is refused on a lite DSN by name.

Red proof: recorded in each test's docstring.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tests.conftest import TEST_DSN, requires_db
from tests.test_lite_cli import _run

_MEMOS = {
    "root.md": "---\ntype: decision\n---\n# Root\n\nA decision at the root of the memory.\n",
    "python/typing.md": "---\ntype: reference\n---\n# Typing\n\nPrefer explicit protocols.\n",
    "python/async.md": "---\ntype: decision\n---\n# Async\n\nUse anyio for structured concurrency.\n",
    "python/tools/ruff.md": "# Ruff\n\nNever run ruff format here; only ruff check.\n",
    "ops/deploy.md": "---\ntype: reference\n---\n# Deploy\n\nDeploys go out on Tuesdays.\n",
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")


def _memos(root: Path) -> Path:
    for name, text in _MEMOS.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _dsn(path: Path) -> str:
    return "sqlite:///" + path.as_posix()


@requires_db
def test_s1_scopes_print_the_same_on_postgres_and_lite(tmp_path: Path, cli_table: str) -> None:
    """Red: baseline `449aa0a1` raises from psycopg on the lite DSN. After the change, each alone:
    `LiteStore.scope_undeclared_count` returning 0 drops the facet listing's "declare no facet"
    line; `scope_inventory` sorting smallest first reorders the folder listing."""
    folder = _memos(tmp_path / "mem")
    backends = {
        "postgres": ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table],
        "lite": ["--embedder", "hashing", "--dsn", _dsn(tmp_path / "memory.db")],
    }
    out: dict[str, dict[str, str]] = {}
    for name, base in backends.items():
        _run([*base, "index", str(folder)])
        out[name] = {
            dimension: _run([*base, "scopes", "--dimension", dimension]) for dimension in ("folder", "facet")
        }
    assert "python/tools" in out["postgres"]["folder"] and "reference" in out["postgres"]["facet"], out
    for dimension in ("folder", "facet"):
        want, got = out["postgres"][dimension], out["lite"][dimension]
        assert got == want, f"{dimension}: postgres {want!r} != lite {got!r}"


def test_s2_a_missing_lite_file_lists_nothing(tmp_path: Path) -> None:
    """Red: `_cmd_scopes` opening the store without the existence check creates the file."""
    path = tmp_path / "absent" / "memory.db"
    out = _run(["--dsn", _dsn(path), "scopes"])
    assert "no folder values in this corpus" in out, out
    assert not path.exists(), "listing scopes created a lite file"


def test_s3_the_generation_route_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red: the `lite_route_refusal` check removed from `_cmd_scopes`: no refusal by name."""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    out = _run(["--dsn", _dsn(tmp_path / "memory.db"), "scopes"])
    assert "has no generations" in out, f"the generation route was not refused: {out}"


def _indexed(tmp_path: Path, *flags: str) -> Path:
    path = tmp_path / "memory.db"
    _run(["--embedder", "hashing", "--dsn", _dsn(path), *flags, "index", str(_memos(tmp_path / "mem"))])
    return path


def test_s4_a_read_never_writes_a_file_that_is_not_a_lite_store(tmp_path: Path) -> None:
    """BUG-001 (P1). Red: opening the store at `inspect_lite_file(path).dim or 1` (the code before
    this fix) writes a lite meta (dim 1) and lite tables into an empty or foreign SQLite file, after
    which `recall index` at the real width is refused."""
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    foreign = tmp_path / "foreign.db"
    conn = sqlite3.connect(foreign)
    conn.execute("CREATE TABLE notes (x TEXT)")
    conn.commit()
    conn.close()
    for path in (empty, foreign):
        before = path.read_bytes()
        out = _run(["--dsn", _dsn(path), "scopes"])
        assert "EXIT" in out and "not a lite store" in out, out
        assert path.read_bytes() == before, f"listing scopes wrote into {path.name}"


def test_s5_a_corrupt_calibration_does_not_stop_the_listing(tmp_path: Path) -> None:
    """BUG-002. Red: the width came from an inspect that stops at a calibration that does not
    verify, so the code before this fix opened the store at width 1 and raised."""
    path = _indexed(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("INSERT INTO calibrations(created_at, payload) VALUES ('2099-01-01', 'garbage')")
    conn.commit()
    conn.close()
    out = _run(["--dsn", _dsn(path), "scopes"])
    assert "python/tools" in out and "RAISED" not in out, f"a corrupt calibration stopped the listing: {out}"


def test_s6_another_tenant_lists_nothing_as_on_postgres(tmp_path: Path) -> None:
    """BUG-003. PostgreSQL lists nothing for a tenant with no rows; lite now does the same instead
    of a `LiteStoreError` traceback (the code before this fix)."""
    path = _indexed(tmp_path, "--tenant", "memory")
    out = _run(["--dsn", _dsn(path), "scopes"])
    assert out.strip() == "no folder values in this corpus", f"another tenant did not list nothing: {out}"


def test_s7_listing_reads_metadata_not_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PERF-001 and PERF-002. Red: with `LiteStore._load` (every embedding into numpy) and
    `inspect_lite_file` (every chunk text hashed) made to fail, the code before this fix failed."""
    path = _indexed(tmp_path)

    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("scopes loaded vectors or hashed the corpus")

    monkeypatch.setattr("recall.lite.store.LiteStore._load", _forbidden)
    monkeypatch.setattr("recall.lite.inspect.inspect_lite_file", _forbidden)
    out = _run(["--dsn", _dsn(path), "scopes"])
    assert "python/tools" in out and "RAISED" not in out, f"scopes did more than read metadata: {out}"


def test_s8_a_listed_value_cannot_drive_the_terminal(tmp_path: Path) -> None:
    """A facet or file name carrying an ANSI escape is printed as text, never interpreted.

    Red, 2026-10-13, against the pre-fix `_print_scopes` (printed the value raw): fails on "an
    escape sequence reached the terminal".
    """
    path = _indexed(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE chunks SET metadata = json_set(metadata, '$.type', ?) WHERE rowid = 1", ("evil\x1b[2K",))
    conn.commit()
    conn.close()
    out = _run(["--dsn", _dsn(path), "scopes", "--dimension", "facet"])
    assert "evil" in out and "\x1b" not in out, f"an escape sequence reached the terminal: {out!r}"


def test_s9_a_bad_route_setting_exits_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid RECALL_INDEX_MODE stops `scopes` with a message, not a traceback.

    Red, 2026-10-13, against the pre-fix `_cmd_scopes` (RouteConfigurationError uncaught): fails on
    "a bad route setting raised".
    """
    path = _indexed(tmp_path)
    monkeypatch.setenv("RECALL_INDEX_MODE", "bogus")
    out = _run(["--dsn", _dsn(path), "scopes"])
    assert "EXIT" in out and "RAISED" not in out, f"a bad route setting raised: {out}"


def test_s10_a_non_string_file_lists_and_filters_alike() -> None:
    """A `file` that is not a string reads as its JSON text, as PostgreSQL's `metadata->>'file'`,
    in the listing and in a scoped search alike, and that text is `jsonb`'s.

    Red, 2026-10-13, against the pre-fix `_matches` (a non-string file read as absent) and
    `_json_text` (`json.dumps`: escaped, keys in insertion order): fails on "a root file the listing
    shows did not match --folder /".
    """
    from recall.lite.store import _json_text, _matches, _Row
    from recall.scope import Scope

    row = _Row(rowid=1, id="c", source="/abs/x", text="t", metadata={"file": 123}, indexed_at="", first_indexed_at="")
    assert _matches(Scope(folder="/"), row), "a root file the listing shows did not match --folder /"
    assert _json_text({"f": {"bb": 1, "a": 2, "x": ["é"]}}, "f") == '{"a": 2, "x": ["é"], "bb": 1}'


def test_s11_a_scratch_table_is_refused_on_a_lite_dsn(tmp_path: Path) -> None:
    """`--table scratch` on a lite DSN is refused by name, not answered from the one real table.

    Red, 2026-10-13, against the pre-fix `_cmd_scopes` (the table was dropped): fails on "a scratch
    table listed the real memory".
    """
    path = _indexed(tmp_path)
    out = _run(["--dsn", _dsn(path), "--table", "scratch", "scopes"])
    assert "python/tools" not in out and "EXIT" in out and "one table" in out, f"a scratch table listed the real memory: {out}"


@pytest.mark.parametrize("command", [("scopes",), ("records", "--all", "--json")])
@pytest.mark.parametrize("damaged", [False, True], ids=["foreign", "damaged"])
def test_metadata_read_refuses_a_lite_identity_without_chunks(
    tmp_path: Path, command: tuple[str, ...], damaged: bool
) -> None:
    """Red proof: red_proofs.toml#lite-metadata-read-requires-chunks."""
    from contextlib import closing

    if damaged:
        path = _indexed(tmp_path)
        assert "EXIT" not in _run(["--dsn", _dsn(path), *command])
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("DROP TABLE chunks")
    else:
        path = tmp_path / "foreign.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE notes (text TEXT)")
            conn.execute("INSERT INTO notes VALUES ('unchanged')")
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.executemany("INSERT INTO meta VALUES (?, ?)", [("dim", "1"), ("tenant", "default"), ("schema_version", "1")])

    before = path.read_bytes()
    out = _run(["--dsn", _dsn(path), *command])

    assert path.read_bytes() == before, f"{command[0]} wrote into {path.name}"
    assert "EXIT" in out and "not a lite store" in out, out


@pytest.mark.parametrize(
    "command",
    [("forget", "missing.md"), ("withdraw", "missing.md"), ("calibration", "list"), ("provenance", "rebuild")],
    ids=["forget-preview", "withdraw-preview", "calibration-list", "provenance-rebuild"],
)
def test_lite_admin_commands_refuse_incomplete_corpus(tmp_path: Path, command: tuple[str, ...]) -> None:
    """Red proof: red_proofs.toml#lite-erase-preview-requires-corpus,
    red_proofs.toml#lite-calibration-inspection-requires-corpus, and
    red_proofs.toml#lite-provenance-write-requires-corpus.
    """
    from contextlib import closing

    from recall.lite import LiteStore
    from recall.lite.facts import ensure_fact_tables

    path = tmp_path / "memory.db"
    with LiteStore(path, dim=4, tenant="default") as store:
        ensure_fact_tables(store)
    argv = ["--dsn", _dsn(path), *command]
    valid = _run(argv)
    assert "EXIT" not in valid and "RAISED" not in valid, valid

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE chunks")
    before = path.read_bytes()
    refused = _run(argv)

    assert path.read_bytes() == before, f"{command} changed a database with no corpus table"
    assert "EXIT" in refused and "not a lite store" in refused, refused
