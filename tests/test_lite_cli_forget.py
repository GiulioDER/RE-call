"""`recall forget` on a `sqlite:///` DSN, and the same output as on PostgreSQL.

`forget` is the CLI's erasure path. Before this, a lite DSN reached `PgVectorStore` and died in
psycopg ("missing '=' after 'sqlite:///...' in connection info string"), so a lite user could not
delete a memory from the command line.

Invariants and the failure each one catches:
- K1 a dry run deletes nothing; `--yes` deletes the named source and reports a typo separately.
- K2 the generation route is refused on a lite DSN, by name, before the file is created.
- K3 a non-default `--table` on a lite DSN is refused: a lite file has one table, and opening it
  anyway would run the command against real memory (`recall --table scratch forget X --yes`
  erasing a real memo).
- K4 the same forget sequence prints the same lines on PostgreSQL and on lite.
- K5 forget on a missing lite path creates nothing (no directory, no file) and says so; it used
  to build a store there and report the source as a typo.
- K6 forget on a SQLite file that is not a lite store leaves it untouched (no tables, no meta,
  no WAL) and says so.
- K7 forget on a lite file that holds another tenant is refused by name, as a clean exit rather
  than a traceback, and deletes nothing.

Red proof: recorded in each test's docstring.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from recall.embeddings import resolve_embedder
from recall.lite import LiteStore
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db
from tests.lite_cli_support import _offline, run_cli, without_lite_calibration  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_cli import _MEMOS, _dsn, _memos

_run = run_cli
#: The width `--embedder hashing` indexes at, so a test can open the store the CLI built.
HASHING_DIM = resolve_embedder("hashing", env={}).dim


def _store_path(tmp_path: Path) -> Path:
    """The file `_dsn(tmp_path)` names."""
    return tmp_path / "store" / "memory.db"


def _sources(tmp_path: Path) -> set[str]:
    with LiteStore(_store_path(tmp_path), dim=HASHING_DIM) as store:
        return set(store.source_content_hashes())


def test_k1_forget_on_a_lite_dsn(tmp_path: Path) -> None:
    """Red: `_cmd_forget` opening `PgVectorStore` again (the baseline) raises from psycopg, so the
    dry run assertion fails "forget did not run on the lite store"."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    assert rate in _sources(tmp_path)

    dry = _run([*base, "forget", rate])
    assert "DRY RUN: would forget 1 source(s)" in dry, f"forget did not run on the lite store: {dry}"
    assert rate in _sources(tmp_path), "the dry run deleted a memo"

    done = _run([*base, "forget", rate, "typo-source", "--yes"])
    assert "forgot 1 chunk(s) from 1 source(s)" in done, done
    assert "not found" in done and "typo-source" in done, done
    assert _sources(tmp_path) == {str((folder / "deploy.md").resolve())}, "forget left the memo or took another"


def test_forget_ignores_an_inherited_embedder_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-cli-erasure-ignores-inherited-profile"""
    from recall import embeddings

    path = _store_path(tmp_path)
    path.parent.mkdir()
    memo = Chunk("rate-chunk", "rate.md", "The rate limit is ten requests.")
    embedder = resolve_embedder("hashing", env={})
    with LiteStore(path, dim=embedder.dim) as store:
        store.record_embedder_spec("hashing", profile="")
        store.upsert([memo], embedder.embed([memo.text]))

    def unexpected_profile(*_args: object) -> None:
        pytest.fail("the forget preview attempted to construct a registered embedder")

    monkeypatch.setattr(embeddings, "resolve_registered_embedder", unexpected_profile)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "bge-small-context-section-v1")
    out = _run(["--dsn", _dsn(tmp_path), "forget", memo.source])

    assert "DRY RUN: would forget 1 source(s): rate.md" in out, out
    assert _sources(tmp_path) == {memo.source}


def test_forget_ignores_an_inherited_profile_on_a_legacy_lite_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-cli-erasure-ignores-profile-on-legacy-store"""
    from recall import embeddings

    path = _store_path(tmp_path)
    path.parent.mkdir()
    memo = Chunk("rate-chunk", "rate.md", "The rate limit is ten requests.")
    embedder = resolve_embedder("hashing", env={})
    with LiteStore(path, dim=embedder.dim) as store:
        store.record_embedder_spec("hashing")
        store.upsert([memo], embedder.embed([memo.text]))

    def unexpected_profile(*_args: object) -> None:
        pytest.fail("the forget preview attempted to construct a registered embedder")

    monkeypatch.setattr(embeddings, "resolve_registered_embedder", unexpected_profile)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "bge-small-context-section-v1")
    out = _run(["--dsn", _dsn(tmp_path), "forget", memo.source])

    assert "DRY RUN: would forget 1 source(s): rate.md" in out, out
    assert _sources(tmp_path) == {memo.source}

    wide_root = tmp_path / "wide"
    wide_path = _store_path(wide_root)
    wide_path.parent.mkdir(parents=True)
    wide = embeddings.HashingEmbedder(dim=1024)
    with LiteStore(wide_path, dim=wide.dim) as store:
        store.record_embedder_spec("fastembed")
        store.upsert([memo], wide.embed([memo.text]))

    narrow = embeddings.HashingEmbedder(dim=384)
    monkeypatch.setattr(embeddings, "FastEmbedEmbedder", lambda **_kwargs: narrow)
    monkeypatch.setattr(embeddings, "resolve_registered_embedder", lambda _profile, _env: wide)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "bge-large-context-section-v1")
    out = _run(["--dsn", _dsn(wide_root), "forget", memo.source])

    assert "DRY RUN: would forget 1 source(s): rate.md" in out, out


@pytest.mark.parametrize("profile_matches", [True, False], ids=["matches", "mismatch"])
def test_forget_checks_the_recorded_profile_before_upkeep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile_matches: bool,
) -> None:
    """red_proofs.toml#lite-cli-erasure-skips-mismatched-profile-upkeep"""
    from recall import embeddings

    path = _store_path(tmp_path)
    path.parent.mkdir()
    memo = Chunk("rate-chunk", "rate.md", "The rate limit is ten requests.")
    profile = "openai-text-embedding-3-small-v1"
    stand_in = embeddings.HashingEmbedder(dim=1536)
    with LiteStore(path, dim=stand_in.dim) as store:
        store.record_embedder_spec("openai", profile=profile)
        store.upsert([memo], stand_in.embed([memo.text]))

    profiles: list[str] = []

    def registered_embedder(profile_id: str, _env: object) -> embeddings.Embedder:
        profiles.append(profile_id)
        return stand_in

    monkeypatch.setattr(embeddings, "resolve_registered_embedder", registered_embedder)
    monkeypatch.setattr(embeddings, "_resolve_openai_embedder", lambda _name, _env: stand_in)
    monkeypatch.setenv("RECALL_EMBED_PROFILE", profile if profile_matches else "bge-small-context-section-v1")
    out = _run(["--dsn", _dsn(tmp_path), "--embedder", "openrouter", "forget", memo.source, "--yes"])

    assert "forgot 1 chunk(s) from 1 source(s)" in out, out
    if profile_matches:
        assert profiles == [profile], "the explicit compatible alias discarded the recorded profile"
    else:
        assert profiles == [], "upkeep initialized a provider despite the mismatched profile"
        assert f"Calibration: stale. set RECALL_EMBED_PROFILE={profile!r}" in out, out


@pytest.mark.parametrize(("command", "receipt"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_lite_erasure_prints_receipt_when_upkeep_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    command: str, receipt: str,
) -> None:
    """red_proofs.toml#lite-cli-erasure-interrupted-upkeep-receipt"""
    from recall.cli import main
    from recall.cli_commands import erasure

    path = _store_path(tmp_path)
    path.parent.mkdir()
    memo = Chunk("rate-chunk", "rate.md", "The rate limit is ten requests.")
    embedder = resolve_embedder("hashing", env={})
    with LiteStore(path, dim=embedder.dim) as store:
        store.record_embedder_spec("hashing", profile="")
        store.upsert([memo], embedder.embed([memo.text]))

    def interrupt(_spec: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    monkeypatch.setattr(erasure, "_make_embedder", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(["--dsn", _dsn(tmp_path), command, memo.source, "--yes"])
    assert _sources(tmp_path) == set()
    assert f"{receipt} 1 chunk(s) from 1 source(s)" in capsys.readouterr().out


def test_k9_forget_by_the_name_a_search_shows(tmp_path: Path) -> None:
    """The preview and the delete find a memo by its root-relative `file`, the name a search hit
    shows, and only an unmatched name is called a typo. Red proof: red_proofs.toml#forget-preview-matches-source-only."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    assert rate in _sources(tmp_path)

    dry = _run([*base, "forget", "rate.md", "typo-source"])
    assert "DRY RUN: would forget 1 source(s): rate.md" in dry, dry
    assert "not found (check for typos): typo-source" in dry, dry
    assert rate in _sources(tmp_path), "the dry run deleted a memo"

    done = _run([*base, "forget", "rate.md", "--yes"])
    assert "forgot 1 chunk(s) from 1 source(s)" in done, done
    assert "not found" not in done, f"a forget that erased the memo called it a typo: {done}"
    assert rate not in _sources(tmp_path), "forget by the shown name left the memo"


def test_k10_a_name_two_memos_share_is_refused_by_preview_and_delete(tmp_path: Path) -> None:
    """A name that resolves to two sources is refused, by name, before anything is deleted, in
    the dry run as with `--yes`, and as a clean exit. Red proof: red_proofs.toml#forget-preview-skips-ambiguity."""
    first = _memos(tmp_path / "a", _MEMOS)
    second = _memos(tmp_path / "b", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(first)])
    _run([*base, "index", str(second)])
    both = {str((first / "rate.md").resolve()), str((second / "rate.md").resolve())}
    assert both <= _sources(tmp_path)

    for extra in ([], ["--yes"]):
        out = _run([*base, "forget", "rate.md", *extra])
        assert "is ambiguous" in out and "EXIT:" in out and "RAISED" not in out, f"{extra}: {out}"
        assert "would forget" not in out, f"the dry run offered to forget an ambiguous name: {out}"
        assert both <= _sources(tmp_path), f"{extra}: an ambiguous forget deleted a memo"


@pytest.mark.parametrize("apply", [False, True], ids=["preview", "apply"])
def test_k11_two_names_count_as_one_source(tmp_path: Path, apply: bool) -> None:
    """Red proofs: red_proofs.toml#forget-preview-counts-aliases and red_proofs.toml#forget-receipt-counts-aliases."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    names = ["rate.md", rate]

    if apply:
        out = _run([*base, "forget", *names, "--yes"])
        assert "forgot 1 chunk(s) from 1 source(s)" in out, out
        assert rate not in _sources(tmp_path)
    else:
        out = _run([*base, "forget", *names])
        assert "DRY RUN: would forget 1 source(s): rate.md\n" in out, out
        assert rate in _sources(tmp_path)


def test_k2_the_generation_route_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red: the `lite_route_refusal` check removed from `_cmd_forget`; the command no longer names
    the missing generations (it fails inside the generation store instead)."""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    out = _run(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "forget", "x.md", "--yes"])
    assert "has no generations" in out, f"the generation route was not refused for forget: {out}"
    assert not _store_path(tmp_path).exists(), "the refused command still created the store"


def test_k3_a_scratch_table_is_refused_on_a_lite_dsn(tmp_path: Path) -> None:
    """Red: `open_legacy_store` ignoring `table` for a lite DSN again (the baseline): the forget runs
    against the real file and erases the memo."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    out = _run(["--embedder", "hashing", "--dsn", _dsn(tmp_path), "--table", "scratch", "forget", rate, "--yes"])
    assert "one table" in out and "scratch" in out, f"a scratch table was not refused on lite: {out}"
    assert "EXIT:" in out and "RAISED" not in out, f"the refusal reached the user as a traceback: {out}"
    assert rate in _sources(tmp_path), "a --table scratch forget erased a real memo"


def test_k5_a_missing_lite_path_is_not_created(tmp_path: Path) -> None:
    """Red, 2026-10-13, against the pre-fix `_cmd_forget` (no read-only check before
    `open_legacy_store`): the dry run builds a store there, failing "a dry run created the store"."""
    target = tmp_path / "typo" / "dir" / "memory.db"
    out = _run(["--embedder", "hashing", "--dsn", "sqlite:///" + target.as_posix(), "forget", "x.md"])
    assert not target.parent.exists(), f"a dry run created the store: {out}"
    assert "does not exist" in out and "EXIT:" in out, f"the missing file was not named: {out}"


def test_k6_a_foreign_sqlite_file_is_left_untouched(tmp_path: Path) -> None:
    """Red, 2026-10-13, against the pre-fix `_cmd_forget`: the dry run writes the lite schema and
    a meta row into the file, failing "a dry run wrote into a foreign file"."""
    target = tmp_path / "people.db"
    with sqlite3.connect(target) as conn:
        conn.execute("CREATE TABLE people (name TEXT)")
    conn.close()
    out = _run(["--embedder", "hashing", "--dsn", "sqlite:///" + target.as_posix(), "forget", "x.md"])
    conn = sqlite3.connect(target)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert tables == {"people"} and journal == "delete", f"a dry run wrote into a foreign file: {tables} {journal} {out}"
    assert "not a lite store" in out and "EXIT:" in out, f"the foreign file was not named: {out}"


def test_k7_another_tenant_is_refused_cleanly(tmp_path: Path) -> None:
    """Red, 2026-10-13, against the pre-fix code: `LiteStore` raises `LiteStoreError` for the
    tenant, which `recall.cli.main` let through as a traceback, failing "a traceback"."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    _run([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    out = _run([*base, "--tenant", "other", "forget", rate, "--yes"])
    assert "EXIT:" in out and "RAISED" not in out, f"another tenant was refused with a traceback: {out}"
    assert "tenant" in out and "other" in out, out
    assert rate in _sources(tmp_path), "a forget for another tenant erased a memo"


@requires_db
def test_k4_forget_prints_the_same_on_postgres_and_lite(tmp_path: Path, cli_table: str) -> None:
    """Red: the lite `source_content_hashes` returning {} makes every lite source "not found", so
    the dry run line differs ("step dry run")."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    rate = str((folder / "rate.md").resolve())
    backends = {
        "postgres": ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table],
        "lite": ["--embedder", "hashing", "--dsn", _dsn(tmp_path)],
    }
    transcripts: dict[str, list[tuple[str, str]]] = {}
    for name, base in backends.items():
        _run([*base, "index", str(folder)])
        transcripts[name] = [
            ("dry run", _run([*base, "forget", rate, "typo-source"])),
            ("delete", _run([*base, "forget", rate, "typo-source", "--yes"])),
            ("again", _run([*base, "forget", rate, "--yes"])),
        ]
    for (step, want), (_, got) in zip(transcripts["postgres"], transcripts["lite"], strict=True):
        assert without_lite_calibration(got) == want, f"step {step}: postgres {want!r} != lite {got!r}"
    assert "forgot 1 chunk(s) from 1 source(s)" in dict(transcripts["lite"])["delete"]


@requires_db
@pytest.mark.parametrize(("command", "verb"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_legacy_erasure_reports_cleanup_failure(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str, verb: str,
) -> None:
    """red_proofs.toml#cli-erasure-partial-receipt-exit"""
    from recall import memory_lifecycle

    for name in ("RECALL_SOURCE_POLICY_FILE", "RECALL_COMPILED_GRAPH_ARTIFACT_ROOT",
                 "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT"):
        monkeypatch.delenv(name, raising=False)

    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table]
    _run([*base, "index", str(folder)])
    clean = _run([*base, command, str(folder / "deploy.md"), "--yes"])
    assert clean.strip() == f"{verb} 1 chunk(s) from 1 source(s).", clean

    def fail_cleanup(*_args: object) -> int:
        raise OSError("synthetic staged upload cleanup failure")

    monkeypatch.setattr(memory_lifecycle, "delete_staged_sources", fail_cleanup)
    source = str(folder / "rate.md")
    out = _run([*base, command, source, "--yes"])
    assert out.startswith(f"{verb} 1 chunk(s) from 1 source(s)."), out
    assert "staged upload cleanup failed" in out, out
    preview = _run([*base, command, source])
    assert f"DRY RUN: would {command} 0 source(s)" in preview, preview
    assert out.endswith("\nEXIT: 1"), out


def test_k8_a_refused_forget_builds_no_embedder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Erasure embeds nothing, so a forget refused on a lite DSN loads no model and sends no
    billed probe.

    Red, 2026-10-13, against the pre-fix `_cmd_forget` (the embedder was built before the lite
    refusals): fails on "a refused forget built an embedder".
    """
    from recall.cli_commands import erasure

    built: list[str] = []
    monkeypatch.setattr(erasure, "_make_embedder", lambda name: built.append(name))
    out = _run(["--embedder", "hashing", "--dsn", "sqlite:///" + (tmp_path / "missing.db").as_posix(), "forget", "x.md"])
    assert "does not exist" in out, out
    assert built == [], f"a refused forget built an embedder: {built}"
