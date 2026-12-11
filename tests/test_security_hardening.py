"""Fail-closed behaviour for the three places this library previously failed open.

Each of these is the same shape of defect: the unsafe condition is DETECTED and then execution
continues anyway. A warning nobody reads is not a control.
"""
from __future__ import annotations

import os
import sys

import pytest

from recall.index import Indexer
from recall.store import require_secure_dsn, warn_if_insecure_dsn


class _NullEmbedder:
    dim = 2
    name = "null"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _RecordingStore:
    """Captures what an Indexer would write, without a database.

    Implements the whole collaborator interface the Indexer uses: it also reads existing content
    hashes (to skip unchanged files) and deletes vanished ones.
    """

    def __init__(self):
        self.chunks = []
        self.deleted = []
        self.analyzed = []

    def source_content_hashes(self):
        return {}  # nothing indexed yet, so every file is new

    def delete_sources(self, sources):
        self.deleted.extend(sources)
        return len(sources)

    def replace_sources(self, sources, chunks, embeddings):
        self.chunks.extend(chunks)
        return len(chunks)

    def analyze_if_stale(self, modified):
        self.analyzed.append(modified)
        return True


# --------------------------------------------------------------------------------------------
# Default credentials against a remote host
# --------------------------------------------------------------------------------------------

REMOTE_DEFAULT = "postgresql://recall:recall@db.example.com:5432/recall"


def test_require_secure_dsn_refuses_default_credentials_on_a_remote_host():
    """`warn_if_insecure_dsn` prints and RETURNS — the process carries on talking to a shared
    database with a published password. A server must refuse instead."""
    assert warn_if_insecure_dsn(REMOTE_DEFAULT) is not None  # detected before, and ignored
    with pytest.raises(PermissionError, match="default 'recall:recall' credentials"):
        require_secure_dsn(REMOTE_DEFAULT)


def test_the_refusal_names_no_environment_variable_as_the_dsn_source():
    """The judged DSN may come from RECALL_SERVING_DSN, a controller DSN or `--existing-dsn`.

    red_proofs.toml#refusal-names-no-dsn-variable
    """
    with pytest.raises(PermissionError) as exc:
        require_secure_dsn(REMOTE_DEFAULT)
    assert "RECALL_DSN" not in str(exc.value)
    assert "this connection string" in str(exc.value)


def test_require_secure_dsn_allows_an_explicit_opt_out(monkeypatch):
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", "1")
    require_secure_dsn(REMOTE_DEFAULT)  # must not raise


@pytest.mark.parametrize("raw", ["0", "false", "False", "no", "off", "", "  ", "maybe", "01"])
def test_a_negative_or_unrecognised_opt_out_keeps_the_guard(monkeypatch, raw):
    """`RECALL_ALLOW_INSECURE_DSN=0` must not DISABLE the guard.

    A bare truthiness test reads every non-empty string as consent, so an operator writing `=0`
    to mean "keep the guard on" switched it off — inverting a security control through the very
    value they chose to express caution. Unrecognised values keep the guard for the same reason:
    a typo in a security switch is not permission.
    """
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", raw)
    with pytest.raises(PermissionError, match="default 'recall:recall' credentials"):
        require_secure_dsn(REMOTE_DEFAULT)


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_an_affirmative_opt_out_is_honoured(monkeypatch, raw):
    """The escape hatch has to stay usable, or it gets worked around in worse ways."""
    monkeypatch.setenv("RECALL_ALLOW_INSECURE_DSN", raw)
    require_secure_dsn(REMOTE_DEFAULT)  # must not raise


def test_require_secure_dsn_allows_local_and_non_default_credentials():
    require_secure_dsn("postgresql://recall:recall@localhost:5432/recall")
    require_secure_dsn("postgresql://recall:a-real-password@db.example.com:5432/recall")


def test_require_secure_dsn_never_leaks_the_password_in_its_message():
    """The exception is going to a log; the DSN in it must be redacted."""
    with pytest.raises(PermissionError) as exc:
        require_secure_dsn("postgresql://recall:recall@db.example.com:5432/recall")
    assert "recall:recall@" not in str(exc.value)
    assert "***" in str(exc.value)


def _libpq_error(dsn: str) -> str:
    """The message libpq gives when it refuses `dsn`, as a caller would show it."""
    from psycopg.conninfo import conninfo_to_dict

    with pytest.raises(Exception) as refused:  # noqa: B017 (the exact psycopg class is not the point)
        conninfo_to_dict(dsn)
    return str(refused.value)


def _libpq_password(dsn: str) -> str:
    from psycopg.conninfo import conninfo_to_dict

    return str(conninfo_to_dict(dsn)["password"])


def test_a_uri_query_password_followed_by_another_parameter_is_scrubbed():
    """red_proofs.toml#dsn-scrub-uri-query-password-ends-at-ampersand"""
    from recall.dsn_security import scrub_dsn_secrets

    dsn = "postgresql://u@db.example.com/recall?password=S3cr%zzPw&sslmode=require"
    message = _libpq_error(dsn)
    assert "S3cr%zzPw" in message
    assert "S3cr%zzPw" not in scrub_dsn_secrets(message, dsn)


@pytest.mark.parametrize(
    "lead",
    [
        pytest.param(" ", id="space"),
        pytest.param("\x01", id="control-byte"),
        pytest.param("1", id="digit"),
    ],
)
def test_a_uri_password_is_scrubbed_after_a_leading_character(lead: str):
    """red_proofs.toml#dsn-scrub-uri-after-leading-whitespace"""
    from recall.dsn_security import scrub_dsn_secrets

    dsn = f"{lead}postgresql://u:S3cretPw@db.example.com/recall"
    message = _libpq_error(dsn)
    assert "S3cretPw" in message
    assert "S3cretPw" not in scrub_dsn_secrets(message, dsn)


def test_a_uri_query_password_under_an_encoded_key_is_scrubbed():
    """red_proofs.toml#dsn-scrub-uri-query-key-decoded"""
    from recall.dsn_security import scrub_dsn_secrets

    dsn = "postgresql://u@db.example.com/recall?pass%77ord=S3cr%zzPw"
    message = _libpq_error(dsn)
    assert "S3cr%zzPw" in message
    assert "S3cr%zzPw" not in scrub_dsn_secrets(message, dsn)


def test_a_userinfo_password_is_scrubbed_when_urlsplit_rejects_the_host():
    """red_proofs.toml#dsn-scrub-uri-userinfo-without-urlsplit"""
    from recall.dsn_security import scrub_dsn_secrets

    dsn = "postgresql://u:S3cr%zzPw@db.example.com]/recall"
    message = _libpq_error(dsn)
    assert "S3cr%zzPw" in message
    assert "S3cr%zzPw" not in scrub_dsn_secrets(message, dsn)


@pytest.mark.parametrize(
    "dsn",
    [
        pytest.param("postgresql://u:pw#S3cret@db.example.com/recall", id="hash-in-userinfo"),
        pytest.param("postgresql://u:S3cret@db.example.com@x/recall", id="second-at-is-host"),
    ],
)
def test_a_userinfo_password_is_read_as_libpq_reads_it(dsn: str):
    """red_proofs.toml#dsn-scrub-uri-userinfo-ends-at-first-at and red_proofs.toml#dsn-scrub-uri-userinfo-keeps-hash"""
    from recall.dsn_security import scrub_dsn_secrets

    password = _libpq_password(dsn)
    assert password not in scrub_dsn_secrets(f"password authentication failed: {password}", dsn)


# --------------------------------------------------------------------------------------------
# Index-root confinement vs symlinks
# --------------------------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32" and not os.environ.get("CI"),
                    reason="creating a directory symlink on Windows needs elevation")
def test_indexing_does_not_follow_a_symlink_out_of_the_index_root(tmp_path):
    """`RECALL_INDEX_ROOT` confines the PATH ARGUMENT, but the walk is a glob.

    `pathlib` only gained `recurse_symlinks` (defaulting False) in 3.13, and this package
    supports 3.11+. On 3.11/3.12 `**` follows directory symlinks, so a symlink planted inside an
    otherwise-confined root reads files from outside it — the confinement check passes and the
    read happens anyway.
    """
    root = tmp_path / "memory"
    root.mkdir()
    (root / "inside.md").write_text("a memory that belongs here", encoding="utf-8")

    secret_dir = tmp_path / "elsewhere"
    secret_dir.mkdir()
    (secret_dir / "secret.md").write_text("private notes from outside the root", encoding="utf-8")

    try:
        (root / "escape").symlink_to(secret_dir, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"cannot create a directory symlink here: {exc}")

    store = _RecordingStore()
    Indexer(store, _NullEmbedder()).index_path(root)

    texts = " ".join(c.text for c in store.chunks)
    assert "belongs here" in texts
    assert "private notes" not in texts, "indexed a file from outside the index root"


def test_a_symlinked_file_inside_the_root_pointing_out_is_also_refused(tmp_path):
    """The file-level case: no directory symlink needed, so it reproduces on every platform."""
    root = tmp_path / "memory"
    root.mkdir()
    (root / "inside.md").write_text("a memory that belongs here", encoding="utf-8")

    outside = tmp_path / "secret.md"
    outside.write_text("private notes from outside the root", encoding="utf-8")
    try:
        (root / "linked.md").symlink_to(outside)
    except (OSError, NotImplementedError) as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"cannot create a symlink here: {exc}")

    store = _RecordingStore()
    Indexer(store, _NullEmbedder()).index_path(root)

    texts = " ".join(c.text for c in store.chunks)
    assert "belongs here" in texts
    assert "private notes" not in texts, "indexed a file from outside the index root"


def test_indexing_a_single_file_directly_still_works(tmp_path):
    """The confinement filter must not break the explicit single-file case."""
    f = tmp_path / "note.md"
    f.write_text("just one note", encoding="utf-8")
    store = _RecordingStore()
    stats = Indexer(store, _NullEmbedder()).index_path(f)
    assert stats.chunks == 1


def test_confined_to_filters_paths_outside_the_root_without_needing_a_symlink():
    """Direct unit test of the filter, so the guard is covered on platforms where a test cannot
    create a symlink (Windows without developer mode) and the cases above skip."""
    from pathlib import Path

    from recall.index import _confined_to

    root = Path(__file__).resolve().parent
    inside = Path(__file__).resolve()
    outside = root.parent / "pyproject.toml"

    kept = _confined_to(root, [inside, outside])
    assert kept == [inside]


def test_confined_to_drops_a_nonexistent_or_directory_path():
    """Only real files may be indexed: a resolved path that is a directory (or gone) is dropped
    rather than handed to `read_text`."""
    from pathlib import Path

    from recall.index import _confined_to

    root = Path(__file__).resolve().parent
    assert _confined_to(root, [root]) == []                    # a directory, not a file
    assert _confined_to(root, [root / "nope.md"]) == []        # does not exist


def test_the_setup_refusal_does_not_offer_a_remedy_that_does_not_work(tmp_path, monkeypatch):
    """`recall setup` refused, then told the reader to do something that refuses identically.

    The addendum read "pass a DSN explicitly with `recall --dsn <dsn> setup`". The guard fires on
    what is IN the DSN, the published `recall:recall` credentials against a non-local host, not on
    how the DSN reached the command, so passing the same value through the flag refuses again.
    Anyone already using the flag, which the install guide tells them to do, was handed their own
    invocation back as the fix.

    This pins two things: that the flag genuinely does not help, and that the text says so rather
    than implying the opposite.
    """
    from recall.cli import main

    monkeypatch.delenv("RECALL_ALLOW_INSECURE_DSN", raising=False)
    monkeypatch.chdir(tmp_path)
    insecure = "postgresql://recall:recall@db.example.com:5432/recall"

    with pytest.raises(SystemExit) as exc:
        main(["--dsn", insecure, "setup"])
    message = str(exc.value)

    # The flag really is not a way out, so the advice must not be phrased as though it were.
    assert "--dsn" not in message or "does not help" in message, message
    # The two remedies that do work must both survive.
    assert "password" in message
    assert "RECALL_ALLOW_INSECURE_DSN=1" in message


def test_docker_internal_warns_but_does_not_refuse(caplog):
    """`host.docker.internal` reaches the container HOST, which can be a shared machine, so it
    no longer counts as local — but refusing it would break the documented compose quickstart,
    so the guard warns and lets it through."""
    import logging

    dsn = "postgresql://recall:recall@host.docker.internal:5432/recall"
    with caplog.at_level(logging.WARNING):
        assert warn_if_insecure_dsn(dsn) is None  # no message returned: require_secure_dsn passes
    assert any("container HOST" in rec.message for rec in caplog.records), (
        "the demotion must still be audible in the log"
    )
    require_secure_dsn(dsn)  # must not raise


@pytest.mark.parametrize("dsn", [
    "host=remote.example user=recall password=recall dbname=recall",
    "host='remote.example' user='recall' password='recall' dbname=recall",
    "postgresql://safe:strong@localhost/recall?user=recall&password=recall&host=remote.example",
    "host=localhost,remote.example user=recall password=recall dbname=recall",
    "postgresql://recall:recall@localhost/recall?host=localhost,remote.example&hostaddr=127.0.0.1,",
])
def test_migration_guard_uses_libpq_connection_parameters(monkeypatch, dsn):
    """SEC-001: published remote credentials refuse before public CLI dispatch reaches DDL.

    Red on a6051cac5: warn_if_insecure_dsn only inspects URI userinfo, so the refusal
    assertion fails for each spelling. Strong keyword and loopback controls still reach DDL.
    """
    from recall import schema
    from recall.cli import main

    monkeypatch.delenv("RECALL_ALLOW_INSECURE_DSN", raising=False)
    calls = []
    monkeypatch.setattr(schema, "apply_migrations", lambda dsn, **kw: calls.append(dsn) or [])
    base = ["--serving-dsn", "postgresql://safe:strong@localhost/recall"]
    refused = False
    try:
        main([*base, "--migration-dsn", dsn, "schema", "--dim", "2", "apply"])
    except PermissionError:
        refused = True
    assert refused, f"published credentials reached the DDL handler: {calls!r}"
    assert calls == []
    for safe in ["host=remote.example user=recall password=strong dbname=recall",
                 "host=localhost user=recall password=recall dbname=recall"]:
        main([*base, "--migration-dsn", safe, "schema", "--dim", "2", "apply"])
        assert calls.pop() == safe
