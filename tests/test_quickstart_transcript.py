"""`recall quickstart`'s printed transcript and the order of its side effects, pinned literally.

Invariant: `_quickstart` prints the same lines, in the same order, and calls the entailment
refusal, the embedder, provisioning, the migrations, the store, the queries and `next_steps` in the
same order, for a provisioned run, a run whose corpus was already indexed, a `--remove` with
nothing to remove, an insecure `--existing-dsn`, and an older install whose schema is not current.

Failure mode caught: splitting `_quickstart` into steps reorders a print or a side effect, drops a
branch's message, or passes `next_steps` a different `provisioned` or compose path. The tests in
`tests/test_quickstart.py` pin the migration calls and the refusals without Docker, but none of
them reads the whole transcript.

Every collaborator that would need Docker, a database or a model is replaced; the embedder is
`hashing` so no extra is needed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import cli
from recall import quickstart as Q
from recall.cli_commands import quickstart_cmd as setup_wizard


@pytest.fixture(autouse=True)
def _confine_quickstart_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECALL_QUICKSTART_ROOT", str(tmp_path / "quickstart"))
    monkeypatch.delenv("RECALL_EMBEDDER", raising=False)


class _Store:
    def __init__(self, events: list[str], held: int) -> None:
        self.events = events
        self.held = held

    def __enter__(self):
        self.events.append("store.enter")
        return self

    def __exit__(self, *exc):
        self.events.append("store.exit")
        return False

    def check_schema(self) -> None:
        self.events.append("store.check_schema")

    def count(self) -> int:
        self.events.append("store.count")
        return self.held


def _stub(monkeypatch, *, chunks: int, held: int = 22, schema_too_old: bool = False,
          installed: tuple = ()) -> list[str]:
    import recall.schema

    events: list[str] = []
    monkeypatch.setattr(
        setup_wizard, "_refuse_removed_entailment", lambda: events.append("entailment")
    )
    real_make = setup_wizard._make_embedder

    def _make(spec):
        events.append(f"embedder:{spec}")
        return real_make(spec)

    monkeypatch.setattr(setup_wizard, "_make_embedder", _make)
    monkeypatch.setattr(Q, "docker_unavailable_reason", lambda: events.append("docker") or None)
    monkeypatch.setattr(
        Q,
        "provision",
        lambda: events.append("provision")
        or ("postgresql://recall:recall@127.0.0.1:5999/recall", 5999, Path("compose.yml"), False),
    )

    def _apply(dsn, *, table, dim):
        events.append(f"apply:{table}:{dim}")
        if schema_too_old and table == Q.QUICKSTART_TABLE and events.count(f"apply:{table}:{dim}") == 1:
            raise recall.schema.SchemaTooOld("globals first")

    monkeypatch.setattr(recall.schema, "apply_migrations", _apply)
    monkeypatch.setattr(
        recall.schema,
        "schema_status",
        lambda dsn, *, table, dim: events.append(f"status:{table}")
        or SimpleNamespace(migrations=installed),
    )
    monkeypatch.setattr(
        setup_wizard,
        "PgVectorStore",
        lambda dsn, *, dim, table, tenant: events.append(f"store:{table}:{tenant}")
        or _Store(events, held),
    )

    class _Indexer:
        def __init__(self, store, embedder, *, context_policy):
            events.append("indexer")

        def index_path(self, path):
            events.append("index_path")
            return SimpleNamespace(files=4, chunks=chunks)

    monkeypatch.setattr(setup_wizard, "Indexer", _Indexer)
    monkeypatch.setattr(
        setup_wizard,
        "_run_queries",
        lambda store, embedder, queries, k, *, policy: events.append(
            f"queries:{len(queries)}:{policy.mode}"
        ),
    )
    monkeypatch.setattr(
        Q,
        "next_steps",
        lambda dsn, *, provisioned, compose_path: events.append(
            f"next_steps:{dsn}:{provisioned}:{compose_path}"
        )
        or ("NEXT 1", "NEXT 2"),
    )
    return events


_EXPLANATION = (
    "What just happened, in order:\n"
    "  1. an ordinary question, answered from the corpus;\n"
    "  2. a question whose nearest match is a RETRACTED claim. `cache_ttl_v2.md` supersedes "
    "`cache_ttl_v1.md`, so the 15 minute answer is marked superseded and points at the 60 "
    "second one that replaced it. A plain vector index returns the retracted answer here;\n"
    "  3. a question the corpus cannot answer, refused rather than answered.\n\n"
    "The DEGRADED code on every result above is not an error. It is this corpus telling you "
    "its threshold was never fitted to it, so no verdict here is certified. That is the state "
    "a strict deployment REFUSES to answer from, and it is why the demo had to ask for "
    "development trust explicitly. `recall wizard` builds a calibrated, promoted generation, "
    "which is what certifies a corpus.\n\n"
    "NEXT 1\nNEXT 2\n"
)


def test_a_provisioned_run_prints_its_transcript_in_order(monkeypatch, capsys) -> None:
    """Pins the provisioned path; red proof: red_proofs.toml#quickstart-transcript-provisioned."""
    events = _stub(monkeypatch, chunks=22)
    cli.main(["--embedder", "hashing", "quickstart"])
    out = capsys.readouterr().out
    expected = (
        "starting a throwaway PostgreSQL (first run pulls an image, later runs reuse it)\n"
        "  started the quickstart database on 127.0.0.1:5999\n"
        "  applied the schema to quickstart_chunks at dim=64\n"
        "  indexed 22 chunks from 4 files\n\n"
        "Three queries. The second one is the reason this project exists.\n\n"
    ) + _EXPLANATION
    assert out == expected
    assert events == [
        "entailment",
        "docker",
        "embedder:hashing",
        "provision",
        "apply:quickstart_chunks:64",
        "store:quickstart_chunks:quickstart",
        "store.enter",
        "store.check_schema",
        "indexer",
        "index_path",
        "store.count",
        "queries:3:development",
        "store.exit",
        "next_steps:postgresql://recall:recall@127.0.0.1:5999/recall:True:compose.yml",
    ]


def test_an_existing_database_already_indexed_says_so(monkeypatch, capsys) -> None:
    """Pins the existing DSN path; red proof: red_proofs.toml#quickstart-transcript-already-indexed."""
    events = _stub(monkeypatch, chunks=0, held=22, schema_too_old=True)
    cli.main(
        ["--embedder", "hashing", "quickstart", "--existing-dsn", "postgresql://u:secret@127.0.0.1/db"]
    )
    out = capsys.readouterr().out
    expected = (
        "using the database you supplied: postgresql://u:***@127.0.0.1/db\n"
        "  applied the schema to quickstart_chunks at dim=64\n"
        "  corpus already indexed: 22 chunks present, nothing to re-read\n\n"
        "Three queries. The second one is the reason this project exists.\n\n"
    ) + _EXPLANATION
    assert out == expected
    assert events == [
        "entailment",
        "embedder:hashing",
        "apply:quickstart_chunks:64",
        "status:chunks",
        "apply:chunks:64",
        "apply:quickstart_chunks:64",
        "store:quickstart_chunks:quickstart",
        "store.enter",
        "store.check_schema",
        "indexer",
        "index_path",
        "store.count",
        "queries:3:development",
        "store.exit",
        "next_steps:postgresql://u:secret@127.0.0.1/db:False:None",
    ]


def test_remove_with_nothing_to_remove_says_so(monkeypatch, capsys) -> None:
    """Pins the empty removal message; red proof: red_proofs.toml#quickstart-transcript-remove-nothing."""
    events = _stub(monkeypatch, chunks=0)
    monkeypatch.setattr(Q, "remove_stack", lambda: events.append("remove") or None)
    cli.main(["quickstart", "--remove"])
    out = capsys.readouterr().out
    assert out == "nothing to remove: no quickstart stack has been created on this machine\n"
    assert events == ["remove"]


def test_an_insecure_existing_dsn_is_refused_before_the_embedder(monkeypatch, capsys) -> None:
    """Pins the DSN refusal; red proof: red_proofs.toml#quickstart-transcript-insecure-dsn."""
    events = _stub(monkeypatch, chunks=0)

    def _refuse(dsn):
        events.append("secure")
        raise PermissionError("plaintext to a remote host")

    monkeypatch.setattr(setup_wizard, "require_secure_dsn", _refuse)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--embedder", "hashing", "quickstart", "--existing-dsn", "postgresql://far/db"])
    assert str(excinfo.value) == (
        "the quickstart's existing DSN is refused: plaintext to a remote host"
    )
    assert events == ["entailment", "secure"]
    assert capsys.readouterr().out == ""


def test_an_older_install_is_not_migrated(monkeypatch, capsys) -> None:
    """Pins the older install refusal; red proof: red_proofs.toml#quickstart-transcript-older-install."""
    events = _stub(
        monkeypatch,
        chunks=0,
        schema_too_old=True,
        installed=(SimpleNamespace(state="applied"),),
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            ["--embedder", "hashing", "quickstart", "--existing-dsn", "postgresql://127.0.0.1/db"]
        )
    assert str(excinfo.value) == (
        "recall quickstart: this database holds an older recall install whose schema is "
        "not current, and the quickstart will not migrate it for you. Bring it up to date "
        "with `recall schema apply` first if you mean to, or point the quickstart at a "
        "database of its own."
    )
    assert events == [
        "entailment",
        "embedder:hashing",
        "apply:quickstart_chunks:64",
        "status:chunks",
    ]
    assert capsys.readouterr().out == "using the database you supplied: postgresql://127.0.0.1/db\n"
