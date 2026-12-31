"""An erasure is authorized on every name the rows it removes are authorized by.

A row is authorized by its root-relative `file`, or by its `source` when it has none (the prefix
arm of `recall.scope.Scope.sql`, and the name the indexer decided when it wrote the row). Forget
and withdraw resolve a requested name to every source whose `file` OR `source` it matches, so
deciding only the requested name let a caller allowed to erase one spelling of a memo (its
absolute path, which is what the CLI and the lite memo tools pass) erase rows the policy denies
that caller under their `file`. A withdrawal also reaches memos forgotten earlier through their
`SupersessionRecord`, which keeps the same two names.

Invariants and the failure each one catches:
- A1 `forget_memory` refuses a source whose `file` the policy denies, though the requested
  absolute path is allowed, and deletes nothing.
- A2 `withdraw_memory` of a memo forgotten earlier is refused when its record's `file` is denied,
  so what the forget kept retired stays retired.
- A3 the check refuses nothing it should allow: a source whose every name is allowed is erased.
- A4 `recall forget` on a lite DSN refuses the same source, before its dry run.
- A5 `recall withdraw` on a lite DSN refuses a forgotten memo by its record.
- A6 PostgreSQL's `PgVectorStore` refuses as the lite store does.
- A7 `GenerationStore` decides the adopted v0.8 rows by their `file` too.
- A8 `GenerationStore.erasure_subjects` reads the generation table's `file`.
- A9 `recall withdraw` on PostgreSQL refuses a forgotten memo by its record.

Red proof: A2, A5 and A9 cite their ledger rows. On master `91bad3448` (before this change) each other
test fails in its intended assertion, named in its docstring: the erasure goes through, or, for A8, `erasure_subjects` does not exist
(A8 is therefore also proved by mutation). A3 is the deliberate control and passes on master.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import psycopg
import pytest

from recall.embeddings import resolve_embedder
from recall.generation_store import GenerationStore
from recall.lite import LiteStore
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.types import Chunk
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, requires_db
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_generations import (  # noqa: F401  # manager: fixture
    _Embedder,
    _manifest,
    _pipeline,
    _reader,
    _ready,
    manager,
)

HASHING_DIM = resolve_embedder("hashing", env={}).dim
ERASURE = frozenset({"erasure"})
MEMOS = {
    "notes/old.md": "# Pay\n\nThe old salary band.\n",
    "notes/a.md": "# Note\n\nA public note.\n",
    "hr/salaries.md": "---\nsupersedes: notes/old.md\n---\n# Pay\n\nThe new salary bands.\n",
}


def _folder(root: Path) -> Path:
    for name, text in MEMOS.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _policy(allowed_prefix: str) -> SourceSecurityPolicy:
    """Anyone may erase under `allowed_prefix` and under `notes`; only `hr-admin` under `hr`."""
    return SourceSecurityPolicy(
        (
            SourceRule(allowed_prefix, purposes=ERASURE),
            SourceRule("notes", purposes=ERASURE),
            SourceRule("hr", purposes=ERASURE, principals=frozenset({"hr-admin"})),
        )
    )


def _context(principal: str, tenant: str = "default") -> AccessContext:
    return AccessContext(principal, tenant, purpose="erasure")


def _lite(tmp_path: Path) -> tuple[Path, str]:
    folder = _folder(tmp_path / "mem")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    run_cli(["--embedder", "hashing", "--dsn", dsn, "index", str(folder)])
    return folder, dsn


def _refuses_only_the_typed_path(answer: str, typed: str) -> bool:
    """Whether `answer` is the refusal of `typed`, telling the recorded name nowhere beside it."""
    refusal = f"source {typed!r} is not authorized for erasure"
    return answer == refusal and "hr/salaries.md" not in answer.replace(repr(typed), "")


def _open(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "store" / "memory.db", dim=HASHING_DIM)


def _write_policy(tmp_path: Path, allowed_prefix: str) -> Path:
    # Every list spelled out: the loader rejects an absent one, whose default is a tuple.
    rules = [
        {"prefix": prefix, "purposes": ["erasure"], "principals": principals, "redactions": []}
        for prefix, principals in ((allowed_prefix, []), ("notes", []), ("hr", ["hr-admin"]))
    ]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    return path


def test_a1_forget_refuses_a_source_whose_file_is_denied(tmp_path: Path) -> None:
    """Node tests/test_erasure_authorization.py::test_a1_forget_refuses_a_source_whose_file_is_denied.

    Red on master `91bad3448`: `DID NOT RAISE PermissionError`; the forget deleted hr/salaries.md.
    """
    folder, _ = _lite(tmp_path)
    salaries = str((folder / "hr" / "salaries.md").resolve())
    with _open(tmp_path) as store:
        with pytest.raises(PermissionError, match="hr/salaries.md"):
            forget_memory(
                store, [salaries], security_policy=_policy(str(folder)), security_context=_context("alice")
            )
        assert store.sources_for_identifiers([salaries]), "the refused forget deleted the rows"


def test_a2_withdraw_of_a_forgotten_memo_refuses_a_denied_record(tmp_path: Path) -> None:
    """alice may erase the path and not `hr/salaries.md`, which only the record tells
    (`red_proofs.toml#erasure-of-a-gone-memo-ignores-a-denied-record`,
    `red_proofs.toml#erasure-refusal-tells-a-recorded-name`)."""
    folder, _ = _lite(tmp_path)
    salaries = str((folder / "hr" / "salaries.md").resolve())
    policy = _policy(str(folder))
    with _open(tmp_path) as store:
        assert store.supersession_graph().successor("notes/old.md") == "hr/salaries.md"
        forget_memory(store, [salaries], security_policy=policy, security_context=_context("hr-admin"))
        assert store.supersession_graph().successor("notes/old.md") == "hr/salaries.md"
        answer = ""
        try:
            withdraw_memory(store, [salaries], security_policy=policy, security_context=_context("alice"))
        except PermissionError as refused:
            answer = str(refused)
        assert _refuses_only_the_typed_path(answer, salaries), answer
        assert store.supersession_graph().successor("notes/old.md") == "hr/salaries.md", (
            "the refused withdrawal gave notes/old.md back"
        )


def test_a3_a_source_whose_every_name_is_allowed_is_erased(tmp_path: Path) -> None:
    """Node tests/test_erasure_authorization.py::test_a3_a_source_whose_every_name_is_allowed_is_erased.

    Control, not a red proof: it passes on master too, and guards the other direction, a check
    that refuses what the policy allows. Red by mutation: `_authorize_erasure` raising whenever
    `subjects` is non-empty fails it with `PermissionError: source 'notes/a.md'`.
    """
    folder, _ = _lite(tmp_path)
    note = str((folder / "notes" / "a.md").resolve())
    with _open(tmp_path) as store:
        result = forget_memory(
            store, [note], security_policy=_policy(str(folder)), security_context=_context("alice")
        )
        assert result.sources_removed == [note]
        assert not store.sources_for_identifiers([note])


def test_a4_cli_forget_refuses_a_source_whose_file_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Node tests/test_erasure_authorization.py::test_a4_cli_forget_refuses_a_source_whose_file_is_denied.

    Red on master `91bad3448`: the "source authorization denied for hr/salaries.md" assertion; the
    dry run listed the source as one it would forget.
    """
    folder, dsn = _lite(tmp_path)
    salaries = str((folder / "hr" / "salaries.md").resolve())
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_write_policy(tmp_path, str(folder))))
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    base = ["--embedder", "hashing", "--dsn", dsn]
    for argv in ([*base, "forget", salaries], [*base, "forget", salaries, "--yes"]):
        out = run_cli(argv)
        assert "source authorization denied for hr/salaries.md" in out, out
    with _open(tmp_path) as store:
        assert store.sources_for_identifiers([salaries]), "the refused forget deleted the rows"


def test_a5_cli_withdraw_refuses_a_forgotten_memo_by_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: `recall withdraw --yes` on a lite store. User: alice
    (`red_proofs.toml#erasure-of-a-gone-memo-ignores-a-denied-record`,
    `red_proofs.toml#erasure-refusal-tells-a-recorded-name`)."""
    folder, dsn = _lite(tmp_path)
    salaries = str((folder / "hr" / "salaries.md").resolve())
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_write_policy(tmp_path, str(folder))))
    base = ["--embedder", "hashing", "--dsn", dsn]
    monkeypatch.setenv("RECALL_PRINCIPAL", "hr-admin")
    forgot = run_cli([*base, "forget", salaries, "--yes"])
    assert "EXIT" not in forgot, forgot
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    out = run_cli([*base, "withdraw", salaries, "--yes"]).strip()
    answer = out.removeprefix("EXIT: withdraw: ").removesuffix("; nothing deleted")
    assert out == f"EXIT: withdraw: {answer}; nothing deleted" and _refuses_only_the_typed_path(answer, salaries), out
    with _open(tmp_path) as store:
        assert store.supersession_graph().successor("notes/old.md") == "hr/salaries.md"


@requires_db
def test_a6_postgres_forget_refuses_a_source_whose_file_is_denied(make_store) -> None:
    """Node tests/test_erasure_authorization.py::test_a6_postgres_forget_refuses_a_source_whose_file_is_denied.

    Red on master `91bad3448`: `DID NOT RAISE PermissionError`; the forget deleted the row.
    """
    store = make_store(3)
    source = "/data/import/hr/salaries.md"
    store.upsert([Chunk("c1", source, "the new salary bands", {"file": "hr/salaries.md"})], [[1.0, 0.0, 0.0]])
    with pytest.raises(PermissionError, match="hr/salaries.md"):
        forget_memory(
            store, [source], security_policy=_policy("data"), security_context=_context("alice", store.tenant)
        )
    assert store.count() == 1, "the refused forget deleted the row"


@requires_db
def test_a7_generation_store_decides_adopted_rows_by_their_file(manager) -> None:  # noqa: F811  # the parameter is the fixture imported above
    """Node tests/test_erasure_authorization.py::test_a7_generation_store_decides_adopted_rows_by_their_file.

    Red on master `91bad3448`: `DID NOT RAISE PermissionError`; the forget erased the adopted rows.
    """
    tenant = manager.tenant_id
    uri = "/data/import/hr/salaries.md"
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        conn.execute(
            "INSERT INTO chunks (tenant_id, id, source, text, embedding, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (tenant, f"legacy-{uuid.uuid4().hex[:8]}", uri, "adopted body",
             "[" + ",".join(["0.0"] * 63) + ",1.0]", json.dumps({"file": "hr/salaries.md"})),
        )
    store = GenerationStore(TEST_DSN, 64, tenant=tenant)
    try:
        with pytest.raises(PermissionError, match="hr/salaries.md"):
            forget_memory(store, [uri], security_policy=_policy("data"), security_context=_context("alice", tenant))
    finally:
        store.close()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        surviving = conn.execute(
            "SELECT count(*) FROM chunks WHERE tenant_id = %s AND source = %s", (tenant, uri)
        ).fetchone()[0]
    assert surviving == 1, "the refused forget erased the adopted rows"


@requires_db
def test_a8_generation_store_reads_the_generation_tables_file(manager) -> None:  # noqa: F811  # the parameter is the fixture imported above
    """Node tests/test_erasure_authorization.py::test_a8_generation_store_reads_the_generation_tables_file.

    Red on master `91bad3448`: `AttributeError: 'GenerationStore' object has no attribute
    'erasure_subjects'`, which is not a behavioural red, so also proved by mutation: with the
    `recall_chunks_v1` query of `GenerationStore._erasure_subject_rows` returning no rows, it fails
    on the equality (`{}` against the built row's name).
    """
    data = b"---\nstatus: current\n---\na built memo"
    manifest = _manifest(manager.tenant_id, data)
    uri = manifest.objects[0].uri
    _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        names = {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT COALESCE(NULLIF(metadata->>'file', ''), source_uri) "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
                (manager.tenant_id, uri),
            ).fetchall()
        }
    assert names, "the build wrote no row to decide"
    store = GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id)
    try:
        assert store.erasure_subjects([uri]) == {uri: names}
    finally:
        store.close()


@requires_db
def test_a_generation_memo_is_erased_by_its_uri_only_when_the_policy_allows_its_name(manager) -> None:  # noqa: F811  # the parameter is the fixture imported above
    """No rule matches the URI, so the name the build verified decides it: bob, whom no rule admits, is
    refused, and alice erases it. Before the build the manifest names the URI but no row does, so
    alice is refused too (`red_proofs.toml#erasure-path-refused-under-a-relative-policy`,
    `red_proofs.toml#erasure-path-allowed-by-a-denied-name`)."""
    tenant = manager.tenant_id
    data = b"---\nstatus: current\n---\na built memo"
    manifest = _manifest(tenant, data)
    uri = manifest.objects[0].uri
    policy = SourceSecurityPolicy((
        SourceRule("memo.md", purposes=frozenset({"indexing", "erasure"}), principals=frozenset({"alice"})),
    ))
    generation = manager.create(manifest, _pipeline("model-a"))
    store = GenerationStore(TEST_DSN, 64, tenant=tenant)

    def forget_as(user: str) -> str:
        try:
            return forget_memory(
                store, [uri], security_policy=policy, security_context=_context(user, tenant)
            ).message
        except PermissionError as refused:
            return f"REFUSED: {refused}"

    refusal = f"REFUSED: source {uri!r} is not authorized for erasure"
    try:
        assert forget_as("alice") == refusal, "a URI with no known name was erased"
        manager.build(
            generation.generation_id, _reader(manifest, data), _Embedder(1), lambda text: [text],
            security_policy=policy, security_context=AccessContext("alice", tenant, purpose="indexing"),
        )
        assert store.erasure_subjects([uri]) == {uri: {"memo.md"}}

        answer = forget_as("bob")
        assert store.erasure_subjects([uri]) == {uri: {"memo.md"}}, f"bob erased the memo: {answer}"
        assert answer == refusal

        answer = forget_as("alice")
        assert store.erasure_subjects([uri]) == {}, f"alice could not erase the memo by its URI: {answer}"
    finally:
        store.close()


def _memo_policy(*principals: str) -> SourceSecurityPolicy:
    """`principals` may index and erase the memo a build names `memo.md`; no rule matches its URI."""
    return SourceSecurityPolicy((
        SourceRule("memo.md", purposes=frozenset({"indexing", "erasure"}), principals=frozenset(principals)),
    ))


@requires_db
def test_an_older_generation_does_not_refuse_the_uri_of_a_memo_built_again(manager) -> None:  # noqa: F811  # the parameter is the fixture imported above
    """Built under an older policy only, the URI is refused to alice; built again under the current one,
    with the older generation kept, it is hers to erase as its name is (CCA FA-2-8 of run
    20261223T123329Z, `red_proofs.toml#erasure-path-refused-by-an-older-generation`,
    `red_proofs.toml#erasure-path-trusts-an-unverified-name`)."""
    tenant = manager.tenant_id
    data = b"---\nstatus: current\n---\na built memo"
    older, current = _memo_policy("owner"), _memo_policy("alice", "owner")
    store = GenerationStore(TEST_DSN, 64, tenant=tenant)

    def build(corpus_version: str, policy: SourceSecurityPolicy) -> str:
        manifest = _manifest(tenant, data, corpus_version=corpus_version)
        generation = manager.create(manifest, _pipeline("model-a"))
        manager.build(
            generation.generation_id, _reader(manifest, data), _Embedder(1), lambda text: [text],
            security_policy=policy, security_context=AccessContext("owner", tenant, purpose="indexing"),
        )
        return manifest.objects[0].uri

    def forget_as_alice(uri: str) -> str:
        try:
            return forget_memory(
                store, [uri], security_policy=current, security_context=_context("alice", tenant)
            ).message
        except PermissionError as refused:
            return f"REFUSED: {refused}"

    def digests(uri: str) -> set[str | None]:
        return {digest for _source, _file, digest in store._erasure_subject_rows([uri])}

    try:
        uri = build("corpus-v1", older)
        assert forget_as_alice(uri) == f"REFUSED: source {uri!r} is not authorized for erasure"
        build("corpus-v2", current)
        assert digests(uri) == {older.digest, current.digest}, "the two generations were not both kept"

        answer = forget_as_alice(uri)

        assert digests(uri) == set(), f"an older generation refused the memo's URI: {answer}"
    finally:
        store.close()


@requires_db
def test_a_generation_memo_known_by_a_supersession_record_is_withdrawn_by_name_only(
    manager, monkeypatch: pytest.MonkeyPatch  # noqa: F811  # manager is the fixture imported above
) -> None:
    """No policy verified the memo, and the operator forgot it with release 0.19.2, which kept its file name on
    a generation store only in the supersession record. So its URI stays refused to alice, and its unshared name
    does not (CCA FA-2-1 of run
    20261223T123329Z, `red_proofs.toml#erasure-path-verified-by-a-supersession-record`)."""
    tenant = manager.tenant_id
    data = b"---\nsupersedes: old.md\n---\na built memo"
    manifest = _manifest(tenant, data)
    uri = manifest.objects[0].uri
    store = GenerationStore(TEST_DSN, 64, tenant=tenant)

    def withdraw_as_alice(name: str) -> str:
        try:
            return withdraw_memory(
                store, [name], security_policy=_memo_policy("alice"), security_context=_context("alice", tenant)
            ).message
        except PermissionError as refused:
            return f"REFUSED: {refused}"

    def records() -> list[str]:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            return [str(row[0]) for row in conn.execute(
                "SELECT event_type FROM recall_audit_events WHERE tenant_id = %s AND source_uri = %s "
                "AND event_type LIKE 'supersession%%' ORDER BY created_at", (tenant, uri),
            ).fetchall()]

    refusal = f"REFUSED: source {uri!r} is not authorized for erasure"
    try:
        _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1))
        assert withdraw_as_alice(uri) == refusal
        with monkeypatch.context() as patch:
            patch.setattr("recall.fact_retraction.chunk_targets", lambda _store, _shadow: [])
            forget_memory(store, [uri])
        assert store.names_once_recorded([uri]) == {}, "the forget kept a record of the memo's name"
        assert records() == ["supersession_forgotten"], "the forget did not leave the memo's claim"

        answer = withdraw_as_alice(uri)
        assert records() == ["supersession_forgotten"], f"a record verified the URI: {answer}"
        assert answer == refusal

        answer = withdraw_as_alice("memo.md")
        assert records() == ["supersession_forgotten", "supersession_withdrawn"], answer
    finally:
        store.close()


@requires_db
def test_a9_postgres_cli_withdraw_refuses_a_forgotten_memo_by_its_record(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: `recall withdraw --yes` on PostgreSQL. User: alice
    (`red_proofs.toml#erasure-of-a-gone-memo-ignores-a-denied-record`,
    `red_proofs.toml#erasure-refusal-tells-a-recorded-name`)."""
    folder = _folder(tmp_path / "mem")
    salaries = str((folder / "hr" / "salaries.md").resolve())
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table]
    run_cli([*base, "index", str(folder)])
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_write_policy(tmp_path, str(folder))))
    monkeypatch.setenv("RECALL_PRINCIPAL", "hr-admin")
    forgot = run_cli([*base, "forget", salaries, "--yes"])
    assert "EXIT" not in forgot, forgot
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    out = run_cli([*base, "withdraw", salaries, "--yes"]).strip()
    answer = out.removeprefix("EXIT: withdraw: ").removesuffix("; nothing deleted")
    assert out == f"EXIT: withdraw: {answer}; nothing deleted" and _refuses_only_the_typed_path(answer, salaries), out
    with PgVectorStore(TEST_DSN, dim=HASHING_DIM, table=cli_table) as store:
        assert store.supersession_graph().successor("notes/old.md") == "hr/salaries.md"


@pytest.mark.parametrize("file_value", [123, 0, True, False, [1, "é"], [], {"bb": 1, "a": 2}, {}])
@pytest.mark.parametrize("withdraw", [False, True], ids=["forget", "withdraw"])
def test_a10_erasure_refuses_a_denied_json_file(
    tmp_path: Path, file_value: object, withdraw: bool
) -> None:
    """SEC-001: erasure uses the same JSON-text subject as retrieval and preserves denied rows.

    Red proof at PR993 head 058d3c041: every parameter fails `DID NOT RAISE PermissionError`
    with the text-only CASE in LiteStore.erasure_subjects. This exercises public upsert and
    forget_memory/withdraw_memory, not a mock or a missing implementation symbol.
    """
    source = "/data/public/memo"
    with LiteStore(tmp_path / "memory.db", dim=3) as store:
        store.upsert([Chunk("c1", source, "private row", {"file": file_value})], [[1.0, 0.0, 0.0]])
        policy = SourceSecurityPolicy((SourceRule("data/public", purposes=ERASURE),))
        remove = withdraw_memory if withdraw else forget_memory
        with pytest.raises(PermissionError):
            remove(store, [source], security_policy=policy, security_context=_context("alice"))
        assert store.count() == 1, "the refused erasure deleted the row"

def test_erase_refuses_untrusted_legacy_policy_file_label(tmp_path):
    """CCA STAKES-002. The prior erasure gate deleted a restricted source using its old alias."""
    path = tmp_path / "restricted" / "private.md"
    with LiteStore(tmp_path / "memory.db", dim=HASHING_DIM) as store:
        store.upsert([Chunk(
            "old", str(path), "private material",
            {"file": "public/private.md", "security_policy_digest": "pre-upgrade-digest"},
        )], [[0.1] * HASHING_DIM])
        policy = SourceSecurityPolicy((SourceRule("public", purposes=ERASURE),))
        with pytest.raises(PermissionError, match="not authorized|reindex|source identity"):
            forget_memory(
                store, ["public/private.md"], security_policy=policy,
                security_context=_context("alice", store.tenant),
            )
        assert store.sources_for_identifiers([str(path)])


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_cli_preview_requires_verified_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Red proof: red_proofs.toml#cli-preview-skips-erasure-authorization."""
    source = str(tmp_path / "notes" / "a.md")
    with _open(tmp_path) as store:
        store.upsert([Chunk("note", source, "A test note", {"file": "notes/a.md"})], [[0.1] * HASHING_DIM])
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_write_policy(tmp_path, str(tmp_path))))
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    out = run_cli(["--embedder", "hashing", "--dsn", dsn, command, "notes/a.md"])
    assert f"EXIT: {command}: source identity must be verified before erasure" in out, out
    assert "DRY RUN" not in out, out
    with _open(tmp_path) as store:
        assert store.count() == 1


def test_cli_preview_does_not_name_a_source_without_authorization_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#cli-preview-discloses-unverified-fallback-name."""
    source = str(tmp_path / "private" / "a.md")
    with _open(tmp_path) as store:
        store.upsert([Chunk("note", source, "A test note", {"file": "notes/a.md"})], [[0.1] * HASHING_DIM])
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(_write_policy(tmp_path, str(tmp_path / "allowed"))))
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    # A source can disappear after resolution and before the independent policy-label read.
    monkeypatch.setattr(LiteStore, "erasure_subjects", lambda *args, **kwargs: {})
    dsn = "sqlite:///" + (tmp_path / "store" / "memory.db").as_posix()
    out = run_cli(["--embedder", "hashing", "--dsn", dsn, "forget", "notes/a.md"])
    assert "EXIT: forget: source authorization denied" in out, out
    assert source not in out, out
    with _open(tmp_path) as store:
        assert store.count() == 1
