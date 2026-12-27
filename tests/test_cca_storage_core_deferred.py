"""Regression tests for the deferred P3 pass over the storage core CCA hunt (run 20261031T220410Z).

Each test names its finding (`DEF-<n>`, with the hunt's original id in brackets) and records its
red proof: the pre-fix behaviour at 8f67f5c70, which this branch starts from, and the assertion
that fails against it. Documentation-only findings carry no test here; see the PR for those.
"""

from __future__ import annotations

import io
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import pytest

from recall.errors import RecallError
from recall.security_policy import AccessContext, SourceSecurityPolicy, load_source_policy
from tests.conftest import requires_db


def _load(tmp_path: Path, payload: object) -> SourceSecurityPolicy | None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_source_policy({"RECALL_SOURCE_POLICY_FILE": str(path)})


_OPEN_RULE = {"prefix": "notes", "principals": [], "purposes": ["retrieval"], "redactions": []}


# --- DEF-20 (ENV-003): a misspelled redaction name is refused when the policy loads ----------


def test_policy_file_refuses_an_unknown_redaction_name(tmp_path: Path) -> None:
    """DEF-20: `load_source_policy` refuses a redaction name `_REDACTIONS` does not define.

    Red proof: at 8f67f5c70 the policy loaded with `redactions=('emial',)` and the typo surfaced
    only at index time, in `redact_with_decision`; the `pytest.raises` fails with DID NOT RAISE.
    Production line: the `_REDACTIONS` membership check in `load_source_policy`.
    """
    rule = {**_OPEN_RULE, "redactions": ["emial"]}
    with pytest.raises(ValueError, match="unknown redactions: emial"):
        _load(tmp_path, {"default_deny": True, "rules": [rule]})


def test_policy_file_with_a_known_redaction_still_loads(tmp_path: Path) -> None:
    """DEF-20 control: a correctly spelled redaction loads and is kept in order."""
    policy = _load(tmp_path, {"default_deny": True, "rules": [{**_OPEN_RULE, "redactions": ["email"]}]})
    assert policy is not None
    decision = policy.decide("notes/a.md", AccessContext("alice", "t"))
    assert decision.allowed and decision.redactions == ("email",)


# --- DEF-22 (STAKES-002): an omitted list is named as missing, never defaulted --------------


@pytest.mark.parametrize("key", ["principals", "purposes", "redactions"])
def test_policy_file_names_a_missing_rule_list(tmp_path: Path, key: str) -> None:
    """DEF-22: an omitted `principals`, `purposes` or `redactions` is refused as missing.

    The old tuple defaults could never apply (they failed the list check), and the refusal said
    the key "must be an array of strings" about a key that was not there. It must stay a refusal:
    an omitted `principals` read as empty would admit every principal.

    Red proof: at 8f67f5c70 the message was "... {key} must be an array of strings", so the
    `match` fails. Production line: the `missing` check in `load_source_policy`.
    """
    rule = {name: value for name, value in _OPEN_RULE.items() if name != key}
    with pytest.raises(ValueError, match=f"missing required keys: {key}"):
        _load(tmp_path, {"default_deny": True, "rules": [rule]})


# --- DEF-14 (DOC-013): the recall.eval exceptions share the package's base -----------------


@pytest.mark.parametrize(
    ("module", "name", "builtin"),
    [
        ("recall.eval.arm_check", "InertArmError", RuntimeError),
        ("recall.eval.arm_check", "EmptySampleError", RuntimeError),
        ("recall.eval.hostload", "HostTooBusyError", RuntimeError),
        ("recall.eval.longmemeval", "ConversionError", ValueError),
        ("recall.eval.promotion.adapters", "CorpusUnavailable", RuntimeError),
        ("recall.eval.promotion.aggregate", "UnpairedArms", ValueError),
        ("recall.eval.promotion.aggregate", "VacuousArm", ValueError),
        ("recall.eval.resume", "LedgerCorrupted", ValueError),
    ],
)
def test_eval_exceptions_are_recall_errors(module: str, name: str, builtin: type) -> None:
    """DEF-14: `recall.errors` promises RecallError is the base of every deliberate exception.

    `tests/test_error_hierarchy.py` skips the whole `recall.eval` prefix, so these eight were
    never checked. Each keeps its built-in as the first base, as `recall.errors` prescribes.

    Red proof: at 8f67f5c70 each class derived only from its built-in, so `issubclass(cls,
    RecallError)` is False and the assertion fails for all eight.
    """
    import importlib

    cls = getattr(importlib.import_module(module), name)
    assert issubclass(cls, RecallError)
    assert cls.__mro__[1] is builtin


# --- DEF-21 (ENV-006): padded RECALL_LOG_FORMAT / RECALL_LOG_LEVEL are honoured -------------


def test_padded_log_format_and_level_are_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEF-21: `configure_logging` strips the two variables like every other RECALL_* read.

    Red proof: at 8f67f5c70 `RECALL_LOG_FORMAT="json "` was not in `_LOG_FORMATS`, so the
    handler got the text formatter and the JSON assertion fails. Production lines: the two
    `.strip()` reads in `recall.observability.configure_logging`.
    """
    from recall.observability import _JsonFormatter, configure_logging, get_logger

    logger = get_logger()
    saved = (list(logger.handlers), logger.level, logger.propagate)
    monkeypatch.setenv("RECALL_LOG_FORMAT", "json ")
    monkeypatch.setenv("RECALL_LOG_LEVEL", " debug ")
    try:
        configure_logging(stream=io.StringIO())
        assert isinstance(logger.handlers[0].formatter, _JsonFormatter)
        assert logger.level == logging.DEBUG
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        for handler in saved[0]:
            logger.addHandler(handler)
        logger.setLevel(saved[1])
        logger.propagate = saved[2]


# --- DEF-24 (NUM-002): vector parameters count toward the byte counters ---------------------


def test_payload_bytes_counts_vector_parameters() -> None:
    """DEF-24: `_payload_bytes` counted a pgvector `Vector`, `SparseVector` and datetime as 0.

    Every dense and sparse query passes its query vector as one of these, so the diagnostic
    `db_parameter_bytes` left out the largest parameter. Sizes are pgvector's binary forms.

    Red proof: at 8f67f5c70 `_payload_bytes({"vec": Vector([0.1] * 1024)})` was 3 (the key
    only), so the first assertion fails. Production lines: the shape checks at the end of
    `recall.observability._payload_bytes`.
    """
    from pgvector import SparseVector, Vector

    from recall.observability import _payload_bytes

    assert _payload_bytes({"vec": Vector([0.1] * 1024)}) == 3 + 4 * 1024
    assert _payload_bytes(SparseVector({1: 0.5, 7: 0.25}, 30522)) == 16
    assert _payload_bytes(datetime(2026, 10, 31, tzinfo=timezone.utc)) == 8
    # Controls: the cases that already counted are unchanged.
    assert _payload_bytes(["ab", 1, None, True]) == 2 + 8


# --- DEF-25 (NUM-003): a hashing dimension it cannot build is refused ----------------------


@pytest.mark.parametrize("name", ["hashing-128", "hashing:384"])
def test_hashing_embedder_refuses_a_dimension_other_than_64(name: str) -> None:
    """DEF-25: `resolve_embedder` built a 64 dimension embedder for any `hashing-<n>`.

    Red proof: at 8f67f5c70 `resolve_embedder("hashing-128").dim == 64` and nothing raised, so
    the `pytest.raises` fails with DID NOT RAISE. Production line: the suffix check in the
    hashing branch of `recall.embeddings.resolve_embedder`.
    """
    from recall.embeddings import resolve_embedder

    with pytest.raises(ValueError, match="always 64"):
        resolve_embedder(name, env={})


@pytest.mark.parametrize("name", ["hashing", "hashing-64", "hashing:64"])
def test_hashing_embedder_spellings_that_mean_64_still_resolve(name: str) -> None:
    """DEF-25 control: the spellings that already meant 64 dimensions are unchanged."""
    from recall.embeddings import resolve_embedder

    assert resolve_embedder(name, env={}).dim == 64


# --- DEF-27 (NUM-005): the learned sparse leg refuses a k it cannot return ------------------


def test_sparse_ef_search_refuses_a_k_beyond_the_hnsw_ceiling() -> None:
    """DEF-27: `sparse_ef_search` clamped a k above 1000 silently; the dense leg refuses it.

    No legal `hnsw.ef_search` can then return k rows, so the caller would never learn that the
    leg truncated. Reachable when the dense leg is off (a SPLADE-only configuration).

    Red proof: at 8f67f5c70 `sparse_ef_search(1001)` returned 1000, so the `pytest.raises` fails
    with DID NOT RAISE. Production line: the `k > _HNSW_EF_SEARCH_MAX` check in
    `recall.store.sparse_ef_search`.
    """
    from recall.store import _HNSW_EF_SEARCH_MAX, sparse_ef_search

    with pytest.raises(ValueError, match="silently truncate"):
        sparse_ef_search(_HNSW_EF_SEARCH_MAX + 1)
    # Control: the largest legal k still gets the capped value.
    assert sparse_ef_search(_HNSW_EF_SEARCH_MAX) == _HNSW_EF_SEARCH_MAX


# --- DEF-30 (DAT-005): the lexical leg breaks rank ties deterministically -------------------


def _lexical_sql(vec: list[float] | None) -> str:
    from recall.store import PgVectorStore

    store = PgVectorStore.__new__(PgVectorStore)
    store._table = "chunks"
    store._tenant = "t"
    store.hidden_sources = frozenset  # type: ignore[method-assign]  # a stand-in: no request is open
    captured: list[str] = []

    class _Conn:
        def execute(self, sql: str, params: object = None) -> "_Conn":
            captured.append(sql)
            return self

        def fetchall(self) -> list[object]:
            return []

    store._with_retry = lambda op: op(_Conn())  # type: ignore[method-assign]
    assert store._query_sparse("alpha beta", 5, vec=vec) == []
    return " ".join(captured[0].split())


@pytest.mark.parametrize("vec", [None, [0.1, 0.2, 0.3]], ids=["lexical", "lexical-with-vector"])
def test_lexical_leg_breaks_rank_ties(vec: list[float] | None) -> None:
    """DEF-30: both lexical SQL shapes ordered by rank alone before LIMIT.

    ts_rank plus the constant numeric boost ties readily, so which tied rows survived LIMIT k,
    and their order into rank-based fusion, depended on the plan. Asserted on the statement the
    store sends, because the tie only shows on a database whose plan happens to differ.

    Red proof: at 8f67f5c70 every ORDER BY in `PgVectorStore._query_sparse` ended at
    `rank DESC` / `score DESC`, so the regex finds no tie-breaker and the assertion fails for both
    shapes. The tie-breaker must lead with the root-relative file, not the chunk id: the id hashes
    the absolute path, see `test_lexical_ties_rank_the_same_wherever_the_corpus_lives`. At
    8e8ed30fd (`, c.id` / `, id`) this assertion fails for both shapes too.
    """
    sql = _lexical_sql(vec)
    orders = re.findall(r"ORDER BY (\w+) DESC(, COALESCE\((?:c\.)?metadata->>'file')?", sql)
    assert orders, sql
    assert all(tie for _, tie in orders), sql


@requires_db
@pytest.mark.parametrize("with_vector", [False, True], ids=["lexical", "lexical-with-vector"])
def test_lexical_ties_rank_the_same_wherever_the_corpus_lives(
    tmp_path: Path, make_store, with_vector: bool
) -> None:
    """The same corpus indexed under two directories returns its lexical ties in one order.

    Eight files whose text matches the query identically tie on `ts_rank`. The chunk id is
    `md5(absolute_path:ordinal)`, so breaking ties by id ordered them by a hash of the directory:
    the LoCoMo harness indexes from a fresh temp dir per run, and on 2026-11-07 two identical
    retrieval runs of master returned the same top-20 list for 5 of 1,536 questions (v0.14.0,
    which had no tie-break: 1,442). The order must follow the root-relative file instead.

    Red proof: at 8e8ed30fd (`ORDER BY rank DESC, c.id` in `PgVectorStore._query_sparse`) the top
    three are three md5-ordered files that differ between the two roots and are not `note_0..2`,
    so the first assertion fails for both shapes (a chance pass is 1 in 336 per root).
    """
    from recall.embeddings import HashingEmbedder
    from recall.index import Indexer

    embedder = HashingEmbedder(64)
    files_by_root = []
    for root in (tmp_path / "a", tmp_path / "b" / "deeper"):
        root.mkdir(parents=True)
        for i in range(8):
            # Same length and same query-term position, so ts_rank ties exactly; the trailing
            # word keeps every file distinct.
            (root / f"note_{i}.md").write_text(f"museum trip {'abcdefgh'[i]}word\n", encoding="utf-8")
        store = make_store(64)
        Indexer(store, embedder).index_path(root)
        vec = embedder.embed(["museum"])[0] if with_vector else None
        hits = store.query_sparse("museum", 3, vec=vec)
        files_by_root.append([hit.chunk.metadata["file"] for hit in hits])

    assert files_by_root[0] == ["note_0.md", "note_1.md", "note_2.md"], files_by_root
    assert files_by_root[1] == files_by_root[0], files_by_root


def _tied_lexical_ids(make_store, ords: dict[str, object], with_vector: bool) -> list[str]:
    """Upsert one file's chunks whose text ties exactly on `ts_rank`, and search for them."""
    from recall.types import Chunk

    store = make_store(64)
    chunks = [
        Chunk(cid, "/abs/note.md", "museum trip", {"file": "note.md"} | ({} if o is None else {"ord": o}))
        for cid, o in ords.items()
    ]
    vector = [1.0] + [0.0] * 63
    store.upsert(chunks, [vector for _ in chunks])
    hits = store.query_sparse("museum", len(chunks), vec=vector if with_vector else None)
    return [hit.chunk.id for hit in hits]


@requires_db
@pytest.mark.parametrize("with_vector", [False, True], ids=["lexical", "lexical-with-vector"])
def test_lexical_ties_rank_ords_as_python_reads_them(make_store, with_vector: bool) -> None:
    """Within one file, tied rows order by the integer ord Python reads, else 0, then id.

    `recall.related._ordinal` and `recall.records._sort_ordinal` read a string "1" as no ordinal
    (0) and -1 as -1. The tie order read the text with `'^[0-9]+$'`, so "1" ranked 1 and -1
    ranked 0, and which of these survived LIMIT k disagreed with every Python reader of the row.

    Red proof, CI on PR 1311 (pgvector/pgvector:pg18, 2026-11-15): at 8f8e90e21, with
    `_lexical_tie_order` still reading `'^[0-9]+$'` as bigint, both nodes failed this assertion
    with `['b-neg', 'e-zero', ...]` where `['b-neg', 'a-str', ...]` was expected: the string "1"
    ranked 1. Green on the fix, d383ccc9f.
    """
    from recall.related import _ordinal
    from recall.types import Chunk

    ords: dict[str, object] = {"a-str": "1", "b-neg": -1, "c-two": 2, "d-one": 1, "e-zero": 0}
    python = sorted(ords, key=lambda cid: (_ordinal(Chunk(cid, "", "", {"ord": ords[cid]})) or 0, cid))
    assert python == ["b-neg", "a-str", "e-zero", "d-one", "c-two"]
    assert _tied_lexical_ids(make_store, ords, with_vector) == python


@requires_db
@pytest.mark.parametrize("with_vector", [False, True], ids=["lexical", "lexical-with-vector"])
def test_lexical_ties_survive_an_ord_past_bigint(make_store, with_vector: bool) -> None:
    """One matching row with an ord past 2**63 must not fail the whole search.

    Its red is the query raising, which this test turns into its own failure on purpose: not
    raising is the behaviour under test. Red proof, same CI run at 8f8e90e21: both nodes failed
    on `value "100000000000000000000" is out of range for type bigint`. Green on d383ccc9f.
    """
    try:
        got = _tied_lexical_ids(make_store, {"m0": 0, "w-big": 10**20}, with_vector)
    except psycopg.errors.NumericValueOutOfRange as exc:
        pytest.fail(f"the lexical leg raised on a large ord: {exc}")
    assert got == ["m0", "w-big"]


@requires_db
@pytest.mark.parametrize("with_vector", [False, True], ids=["lexical", "lexical-with-vector"])
def test_lexical_ties_with_one_file_and_ord_order_by_id_in_code_point_order(
    make_store, with_vector: bool
) -> None:
    """The id, the last tie-break, sorts as Python sorts strings, not by the database collation.

    The file term already orders `COLLATE "C"`; the id term did not, so under a linguistic
    collation (the CI service's en_US.utf8 sorts case-insensitively first) the rows that tie on
    file and ord came back in an order no Python comparison of their ids produces.

    Red proof, CI on PR 1311 (pgvector/pgvector:pg18, 2026-11-15): at ef139ad2f, the id term
    without `COLLATE "C"`, both nodes failed this assertion with `['a-one', 'b-...o', 'C-three']`
    (as pytest truncated it), the case-insensitive order. Green on the fix, 70e80d78b.
    """
    ids = ["B-two", "a-one", "C-three", "b-four"]
    assert sorted(ids) == ["B-two", "C-three", "a-one", "b-four"]
    assert _tied_lexical_ids(make_store, dict.fromkeys(ids, 0), with_vector) == sorted(ids)


# --- DEF-32 (DEPLOY-002): an unmigrated database says so, with the command that fixes it ----


def test_missing_vector_type_raises_schema_too_old(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEF-32: `_prepare_connection` let pgvector's ProgrammingError escape.

    On a database where migration 0001 (the only CREATE EXTENSION) has not run, store
    construction failed before `check_schema` could raise SchemaTooOld with its guidance.

    Red proof: at 8f67f5c70 the ProgrammingError escaped unchanged, so `pytest.raises(
    SchemaTooOld)` fails with that error. Production line: the `except psycopg.ProgrammingError`
    around `register_vector` in `recall.store_connection._prepare_connection`.
    Retargeted from `recall.store`: red_proofs.toml#store-connection-schema-too-old-relabels-nothing
    """
    import recall.store_connection as store_module
    from recall.schema import SchemaTooOld

    def _absent(conn: object) -> None:
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(store_module, "register_vector", _absent)
    with pytest.raises(SchemaTooOld, match="recall schema apply"):
        store_module._prepare_connection(object(), "t", None)  # type: ignore[arg-type]


def test_other_programming_errors_from_register_vector_are_not_relabelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEF-32 control: only pgvector's missing-type error becomes SchemaTooOld."""
    import recall.store_connection as store_module

    def _other(conn: object) -> None:
        raise psycopg.ProgrammingError("something else")

    monkeypatch.setattr(store_module, "register_vector", _other)
    with pytest.raises(psycopg.ProgrammingError, match="something else"):
        store_module._prepare_connection(object(), "t", None)  # type: ignore[arg-type]
