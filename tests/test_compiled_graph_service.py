"""Building the compiled graph for a store: mode, lineage, backoff, erasure, never raising into a write.

Fake transport and fake embedder; no network. Red proof, recorded 2026-11-26 (production symbols
in ``recall.compiled_graph.service``):

- ``test_mode_by_tenant_overrides``: the per-tenant map ignored fails on the override.
- ``test_a_malformed_tenant_entry_is_refused`` (CCA ENV-002): against the pre-fix
  ``compiled_graph_mode`` fails with no exception, the tenant served the global ``active``.
- ``test_a_tenant_name_may_hold_a_colon`` (CCA FA-1-2): against the pass-1 parser, which split on
  the first colon, fails with ``ValueError`` on ``team:active``.
- ``test_a_bad_mode_never_fails_the_write_or_the_promotion`` (CCA FA-1-1): against the pass-1
  ``ensure_for_store`` and ``ensure_for_generation`` fails with the raised ``ValueError``.
- ``test_the_server_refuses_a_bad_tenant_map_at_startup`` (CCA FA-1-1): against the pass-1
  ``_validate_runtime_options`` fails with no exception.
- ``test_a_partial_erase_serves_nothing`` (CCA FA-1-3): against the pass-1
  ``erase_forgotten_sources``, which left the manifest, fails with no exception, the cached
  records served.
- ``test_a_relative_artifact_root_is_refused`` (CCA ENV-003): against the pre-fix
  ``artifact_root``, which resolved a relative root against each process's cwd, fails with no
  exception.
- ``test_body_from_chunks_keeps_offsets``: chunks concatenated without their offsets fails on the
  slice equality.
- ``test_a_build_reports_sources_without_offsets`` and
  ``test_a_dry_run_reports_sources_without_offsets`` (recorded 2026-11-27): with
  ``recall.compiled_graph.build.without_offsets`` mutated to ``return False``, both fail on the
  count assertion, the build and the dry run each reporting ``0`` skipped for a source whose only
  chunk has ``text_start=None``. Before the fix such a source was skipped without being counted.
- ``test_body_from_chunks_places_each_code_span`` and
  ``test_a_dry_run_counts_a_code_source_as_one_to_compile`` (recorded 2026-11-27):
  ``recall.compiled_graph.promotion.placements`` ignoring ``TEXT_SPANS_KEY`` fails both, on the
  empty body slice and on ``0 source(s) to compile``; ``body_from_chunks`` placing
  ``chunk.text`` instead of ``chunk.text[offset:]`` fails the first on the class chunk's second run.
- ``test_a_source_whose_offsets_place_nothing_is_counted`` (recorded 2026-11-27, CCA CODE-001):
  against ``without_offsets`` judged by ``promotion._offsets`` (commit adce9b281), it fails on the
  count assertion: ``text_start=-1`` passes ``_offsets`` but ``body_from_chunks`` places nothing,
  so the source was skipped and reported as ``0`` skipped.
- ``test_a_dry_run_reports_sources_without_offsets`` again (recorded 2026-11-27, CCA CODE-004): it
  now asserts the build's phrasing, ``1 source(s) skipped``; against the dry run of d48d393a0,
  which said ``1 skipped``, it fails on that assertion.
- ``test_no_skip_clause_when_every_source_has_offsets`` (recorded 2026-11-27, CCA CODE-006):
  against d48d393a0, which printed ``0 source(s) skipped because ...`` on every build, it fails on
  the build-message assertion. Its first assertion requires the success line (CCA FA-1-1): with
  ``ensure_compiled_graph``'s publish step mutated to ``if True:``, so the build returns ``not
  built: a source was forgotten``, it fails on that assertion, where ``"built" in message`` passed.
- ``test_the_offset_docs_name_the_mcp_ingest_route`` (recorded 2026-11-28, CCA FA-1-1..3 of run
  20261128T105336Z; re-proved 2026-11-28 for FA-3-3, since the wording that first failed it was
  never committed): with " on the legacy route" deleted from ``docs/COMPILED_GRAPH.md``'s "a code
  file indexed by `recall index` or by MCP ingest on the legacy route", it fails on ``assert not
  unqualified``, naming that passage. It fails the same way with "MCP ingest" in that mutated
  phrase replaced by "the MCP write path", and again by "`recall_ingest`", so each name of the
  route is checked (FA-3-4).
- ``test_off_or_rootless_builds_nothing``: the mode check removed fails on the call count.
- ``test_build_writes_an_artifact_the_loader_serves``: the loader lineage built without the model
  fails with ``ArtifactMissing``.
- ``test_existing_artifact_is_not_rebuilt``: the in-force check removed fails on the call count.
- ``test_credit_stop_sets_backoff_and_never_raises``: the backoff file not written fails on the
  second call count.
- ``test_forced_build_clears_backoff``: ``force`` ignored fails on the call count.
- ``test_config_error_is_reported_not_raised``: the error re-raised fails with an exception.
- ``test_erase_forgotten_sources_removes_artifacts_and_cache``: artifacts kept on forget fails on
  the quote check.
- ``test_a_forget_keeps_another_tenants_artifacts`` (recorded 2026-11-27): the erase globbing every
  tenant folder again (``root.glob("tenant-*/cg-*/records.jsonl")``) fails on the other tenant's
  artifact count.
- ``test_artifact_dropped_when_a_source_vanished_during_build``: the post-write presence check
  removed fails on ``ArtifactMissing``.
- ``test_generation_build_fixes_the_generation_first``: ``set_fixed_generation`` removed fails on
  ``store.fixed``.
- ``test_generation_build_never_raises_into_the_promotion``: the broad catch narrowed to
  ``KeyError`` fails with ``RuntimeError``.

The source policy decides what is compiled (SEC-001), recorded 2026-11-28. Before the fix (the
build ignored the policy), every test below except
``test_a_source_with_the_compile_purpose_is_compiled``, the positive control, failed on its call
count or its withheld clause. Mutations of ``recall.compiled_graph.service``, each failing on the
same assertions:

- ``_admitted`` returning every chunk (``if True: return list(chunks), 0``):
  ``test_a_source_without_the_compile_purpose_is_withheld``,
  ``test_a_chunk_under_an_older_policy_withholds_its_source``,
  ``test_an_egress_restricted_source_needs_egress_permission``,
  ``test_a_principal_the_rule_does_not_list_is_withheld`` and
  ``test_the_dry_run_counts_withheld_sources_as_the_build_does`` fail.
- ``_admitted`` letting a source's last chunk decide instead of any chunk:
  ``test_a_chunk_under_an_older_policy_withholds_its_source`` fails on ``assert 1 == 0``.
- The context built with ``purpose="retrieval"``: ``test_a_source_without_the_compile_purpose_is_withheld``
  and the dry run test fail.
- ``test_an_unreadable_policy_builds_nothing_and_never_raises`` failed before the fix with the
  artifact built (the missing file was never read).
- ``test_a_policy_change_rebuilds_the_artifact``: before the policy digest joined the lineage, and
  with ``lineage["policy"] = policy.digest`` mutated to ``pass``, it fails on the second build
  returning ``compiled graph in force for g1``.
- ``test_the_policy_is_parsed_once_per_file_version``: before the fix it failed on ``0 == 1`` (the
  lineage never read the policy); with the memo lookup mutated to ``policy = None`` it fails on
  ``2 == 1``. ``test_without_a_policy_the_lineage_is_unchanged`` is the control and passed both.
- ``test_a_compile_context_change_rebuilds_the_artifact`` (final review I1): before the operator
  context joined the lineage, and with that line mutated away, it fails on the second build
  returning ``compiled graph in force for g1``.
- ``test_a_build_reads_the_policy_file_not_the_memo`` (final review M1): before a build cleared
  the memo, and with ``_POLICY_MEMO.clear()`` in ``ensure_compiled_graph`` mutated to ``pass``, it
  fails on ``assert 1 == 0`` (the stale admitting policy was used).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from recall.compiled_graph.anchors import build_source_anchors
from recall.compiled_graph.artifact import ArtifactMissing, load_artifact
from recall.compiled_graph import serving
from recall.compiled_graph.service import (
    body_from_chunks,
    compiled_graph_mode,
    ensure_compiled_graph,
    erase_forgotten_sources,
    estimate_compile,
    serving_lineage,
    tenant_folder,
)
from recall.index import code_pieces
from recall.security_policy import SourceSecurityPolicy, load_source_policy
from recall.types import TEXT_SPANS_KEY, Chunk

BODY = "Alice owns the release checklist. " + "x" * 2_000 + " The deploy uses port 18015."
BINDING = {"generation_id": "g1", "corpus_fingerprint": "cf1"}


class FakeEmbedder:
    dim = 4
    name = "fake-4"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(text)), 0.0, 0.0] for text in texts]


class Transport:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.calls = 0

    def __call__(self, url: str, body: bytes, headers: Mapping[str, str], timeout: float):  # type: ignore[no-untyped-def]  # matches provider.Transport
        self.calls += 1
        if self.status != 200:
            return self.status, {}, b"{}"
        anchor = build_source_anchors("a.md", BODY)[0].id
        record = {"kind": "fact", "summary": "Alice owns the release checklist.", "detail": "",
                  "entities": ["Alice"], "evidence_anchor_ids": [anchor]}
        content = json.dumps({"records": [record]})
        reply = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        return 200, {}, json.dumps(reply).encode()


def _chunks() -> list[Chunk]:
    return [
        Chunk(id=f"a.md:{i}", source="a.md", text=BODY[start : start + 1_000],
              metadata={"file": "a.md", "text_start": start, "text_end": min(start + 1_000, len(BODY))})
        for i, start in enumerate(range(0, len(BODY), 1_000))
    ]


def _env(root: Path, mode: str = "active") -> dict[str, str]:
    return {
        "RECALL_COMPILED_GRAPH_MODE": mode,
        "RECALL_COMPILED_GRAPH_ARTIFACT_ROOT": str(root),
        "RECALL_COMPILED_GRAPH_API_KEY": "sk-test",
        "RECALL_COMPILED_GRAPH_MODEL": "openai/gpt-6-luna-pro",
        "RECALL_COMPILED_GRAPH_MAX_USD": "1",
        "RECALL_COMPILED_GRAPH_COST_PER_1K_INPUT": "0.001",
        "RECALL_COMPILED_GRAPH_COST_PER_1K_OUTPUT": "0.002",
    }


def _ensure(env: Mapping[str, str], transport: Transport, **kwargs: object) -> str:
    return ensure_compiled_graph(
        "t1", _chunks(), BINDING, FakeEmbedder(), env=env, transport=transport,
        sleep=lambda _: None, **kwargs,  # type: ignore[arg-type]  # forwarding keyword options under test
    )


def test_mode_by_tenant_overrides() -> None:
    env = {"RECALL_COMPILED_GRAPH_MODE": "shadow",
           "RECALL_COMPILED_GRAPH_MODE_BY_TENANT": "t1:active, t2:off"}
    assert compiled_graph_mode(env, "t1") == "active"
    assert compiled_graph_mode(env, "t2") == "off"
    assert compiled_graph_mode(env, "t3") == "shadow"
    assert compiled_graph_mode({}, "t1") == "off"
    with pytest.raises(ValueError):
        compiled_graph_mode({"RECALL_COMPILED_GRAPH_MODE": "on"}, "t1")


@pytest.mark.parametrize("entries", ["t1=off", "t1 off", ":off", "t2:on, t1:off"])
def test_a_malformed_tenant_entry_is_refused(entries: str) -> None:
    env = {"RECALL_COMPILED_GRAPH_MODE": "active", "RECALL_COMPILED_GRAPH_MODE_BY_TENANT": entries}
    with pytest.raises(ValueError, match="RECALL_COMPILED_GRAPH_MODE_BY_TENANT"):
        compiled_graph_mode(env, "t1")


def test_a_tenant_name_may_hold_a_colon() -> None:
    env = {"RECALL_COMPILED_GRAPH_MODE_BY_TENANT": "org:team:active, t2:off"}
    assert compiled_graph_mode(env, "org:team") == "active"
    assert compiled_graph_mode(env, "t2") == "off"


def test_a_bad_mode_never_fails_the_write_or_the_promotion(tmp_path: Path) -> None:
    from recall.compiled_graph import service

    class Store:
        tenant = "t1"

    env = {**_env(tmp_path), "RECALL_COMPILED_GRAPH_MODE_BY_TENANT": "t2=off"}
    assert service.ensure_for_store(Store(), FakeEmbedder(), env).startswith("compiled graph not built")  # type: ignore[arg-type]  # only the tenant is read before the refusal
    message = service.ensure_for_generation("postgresql://x", "t1", "g7", FakeEmbedder, env)
    assert message.startswith("compiled graph not built")


def test_the_server_refuses_a_bad_tenant_map_at_startup() -> None:
    from recall_mcp.settings import _validate_runtime_options

    with pytest.raises(ValueError, match="RECALL_COMPILED_GRAPH_MODE_BY_TENANT"):
        _validate_runtime_options({"RECALL_COMPILED_GRAPH_MODE_BY_TENANT": "t2=off"})


def test_a_partial_erase_serves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from recall.compiled_graph import service

    env = _env(tmp_path)
    _ensure(env, Transport())
    lineage = serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert lineage is not None
    load_artifact(tenant_folder(tmp_path, "t1"), lineage)

    def stops_part_way(path: Path) -> None:
        (Path(path) / "records.jsonl").unlink()
        raise PermissionError("a member is held open")

    monkeypatch.setattr(service.shutil, "rmtree", stops_part_way)
    with pytest.raises(service.CompiledGraphErasureIncomplete):
        erase_forgotten_sources(["a.md"], tenant="t1", env=env)
    with pytest.raises(ArtifactMissing):
        load_artifact(tenant_folder(tmp_path, "t1"), lineage)


def test_a_relative_artifact_root_is_refused(tmp_path: Path) -> None:
    from recall.compiled_graph import service
    from recall_mcp.settings import _validate_runtime_options

    env = {**_env(tmp_path), "RECALL_COMPILED_GRAPH_ARTIFACT_ROOT": "graphs"}
    with pytest.raises(ValueError, match="RECALL_COMPILED_GRAPH_ARTIFACT_ROOT"):
        service.artifact_root(env)
    with pytest.raises(ValueError, match="RECALL_COMPILED_GRAPH_ARTIFACT_ROOT"):
        _validate_runtime_options({"RECALL_COMPILED_GRAPH_ARTIFACT_ROOT": "graphs"})


def test_body_from_chunks_keeps_offsets() -> None:
    chunks = _chunks()
    body = body_from_chunks(chunks)
    for chunk in chunks:
        assert body[chunk.metadata["text_start"] : chunk.metadata["text_end"]] == chunk.text
    gap = [Chunk(id="g:0", source="g", text="abc", metadata={"text_start": 5, "text_end": 8})]
    assert body_from_chunks(gap) == "     abc"


def _chunks_with_an_unplaced_source() -> list[Chunk]:
    unplaced = Chunk(id="c.py:0", source="c.py", text="def f():\n    return 3",
                     metadata={"file": "c.py", "text_start": None, "text_end": None})
    return [*_chunks(), unplaced]


def test_a_build_reports_sources_without_offsets(tmp_path: Path) -> None:
    message = ensure_compiled_graph(
        "t1", _chunks_with_an_unplaced_source(), BINDING, FakeEmbedder(), env=_env(tmp_path),
        transport=Transport(), sleep=lambda _: None,
    )
    assert "built" in message, message
    assert "1 source(s) skipped because no chunk carries usable character offsets" in message, message


def test_a_dry_run_reports_sources_without_offsets(tmp_path: Path) -> None:
    estimate = estimate_compile("t1", _chunks_with_an_unplaced_source(), _env(tmp_path))
    assert "1 source(s) to compile" in estimate, estimate
    assert "1 source(s) skipped because no chunk carries usable character offsets" in estimate, estimate


def test_a_source_whose_offsets_place_nothing_is_counted(tmp_path: Path) -> None:
    unplaceable = Chunk(id="d.md:0", source="d.md", text="hello",
                        metadata={"file": "d.md", "text_start": -1, "text_end": 5})
    estimate = estimate_compile("t1", [*_chunks(), unplaceable], _env(tmp_path))
    assert "1 source(s) skipped because no chunk carries usable character offsets" in estimate, estimate


def test_no_skip_clause_when_every_source_has_offsets(tmp_path: Path) -> None:
    message = ensure_compiled_graph(
        "t1", _chunks(), BINDING, FakeEmbedder(), env=_env(tmp_path),
        transport=Transport(), sleep=lambda _: None,
    )
    estimate = estimate_compile("t1", _chunks(), _env(tmp_path / "dry"))
    assert message.startswith("compiled graph built for "), message
    assert "skipped because" not in message, message
    assert "skipped because" not in estimate, estimate


CODE_SOURCE = "class C:\n    x = 1\n\n    def m(self):\n        return 1\n\n    y = 2\n"


def _code_chunks() -> list[Chunk]:
    return [
        Chunk(id=f"c.py:{i}", source="c.py", text=text, metadata=meta)
        for i, (text, meta) in enumerate(code_pieces(CODE_SOURCE, file="c.py", repo=None))
    ]


def test_body_from_chunks_places_each_code_span() -> None:
    chunks = _code_chunks()
    body = body_from_chunks(chunks)
    for chunk in chunks:
        for start, end, offset in chunk.metadata[TEXT_SPANS_KEY]:
            assert body[start:end] == chunk.text[offset : offset + end - start]
            assert body[start:end] == CODE_SOURCE[start:end]


def test_a_dry_run_counts_a_code_source_as_one_to_compile(tmp_path: Path) -> None:
    estimate = estimate_compile("t1", _code_chunks(), _env(tmp_path))
    assert "1 source(s) to compile" in estimate, estimate
    assert "skipped because" not in estimate, estimate


def test_the_offset_docs_name_the_mcp_ingest_route() -> None:
    """Whether MCP ingest records offsets depends on its route: the generation route chunks with
    ``CodeChunker`` and records ``text_spans`` (``recall_mcp/server_ingest.py``, the
    ``route.uses_generation`` branch), the legacy route with ``chunk_code`` and records none.
    The guide, changelog, and pending fragments must qualify mentions of MCP ingest in entries
    about offsets. The changelog retains those entries across release bumps, so the check still
    covers them when the newest release has no offset changes. Other entries can name
    ``recall_ingest`` for reasons unrelated to offsets, such as the ``indexed_via`` channel."""
    root = Path(__file__).resolve().parents[1]
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    fragments = [
        path.read_text(encoding="utf-8")
        for path in sorted((root / "changelog.d").glob("*.md"))
        if path.name != "README.md"
    ]
    entries = [
        entry
        for note in (changelog, *fragments)
        for entry in re.split(r"(?m)^(?=\* |#{1,6} )", note)
        if re.search(r"offset|text_spans", entry)
    ]
    assert any("text_spans" in entry for entry in entries), "the changelog must retain the code offset documentation"
    texts = {
        "CHANGELOG.md": "\n".join(entries),
        "docs/COMPILED_GRAPH.md": (root / "docs/COMPILED_GRAPH.md").read_text(encoding="utf-8"),
    }
    route_names = r"(?:MCP ingest|MCP write path|recall_ingest`?)"
    unqualified = []
    for name, text in texts.items():
        flat = " ".join(text.split())
        for match in re.finditer(route_names + r"(?! on the (?:legacy|generation) route)", flat):
            unqualified.append((name, flat[max(0, match.start() - 60) : match.end() + 60]))
    assert not unqualified, unqualified


def test_off_or_rootless_builds_nothing(tmp_path: Path) -> None:
    transport = Transport()
    assert _ensure(_env(tmp_path, "off"), transport) == ""
    env = _env(tmp_path)
    del env["RECALL_COMPILED_GRAPH_ARTIFACT_ROOT"]
    assert "RECALL_COMPILED_GRAPH_ARTIFACT_ROOT is not set" in _ensure(env, transport)
    assert transport.calls == 0


def test_build_writes_an_artifact_the_loader_serves(tmp_path: Path) -> None:
    env = _env(tmp_path)
    message = _ensure(env, Transport())
    assert "built" in message
    lineage = serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert lineage is not None
    artifact = load_artifact(tenant_folder(tmp_path, "t1"), lineage)
    assert artifact.records[0].edges == ("a.md:0", "a.md:1")


def test_existing_artifact_is_not_rebuilt(tmp_path: Path) -> None:
    env = _env(tmp_path)
    _ensure(env, Transport())
    again = Transport()
    assert "in force" in _ensure(env, again)
    assert again.calls == 0


def test_credit_stop_sets_backoff_and_never_raises(tmp_path: Path) -> None:
    env = _env(tmp_path)
    refused = Transport(402)
    assert "credit" in _ensure(env, refused)
    assert refused.calls == 1
    later = Transport()
    assert "backoff" in _ensure(env, later)
    assert later.calls == 0


def test_forced_build_clears_backoff(tmp_path: Path) -> None:
    env = _env(tmp_path)
    _ensure(env, Transport(402))
    forced = Transport()
    assert "built" in _ensure(env, forced, force=True)
    assert forced.calls == 1


def test_config_error_is_reported_not_raised(tmp_path: Path) -> None:
    env = _env(tmp_path)
    del env["RECALL_COMPILED_GRAPH_API_KEY"]
    message = _ensure(env, Transport())
    assert "RECALL_COMPILED_GRAPH_API_KEY" in message
    del env["RECALL_COMPILED_GRAPH_MODEL"]
    assert "RECALL_COMPILED_GRAPH_MODEL" in _ensure(env, Transport())


def test_erase_forgotten_sources_removes_artifacts_and_cache(tmp_path: Path) -> None:
    env = _env(tmp_path)
    _ensure(env, Transport())
    removed, unreached = erase_forgotten_sources(["a.md"], tenant="t1", env=env)
    assert removed >= 1 and unreached == []
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"Alice owns the release checklist." not in path.read_bytes(), path


def test_a_forget_keeps_another_tenants_artifacts(tmp_path: Path) -> None:
    import numpy as np

    from recall.compiled_graph.artifact import ArtifactRecord, CompiledGraphArtifact, write_artifact

    record = ArtifactRecord("a.md#0", "a.md", "fact", ("x",), ("Alice",), ("c1",))
    for tenant in ("t1", "t2"):
        write_artifact(tenant_folder(tmp_path, tenant),
                       CompiledGraphArtifact({"tenant": tenant}, (record,), np.ones((1, 4), dtype=np.float32)))
    assert erase_forgotten_sources(["a.md"], tenant="t1", env=_env(tmp_path)) == (1, [])
    assert list(tenant_folder(tmp_path, "t1").glob("cg-*")) == []
    assert len(list(tenant_folder(tmp_path, "t2").glob("cg-*/records.jsonl"))) == 1


def test_artifact_dropped_when_a_source_vanished_during_build(tmp_path: Path) -> None:
    env = _env(tmp_path)
    message = _ensure(env, Transport(), all_present=lambda sources: False)
    assert "not built" in message
    lineage = serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert lineage is not None
    with pytest.raises(ArtifactMissing):
        load_artifact(tenant_folder(tmp_path, "t1"), lineage)


class _GenerationStoreDouble:
    """Stands in for ``GenerationStore``: records the generation fixed before chunks are read."""

    opened: list["_GenerationStoreDouble"] = []

    def __init__(self, dsn: str, dim: int, *, tenant: str) -> None:
        self.tenant = tenant
        self.fixed: str | None = None
        self.read_after_fix = False
        _GenerationStoreDouble.opened.append(self)

    def __enter__(self) -> "_GenerationStoreDouble":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def set_fixed_generation(self, generation_id: str) -> None:
        self.fixed = generation_id

    def iter_chunks(self, batch_size: int = 1000):  # type: ignore[no-untyped-def]  # mirrors the store
        self.read_after_fix = self.fixed is not None
        return iter(_chunks())

    def generation_binding(self) -> dict[str, str]:
        return {"generation_id": str(self.fixed), "corpus_fingerprint": "cf"}

    def sources_present(self, sources: list[str]) -> set[str]:
        return set(sources)

    def record_compiled_graph_root(self, root: Path) -> None:
        return None


def test_generation_build_fixes_the_generation_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from recall.compiled_graph import service

    monkeypatch.setattr("recall.generation_store.GenerationStore", _GenerationStoreDouble)
    monkeypatch.setattr(service, "urllib_transport", Transport())
    _GenerationStoreDouble.opened.clear()
    message = service.ensure_for_generation("postgresql://x", "t1", "g7", FakeEmbedder, _env(tmp_path))
    (store,) = _GenerationStoreDouble.opened
    assert store.fixed == "g7" and store.read_after_fix
    assert "built for g7" in message


def test_generation_build_never_raises_into_the_promotion(tmp_path: Path) -> None:
    from recall.compiled_graph import service

    def broken() -> FakeEmbedder:
        raise RuntimeError("model not available")

    message = service.ensure_for_generation("postgresql://x", "t1", "g7", broken, _env(tmp_path))
    assert message == "compiled graph not built for g7: RuntimeError"
    assert service.ensure_for_generation("postgresql://x", "t1", "g7", broken, _env(tmp_path, "off")) == ""


# --- The source policy decides what is compiled (SEC-001) ---

RETRIEVAL_ONLY = {"prefix": "a.md", "principals": [], "purposes": ["retrieval"], "redactions": []}
COMPILE = {**RETRIEVAL_ONLY, "purposes": ["retrieval", "compile"]}
WITHHELD = "1 source(s) withheld by the source policy for purpose compile"


def _policy_env(
    tmp_path: Path, rules: list[dict[str, object]], **extra: str
) -> tuple[dict[str, str], SourceSecurityPolicy]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    env = {**_env(tmp_path / "cg"), "RECALL_SOURCE_POLICY_FILE": str(path), **extra}
    policy = load_source_policy(env)
    assert policy is not None
    return env, policy


def _stamped(chunks: list[Chunk], digest: str) -> list[Chunk]:
    return [
        Chunk(id=chunk.id, source=chunk.source, text=chunk.text,
              metadata={**chunk.metadata, "security_policy_digest": digest})
        for chunk in chunks
    ]


def _build(env: Mapping[str, str], chunks: list[Chunk], transport: Transport) -> str:
    return ensure_compiled_graph(
        "t1", chunks, BINDING, FakeEmbedder(), env=env, transport=transport, sleep=lambda _: None,
    )


def test_a_source_without_the_compile_purpose_is_withheld(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [RETRIEVAL_ONLY])
    transport = Transport()
    message = _build(env, _stamped(_chunks(), policy.digest), transport)
    assert transport.calls == 0, message
    assert WITHHELD in message, message


def test_a_source_with_the_compile_purpose_is_compiled(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [COMPILE])
    transport = Transport()
    message = _build(env, _stamped(_chunks(), policy.digest), transport)
    assert transport.calls >= 1, message
    assert message.startswith("compiled graph built for "), message
    assert "withheld" not in message, message


def test_a_chunk_under_an_older_policy_withholds_its_source(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [COMPILE])
    first, *rest = _stamped(_chunks(), policy.digest)
    stale = _stamped([first], "0" * 64)
    transport = Transport()
    message = _build(env, [*stale, *rest], transport)
    assert transport.calls == 0, message
    assert WITHHELD in message, message


def test_an_egress_restricted_source_needs_egress_permission(tmp_path: Path) -> None:
    rule = {**COMPILE, "allow_egress": True}
    env, policy = _policy_env(tmp_path / "denied", [rule])
    transport = Transport()
    message = _build(env, _stamped(_chunks(), policy.digest), transport)
    assert transport.calls == 0, message
    assert WITHHELD in message, message
    env, policy = _policy_env(tmp_path / "allowed", [rule], RECALL_EGRESS_ALLOWED="1")
    transport = Transport()
    message = _build(env, _stamped(_chunks(), policy.digest), transport)
    assert transport.calls >= 1, message


def test_a_principal_the_rule_does_not_list_is_withheld(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [{**COMPILE, "principals": ["local"]}])
    transport = Transport()
    message = _build(env, _stamped(_chunks(), policy.digest), transport)
    assert transport.calls == 0, message
    assert WITHHELD in message, message


def test_the_dry_run_counts_withheld_sources_as_the_build_does(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [RETRIEVAL_ONLY])
    estimate = estimate_compile("t1", _stamped(_chunks(), policy.digest), env)
    assert "0 source(s) to compile" in estimate, estimate
    assert WITHHELD in estimate, estimate


def test_an_unreadable_policy_builds_nothing_and_never_raises(tmp_path: Path) -> None:
    env = {**_env(tmp_path), "RECALL_SOURCE_POLICY_FILE": str(tmp_path / "missing.json")}
    transport = Transport()
    message = _build(env, _chunks(), transport)
    assert message.startswith("compiled graph not built"), message
    assert transport.calls == 0, message


def test_without_a_policy_the_lineage_is_unchanged(tmp_path: Path) -> None:
    lineage = serving_lineage("t1", BINDING, FakeEmbedder(), _env(tmp_path))
    assert lineage is not None
    assert "policy" not in lineage


def test_a_policy_change_rebuilds_the_artifact(tmp_path: Path) -> None:
    env, first = _policy_env(tmp_path, [COMPILE])
    assert _build(env, _stamped(_chunks(), first.digest), Transport()).startswith("compiled graph built for ")
    before = serving_lineage("t1", BINDING, FakeEmbedder(), env)
    other = {**RETRIEVAL_ONLY, "prefix": "b.md"}
    _, second = _policy_env(tmp_path, [COMPILE, other])
    assert second.digest != first.digest
    message = _build(env, _stamped(_chunks(), second.digest), Transport())
    after = serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert message.startswith("compiled graph built for "), message
    assert after is not None and after != before
    assert after["policy"] == second.digest
    load_artifact(tenant_folder(tmp_path / "cg", "t1"), after)


def test_the_policy_is_parsed_once_per_file_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env, _ = _policy_env(tmp_path, [COMPILE])
    monkeypatch.setattr(serving, "_POLICY_MEMO", {})
    reads: list[object] = []
    real = serving.load_source_policy

    def counting(values: dict[str, str] | None = None) -> SourceSecurityPolicy | None:
        reads.append(values)
        return real(values)

    monkeypatch.setattr(serving, "load_source_policy", counting)
    serving_lineage("t1", BINDING, FakeEmbedder(), env)
    serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert len(reads) == 1
    _policy_env(tmp_path, [COMPILE, {**RETRIEVAL_ONLY, "prefix": "b.md"}])
    serving_lineage("t1", BINDING, FakeEmbedder(), env)
    assert len(reads) == 2


def test_a_compile_context_change_rebuilds_the_artifact(tmp_path: Path) -> None:
    env, policy = _policy_env(tmp_path, [{**COMPILE, "principals": ["local"]}])
    chunks = _stamped(_chunks(), policy.digest)
    assert WITHHELD in _build(env, chunks, Transport())
    transport = Transport()
    message = _build({**env, "RECALL_PRINCIPAL": "local"}, chunks, transport)
    assert message.startswith("compiled graph built for "), message
    assert "withheld" not in message, message
    assert transport.calls >= 1, message


def test_a_build_reads_the_policy_file_not_the_memo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env, _ = _policy_env(tmp_path, [RETRIEVAL_ONLY])
    path = env["RECALL_SOURCE_POLICY_FILE"]
    stat = Path(path).stat()
    # A rewrite that kept the size within one mtime tick: the memo still holds the old policy.
    _, admitting = _policy_env(tmp_path / "old", [COMPILE])
    monkeypatch.setattr(serving, "_POLICY_MEMO", {(path, stat.st_mtime_ns, stat.st_size): admitting})
    transport = Transport()
    message = _build(env, _stamped(_chunks(), admitting.digest), transport)
    assert transport.calls == 0, message
