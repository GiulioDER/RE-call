"""Write-time SEMANTIC lint — the missing-edge catch the static lint can't do.

The static `recall lint` checks edges you *wrote* (dangling / cycle / version-sibling). It is
blind to the edge you *forgot*: a new memo that is really about a prior settled decision but
never declares `supersedes:`. That relation is not in the frontmatter — it's in the meaning —
so only retrieval can find it. This is the write-time mirror of anti-re-litigation: query the
index with the new memo before committing; any high-similarity CLOSED decision it does not
reference is a candidate unlinked chain, surfaced for a one-keystroke confirm.

Pure core (no DB, no embedder) tested exhaustively here; the DB driver is proven on a planted
orphan corpus (requires_db).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recall.semantic_lint import (
    ChainCandidate,
    UnlinkedChain,
    find_unlinked_chains,
    is_closed_decision,
)

from tests.conftest import TEST_DSN, requires_db


def _c(name, cosine, closed=True):
    return ChainCandidate(name=name, cosine=cosine, is_closed_decision=closed)


# ── pure core: find_unlinked_chains ─────────────────────────────────────────

def test_flags_high_sim_closed_decision_not_referenced():
    cands = [_c("cache_ttl_v1.md", 0.82)]
    out = find_unlinked_chains("cache_ttl_v3.md", supersedes=set(), candidates=cands,
                               threshold=0.70)
    assert out == [UnlinkedChain("cache_ttl_v3.md", "cache_ttl_v1.md", 0.82)]


def test_skips_referenced_candidate():
    # the new memo already declares supersedes: cache_ttl_v2.md — no missing edge
    cands = [_c("cache_ttl_v2.md", 0.90)]
    out = find_unlinked_chains("cache_ttl_v3.md", supersedes={"cache_ttl_v2.md"},
                               candidates=cands, threshold=0.70)
    assert out == []


def test_skips_self():
    cands = [_c("a.md", 0.99)]
    assert find_unlinked_chains("a.md", set(), cands, 0.70) == []


def test_skips_below_threshold():
    cands = [_c("a.md", 0.55)]
    assert find_unlinked_chains("new.md", set(), cands, 0.70) == []


def test_skips_open_hypothesis_only_closed_decisions_flag():
    # an OPEN investigation legitimately coexists with a new related memo — not a missing edge
    cands = [_c("h021_reranking.md", 0.88, closed=False)]
    assert find_unlinked_chains("new.md", set(), cands, 0.70) == []


def test_sorts_by_cosine_descending():
    cands = [_c("a.md", 0.72), _c("b.md", 0.91), _c("c.md", 0.80)]
    out = find_unlinked_chains("new.md", set(), cands, 0.70)
    assert [u.prior for u in out] == ["b.md", "c.md", "a.md"]


# ── prior-decision detection: is_closed_decision ────────────────────────────

def test_is_closed_decision_true_for_settled_status():
    assert is_closed_decision("Rate limit is 100 rps. Status: adopted.")
    assert is_closed_decision("The experiment failed. Status: falsified.")
    assert is_closed_decision("This lane is closed.\nStatus: closed")


def test_is_closed_decision_true_for_closure_prose():
    assert is_closed_decision("This replaces the original lazy expiry choice.")
    assert is_closed_decision("Superseded by the new gateway approach.")


def test_is_closed_decision_false_for_open_or_plain():
    # an open hypothesis is not a settled decision
    assert not is_closed_decision("Early signal positive. Status: open, collecting data.")
    assert not is_closed_decision("Reciprocal Rank Fusion combines several ranked lists.")


# ── DB driver: semantic_lint over a planted-orphan corpus ───────────────────

def _write(d, name, text):
    (d / name).write_text(text, encoding="utf-8")


def _planted_corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    # correctly-linked pair (control: must NOT flag)
    _write(d, "retry_v1.md",
           "# Retry policy\nOutbound calls retry three times with backoff. Status: adopted.")
    _write(d, "retry_v2.md",
           "---\nsupersedes: retry_v1.md\n---\n# Retry policy revision\n"
           "Retries reduced to a single attempt after the thundering-herd incident. "
           "This replaces the three-attempt policy.")
    # PLANTED ORPHAN: a revision of the pricing-cache decision that forgets the supersedes link
    _write(d, "pricing_cache_v1.md",
           "# Pricing snapshot cache TTL\nThe pricing snapshot cache TTL is 15 minutes, "
           "refreshed lazily on first read after expiry. Status: adopted.")
    _write(d, "pricing_cache_rev.md",
           "# Snapshot caching update\nSnapshot pricing cache entries now expire after 60 "
           "seconds, refreshed proactively by a background worker instead of lazily.")
    # unrelated settled decision (control: must NOT flag — nothing similar)
    _write(d, "backups.md",
           "# Backups\nDatabase backups run every six hours with thirty-day retention. "
           "Status: adopted.")
    return d


@pytest.fixture
def semantic_fixture_retriever(monkeypatch):
    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def ensure_schema(self):
            pass

        def drop_table(self):
            pass

        def close(self):
            pass

    def hit(path):
        return SimpleNamespace(chunk=SimpleNamespace(metadata={"file": path}), score=0.9)

    monkeypatch.setattr("recall.semantic_lint.PgVectorStore", Store)
    monkeypatch.setattr(
        "recall.semantic_lint.Indexer",
        lambda *args, **kwargs: SimpleNamespace(index_path=lambda *args, **kwargs: None),
    )
    return hit



def test_semantic_lint_reuses_passages_without_writing_cache(
    tmp_path, monkeypatch, semantic_fixture_retriever,
):
    """red_proofs.toml#semantic-lint-ignores-warm-passage-cache"""
    from recall.cache import EmbeddingCache, embed_with_cache
    from recall.semantic_lint import semantic_lint

    warm = "A settled choice. Status: adopted."
    cold = "A new open note."
    _write(tmp_path, "prior.md", warm)
    _write(tmp_path, "revision.md", cold)
    embedded = []

    def embed(texts):
        embedded.extend(texts)
        return [[float(len(text)), 1.0] for text in texts]

    embedder = SimpleNamespace(name="lint-cache-fixture", dim=2, embed=embed)
    cache_path = tmp_path / "passages #1.sqlite"
    monkeypatch.setenv("RECALL_EMBED_CACHE", str(cache_path))
    with EmbeddingCache(cache_path) as cache:
        embed_with_cache(embedder, [warm], cache, purpose="passage")
    original_cache = cache_path.read_bytes()
    embedded.clear()

    def indexer(_store, embedder, *, cache=None):
        def index_path(_corpus_dir, *, glob):
            embed_with_cache(embedder, [warm, cold], cache, purpose="passage")

        return SimpleNamespace(index_path=index_path)

    monkeypatch.setattr("recall.semantic_lint.Indexer", indexer)
    monkeypatch.setattr(
        "recall.semantic_lint.HybridRetriever",
        lambda *args, **kwargs: SimpleNamespace(search=lambda *args, **kwargs: SimpleNamespace(hits=[])),
    )
    assert semantic_lint("fixture", embedder, tmp_path, 0.5) == []
    assert embedded == [cold]
    assert cache_path.read_bytes() == original_cache


def test_semantic_lint_skips_matching_directories(tmp_path, monkeypatch, semantic_fixture_retriever):
    """red_proofs.toml#semantic-lint-reads-a-directory"""
    from recall.semantic_lint import semantic_lint

    (tmp_path / "folder.md").mkdir()
    monkeypatch.setattr(
        "recall.semantic_lint.HybridRetriever",
        lambda *args, **kwargs: SimpleNamespace(search=lambda *args, **kwargs: SimpleNamespace(hits=[])),
    )
    try:
        result = semantic_lint("fixture", SimpleNamespace(dim=2), tmp_path, 0.5)
    except (IsADirectoryError, PermissionError):
        result = None
    assert result == []


def test_semantic_lint_counts_equivalent_reference_stems(tmp_path, monkeypatch, semantic_fixture_retriever):
    """red_proofs.toml#semantic-lint-counts-literal-basenames"""
    from recall.semantic_lint import semantic_lint

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _write(tmp_path / "a", "Policy.md", "Status: adopted.")
    _write(tmp_path / "b", "policy.md", "Status: adopted.")
    _write(tmp_path, "revision.md", "A related open note.")
    hit = semantic_fixture_retriever("a/Policy.md")
    monkeypatch.setattr(
        "recall.semantic_lint.HybridRetriever",
        lambda *args, **kwargs: SimpleNamespace(search=lambda *args, **kwargs: SimpleNamespace(hits=[hit])),
    )
    assert semantic_lint("fixture", SimpleNamespace(dim=2), tmp_path, 0.5) == []


def test_semantic_lint_skips_the_store_without_an_eligible_closed_decision(
    tmp_path, monkeypatch, semantic_fixture_retriever,
):
    """red_proofs.toml#semantic-lint-opens-store-without-eligible-decision"""
    from recall import semantic_lint as lint

    (tmp_path / "archived").mkdir()
    _write(tmp_path, "policy.md", "Status: adopted.")
    _write(tmp_path / "archived", "policy.md", "Status: closed.")
    _write(tmp_path, "investigation.md", "Status: open, collecting data.")
    store = Mock(wraps=lint.PgVectorStore)
    monkeypatch.setattr(lint, "PgVectorStore", store)
    monkeypatch.setattr(
        lint, "HybridRetriever",
        lambda *args, **kwargs: SimpleNamespace(
            search=lambda *args, **kwargs: SimpleNamespace(hits=[]),
        ),
    )

    assert lint.semantic_lint("fixture", SimpleNamespace(dim=2), tmp_path, 0.5) == []
    assert store.call_count == 0


def test_semantic_lint_expands_candidate_pool_before_fusion(tmp_path, monkeypatch, semantic_fixture_retriever):
    """red_proofs.toml#semantic-lint-keeps-the-default-candidate-pool"""
    from recall.retriever import DEFAULT_CANDIDATE_K
    from recall.semantic_lint import semantic_lint

    _write(tmp_path, "prior.md", "Status: adopted.")
    _write(tmp_path, "revision.md", "A related open note.")
    own = semantic_fixture_retriever("revision.md")
    prior = semantic_fixture_retriever("prior.md")
    chunks = DEFAULT_CANDIDATE_K + 1
    monkeypatch.setattr("recall.semantic_lint.chunk_text", lambda _body: [None] * chunks)

    def retriever(*args, candidate_k=DEFAULT_CANDIDATE_K):
        candidates = ([own] * chunks + [prior])[:candidate_k]
        return SimpleNamespace(search=lambda _query, k: SimpleNamespace(hits=candidates[:k]))

    monkeypatch.setattr("recall.semantic_lint.HybridRetriever", retriever)
    findings = semantic_lint("fixture", SimpleNamespace(dim=2), tmp_path, 0.5)
    assert [(row.new_memo, row.prior) for row in findings] == [("revision.md", "prior.md")]


@requires_db
def test_semantic_lint_flags_only_the_planted_orphan(tmp_path):
    import pytest

    from recall.semantic_lint import semantic_lint

    try:
        from recall.embeddings import FastEmbedEmbedder

        emb = FastEmbedEmbedder()
    except Exception:  # pragma: no cover - fastembed extra not installed
        pytest.skip("fastembed not installed (recall[fastembed])")

    corpus = _planted_corpus(tmp_path)
    # threshold 0.70 = bge-small's calibrated value (FINDINGS §2). Below it (e.g. 0.60) the
    # unrelated pairs land in bge-small's noise floor — the exact non-transfer this whole
    # project is about — so the threshold MUST be calibrated per embedder.
    findings = semantic_lint(TEST_DSN, emb, corpus_dir=corpus, threshold=0.70)

    flagged = {(f.new_memo, f.prior) for f in findings}
    # the orphan revision surfaces its unreferenced predecessor, and nothing else survives:
    assert flagged == {("pricing_cache_rev.md", "pricing_cache_v1.md")}
    # the correctly-linked pair is never flagged (retry_v2 references retry_v1, either direction)
    assert not any("retry" in f.prior for f in findings)
    # the unrelated settled decision is never flagged
    assert not any(f.prior == "backups.md" for f in findings)


@requires_db
def test_long_multichunk_memo_still_finds_its_prior(tmp_path):
    # BUG-001 (audit): self-hits are excluded only AFTER the retriever truncates to top-k, so a
    # memo long enough to produce >= k chunks fills every slot with its own chunks and the real
    # prior is dropped — a false negative that scales with memo length (the long-memo case the
    # tool targets). Must survive that.
    import pytest

    try:
        from recall.embeddings import FastEmbedEmbedder

        emb = FastEmbedEmbedder()
    except Exception:  # pragma: no cover
        pytest.skip("fastembed not installed (recall[fastembed])")

    from recall.semantic_lint import semantic_lint

    d = tmp_path / "corpus"
    d.mkdir()
    (d / "pricing_cache_v1.md").write_text(
        "# Pricing snapshot cache TTL\nThe pricing snapshot cache TTL is 15 minutes, refreshed "
        "lazily on first read after expiry. Status: adopted.", encoding="utf-8")
    # a long revision of the SAME decision (~15 chunks at 800 chars) that omits the supersedes
    sentence = ("Snapshot pricing cache entries now expire after 60 seconds and are refreshed "
                "proactively by a background worker instead of the old lazy read path. ")
    (d / "pricing_cache_rev.md").write_text(
        "# Snapshot caching update\n" + sentence * 90, encoding="utf-8")

    findings = semantic_lint(TEST_DSN, emb, corpus_dir=d, threshold=0.70)
    assert any(f.new_memo == "pricing_cache_rev.md" and f.prior == "pricing_cache_v1.md"
               for f in findings)


@requires_db
def test_duplicate_basenames_in_subdirs_are_not_misqueried(tmp_path):
    # DAT-001 (audit): keying per-file state by basename shadows same-named files in different
    # subdirs (the BUG-004 class the static lint fixed by keying on rel-path). A shadowed file
    # must not be queried with another file's body and fabricate a finding.
    import pytest

    try:
        from recall.embeddings import FastEmbedEmbedder

        emb = FastEmbedEmbedder()
    except Exception:  # pragma: no cover
        pytest.skip("fastembed not installed (recall[fastembed])")

    from recall.semantic_lint import semantic_lint

    d = tmp_path / "corpus"
    (d / "a").mkdir(parents=True)
    (d / "b").mkdir(parents=True)
    # a prior closed decision about pricing cache
    (d / "pricing_cache_v1.md").write_text(
        "# Pricing snapshot cache TTL\nThe pricing snapshot cache TTL is 15 minutes. "
        "Status: adopted.", encoding="utf-8")
    # two DIFFERENT files sharing basename topic.md: a/ is about backups, b/ about pricing cache
    (d / "a" / "topic.md").write_text(
        "# Backup retention\nDatabase backups run every six hours, thirty-day retention. "
        "Status: adopted.", encoding="utf-8")
    (d / "b" / "topic.md").write_text(
        "# Snapshot caching update\nSnapshot pricing cache entries now expire after 60 seconds, "
        "refreshed proactively instead of lazily.", encoding="utf-8")
    # a clean, uniquely-named orphan that MUST still be caught
    (d / "clean_rev.md").write_text(
        "# Cache refresh change\nThe pricing snapshot cache now refreshes proactively every 60 "
        "seconds rather than lazily on read.", encoding="utf-8")

    findings = semantic_lint(TEST_DSN, emb, corpus_dir=d, threshold=0.70)
    # the ambiguous basename must never appear as a subject (it can't be disambiguated)
    assert not any(f.new_memo == "topic.md" for f in findings)
    # the unambiguous orphan is still surfaced
    assert any(f.new_memo == "clean_rev.md" and f.prior == "pricing_cache_v1.md"
               for f in findings)


@pytest.fixture
def semantic_lint_cli_doubles(tmp_path, monkeypatch):
    from recall import cli, lint, semantic_lint
    from recall.cli_commands import lint_check

    corpus = tmp_path / "empty-corpus"
    corpus.mkdir()
    scan = Mock(return_value=[])
    repair = Mock(return_value=None)
    provider = Mock(return_value=SimpleNamespace(name="fixture-embedder"))
    analyze = Mock(return_value=[])
    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setattr(lint, "lint_corpus", scan)
    monkeypatch.setattr(lint_check, "_run_fix", repair)
    monkeypatch.setattr(lint_check, "_make_embedder", provider)
    monkeypatch.setattr(lint_check, "load_for", lambda _name: None)
    monkeypatch.setattr(lint_check, "resolved_path", lambda: tmp_path / "calibration.json")
    monkeypatch.setattr(semantic_lint, "semantic_lint", analyze)
    return corpus, scan, repair, provider, analyze


def test_cli_semantic_lint_refuses_before_work_under_source_policy(
    tmp_path, monkeypatch, semantic_lint_cli_doubles,
):
    """red_proofs.toml#semantic-lint-guard-precedes-work"""
    from recall import cli
    from recall.security_policy import SOURCE_POLICY_ENV

    corpus, scan, repair, provider, analyze = semantic_lint_cli_doubles
    policy = tmp_path / "policy.json"
    policy.write_text('{"default_deny": true, "rules": []}', encoding="utf-8")
    monkeypatch.setenv(SOURCE_POLICY_ENV, str(policy))
    monkeypatch.setenv("RECALL_PRINCIPAL", "fixture-policy-operator")

    refusal = None
    try:
        cli.main([
            "--dsn", "postgresql://localhost/unused", "--embedder", "hashing",
            "lint", str(corpus), "--semantic", "--fix", "--apply", "fixture-edge",
        ])
    except SystemExit as exc:
        refusal = str(exc)

    assert scan.call_count == repair.call_count == provider.call_count == analyze.call_count == 0
    assert refusal is not None and "source policy is configured" in refusal


def test_cli_semantic_lint_admits_command_without_source_policy(monkeypatch, semantic_lint_cli_doubles):
    from recall import cli
    from recall.security_policy import SOURCE_POLICY_ENV

    corpus, scan, repair, provider, analyze = semantic_lint_cli_doubles
    monkeypatch.delenv(SOURCE_POLICY_ENV, raising=False)
    monkeypatch.setenv("RECALL_PRINCIPAL", "fixture-ordinary-operator")
    cli.main([
        "--dsn", "postgresql://localhost/unused", "--embedder", "hashing",
        "lint", str(corpus), "--semantic", "--fix", "--apply", "fixture-edge",
    ])

    scan.assert_called_once()
    repair.assert_called_once()
    provider.assert_called_once()
    analyze.assert_called_once()


@requires_db
def test_cli_lint_semantic_reports_the_orphan(tmp_path, capsys):
    import pytest

    try:
        # instantiate, not just import: FastEmbedEmbedder imports fine without the extra and
        # only raises ImportError in __init__ (which is what main() triggers below)
        from recall.embeddings import FastEmbedEmbedder

        FastEmbedEmbedder()
    except Exception:  # pragma: no cover
        pytest.skip("fastembed not installed (recall[fastembed])")

    from recall.cli import main

    corpus = _planted_corpus(tmp_path)
    main(["--dsn", TEST_DSN, "--embedder", "fastembed",
          "lint", str(corpus), "--semantic", "--threshold", "0.70"])
    out = capsys.readouterr().out
    assert "unlinked-chain" in out
    assert "pricing_cache_v1.md" in out
    assert "retry_v1.md" not in out  # the linked pair stays quiet


@requires_db
def test_mutually_similar_pair_is_reported_once_not_both_directions(tmp_path):
    # BUG-003 (deferred): two mutually-similar unlinked closed decisions each surface the other;
    # the missing link must be reported ONCE, not as two opposite-direction warnings.
    import pytest

    try:
        from recall.embeddings import FastEmbedEmbedder

        emb = FastEmbedEmbedder()
    except Exception:  # pragma: no cover
        pytest.skip("fastembed not installed (recall[fastembed])")

    from recall.semantic_lint import semantic_lint

    d = tmp_path / "corpus"
    d.mkdir()
    # two settled decisions about the SAME topic, neither declaring an edge to the other
    (d / "cache_ttl_a.md").write_text(
        "# Pricing cache expiry\nThe pricing snapshot cache expires entries after 15 minutes. "
        "Status: adopted.", encoding="utf-8")
    (d / "cache_ttl_b.md").write_text(
        "# Snapshot cache TTL policy\nSnapshot pricing cache records are evicted 15 minutes "
        "after they are written. Status: adopted.", encoding="utf-8")

    findings = semantic_lint(TEST_DSN, emb, corpus_dir=d, threshold=0.70)
    pairs = [frozenset({f.new_memo, f.prior}) for f in findings]
    # the a/b pair appears at most once (deduped), never as two opposite-direction rows
    assert pairs.count(frozenset({"cache_ttl_a.md", "cache_ttl_b.md"})) <= 1
