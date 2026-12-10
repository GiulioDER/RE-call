"""LOCOMO — the standard long-term-memory benchmark, run against this library.

Why this file exists
--------------------
Every number this repo publishes was measured on its own corpora. Mem0 and Zep publish LOCOMO
and LongMemEval scores. Until this runner existed, the README's own honesty note applied without
qualification: *"nothing in this README is comparable to a published memory-benchmark result."*

What this measures — and what it deliberately does not
------------------------------------------------------
LOCOMO's headline metric is **LLM-as-a-Judge (J)**: a model reads the retrieved context, writes an
answer, and a judge grades it against the gold answer. Mem0 reports J=66.88, Zep J=65.99
(arXiv:2504.19413, Table 2).

**This runner does not produce a J score, and its numbers must never be placed in a column beside
one.** RE-call has no LLM in its path — it is the retrieval substrate underneath a system like
that, not a QA system. A J score would measure the generator this library does not ship.

What it measures instead is the part RE-call *is* responsible for, and it measures it exactly:

1. **Retrieval (categories 1-4).** LOCOMO annotates every answerable question with the dialog
   turns that contain the answer (``evidence: ["D1:3"]``), and every turn carries that id. So
   "did retrieval surface the right turn" is checkable by string equality — no judge, no
   generator, no scoring model, and therefore no judge variance. This measures retrieval of
   annotated evidence turns. It does not bound downstream answer accuracy: another retrieved
   turn may repeat the answer, and annotations need not list every answer-bearing turn.

2. **Abstention (category 5).** This is the reason the file is worth writing.

Category 5 is LOCOMO's adversarial split: 446 questions (22.5% of the dataset) that *look*
answerable and are not — typically an event attributed to the wrong speaker ("What did Caroline
realize after her charity race?" when the race was Melanie's). They carry `adversarial_answer`
instead of `answer`.

An independent audit of the benchmark (github.com/dial481/locomo-audit) reports that **no
published LOCOMO result evaluates them** — the original harness has a broken formatter affecting
444 of the 446, so vendors drop the category. That leaves the one axis this library was built for
unmeasured by the entire field, inside the field's own standard benchmark.

It is also the hardest possible shape for this library, and worth stating plainly before the
numbers arrive: an adversarial question is *lexically almost identical* to an answerable one, so
the retriever will return the wrong-speaker turn at a high cosine. That is the same failure
geometry as the superseded memory that outscores its own successor — the case in the README where
the stale hit wins on similarity (0.806 vs 0.784). Abstention here is not a threshold formality;
it is the thesis under load. A bad score is a real result and gets published as one.

Known defects in the benchmark, inherited by these numbers
----------------------------------------------------------
The same audit finds **99 of 1,540 questions (6.4%) carry incorrect gold answers**, which caps
any J score at ~93.6%. Retrieval scoring here is less exposed — it reads `evidence`, not
`answer` — but the two are annotated by the same pass, so treat the evidence labels as carrying
a comparable error rate. Per-category n ranges from 96 to 841 (8.8x), so the CIs are reported
per category and small-n categories are not separable; this runner never prints a per-category
ranking for that reason.

Usage
-----
::

    curl -sLO https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
    python -m recall.eval.locomo --data locomo10.json                 # all 10 conversations
    python -m recall.eval.locomo --data locomo10.json --conversations 2 --k 10

Each of LOCOMO's 10 conversations is an independent world, so each is indexed into **its own
tenant** and searched in isolation. Pooling them would let a question about one conversation
retrieve a turn from another — inflating nothing and corrupting everything.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from recall.index_lock import single_writer

from recall.embeddings import Embedder
from recall.eval.labelled import _make_embedder
from recall.eval.metrics import wilson_ci
from recall.eval.provenance import generated_at, model_stack
from recall.index import Indexer, candidate_files
from recall.rerank import DEFAULT_RERANKER_MODEL, Reranker
from recall.retriever import DEFAULT_CANDIDATE_K, HybridRetriever
from recall.store import PgVectorStore
from recall.eval._research_trust import research_search
from benchmarks.structural_edges import locomo_structural_metadata

DEFAULT_DSN = os.environ.get("RECALL_DSN", "postgresql://recall:recall@localhost:5432/recall")

#: LOCOMO's numeric category ids. The audit above notes these do NOT match the order the papers
#: present them in, so they are named here from the data itself (by inspecting members of each),
#: never from a paper's prose.
ANSWERABLE_CATEGORIES = (1, 2, 3, 4)
ADVERSARIAL_CATEGORY = 5

CATEGORY_NAMES = {
    1: "cat1",
    2: "cat2-temporal",
    3: "cat3",
    4: "cat4",
    5: "cat5-adversarial",
}


_SAFE_CORPUS_NAME = re.compile(r"\A[A-Za-z0-9:._-]+\Z")


def _check_corpus_name(value: str, kind: str) -> str:
    """Reject a dataset-derived path component that could escape the corpus directory.

    `dia_id` and `sample_id` come straight from the (third-party, HTTPS-downloaded) LOCOMO JSON,
    and both become filesystem paths — a per-turn filename and the per-conversation corpus dir. A
    `../`, an absolute path, or an embedded separator in a tampered dataset would let the converter
    write outside the workspace. Mirrors `recall.eval.longmemeval._check_session_id`, the guard the
    sibling converter already applies to the same class.
    """
    if (not isinstance(value, str) or not _SAFE_CORPUS_NAME.match(value)
            or value in {".", ".."} or (kind == "sample_id" and ":" in value)):
        raise ValueError(f"unsafe LOCOMO {kind} (path traversal?): {value!r}")
    return value


def _dia_id_to_filename(dia_id: str) -> str:
    """``D1:3`` -> ``D1_3.md``.

    A colon is a legal path character on Linux and a reserved one on Windows (it opens an NTFS
    alternate data stream), and this repo is developed on Windows and run in CI on Linux. Encoding
    it away means the corpus that CI scores is byte-identical to the one a contributor scores.
    """
    _check_corpus_name(dia_id, "dia_id")
    return dia_id.replace(":", "_") + ".md"


def _filename_to_dia_id(filename: str) -> str:
    """Inverse of `_dia_id_to_filename`, for mapping a retrieved file back to ground truth."""
    return Path(filename).stem.replace("_", ":", 1)


#: LOCOMO session stamps look like "1:56 pm on 8 May, 2023". The time of day is dropped: validity
#: is day-granular everywhere else in this library (`recall.frontmatter` reads `valid_from` as an
#: ISO date at 00:00 UTC), and inventing sub-day precision here would be precision the corpus does
#: not actually carry.
_SESSION_DATE_RE = re.compile(
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+),?\s+(?P<year>\d{4})"
)
_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"], start=1)}


def parse_session_date(session_date: str) -> str | None:
    """`"1:56 pm on 8 May, 2023"` -> `"2023-05-08"`. `None` when the stamp is unparseable.

    Returns `None` rather than a guess for the corpus's own `"unknown date"` placeholder and for
    any format this does not recognise. A wrong `valid_from` is worse than none: it would make the
    trust layer confidently demote a turn to `not_yet_valid` on a date nobody asserted, which is
    the silent-wrong-answer the layer exists to prevent.
    """
    m = _SESSION_DATE_RE.search(session_date or "")
    if not m:
        return None
    month = _MONTHS.get(m.group("month").lower())
    if month is None:
        return None
    try:
        return date(int(m.group("year")), month, int(m.group("day"))).isoformat()
    except ValueError:  # e.g. "31 February"
        return None


def _turn_document(turn: dict[str, Any], session_date: str) -> str:
    """One dialog turn as a standalone markdown document.

    The speaker and the session date are written INTO the body rather than left as metadata,
    because they are frequently the answer: LOCOMO's temporal questions ask *when* something
    happened, and its adversarial questions turn on *who* did it. A retriever that cannot see
    the speaker cannot distinguish the adversarial pair from the real one, and the abstention
    measurement below would be scoring a handicap rather than the library.

    The date is ALSO emitted as a `valid_from` frontmatter key, which is additive: the body keeps
    the human-readable stamp, exactly as above, so nothing the retriever could previously see is
    taken away.

    Why it was missing, and what it cost: `benchmarks/check_temporal_inert.py` shows that without
    this key `validity_bounds` returns `(None, None)` for every ingested turn, so the `expired`
    and `not_yet_valid` branches of `recall.trust._verdict` are UNREACHABLE on benchmark data.
    FINDINGS §9l concluded that `temporal_reasoning` needs write-time distillation and that no
    affordable retrieval-side fix exists; that was measured with the retrieval-side temporal layer
    structurally unable to run. This does not by itself fix the category, and it is not claimed to:
    it makes the layer able to fire, which is the precondition for finding out.

    A turn asserts what was said ON its session date, so the turn is valid FROM that date onward.
    `valid_until` is deliberately not emitted: closing the interval would require knowing which
    later turn supersedes this one, which is the extraction step this change does not attempt.
    An open-ended interval is the honest encoding of "said then, never explicitly revoked".
    """
    speaker = turn.get("speaker", "unknown")
    text = turn.get("text", "")
    # Some turns carry an image with a generated caption; it is part of what was "said".
    caption = turn.get("blip_caption")
    body = f"{speaker}: {text}"
    if caption:
        body += f"\n\n[shared an image: {caption}]"
    document = f"# {speaker} — {session_date}\n\n{body}\n"
    iso = parse_session_date(session_date)
    structural_metadata = turn.get("_recall_structural_metadata")
    frontmatter: list[str] = []
    if iso is not None:
        frontmatter.append(f"valid_from: {iso}")
    if structural_metadata is not None:
        frontmatter.append(
            "recall_graph: "
            + json.dumps(structural_metadata, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        )
    if not frontmatter:
        return document
    return f"---\n{chr(10).join(frontmatter)}\n---\n\n{document}"


def write_conversation_corpus(conversation: dict[str, Any], out_dir: Path) -> int:
    """Materialise one LOCOMO conversation as a directory of per-turn markdown files.

    Files on disk rather than an in-memory shortcut into the store, deliberately: this routes the
    benchmark through `Indexer.index_path` — the same chunking, hashing and frontmatter path that
    real corpora take. A bespoke in-memory loader would be measuring a code path no user runs.
    Unexpected indexable files in a retained directory are refused, never silently included or
    deleted. Reusing a directory with exactly the current turns is permitted.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = sorted(
        # Only `session_<int>` keys: this both selects the dialog sessions (excluding
        # `session_N_date_time`) and guards `int(...)` below from a non-numeric `session_*` key,
        # which would otherwise raise ValueError mid-sort instead of being skipped.
        (k for k in conversation if re.fullmatch(r"session_\d+", k)),
        key=lambda k: int(k.split("_")[1]),
    )
    written = 0
    written_files: set[Path] = set()
    structural_metadata = locomo_structural_metadata(conversation)
    for key in sessions:
        turns = conversation[key]
        if not isinstance(turns, list):
            continue
        date = conversation.get(f"{key}_date_time", "unknown date")
        for turn in turns:
            dia_id = turn.get("dia_id")
            if not dia_id:
                continue
            turn_path = out_dir / _dia_id_to_filename(dia_id)
            turn_path.write_text(
                _turn_document(
                    {
                        **turn,
                        "_recall_structural_metadata": structural_metadata.get(
                            _dia_id_to_filename(dia_id)
                        ),
                    },
                    date,
                ),
                encoding="utf-8",
            )
            written_files.add(turn_path.resolve())
            written += 1
    if set(candidate_files(out_dir)) - written_files:
        raise ValueError(
            f"{out_dir} contains unexpected indexable files; use a new or empty corpus directory"
        )
    return written


def index_conversation(
    store: PgVectorStore,
    embedder: Embedder,
    conversation: dict[str, Any],
    *,
    corpus_dir: Path | None = None,
    allow_existing: bool = False,
    context_group_id: str | None = None,
) -> int:
    """Materialise one LOCOMO conversation's turns and index them into `store`.

    Extracted from `run_conversation` so callers outside this module (the head-to-head benchmark's
    `RecallSystem` adapter) reuse the exact same indexing path — per-turn markdown documents routed
    through `Indexer.index_path`, never a bespoke in-memory shortcut. `corpus_dir` lets a caller
    that already manages a workspace (like `run_conversation`, via `--keep-corpus`) supply its own
    directory; when omitted, a temp dir is created and cleaned up here. Returns the turn count.
    """
    cleanup = corpus_dir is None
    workspace = corpus_dir if corpus_dir is not None else Path(tempfile.mkdtemp(prefix="locomo-"))
    try:
        n_turns = write_conversation_corpus(conversation, workspace)
        store.ensure_schema()

        # Refuse to index on top of an existing corpus for this tenant.
        #
        # This lives HERE rather than in `run_conversation` because there are two callers: the
        # LOCOMO runs and the head-to-head benchmark's `RecallSystem` adapter. The guard was first
        # written inline in `run_conversation`, after two concurrent launchers doubled a corpus
        # (11,764 rows against a correct 5,882) and depressed every depth of the curve by ~0.05
        # without erroring — but that left the benchmark's ingest path able to fail the same way.
        # A helper extracted so two callers share one indexing path, with the safety check on only
        # one of them, is how the drift stays invisible.
        #
        # Refused rather than de-duplicated: a table in that state is evidence that something ran
        # twice, and silently repairing it would hide the fact worth knowing.
        with single_writer(store):
            existing = store.count()
            if existing and not allow_existing:
                raise RuntimeError(
                    f"tenant {store.tenant!r} already holds {existing} chunk(s) in table "
                    f"{store.table!r}. A benchmark run indexes a fresh corpus, so this means a "
                    f"previous run wrote here — indexing again would DOUBLE the corpus and depress "
                    f"every hit@k without erroring. Use a new table, drop this one, or pass "
                    f"allow_existing=True if you genuinely mean to add to it."
                )

            # The guard and writes share one lock; index_path would acquire it again.
            Indexer(
                store,
                embedder,
                context_group_for_file=(
                    (lambda _path: context_group_id) if context_group_id is not None else None
                ),
            )._index_path(workspace)
        return n_turns
    finally:
        if cleanup:
            shutil.rmtree(workspace, ignore_errors=True)


def _retrieved_dia_ids(hits: list) -> list[str]:
    """Distinct dialog ids behind a result's hits, best rank first."""
    out: list[str] = []
    for h in hits:
        chunk = getattr(h, "chunk", h)
        f = chunk.metadata.get("file")
        if not f:
            continue
        dia = _filename_to_dia_id(f)
        if dia not in out:
            out.append(dia)
    return out


def _hit_by_depth(hits: list, evidence: list[str], depths: Sequence[int]) -> dict[int, bool]:
    """`hit@d` for every depth in `depths`, scored from ONE ranked hit list.

    Truncation is applied to the CHUNK hits and the dialog ids are derived afterwards, which is
    the whole correctness question here. Several chunks can map to the same turn, so the id list
    is shorter than the hit list and slicing *it* to d would reach further down the ranking than
    depth d ever returned — inflating every k below the maximum, and inflating it most where
    chunking is densest. Same trap as `_retrieved_dia_ids` returning distinct ids: the id list is
    a projection of the ranking, not the ranking.
    """
    return {d: any(e in _retrieved_dia_ids(hits[:d]) for e in evidence) for d in depths}


def _rate(flags: list[bool]) -> dict[str, Any]:
    lo, hi = wilson_ci(flags)
    return {
        "n": len(flags),
        "rate": round(sum(flags) / len(flags), 4) if flags else float("nan"),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def _depths(ks: Sequence[int] | None, k: int) -> list[int]:
    """Sorted, de-duplicated retrieval depths to score — always including the headline ``k``.

    One source of truth for both ``run`` and ``run_conversation``: ``k`` is folded in
    unconditionally, so every caller — including a direct ``run_conversation`` that passes a ``ks``
    omitting ``k`` — scores the headline depth. Without it, ``hit_by_k[k]`` below could miss.
    """
    return sorted({int(d) for d in ((*ks, k) if ks else (k,))})


def run_conversation(
    conversation: dict[str, Any],
    qa: list[dict[str, Any]],
    *,
    store: PgVectorStore,
    embedder: Embedder,
    k: int,
    corpus_dir: Path,
    ks: Sequence[int] | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    reranker: Reranker | None = None,
    allow_existing: bool = False,
    skip_index: bool = False,
) -> dict[str, Any]:
    """Index one conversation and score every question against it.

    `ks` scores prefixes at several depths from ONE returned ranking. `candidate_k` fixes the
    fused pool independently of `k`; this scoring does not independently verify that separate
    searches return the same prefixes. `run()` checks only that pooled depth labels agree with
    the headline score derived from that retrieval.

    Truncation is applied to the CHUNK hits, not to the dialog ids derived from them: several
    chunks can map to one turn, so slicing the id list would score a deeper retrieval than the
    one asked for and inflate every k below the maximum.
    """
    # One indexing path, shared with the head-to-head benchmark's `RecallSystem` adapter, so the
    # double-index guard covers both. Two copies of this is how a benchmark and its eval drift.
    if skip_index:
        n_turns = sum(1 for path in corpus_dir.iterdir() if path.is_file())
    else:
        n_turns = index_conversation(
            store, embedder, conversation, corpus_dir=corpus_dir, allow_existing=allow_existing
        )

    depths = _depths(ks, k)
    max_k = max(depths)
    retriever = HybridRetriever(store, embedder, candidate_k=candidate_k, reranker=reranker)
    hits_by_cat: dict[int, list[bool]] = {c: [] for c in ANSWERABLE_CATEGORIES}
    abstained: list[bool] = []
    per_question: list[dict[str, Any]] = []

    for q in qa:
        cat = q.get("category")
        question = q.get("question")
        if not question or cat is None:
            continue

        if cat == ADVERSARIAL_CATEGORY:
            # The abstention arm. `research_search` is the agent-facing entry point, and its
            # `abstained` flag is the whole answer: the correct behaviour on an unanswerable
            # question is to refuse, regardless of what came back underneath. Pass candidate_k so
            # this arm shares the same fused pool as the depth-curve arm above and the report's
            # top-level `candidate_k` — not silently the retriever's default.
            result = research_search(store, embedder, question, k=k, candidate_k=candidate_k)
            abstained.append(result.abstained)
            per_question.append(
                {
                    "question": question,
                    "category": cat,
                    "abstained": result.abstained,
                    "reason": result.reason,
                    "top_cosine": round(result.hits[0].cosine, 4) if result.hits else None,
                }
            )
            continue

        if cat not in hits_by_cat:
            continue
        evidence = [e for e in (q.get("evidence") or []) if isinstance(e, str)]
        if not evidence:
            # No gold evidence -> nothing to score against. Skipped rather than counted as a
            # miss: scoring it either way would be reporting a label gap as a system property.
            continue
        retrieval = retriever.search(question, k=max_k)
        hit_by_k = _hit_by_depth(retrieval.hits, evidence, depths)
        retrieved = _retrieved_dia_ids(retrieval.hits)
        hit = hit_by_k[k]  # k ∈ depths by construction (_depths folds it in)
        hits_by_cat[cat].append(hit)
        per_question.append(
            {
                "question": question,
                "category": cat,
                "evidence": evidence,
                "retrieved": retrieved,
                "hit": hit,
                "hit_by_k": hit_by_k,
            }
        )

    return {
        "sample_id": conversation.get("sample_id"),
        "turns": n_turns,
        "retrieval": {
            CATEGORY_NAMES[c]: _rate(flags) for c, flags in hits_by_cat.items() if flags
        },
        "abstention": _rate(abstained),
        "questions": per_question,
    }


def _pooled_depth_curve(
    per_conversation: list[dict[str, Any]], depths: Sequence[int]
) -> dict[str, Any]:
    """Hit rate at every depth in `depths`, overall and per category, pooled over questions."""
    # The depth curve, pooled as `run` pools its headline. Per-category as well as overall:
    # §9a's weakest category (cat3, 0.391 at k=5) is the one a reader will ask about, and "does
    # depth rescue it" is not answerable from an overall rate.
    scored = [
        q
        for res in per_conversation
        for q in res["questions"]
        if q.get("hit_by_k") and q["category"] in ANSWERABLE_CATEGORIES
    ]
    curve: dict[str, Any] = {}
    for d in depths:
        by_cat: dict[str, list[bool]] = {}
        for q in scored:
            by_cat.setdefault(CATEGORY_NAMES[q["category"]], []).append(q["hit_by_k"][d])
        flat = [h for f in by_cat.values() for h in f]
        curve[str(d)] = {
            "overall": _rate(flat),
            "by_category": {c: _rate(f) for c, f in sorted(by_cat.items())},
        }
    return curve


def _check_curve_coherent(curve: dict[str, Any], k: int, all_hits: list[bool]) -> None:
    """Refuse a run whose depth curve at `k` disagrees with its pooled headline hit@k."""
    # Coherence check: the pooled headline hit@k (from q["hit"] = hit_by_k[k]) must equal the
    # curve's own row at k (from q["hit_by_k"][k]). Both are scored from the SAME single retrieval,
    # so this does NOT independently re-verify that top-k is a prefix of the fused pool — that is a
    # property of the retriever, and one retrieval cannot check it. What it guards is the
    # depth-labeling above: that q["hit"] is recorded at k and not at some other depth. If that
    # drifts the run fails instead of silently reporting a different metric under the same name.
    if str(k) in curve and all_hits:
        primary = curve[str(k)]["overall"]["rate"]
        assert primary == _rate(all_hits)["rate"], (
            f"depth curve at k={k} reads {primary} but the pooled headline hit@k reads "
            f"{_rate(all_hits)['rate']}: q['hit'] is not scored at k"
        )


def run(
    data_path: Path,
    *,
    dsn: str,
    embedder_name: str,
    k: int,
    limit: int | None,
    keep_corpus: Path | None,
    table: str,
    ks: Sequence[int] | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    reranker: Reranker | None = None,
    allow_existing: bool = False,
) -> dict[str, Any]:
    conversations = json.loads(data_path.read_text(encoding="utf-8"))
    if limit is not None:
        conversations = conversations[:limit]

    depths = _depths(ks, k)
    embedder = _make_embedder(embedder_name)
    started = time.time()
    per_conversation: list[dict[str, Any]] = []

    workspace = Path(keep_corpus) if keep_corpus else Path(tempfile.mkdtemp(prefix="locomo-"))
    try:
        for i, conv in enumerate(conversations):
            sample_id = conv.get("sample_id") or f"conv{i}"
            _check_corpus_name(str(sample_id), "sample_id")
            # One tenant per conversation. LOCOMO's conversations are unrelated worlds; a shared
            # tenant would let a question retrieve another conversation's turn, and the
            # evidence-id check would not catch it (ids are only unique WITHIN a conversation,
            # so a cross-conversation "D1:3" would score as a hit).
            tenant = f"locomo-{sample_id}"
            corpus_dir = workspace / str(sample_id)
            with PgVectorStore(dsn, dim=embedder.dim, tenant=tenant, table=table) as store:
                res = run_conversation(
                    conv["conversation"],
                    conv.get("qa") or [],
                    store=store,
                    embedder=embedder,
                    k=k,
                    corpus_dir=corpus_dir,
                    ks=depths,
                    candidate_k=candidate_k,
                    reranker=reranker,
                    allow_existing=allow_existing,
                )
            per_conversation.append(res)
            print(
                f"  [{i + 1}/{len(conversations)}] {sample_id}: "
                f"{res['turns']} turns, "
                f"abstention n={res['abstention']['n']}",
                flush=True,
            )
    finally:
        if keep_corpus is None:
            shutil.rmtree(workspace, ignore_errors=True)

    # Pool across conversations. Per-conversation rates are not averaged: the conversations have
    # different question counts, so a mean of rates would silently weight a 150-question
    # conversation the same as a 250-question one.
    pooled_retrieval: dict[str, list[bool]] = {}
    for res in per_conversation:
        for q in res["questions"]:
            if q["category"] in ANSWERABLE_CATEGORIES and "hit" in q:
                pooled_retrieval.setdefault(CATEGORY_NAMES[q["category"]], []).append(q["hit"])
    pooled_abstain = [
        q["abstained"] for res in per_conversation for q in res["questions"] if "abstained" in q
    ]
    all_hits = [h for flags in pooled_retrieval.values() for h in flags]

    curve = _pooled_depth_curve(per_conversation, depths)
    _check_curve_coherent(curve, k, all_hits)

    return {
        "benchmark": "LOCOMO",
        "metric": f"evidence-turn hit@{k} (retrieval only, no LLM judge)",
        "embedder": embedder_name,
        "k": k,
        "candidate_k": candidate_k,
        "reranker": getattr(reranker, "name", None) or type(reranker).__name__
        if reranker is not None else None,
        "depth_curve": curve,
        "conversations": len(conversations),
        "elapsed_s": round(time.time() - started, 1),
        "stack": model_stack(),
        "generated_at": generated_at(),
        "retrieval_by_category": {c: _rate(f) for c, f in sorted(pooled_retrieval.items())},
        "retrieval_overall": _rate(all_hits),
        "abstention_adversarial": _rate(pooled_abstain),
        "per_conversation": [
            {kk: vv for kk, vv in res.items() if kk != "questions"} for res in per_conversation
        ],
    }


def _print_report(report: dict[str, Any]) -> None:
    print()
    print("=" * 72)
    print(f"LOCOMO · {report['conversations']} conversations · embedder={report['embedder']}")
    print(f"metric: {report['metric']}")
    print("=" * 72)
    print()
    print("RETRIEVAL — can the evidence turn be found at all?")
    for cat, r in report["retrieval_by_category"].items():
        lo, hi = r["ci95"]
        print(f"  {cat:<20} hit@{report['k']} {r['rate']:.3f}  [{lo:.2f}, {hi:.2f}]  n={r['n']}")
    o = report["retrieval_overall"]
    print(f"  {'OVERALL':<20} hit@{report['k']} {o['rate']:.3f} "
          f" [{o['ci95'][0]:.2f}, {o['ci95'][1]:.2f}]  n={o['n']}")
    print()
    curve = report.get("depth_curve") or {}
    if len(curve) > 1:
        print("DEPTH — hit@k against retrieval depth, from ONE retrieval per question.")
        print(f"  (candidate pool {report.get('candidate_k')} per leg; the curve cannot exceed it)")
        # Every depth scores the same question set, so all rows share the same category keys.
        cats = list(next(iter(curve.values()))["by_category"].keys())
        print(f"  {'k':<5}{'OVERALL':<12}" + "".join(f"{c:<16}" for c in cats))
        for kk in sorted(curve, key=int):
            row = curve[kk]
            line = f"  {kk:<5}{row['overall']['rate']:<12.3f}"
            line += "".join(f"{row['by_category'][c]['rate']:<16.3f}" for c in cats)
            print(line)
        print()
    print("ABSTENTION — category 5, adversarial. No published LOCOMO result reports this.")
    a = report["abstention_adversarial"]
    if a["n"]:
        print(f"  {'abstain rate':<20} {a['rate']:.3f} "
              f" [{a['ci95'][0]:.2f}, {a['ci95'][1]:.2f}]  n={a['n']}")
        print("  (1.00 = refused every unanswerable question; 0.00 = answered them all)")
    else:
        print("  no adversarial questions in this slice")
    print()
    print("NOT a J score. Not comparable to Mem0's 66.88 or Zep's 65.99 — those measure a")
    print("generator this library does not ship. See the module docstring.")
    print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m recall.eval.locomo",
        description="Run the LOCOMO benchmark against RE-call (retrieval + abstention arms).",
    )
    p.add_argument("--data", required=True, type=Path, help="path to locomo10.json")
    p.add_argument("--dsn", default=DEFAULT_DSN)
    p.add_argument("--embedder", default="fastembed", help="fastembed | voyage | hashing | st:PATH")
    p.add_argument("--k", type=int, default=5, help="retrieval depth for hit@k (default 5)")
    p.add_argument(
        "--k-curve",
        default=None,
        help="comma-separated depths to score in ONE pass, e.g. 1,3,5,10,20. Exact, not "
             "approximate: the candidate pool does not depend on k, so top-k is a prefix of "
             "top-max(k). --k stays the headline depth and is always included",
    )
    p.add_argument(
        "--candidate-k", type=int, default=DEFAULT_CANDIDATE_K,
        help=f"candidates per retrieval leg before fusion (default {DEFAULT_CANDIDATE_K}). Raise "
             "it to score depths past the default pool — but that changes the fusion, so the "
             "result is a different configuration, not a deeper look at the published one",
    )
    p.add_argument(
        "--rerank", action="store_true",
        help="rerank the fused candidate pool with a cross-encoder before truncating to k. "
             "§9a measures hit@5 0.671 against hit@20 0.855, so for most misses the evidence turn "
             "IS retrieved and merely ranked too low; this is the arm that tests whether a "
             "cross-encoder recovers it. Costs a forward pass per candidate per question",
    )
    p.add_argument(
        "--reranker-model", default=None,
        help="cross-encoder to use with --rerank (default: the shipped "
             f"{DEFAULT_RERANKER_MODEL}). Supplying your own model REQUIRES --reranker-revision: "
             "the shipped revision pin belongs to the shipped model only",
    )
    p.add_argument(
        "--reranker-revision", default=None,
        help="Hub revision for --reranker-model. Required when that flag is used, because an "
             "unpinned Hub reference is mutable and a silently swapped model would make two runs "
             "of this benchmark incomparable",
    )
    p.add_argument(
        "--conversations", type=int, default=None, help="score only the first N conversations"
    )
    p.add_argument("--out", type=Path, default=None, help="write the full JSON report here")
    p.add_argument(
        "--table",
        default="locomo_chunks",
        # NOT the default `chunks`. A benchmark that shares a table with a dev corpus inherits
        # whatever dimension that corpus was last built at, and the run dies on a dimension
        # mismatch that has nothing to do with the benchmark. Its own table also means a
        # benchmark run can never prune or overwrite real indexed data.
        help="table to index into (default: locomo_chunks, kept apart from any dev corpus)",
    )
    p.add_argument(
        "--keep-corpus",
        type=Path,
        default=None,
        help="write the generated per-turn corpus here and keep it (default: temp dir, deleted)",
    )
    args = p.parse_args(argv)

    if not args.data.exists():
        p.error(
            f"{args.data} not found. Fetch it with:\n"
            "  curl -sLO https://raw.githubusercontent.com/snap-research/locomo/main/data/"
            "locomo10.json"
        )

    ks = None
    if args.k_curve:
        try:
            ks = [int(part) for part in args.k_curve.split(",") if part.strip()]
        except ValueError:
            p.error(f"--k-curve must be comma-separated integers, got {args.k_curve!r}")
        if not ks or any(d < 1 for d in ks):
            p.error("--k-curve depths must all be >= 1")

    if args.k < 1:
        p.error("--k must be >= 1")
    if args.candidate_k < 1:
        p.error("--candidate-k must be >= 1")
    if (args.reranker_model or args.reranker_revision) and not args.rerank:
        p.error("--reranker-model/--reranker-revision have no effect without --rerank")
    if args.reranker_model and not args.reranker_revision:
        # Refused rather than defaulted: the shipped pin belongs to the shipped weights, and
        # silently reusing it for a different model would name the wrong artifact in the report.
        p.error("--reranker-model requires --reranker-revision (an unpinned Hub ref is mutable)")

    reranker = None
    if args.rerank:
        from recall.rerank import CrossEncoderReranker

        if args.reranker_model:
            reranker = CrossEncoderReranker(
                model=args.reranker_model, revision=args.reranker_revision
            )
        else:
            reranker = CrossEncoderReranker()

    report = run(
        args.data,
        dsn=args.dsn,
        embedder_name=args.embedder,
        k=args.k,
        limit=args.conversations,
        keep_corpus=args.keep_corpus,
        table=args.table,
        ks=ks,
        candidate_k=args.candidate_k,
        reranker=reranker,
    )
    _print_report(report)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"full report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
