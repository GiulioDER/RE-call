# Retrieval-Augmented Self-Recall engineering writeup

RE-call gives agents a searchable record of their own decisions, corrections and evidence across
sessions. The design below describes the current system. The evaluation records early experiments
on specific releases and corpora. For the supported interfaces and deployment requirements, see
the [API reference](API.md) and [production guide](PRODUCTION.md).

## 1. The problem: retrieval for an agent's own memory

Most RAG systems answer a human's question over a document corpus. **RE-call** targets a different
setting that shows up in every long-running autonomous agent:

**An agent accumulates memory — decisions it made, hypotheses it falsified, incidents it resolved —
and needs to retrieve from that memory before it acts.** Three failure modes dominate here, and
all are failures of *honesty*, not of ranking:

1. **Re-litigation.** The agent re-proposes an idea it already tried and rejected, because nothing
   surfaced the prior decision. Wasted work, and worse, silent drift away from settled conclusions.
2. **Confidently building on a memory that is no longer true.** The semantically-closest match
   keeps winning retrieval even after the decision it records was reversed — superseded or
   expired memory reads exactly like current memory to a vector index.
3. **Confident retrieval on a gap.** The agent asks something the memory genuinely doesn't cover.
   A naive top-k retriever *always* returns k chunks — so it hands back the nearest noise with no
   signal that the corpus is empty on this topic. The agent then acts on that noise.

Ranking quality (precision@k, MRR) is necessary but not sufficient. The distinguishing requirement
is **calibrated abstention**: the system has to know, and say, when it doesn't know.

---

## 2. Design

### 2.1 Retrieval backbone

- **Two stores.** [Lite](LITE.md) keeps one project's memory in a local SQLite file. PostgreSQL
  with pgvector provides shared serving, tenant isolation, and immutable index generations.
  A generation binds the corpus and retrieval pipeline to its calibration.
- **Hybrid retrieval.** Both stores combine dense vectors and lexical matches with reciprocal
  rank fusion. Lexical search helps recover exact identifiers and error codes. Dense search
  helps recover paraphrases. Embedding and optional reranking are configured for the deployment.
- **Optional expansion.** Atomic rescue uses short views to recover a chunk whose relevant detail
  is easy to miss in a long passage. The semantic graph links related memos. Multimodal retrieval
  uses an isolated PostgreSQL tenant and requires a certified generation for the federated route.
  See [generations](GENERATIONS.md) and [multimodal memory](MULTIMODAL.md).

### 2.2 The honesty guards

| Guard | Current behavior |
|---|---|
| **Lineage and calibration** | Strict mode checks that a certified calibration matches the serving store and retrieval identity before returning corpus text. When the trust gate cannot establish that match, search refuses with a failure code. Development mode can return degraded diagnostics. |
| **Verdicts and abstention** | Each hit carries provenance and a verdict. The trust gate checks confidence, supersession, and validity windows. A trusted search can abstain when no eligible passage earns the verdict `ok`. |
| **Answerability** | `answer_check` says whether the citable passages carry an answerability signal. `unconfirmed` can accompany valid citations. The optional hosted judge evaluates the supplied passages and can be configured to withhold evidence. The agent still checks what each passage supports. |
| **Writes and corrections** | Authors can state validity and supersession in memo frontmatter. Local Lite proposes possible replacements for human review and checks the memo versions shown in the review. The structured fact projection can show contested values and observations that refute a fact. |

The old QNLI entailment stage in Finding 5 was removed. For the current judge modes and the
distinction between a citable passage and support for a claim, see
[retrieval eligibility and answerability](API.md#retrieval-eligibility-and-answerability).

### 2.3 Exposed as an MCP server

`recall_search` finds candidates and identifies citable chunks. `recall_evidence` returns the
selected excerpts with their citations and lineage. The configured MCP surface can also expose
memo writes, structured facts, reasoning and calibration. Local integrations can use stdio.
Shared production HTTP serving uses OIDC and restricts calls by tenant and scope. See the
[MCP tool table](API.md#mcp) and [authentication guide](AUTH.md).

## 3. Evaluation

The early ablation harness (`recall/eval`, `make eval`) scored each
`embedder × fusion (dense / hybrid / +rerank)` configuration against a labeled query set — 14
answerable and 5 deliberately-unanswerable queries — on a synthetic corpus, using precision@k,
recall@k, MRR, nDCG@10, and a guard-specific **false-confident rate (FCR)**: the fraction of
unanswerable queries the guard *failed* to flag. The figures below belong to those experiment
configurations. See the original tables in [`FINDINGS.md`](../results/FINDINGS.md) and
[`RESULTS.md`](../results/RESULTS.md).

### Finding 1 — hybrid + rerank helps *where the embedder isn't already saturated*

On the weak, non-semantic hashing embedder, quality climbs monotonically as the sparse leg and then
the cross-encoder are added:

| fusion | MRR | nDCG@10 |
|---|---|---|
| dense only | 0.63 | 0.72 |
| + sparse (hybrid) | 0.96 | 0.97 |
| + cross-encoder rerank | 1.00 | 1.00 |

> Re-measured 2026-07-25 after [#81](https://github.com/GiulioDER/RE-call/issues/81) (the sparse leg
> ANDed every query term, so it only fired when one chunk held them all). The hybrid row was
> published as 0.74 / 0.80; the finding's direction was right and its magnitude understated.

On the strong bge-small embedder, dense retrieval already scores nDCG@10 0.97 and the hybrid arm
saturates the corpus at 1.00, so the reranker has nothing left to gain. The honest reading — which a real eval must be able to
*show*, not hide — is: **hybrid + rerank buys the most on weaker embedders or harder corpora; on an
easy corpus with a strong embedder it is redundant.**

### Finding 2 — the honest negative: a fixed gap threshold does NOT transfer across embedders

This is the load-bearing result. Measuring the top-cosine distribution for answerable vs.
unanswerable queries, per embedder:

| embedder | answerable cos | unanswerable cos | good threshold | FCR @0.50 | FCR @calibrated |
|---|---|---|---|---|---|
| hashing-64 | 0.30 – 0.68 | 0.35 – 0.53 | — (overlap) | 0.20\* | — |
| bge-small | 0.70 – 0.90 | 0.51 – 0.64 | ~0.70 | **1.00** | **0.00** |
| voyage-3\† | 0.53 – 0.70 | 0.09 – 0.32 | ~0.50 | **0.00** | **0.00** |

Three embedders, three completely different cosine regimes. The default 0.50 threshold sits in
Voyage's clean gap (works by luck), sits *below the entire* bge distribution (so the guard almost
never fires — FCR **1.00**), and lands inside hashing's overlap (unseparable at any threshold).
Recalibrating bge-small to ~0.70 makes its guard perfect (FCR 0.00). (\* hashing's 0.20 also
wrongly flags answerable queries below 0.50 — no threshold works. \† voyage-3 measured on
the v0.1 corpus.)

**Takeaway:** calibrate the abstention threshold per embedding model against a small labeled set;
do not ship a hard-coded constant, and do not assume a strong embedder's cosines are centered where
a weak one's are. Gap-detection quality is also *bounded by the embedder* — a non-semantic model's
answerable/unanswerable distributions overlap, so no threshold separates them.

### Finding 3 — domain fine-tuning: an honest null result (see also Finding 4)

`benchmarks/finetune/train.py` fine-tunes `all-MiniLM-L6-v2` (OnlineContrastiveLoss on query/gold-chunk
positives and query/wrong-chunk negatives, recipe adapted from a production trainer), then measures
on a **held-out** set of differently-phrased queries:

| model | test MRR | test nDCG@10 |
|---|---|---|
| base | 1.00 | 1.00 |
| + fine-tuned | 1.00 | 1.00 |
| **Δ** | **+0.00** | **+0.00** |

**Zero lift — and that is the correct outcome here.** The 14-document corpus is highly separable;
a modern small embedder already retrieves the right chunk for every held-out query. There is no
headroom. Manufacturing a win would have meant evaluating on the *training* queries (memorization)
or crippling the base model on purpose. The pipeline (held-out split, pre/post measurement, proven
loss) is built and runs end-to-end; on a saturated corpus it correctly reports no gain. To show a
*real* lift you need a corpus the base model struggles on — many mutually-confusable documents or
genuine unseen jargon.

---

### Finding 4 — validity beats similarity (v0.2 trust layer)

On validity-sensitive queries worded deliberately closer to the *stale* memory, plain search
returns the superseded/expired memory as the answer 83-100% of the time; the trust layer never
presents it as trustworthy (superseded-trust rate 0.00 on both embedders) at zero cost to
ordinary retrieval (identical answerable MRR). Abstention on expired-only queries works on the
calibrated semantic embedder (2/2) and not at all on the weak one (0/2) - the same
embedder-bound limit as Finding 2. The eval also scores the *steelman* timestamp alternative —
"among the confidently-relevant hits, trust the newest", with stale docs re-synced later as any
living corpus does: it trusts the stale memory 83–100% of the time and on bge-small is worse
than plain ranking. Supersession is a relation between two documents; a per-document timestamp
cannot see it. Full table + limits: [FINDINGS.md §4](../results/FINDINGS.md).

### Finding 5 — entailment abstention: a judged decision stacked on the threshold, not a replacement

The threshold in this early experiment missed the **near-miss** class — a high-similarity memory that
does not answer the query (baseline false-confident rate 0.40–1.00 on a held-out 10-query
challenge set). The optional QNLI judge in v0.3 (`recall[entail]`, off by default at the time) demoted
non-answering hits and cut near-miss FCR to 0.40–0.60 with the *identical judge on every
embedder — no recalibration*, the transfer property Finding 2 proved a score threshold lacks.
The ablation is the honest half: judge-alone *degrades* far-gap detection (0.00→0.40) — the
threshold and the judge guard different failure classes and must be stacked — and the costs
are measured: ~0.1–1.0 s of judge time per query (from ~1.3× total latency on voyage-3 to
>200× on the near-instant offline embedder), one negation-phrased answerable query wrongly rejected (MRR
1.000→0.929). Abstention quality is bounded by the judge, exactly as gap detection is bounded
by the embedder. Full study:
[docs/ENTAILMENT_SUPERSESSION_STUDY.md](ENTAILMENT_SUPERSESSION_STUDY.md).

## 4. What this demonstrates

- **Ranking and validity need separate checks.** Similarity often picked the stale source in the
  early study. Authored supersession gave the trust gate a relation it could check.
- **Calibration depends on the serving pipeline.** Changing the embedder changed the score
  distribution. Re-run the calibration checks when the serving identity or corpus changes.
- **An abstention policy needs its own evaluation.** Ranking metrics measure placement on
  answerable queries. Gap, near-miss and temporal cases reveal different errors. The QNLI study
  measured both refusals on unanswerable questions and lost answers on the held-out set.

## 5. Reproduce

Use the configuration and artifacts linked from each historical finding to reproduce it. The
current evaluation entry point is `make eval`. For newer runs, use the commands and artifacts
linked in the [benchmark results](BENCHMARKS.md). To try current search behavior, follow the
[Lite walkthrough](GETTING_STARTED.md#try-lite-across-two-sessions) or the
[PostgreSQL demo](GETTING_STARTED.md#try-the-postgresql-demo).
