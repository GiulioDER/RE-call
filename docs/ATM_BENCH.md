# ATM-Bench: personal memory QA, scored by the benchmark's own evaluator

> **Newer result.** This page documents the August 2026 run. RE-call's November run scores
> 94.05 <!--@ atm/atm_board_20261223.json # recall_at_10.re_call --> Recall@10, first on the board as of 2026-12-23: see the
> [scorecard](BENCHMARKS.md#atm-bench).

> **The one-line summary: the official evaluator scores this run at QS 68.4264 <!--@ atm/atm_bench_full_20260821.json # official_score.qs_percent -->
> and Recall@10 90.0995 <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> on the full 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count -->-question split, which is first on both columns of the public
> board as merged on 2026-10-04. The row is merged: [pull request #2](https://github.com/atmbench/atmbench.github.io/pull/2)
> against the leaderboard, opened 2026-08-21, was merged 2026-08-23 by the benchmark's maintainer.
> Two things still stop that from being a clean "state of the art" claim, and both are below: the
> answer model is not matched to the baselines, and the judge ran over a non-official transport.**

🔁 **Corrected 2026-10-04: the Recall@10 published here and submitted to the board until that day,
92.8924 <!--@ atm/atm_recall_rescore_20261004.json # cross_check.hit_at_10_percent -->, is Hit@10**, the share of questions with at least one gold item in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->.
The board's Recall@10 is the mean, over questions, of the fraction of gold items in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->, and
the benchmark's own evaluator gives 90.0995 <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> on the same frozen run
(`results/atm/atm_recall_rescore_20261004.json`; no retrieval was re-run). The cause is a key name:
`benchmarks/atm_bench.py::metrics_for` stores the any-hit indicator under `Recall@10`. The board's
maintainer found it while reviewing [#3](https://github.com/atmbench/atmbench.github.io/pull/3), and
[#4](https://github.com/atmbench/atmbench.github.io/pull/4) corrects the row. #3, still under review,
reports a `Memexa v2` row at QS 76.68 <!--@ citation-pending: a figure in a submission to the ATM-Bench leaderboard (atmbench/atmbench.github.io#3), not a RE-call measurement; no artifact in this repository retains it --> and Recall@10 92.32 <!--@ citation-pending: a figure in a submission to the ATM-Bench leaderboard (atmbench/atmbench.github.io#3), not a RE-call measurement; no artifact in this repository retains it -->; if it is merged, this run is second on both columns.

This document is under the claim gate, so every RE-call figure in it resolves to a committed
artifact and CI checks the digits against it.

There are two artifacts. The run itself is
[`results/atm/atm_bench_full_20260821.json`](../results/atm/atm_bench_full_20260821.json), which
also carries the checksums of the offline package the figures come from; the answer-side
decomposition in §5 is
[`results/atm/atm_answer_diagnosis_20260822.json`](../results/atm/atm_answer_diagnosis_20260822.json),
regenerable at any time with `benchmarks/atm_answer_diagnosis.py` and zero provider calls.

Two classes of number here cannot resolve, and each says so in the source rather than passing
quietly: the **maintainers' own leaderboard rows** in §3, which are their published figures and not
a RE-call measurement, and the **judge-transport comparison**, whose per-question output is not
retained here.

---

## 1. What ATM-Bench is

[ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench)
([arXiv:2603.01990](https://arxiv.org/abs/2603.01990), leaderboard at
[atmbench.github.io](https://atmbench.github.io)) is a long-horizon **personal referential memory**
QA benchmark: 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count --> questions over 11,034 <!--@ atm/atm_bench_full_20260821.json # corpus_items --> personal memory items drawn from email, images and video,
asked in the first person about the owner's own past ("How much did I pay in total for my
accommodation for BMVC 2024?").

Two properties make it the right third opinion for a memory layer.

1. **The corpus is a person's memory, not a document collection.** Answering needs the right item
   out of eleven thousand near-identical receipts, itineraries and confirmations, which is the
   failure mode a memory layer exists to handle and which a topical IR benchmark does not test.
2. **Half of the score never touches an LLM judge.** The headline metric, **QS**, is three
   different metrics stacked by question type:

   | type | n | how it is scored |
   |---|---:|---|
   | `number` | 360 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.number.count --> | exact multiset equality against the gold value |
   | `list_recall` | 139 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.list_recall.count --> | Jaccard overlap over gold evidence IDs |
   | `open_end` | 514 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.open_end.count --> | an LLM judge, officially `gpt-5-mini` |

   So **499 <!--@ atm/atm_bench_full_20260821.json # deterministic_question_count --> of 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count --> questions are scored deterministically**. That half is free to re-measure and
   noiseless to compare, which is what made the diagnosis in §5 possible at zero API cost.

The board reports two columns: **QS** and **Recall@10**, the mean over questions of the fraction of
gold evidence items found in the retrieved top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->. 🔁 Corrected 2026-10-04: this sentence
used to define Recall@10 as the share of questions with at least one gold item in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->, which is
Hit@10; see the note at the top.

---

## 2. The result

Full split, 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count --> questions, run 2026-08-21. QS and the per-type rows are the official evaluator's
`atm_openai_gpt-5-mini_summary.json`, unedited.

| Measure | Result |
|---|---:|
| **Official QS** | **68.4264** <!--@ atm/atm_bench_full_20260821.json # official_score.qs_percent --> |
| QS, `number` | 72.7778 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.number.qs_percent --> |
| QS, `list_recall` | 59.8270 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.list_recall.qs_percent --> |
| QS, `open_end` | 67.7043 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.open_end.qs_percent --> |
| **Recall@10** (official evaluator, mean gold fraction) | **90.0995** <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> |
| Hit@10 (at least one gold item in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->; published as Recall@10 until 2026-10-04) | 92.8924 <!--@ atm/atm_bench_full_20260821.json # retrieval.recall_at_10_percent --> |
| Recall@10GT (all gold evidence in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->) | 86.9694 <!--@ atm/atm_bench_full_20260821.json # retrieval.recall_at_10gt_percent --> |
| Joint@10 (QS times Hit@10) | 63.5629 <!--@ atm/atm_bench_full_20260821.json # joint_at_10_percent --> |
| Questions answered | 1,013 <!--@ atm/atm_bench_full_20260821.json # answer_count --> of 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count --> |
| Blank answers | 0 <!--@ atm/atm_bench_full_20260821.json # blank_answers --> |

The evaluator's separate LLM-only summary reads 694 <!--@ atm/atm_bench_full_20260821.json # llm_only_diagnostic.weighted_correct --> of 1,013 <!--@ atm/atm_bench_full_20260821.json # question_count --> = 68.5094 <!--@ atm/atm_bench_full_20260821.json # llm_only_diagnostic.qs_percent -->. It is a diagnostic and is
**not** substituted for the QS score, which is the board's metric.

Hit@10 and Recall@10GT were **recomputed for this document** from `retrieval.jsonl` against the
released ground truth, independently of the harness that produced them, and reproduce the
submitted values to four decimal places. Recall@10 is the benchmark's own evaluator
(`comprehensive_eval.py`, `compute_metrics`) run on 2026-10-04 over the same two files, whose hashes
match the run package.

### Configuration

| | |
|---|---|
| Embedder | `voyage:voyage-4-large` |
| Reranker | `voyage:rerank-2.5` |
| Sparse leg | lexical (Postgres FTS) |
| Candidate pool, then final | 25 <!--@ atm/atm_bench_full_20260821.json # config.candidate_k -->, then 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k --> |
| Evidence budget | 8,192 <!--@ atm/atm_bench_full_20260821.json # config.evidence_chars --> characters |
| Answer model | `deepseek/deepseek-v4-pro` through OpenRouter, reasoning requested `medium` |
| Answer accounting | 1,082 <!--@ atm/atm_bench_full_20260821.json # usage.calls --> provider calls, 69 <!--@ atm/atm_bench_full_20260821.json # config.truncation_retry_count --> truncation retries, 2,886,847 <!--@ atm/atm_bench_full_20260821.json # usage.total_tokens --> tokens |
| Index | isolated table and tenant; the production index was not touched |

The candidate pool is 25 <!--@ atm/atm_bench_full_20260821.json # config.candidate_k --> rather than larger because larger Voyage pools exceeded the observed
rerank token-per-minute project limit, not because 25 <!--@ atm/atm_bench_full_20260821.json # config.candidate_k --> measured best.

---

## 3. What this may and may not be compared against

The board's own rows, full split, memory and RAG systems:

| type | harness | answer model | QS | Recall@10 |
|---|---|---|---:|---:|
| RAG | **RE-call** | `DeepSeek V4 Pro` | **68.4264** <!--@ atm/atm_bench_full_20260821.json # official_score.qs_percent --> | **90.0995** <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> |
| Memory | Memexa (plus `Qwen3.6-27B` captions) | `DeepSeek-V4-flash` | 68.04 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> \* | 79.09 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| Memory | Memexa | `DeepSeek-V4-flash` | 65.28 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> \* | 78.93 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| Memory | MemPalace | `Qwen3-VL-8B-Instruct` | 56.80 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> | 76.40 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| Memory | ScrapMem (No-Forget) | `Qwen3-VL-8B-Instruct` | 52.50 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> | 70.30 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| RAG | ATM-RAG | `Qwen3-VL-8B-Instruct` | 51.00 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> | 68.70 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| RAG | Self-RAG | `Qwen3-VL-8B-Instruct` | 50.30 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> | 68.70 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |
| Memory | Mem0 | `Qwen3-VL-8B-Instruct` | 43.50 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> | 61.90 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> |

\* the board marks Memexa's QS as measured with a `DeepSeek-V4-flash` judge rather than
`gpt-5-mini`, so it is shown for reference and is not directly comparable. Its Recall is.

⛔ **Three boundaries, and none of them is a footnote.**

1. **The answer model is not matched.** Most baselines answer with `Qwen3-VL-8B-Instruct`; this run
   answers with `DeepSeek V4 Pro`. So the QS column compares *systems as configured*, not retrieval
   quality holding the reader fixed, and a share of the QS lead is bought by a stronger answerer.
   The board's own **Oracle** rows price that share: handed the gold evidence with no retrieval at
   all, `Qwen3-VL-8B-Instruct` scores 78.19 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it --> and the strongest listed answerer scores 86.00 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it -->. A
   controlled claim needs this run repeated on the baselines' answerer, and that has not been done.
2. **Recall@10 is the clean column.** It depends on neither the judge nor the answer model, so
   **90.0995 <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> against 79.09 <!--@ citation-pending: a figure published on the ATM-Bench leaderboard by its maintainers, not a RE-call measurement; no artifact in this repository retains it -->** is like-for-like in a way the QS comparison is not. It is also the
   result this project would defend first, because retrieval is what RE-call is. The pending
   `Memexa v2` row in #3 reports 92.32 <!--@ citation-pending: a figure in a submission to the ATM-Bench leaderboard (atmbench/atmbench.github.io#3), not a RE-call measurement; no artifact in this repository retains it --> on the same column, which is above this run.
3. **The judge ran over a non-official transport.** The official evaluator, its prompt and the
   `gpt-5-mini` judge identity were all kept; only the HTTP endpoint was OpenRouter rather than
   OpenAI directly. 🔁 **Ruled on 2026-08-23: the maintainers accepted it**, and the merged row
   carries a source comment recording the disclosure. This paragraph stays because the ruling is
   about admissibility, not about fidelity, and the measurement below is what bounds the latter.
   A same-prompt comparison of the two routes on 60 <!--@ citation-pending: measured 2026-08-20 by re-judging an existing answer file over both routes; the per-question output is not retained in this repository --> already-judged `open_end` questions
   agreed on 56 <!--@ citation-pending: measured 2026-08-20 by re-judging an existing answer file over both routes; the per-question output is not retained in this repository --> of 59 <!--@ citation-pending: measured 2026-08-20 by re-judging an existing answer file over both routes; the per-question output is not retained in this repository --> verdicts and ran about 1.7 <!--@ citation-pending: measured 2026-08-20 by re-judging an existing answer file over both routes; the per-question output is not retained in this repository --> points lower
   on that type, which is roughly 0.86 <!--@ citation-pending: measured 2026-08-20 by re-judging an existing answer file over both routes; the per-question output is not retained in this repository --> QS at its population share. That spread cannot be separated from the judge's own run-to-run
   variance, so treat it as an upper bound on route fidelity rather than a correction.

**The submission is merged**, not merely open: [pull request #2](https://github.com/atmbench/atmbench.github.io/pull/2)
against the leaderboard, opened 2026-08-21, was merged 2026-08-23 by `JingbiaoMei`, one of the
benchmark's maintainers. "First on the board" is a placement rather than only a claim about
arithmetic, still subject to the three comparability limits above, and it holds for the board as
merged on 2026-10-04 with the corrected Recall@10; it does not survive #3 if that is merged.

Two smaller scope limits: the 31 <!--@ citation-pending: a property of the ATM-Bench dataset as published by its maintainers, not a RE-call measurement; no artifact in this repository retains it -->-question **ATM-Bench-Hard** split was not run, and `index_time` is
not reported because the run reused an existing index rather than building one.

---

## 4. Retrieval is not the bottleneck, and the gap says so

| type | Recall@10 | Hit@10 | Recall@10GT | QS | gap (Hit@10 minus QS) |
|---|---:|---:|---:|---:|---:|
| `number` | 89.5073 <!--@ atm/atm_recall_rescore_20261004.json # by_qtype.number.recall_at_10_percent --> | 93.0556 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.number.recall_at_10_percent --> | 86.6667 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.number.recall_at_10gt_percent --> | 72.7778 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.number.qs_percent --> | 20.2778 <!--@ atm/atm_bench_full_20260821.json # retrieval_to_qs_gap.number --> |
| `list_recall` | 87.3022 <!--@ atm/atm_recall_rescore_20261004.json # by_qtype.list_recall.recall_at_10_percent --> | 89.9281 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.list_recall.recall_at_10_percent --> | 83.4532 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.list_recall.recall_at_10gt_percent --> | 59.8270 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.list_recall.qs_percent --> | 30.1011 <!--@ atm/atm_bench_full_20260821.json # retrieval_to_qs_gap.list_recall --> |
| `open_end` | 91.2708 <!--@ atm/atm_recall_rescore_20261004.json # by_qtype.open_end.recall_at_10_percent --> | 93.5798 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.open_end.recall_at_10_percent --> | 88.1323 <!--@ atm/atm_bench_full_20260821.json # retrieval.by_qtype.open_end.recall_at_10gt_percent --> | 67.7043 <!--@ atm/atm_bench_full_20260821.json # official_score.by_qtype.open_end.qs_percent --> | 25.8755 <!--@ atm/atm_bench_full_20260821.json # retrieval_to_qs_gap.open_end --> |
| **overall** | **90.0995** <!--@ atm/atm_recall_rescore_20261004.json # official_evaluator.recall_at_10_percent --> | **92.8924** <!--@ atm/atm_bench_full_20260821.json # retrieval.recall_at_10_percent --> | **86.9694** <!--@ atm/atm_bench_full_20260821.json # retrieval.recall_at_10gt_percent --> | **68.4264** <!--@ atm/atm_bench_full_20260821.json # official_score.qs_percent --> | **24.4660** <!--@ atm/atm_bench_full_20260821.json # retrieval_to_qs_gap.overall --> |

Retrieval finds the evidence for roughly nine questions in ten and the score lands at roughly seven
in ten. Whatever is left is **answer selection, synthesis and formatting**, not search.
`list_recall` is the weakest arm by a wide margin despite retrieval on it being only three points
below the others.

---

## 5. Where the remaining loss actually is

Measured 2026-08-22 by replaying the archived run package against the official scorer, **zero API calls**. `benchmarks/atm_answer_diagnosis.py` recomputes QS 0.6843 <!--@ atm/atm_answer_diagnosis_20260822.json # qs --> and the per-type aggregates. Supplying `--run-artifact` checks only overall QS against the published run within its rounding tolerance and refuses output on disagreement. Omitting that flag skips the comparison; per-type accuracies are not independently checked against the published run. The module's reproduction example includes the flag. The abstention and tokenisation rules are imported from the evaluator's own normalizer rather than reimplemented.

**Coverage revalidation required, 2026-10-31.** The original token-coverage calculation counted substrings as complete tokens, so a gold token could match inside a different evidence token. The current script compares complete tokens from the same normalizer. The coverage-dependent answer-on-screen and modality-floor figures below remain historical outputs of the earlier implementation and require revalidation against the archived package. The original artifacts are preserved; no corrected coverage figures have been measured here. The score and abstention aggregates do not depend on this coverage calculation.

**22.53 <!--@ atm/atm_answer_diagnosis_20260822.json # recoverable_with_complete_evidence.qs_points_lost --> QS points are lost on questions where the complete gold evidence was already in the top 10 <!--@ atm/atm_bench_full_20260821.json # config.retrieval_k -->.** Split by type: `number` 5.92 <!--@ atm/atm_answer_diagnosis_20260822.json # recoverable_with_complete_evidence.by_qtype.number.qs_points_lost -->, `list_recall` 3.58 <!--@ atm/atm_answer_diagnosis_20260822.json # recoverable_with_complete_evidence.by_qtype.list_recall.qs_points_lost -->, `open_end` 13.03 <!--@ atm/atm_answer_diagnosis_20260822.json # recoverable_with_complete_evidence.by_qtype.open_end.qs_points_lost -->.

The largest single recoverable mechanism is **over-abstention**:

- The model declines to answer **156 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.abstentions --> of 1,013 <!--@ atm/atm_answer_diagnosis_20260822.json # question_count --> questions (15.4 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.abstention_rate_percent -->%)**. **Only 17 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.correct_abstentions --> of those are correct**, and every one of the 23 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.gold_abstention_questions --> gold-abstention questions is `open_end`.
- The other **139 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.wrong_abstentions --> wrong refusals are 13.72 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.wrong_abstention_qs_points_lost --> QS of dead loss**, and 92 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.wrong_abstentions_with_complete_evidence --> of them had the complete gold evidence retrieved.
- Because no gold abstention exists outside `open_end`, a rescue restricted to `number` and `list_recall` (53 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.by_qtype.number.abstentions --> and 31 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.by_qtype.list_recall.abstentions --> refusals, each scoring exactly 0.0000 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention.by_qtype.number.mean_score_when_abstaining -->) **cannot lose points**.

⛔ **The calibrated retrieval score does not separate a correct refusal from a wrong one.** P(correct-abstention `top-1` score < wrong-abstention `top-1` score) = 0.493 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention_separability.p_correct_below_wrong -->, where a signal carrying no information sits at one half. The medians are 0.5192 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention_separability.correct_median --> against 0.5229 <!--@ atm/atm_answer_diagnosis_20260822.json # abstention_separability.wrong_median -->. So "gate abstention on the trust layer" is dead as stated: a threshold on that signal is a rigged coin, not a judgement. A genuine sufficiency classifier is required, or nothing.

The second mechanism is **selection among retrieved items**: 117 <!--@ atm/atm_answer_diagnosis_20260822.json # answered_wrong_with_evidence_on_screen.count --> questions, 11.31 <!--@ atm/atm_answer_diagnosis_20260822.json # answered_wrong_with_evidence_on_screen.qs_points_lost --> QS, were answered wrongly with at least 80 <!--@ atm/atm_answer_diagnosis_20260822.json # answered_wrong_with_evidence_on_screen.on_screen_threshold_percent -->% of the gold answer's content tokens present in the evidence the model actually received. A representative case named "Cambridge, U.S." and was answered with a Cambridge UK address while both were on screen.

And there is a floor. On 18 <!--@ atm/atm_answer_diagnosis_20260822.json # modality_floor.count --> questions, 1.78 <!--@ atm/atm_answer_diagnosis_20260822.json # modality_floor.qs_points_lost --> QS, the gold item was retrieved but its **text description does not contain the answer**, which is the modality ceiling of answering from generated descriptions rather than from the image. That part is not winnable by any prompt or selector.

> 🔁 **Corrected 2026-08-22: that floor was published here as twenty questions and
> 1.97 <!--@ withdrawn: docs/ATM_BENCH.md section 5 correction notice; results/WITHDRAWN.json --> QS.** The
> throwaway script it came from tested `(coverage or 0) < 0.5`, so two questions whose gold answer
> has no content tokens, and whose coverage is therefore *unmeasurable*, became a coverage of zero
> and were counted as "the answer was not on screen". `token_coverage` now returns `None` rather
> than `0.0` for that case and the filter honours it. Recorded rather than silently fixed because
> the direction is the informative part: treating a missing input as a clean zero inflated a
> ceiling, which is the one direction that makes a problem look *less* winnable than it is.

**Five answer-side arms have already been measured on a 300 <!--@ citation-pending: the answer-selection arm study, whose pre-registrations and appended results live on the branch named below; no artifact in this repository retains it -->-question subset and four had negative point estimates**: answer-format contracts, per-item qualifier marking, a disposition sentence, and evidence budget reallocation. The best arm was the official prompt with the original greedy packer, and nothing beat it with a confidence interval excluding zero. Do not repeat that family without a new mechanism. The pre-registrations and their appended results are on [`claude/atm-answer-selection-public`](https://github.com/GiulioDER/RE-call/tree/claude/atm-answer-selection-public).

---

## 6. Reproduction, and what is left of the gap in it

The offline run package (`manifest.json`, `answers.jsonl`, `retrieval.jsonl` and the four official
evaluator outputs) is archived outside this tree, and its `SHA-256` checksums, the dataset hashes and
the evaluator file hash are recorded inside
[`results/atm/atm_bench_full_20260821.json`](../results/atm/atm_bench_full_20260821.json). The
evaluator is ATM-Bench's own `memqa/utils/evaluator/evaluate_qa.py`, run with `--metrics atm`.

### The harness is now in this repository, byte for byte

Landed 2026-08-23. Both files are copied from run commit `6c0ec26b` without a character changed,
and their hashes are recorded in
`results/atm/atm_harness_20260823.json`:

| File | What it does | `SHA-256` prefix |
|---|---|---|
| [`benchmarks/atm_full_run.py`](../benchmarks/atm_full_run.py) | retrieve, rerank, answer, checkpoint; produced `answers.jsonl` and `retrieval.jsonl` | `d15cc745790a9d23` |
| [`benchmarks/atm_bench.py`](../benchmarks/atm_bench.py) | the retrieval-only driver, and the corpus builder the runner imports | `88cde31a0e50256c` |

They are frozen rather than maintained, and the freeze is mechanical rather than a note: the pin in
`tests/test_atm_runner_published.py` fails on a single changed byte, and both files are exempt from
`ruff` and `mypy` because a style fix is a falsification of this pointer and not an improvement.
The eight lint findings and six type findings they carry are listed, with their reasons, beside the
exemptions in `pyproject.toml`.

### One library change was required, and it says something about the run

The frozen runner records `diagnostics.max_dense_score` for every question. That field was added on
the run's own private branch and had **never existed on `master`**, so publishing the runner alone
would have published a program that raises `AttributeError` on its first retrieval record. It is
ported back in the same change, populated at both of the retriever's construction sites, and pinned
by a test that a `None` default cannot satisfy.

The general point is worth more than the field: freezing a file does not freeze the library it
calls, and the reproduction pointer is only as good as the binding between them.

### What still stands between this and a byte-exact re-execution

1. **The library moved.** Between the run commit and this publication, `recall/` changed by
   49 <!--@ atm/atm_harness_20260823.json # library.recall_diff_run_commit_to_master.files_changed -->
   files, 14,462 <!--@ atm/atm_harness_20260823.json # library.recall_diff_run_commit_to_master.insertions -->
   insertions and 344 <!--@ atm/atm_harness_20260823.json # library.recall_diff_run_commit_to_master.deletions -->
   deletions. So a re-execution today runs the same driver over a different `recall`, which
   reproduces the **method** and is not expected to reproduce the **numbers** to the last decimal.
2. **The answer model is a moving alias.** `deepseek/deepseek-v4-pro` on 2026-08-21 is not
   addressable by name today, and the same limit applies to the judge.
3. **The dataset is an input, not a file here.** ATM-Bench's own corpus and question files stay
   outside this repository, as every benchmark's do; their `SHA-256` sums are in the run artifact.

What has closed is the part that was ours to close: the code is public, it is provably the code
that ran, and the claim can be checked rather than taken on trust.

```bash
python -m pytest tests/test_atm_runner_published.py -q
```

---

## 7. Prior context in this repository

| Document | What it adds |
|---|---|
| [MTRAG_BENCHMARK.md](MTRAG_BENCHMARK.md) | The other external benchmark, where RE-call does **not** top the board, and the abstention result that does hold up |
| [EVIDENCE.md](EVIDENCE.md) | The one-line version of this result beside every other claim and its limit |
| [../results/ARTIFACTS.md](../results/ARTIFACTS.md) | The artifact map, including this run's checksums |
