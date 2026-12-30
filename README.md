<!-- mcp-name: io.github.GiulioDER/re-call -->

<h3 align="center">
  <a href="https://re-call.dev/"><img src="docs/assets/re_call_logo.png" alt="RE-call" width="39" height="39" align="absmiddle"> official site</a>
</h3>

# RE-call | Open-source memory for AI coding agents

Save a project decision and find it with its source in a fresh Claude Code, Codex, Hermes, or OpenCode session.

[Memory for AI agents](https://re-call.dev/why.html) · [Local SQLite quickstart](#quickstart) · [Latest release](https://github.com/GiulioDER/RE-call/releases/latest)

RE-call 0.19.2 makes the agent hooks quote notes as data to check, not instructions to follow, and
fixes setup on Windows for projects Claude Code had not opened before. See the [release
notes](CHANGELOG.md#0192-2026-12-24).

## Quickstart

```bash
python -m pip install "recall-rag[fastembed,mcp]>=0.19.2"
recall setup --lite --memory ./notes
```

- Two commands. One SQLite file.
- No Docker, no account, no API key.
- Need more scale? Use your own PostgreSQL with pgvector. LangChain retrievers are included.

Point setup at an existing folder of Markdown notes. It indexes them into `.recall/memory.db`,
attempts calibration, and reports what it registered for Claude Code and Codex. Check the
reported calibration and run the printed doctor command. Restart your client. On Codex, review the
project trust and hook prompts as applicable.

The default embedder runs on your machine after a one-time model download. If the store cannot certify, strict search refuses to serve trusted evidence.

[Try Lite across two sessions](docs/GETTING_STARTED.md#try-lite-across-two-sessions) with an
existing decision, a correction and a question your notes leave open.
[Getting started](docs/GETTING_STARTED.md) covers the other integrations.

<p align="center">
  <a href="https://github.com/GiulioDER/RE-call/actions/workflows/ci.yml"><img src="https://github.com/GiulioDER/RE-call/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/recall-rag/"><img src="https://img.shields.io/pypi/v/recall-rag" alt="PyPI version"></a>
  <a href="https://github.com/GiulioDER/RE-call/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-blue.svg" alt="License: AGPL-3.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <a href="docs/LITE.md"><img src="https://img.shields.io/badge/Lite-SQLite%2C%20no%20server-003B57" alt="Lite: SQLite, no server"></a>
  <a href="docs/INSTALLATION.md#guided-postgresql-setup"><img src="https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&amp;logoColor=white" alt="PostgreSQL + pgvector"></a>
  <a href="https://glama.ai/mcp/servers/GiulioDER/RE-call"><img src="https://glama.ai/mcp/servers/GiulioDER/RE-call/badges/score.svg" alt="RE-call MCP server"></a>
  <a href="https://mcprush.com/to/re-call-mcp-memory-server?ref=badge"><img src="https://mcprush.com/badge/re-call-mcp-memory-server/score.svg" alt="RE-call MCP Memory Server on mcprush"></a>
</p>

## Why

- **Your agent forgets.** Every session starts from zero.
- **Its memory gets cut off.** Claude Code loads only the first 200 <!--@ claude_code/claude_code_auto_memory_limit_20261204.json # auto_memory_load_lines --> lines or 25KB <!--@ claude_code/claude_code_auto_memory_limit_20261204.json # auto_memory_load_kb --> of its memory index.
- **The nearest note is not an answer.** Plain vector search always returns something, even when nothing fits.

## What RE-call does

- **Searches every memo**, not just the first page.
- **Hands back the one that answers.**
- **Says so when nothing matches**, instead of guessing.
- **One memory, every agent:** Claude Code, Codex, OpenCode and Hermes share one store.

**Guides for your agent.** How its built-in memory works, where it stops, and how to add RE-call:

- [Claude Code setup](https://re-call.dev/integrations/claude-code.html) · [Restart checklist](https://re-call.dev/integrations/claude-code.html#restart-troubleshooting) · [MEMORY.md limit and how to fix it](https://re-call.dev/claude-code-memory-limit.html)
- [Codex memory](https://re-call.dev/integrations/codex.html)
- [OpenCode memory](https://re-call.dev/integrations/opencode.html)
- [Hermes Agent memory](https://re-call.dev/integrations/hermes.html)

**Personal use, research and teaching.** Running RE-call on your own machine with your own agent,
including academic research at a university, places no obligation on you under the AGPL. The
license's conditions apply when you distribute RE-call, or a modified version, to others, or let
other people use a modified version over a network: then you must offer them its source under the
AGPL. A closed source product or a proprietary hosted service needs the
[commercial license](COMMERCIAL_LICENSE.md).

## Proof

- **ATM-Bench, personal memory across text, photos and video: first in evidence retrieval.** Recall@10
  94.05 <!--@ atm/atm_board_20261223.json # recall_at_10.re_call -->, ahead of Memexa at 92.32 <!--@ atm/atm_board_20261223.json # recall_at_10.second_place -->, on the
  [official board](https://atmbench.github.io/leaderboard.html) as of 2026-12-23. Hindsight scores
  93.06 <!--@ amb/amb_harness_20261126.json # atm_bench.hindsight --> in the Agent Memory Benchmark's (AMB) own published run of the same test. The setup used hosted models and was
  tuned on 300 <!--@ atm/atm_board_20261223.json # tuning_questions --> of the 1,013 <!--@ atm/atm_board_20261223.json # question_count --> questions; on the other 713 <!--@ amb/amb_harness_20261126.json # atm_bench.untuned_questions --> it scores
  93.92 <!--@ amb/amb_harness_20261126.json # atm_bench.re_call_untuned --> against Hindsight's 92.82 <!--@ amb/amb_harness_20261126.json # atm_bench.hindsight_untuned -->. On answer quality it scores 70.85 <!--@ atm/atm_board_20261223.json # qs.re_call -->;
  the board's best is 81.71 <!--@ atm/atm_board_20261223.json # qs.highest -->.
- **LegalBench-RAG mini, passages from legal contracts: ahead of Hindsight at AMB's default setting.**
  Character recall@5 89.50 <!--@ amb/amb_harness_20261126.json # legalbench_rag_mini.re_call --> against 87.22 <!--@ amb/amb_harness_20261126.json # legalbench_rag_mini.hindsight_default_names -->, with neutral file names. RE-call's
  run has an LLM pick the final passages. Hindsight leads on three of the four document sets, and
  scores 94.97 <!--@ amb/amb_harness_20261126.json # legalbench_rag_mini.hindsight_original_names --> with the original file names, a setting RE-call has not run.
- **Does memory change what an agent does?** The same agent with the same `CLAUDE.md` repeated known
  project mistakes in 0.000 <!--@ agent_ab/agent_ab_additive_2026-08-21.json # primary_trap_hit_rate_memory_only.on_mean --> of runs with RE-call and 0.525 <!--@ agent_ab/agent_ab_additive_2026-08-21.json # primary_trap_hit_rate_memory_only.off_mean --> without, over
  40 <!--@ agent_ab/agent_ab_additive_2026-08-21.json # primary_trap_hit_rate_memory_only.n_pairs --> pairs. The author ran this small test: four mistakes, recommendations rather than
  working code ([details and limits](docs/EVIDENCE.md)).
- **Agent Memory Leaderboard, Cycle 2** <!--@ aml/aml_cycle2_official_20261119.json # cycle --> (289 <!--@ aml/aml_cycle2_official_20261119.json # track_entries_total --> entries across all tracks)**:** 4th <!--@ aml/aml_cycle2_official_20261119.json # multimodal_closed.rank --> of 10 <!--@ aml/aml_cycle2_official_20261119.json # multimodal_closed.entries --> in closed-source Multimodal,
  joint 5th <!--@ aml/aml_cycle2_official_20261119.json # coding_open_source.rank --> of 20 <!--@ aml/aml_cycle2_official_20261119.json # coding_open_source.entries --> in open-source Coding, and 22nd <!--@ aml/aml_cycle2_official_20261119.json # textual_open_source.rank --> of 89 <!--@ aml/aml_cycle2_official_20261119.json # textual_open_source.entries --> in open-source Textual
  (59.11 <!--@ aml/aml_cycle2_official_20261119.json # textual_open_source.overall -->; first place 61.22 <!--@ aml/aml_cycle2_official_20261119.json # textual_open_source.first_place_overall -->)
  ([results](https://agentmemoryleaderboard.ai/results/cycle-2/), PostgreSQL service build).
- **Submitted to AMB, not yet added:** both AMB harness results are in [hindsightai/agent-memory-benchmark#98](https://github.com/hindsightai/agent-memory-benchmark/issues/98),
  open since November with no reply. Result files and a rescoring script: [ATM-Bench](https://github.com/GiulioDER/RE-call/releases/tag/amb-results-20261125),
  [LegalBench-RAG](https://github.com/GiulioDER/RE-call/releases/tag/amb-results-20261126-legalbench).

[Benchmarks and limits](docs/EVIDENCE.md) · [Security policy](SECURITY.md) · [For agents](docs/FOR_AGENTS.md)

## What changes for your agent

- Every search comes back trusted, degraded or abstained, with the reason.
- A memo that declares `supersedes:` outranks the memo it replaces. If an agent wrote it through
  `recall_ingest` or `recall_index`, that waits until a person approves it.
- A memo past its validity date comes back flagged as expired.
- On Lite, forget zeroes the deleted bytes in the store.
- Storing a memory makes no LLM call.
- Claude Code and Codex read and write the same store.

Claude Code loads the first 200 <!--@ claude_code/claude_code_auto_memory_limit_20261204.json # auto_memory_load_lines --> lines or 25KB <!--@ claude_code/claude_code_auto_memory_limit_20261204.json # auto_memory_load_kb --> of its own memory index, whichever comes first. RE-call searches every memo.

## Use it for

- **Persistent memory for Claude Code across sessions.** Claude Code loads only the start of its
  memory index; RE-call searches every memo and returns the one that answers.
- **One memory shared by several agents.** Claude Code, Codex, OpenCode and Hermes read and write
  the same store, so a decision one agent records is there for the others.
- **A local memory MCP server with no Docker.** RE-call Lite keeps memory in a SQLite file on your
  machine, installs with pip and needs no account or API key.
- **Self-hosted agent memory on PostgreSQL and pgvector** for a team, served over HTTPS with an
  access token per teammate.

## What a search returns

Real `recall_search` responses from two certified corpora, returned on 2026-10-20: RE-call's own
source code, and the author's working memory. They are abridged: fields and text are cut, never
edited, and chunk ids are shortened.

**An answer, with the chunks it may cite.**

```json
recall_search {"query": "where is reciprocal rank fusion implemented?", "k": 3}

{"decision_state": "supported", "abstained": false,
 "calibration_status": "certified", "trust_state": "trusted",
 "hits": [
  {"chunk_id": "b52539f1ef1f", "source": "recall/retriever.py", "score": 0.7776,
   "confidence": 0.9984, "verdict": "ok", "superseded_by": null,
   "text": "def _rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]: ..."},
  {"chunk_id": "69f9573b0bde", "source": "benchmarks/mtrag/multiquery.py", "score": 0.7712,
   "confidence": 0.9977, "verdict": "ok"},
  {"chunk_id": "68806c06538a", "source": "scripts/agent_ab_fusion_frontier.py", "score": 0.7665,
   "confidence": 0.997, "verdict": "ok"}],
 "evidence": {"decision": "answer",
  "citable": ["b52539f1ef1f", "69f9573b0bde", "68806c06538a"]}}
```

Every hit carries a calibrated confidence and a verdict. `evidence.citable` lists exactly what an
answer may cite.

**An abstention, on a question the corpus cannot answer.**

```json
recall_search {"query": "how does the Kubernetes operator autoscale the GPU inference pods?", "k": 3}

{"decision_state": "corpus_gap", "abstained": true,
 "reason": "no hit above the calibrated confidence threshold (probable corpus gap)",
 "calibration_status": "certified",
 "hits": [
  {"source": "benchmarks/mtrag/rerank_offload.py", "score": 0.5628, "confidence": 0.0036,
   "verdict": "low_confidence"},
  {"source": "recall/index.py", "score": 0.4139, "confidence": 0.0, "verdict": "low_confidence"},
  {"source": "recall/ops/__init__.py", "score": 0.5553, "confidence": 0.0023,
   "verdict": "low_confidence"}],
 "evidence": {"decision": "abstain", "reason_code": "corpus_gap", "citable": []}}
```

Plain vector search would answer from the first file. RE-call shows the candidates, says why none
qualifies, and offers nothing to cite.

**A superseded note, kept out of the answer.**

```json
recall_search {"query": "does the 0.12.0 release candidate include the first class Codex integration from PR 583?", "k": 3}

{"decision_state": "supported", "abstained": false,
 "calibration_status": "certified", "trust_state": "trusted",
 "hits": [
  {"chunk_id": "5781fb607b3d", "source": "recall/2026-09-02-release-0.12.0-published.md",
   "score": 0.4695, "confidence": 0.8525, "verdict": "ok", "superseded_by": null,
   "text": "The release changelog covers ... and Codex integration from PR #583. ..."},
  {"chunk_id": "9f245a7a6959", "source": "recall/2026-09-02-release-preparation-0.12.0-pr583.md",
   "score": 0.5838, "confidence": 0.9941, "verdict": "superseded",
   "superseded_by": "recall/2026-09-02-release-0.12.0-published.md",
   "text": "RE-call PR #583 ... merged into master on 2026-09-02 ... the candidate now includes PR #583's merged changes as well."},
  {"chunk_id": "00f4a94bab54", "source": "recall/project_index.md",
   "score": 0.4081, "confidence": 0.486, "verdict": "low_confidence"}],
 "evidence": {"decision": "answer", "citable": ["5781fb607b3d"]},
 "historical": {"candidates": ["9f245a7a6959"], "scope": "historical_only",
  "requires_validity_check": true}}
```

The later note declares that it supersedes the earlier one. The stale note is the closest match,
so similarity alone would answer from it. RE-call names its successor, keeps it out of
`evidence.citable`, and offers it only as history.

**A bug fixed from its symptom.**

```json
recall_search {"query": "my long background job on the server died when I closed the SSH session, even though I started it with nohup and &", "k": 3}

{"decision_state": "supported", "abstained": false,
 "calibration_status": "certified", "trust_state": "trusted",
 "hits": [
  {"chunk_id": "00192d073e84", "source": "recall/detached-runs-need-setsid.md",
   "score": 0.6413, "confidence": 0.9989, "verdict": "ok",
   "text": "A long run ... launched as `nohup bash script.sh > log 2>&1 &` died silently at row 29 of 500 when the SSH session closed. ... Relaunched with `setsid nohup ... < /dev/null &` it ran to completion. ..."},
  {"chunk_id": "c73d42e81759", "source": "recall/detached-runs-need-setsid.md",
   "score": 0.5695, "confidence": 0.991, "verdict": "ok",
   "text": "A judge run launched with the Bash tool's `run_in_background` died at query 527 of 759 when the Claude session restarted ... **Fix that worked:** launch the long job as its own Windows process ..."},
  {"chunk_id": "cfcbb0b31d77", "source": "recall/systemd-user-scopes-need-linger.md",
   "score": 0.5393, "confidence": 0.9784, "verdict": "ok",
   "text": "... **`setsid` and `nohup` do not help.** They protect against terminal HANGUP. This is systemd stopping the whole user manager, a different failure ..."}],
 "evidence": {"decision": "answer",
  "citable": ["00192d073e84", "c73d42e81759", "cfcbb0b31d77"]}}
```

The question names only the symptom. Memory returns the fix that worked, a second case of the
same failure, and the neighbouring failure where that fix does not apply. The agent reads what was
learned the first time instead of repeating the diagnosis.

## How it works

RE-call is hybrid retrieval with rank fusion: on SQLite or PostgreSQL, it combines dense vectors
and full-text search using reciprocal rank fusion (RRF).

**Atomic rescue** recovers a passage when a single sentence matches the query.
A **semantic graph** maps the links between your memos.

**The trust layer** abstains when no result clears a threshold calibrated on your own store.
It ranks superseded memos below their successors.
Set `valid_from` and `valid_until` to define when a memo is valid: a date is a UTC day, and a
date-time with its offset (`2026-12-05T00:30:00+01:00`) is that instant. Search flags memos
that are expired or not yet valid. Use `recall forget` to erase a memo's indexed data from the store.

An **optional judge** handles the harder case, a note on the right subject that does not hold the answer.
On a private memory corpus it rejected 208 <!--@ answerability_judge/memory_questions_20261128.json # near_miss.rejected --> of 221 <!--@ answerability_judge/memory_questions_20261128.json # near_miss.n --> such near misses and wrongly rejected 18 <!--@ answerability_judge/memory_questions_20261128.json # answerable.wrongly_rejected --> of 358 <!--@ answerability_judge/memory_questions_20261128.json # answerable.n --> answerable questions.
It is off by default, because it sends the question and the passages to a hosted model
([settings](docs/ENVIRONMENT.md), [evidence](docs/EVIDENCE.md)).

## Lite or PostgreSQL

| Choose | Best fit |
|---|---|
| **Lite** | One project on one machine, in a local SQLite file. |
| **PostgreSQL** | Shared serving, immutable generations, several tenants, or authentication. |

## Read next

| Need | Document |
|---|---|
| Install, integrations, the PostgreSQL demo | [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| Architecture and optional modules | [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) |
| Lite in depth | [docs/LITE.md](docs/LITE.md) |
| Python, CLI and MCP reference | [docs/API.md](docs/API.md) |
| Measurements and limits | [docs/EVIDENCE.md](docs/EVIDENCE.md) |
| Why an agent needs trusted memory | [docs/FOR_AGENTS.md](docs/FOR_AGENTS.md) |
| Everything else | [docs/README.md](docs/README.md) |

Published numbers are tied to committed artifacts, and the claim gate checks them in CI.

## Citation

Cite the project and credit Giulio D'Erme. [CITATION.cff](CITATION.cff) is the canonical source.

## License

Open source under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). For a closed
source product or a proprietary hosted service, a commercial license is available: see
[COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md). Preserve [NOTICE](NOTICE) when redistributing.
Contributions are accepted under the [Contributor License Agreement](CLA.md).

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference)" srcset="docs/banner.gif">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/banner.png">
    <img src="https://raw.githubusercontent.com/GiulioDER/RE-call/master/docs/banner.png" alt="RE-call. One memory, every agent." width="900">
  </picture>
</p>
