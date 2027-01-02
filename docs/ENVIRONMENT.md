# Environment Reference

This is the detailed environment reference. The root `.env.example` keeps the short copyable
template, while this file records the operational rationale behind each group.

## Quickstart

| Variable | Default | Purpose |
|---|---|---|
| `RECALL_QUICKSTART_ROOT` | On Windows, `%APPDATA%\RE-call\quickstart` (or `%LOCALAPPDATA%` when `%APPDATA%` is unset); otherwise `~/.recall/quickstart` | Overrides the directory where `recall quickstart` places its Compose file and related files. The supplied path expands `~` and resolves to an absolute path. |

## Lite store and maintenance

See [LITE.md](LITE.md) for installation, client configuration, updates, and backup and restore.
Lite setup prints the absolute SQLite DSN and configured diagnostic commands. The CLI does not
read the MCP registration, so apply those settings when running CLI searches or doctor.

| Variable | Default or setup value | Purpose |
|---|---|---|
| `RECALL_SERVING_DSN` | Setup prints `sqlite:///<absolute-path>` | Select the local store; use the same file in every client and CLI command. |
| `RECALL_INDEX_ROOT` | The folder passed to Lite setup | Memo root for automatic refresh and source names. |
| `RECALL_TRUST_MODE` | Setup writes `strict` | Require certification; do not relax it to hide a calibration failure. |
| `RECALL_ENV` | Setup writes `development` | Local operating mode, separate from strict trust. |
| `RECALL_INDEX_MODE` | Setup writes `legacy` | Lite uses its single-file corpus, not PostgreSQL generations. |
| `RECALL_LITE_AUTO_REFRESH` | On | Refresh at MCP startup and before retrieval when memos changed; `0` disables both triggers. |
| `RECALL_LITE_REFRESH_INTERVAL` | `30` seconds | Minimum interval between folder checks in development trust mode. |
| `RECALL_LITE_REFRESH_WAIT` | `3` seconds | How long a retrieval waits for refresh. Strict retrieval refuses if the index is still unverified. |
| `RECALL_LITE_WRITE_WAIT` | `300` seconds | Maximum wait in the local writer queue. |
| `RECALL_LITE_REFIT_WAIT` | `120` seconds | Maximum wait in the separate calibration queue. |
| `RECALL_ASSISTANT_MEMOS` | Unset (off) | A folder inside `RECALL_INDEX_ROOT` where the assistant tools write memo files. On PostgreSQL a memo is indexed by the next build of the corpus, so `RECALL_INDEX_ROOT` must be the folder the manifest is built from, and `RECALL_STATED_FACT_SOURCES` must name the memo folder for its facts to be recorded. |
| `RECALL_ASSISTANT_SETTLE_SUCCESSORS` | `0` (off) | Lets `recall_remember(settle=true)` write the `supersedes` rule `deterministic.stated_key_successor` proposes (see [API](API.md)); read only with `RECALL_ASSISTANT_MEMOS` set. Accepts 1/true/yes/on, and 0/false/no/off or empty for off; any other value stops the server at startup. |
| `RECALL_SUPERSESSION_PROPOSALS` | On | Controls local Lite proposal generation, MCP responses, and the prompt hook. `0`, `false`, `no` and `off` disable it. The refresh reports malformed values in `proposal_error` and skips proposals. Lite setup carries the explicit setting into the registered server and its project hook. A configured source policy disables local proposals. See [LITE](LITE.md). |
| `RECALL_SQLITE_SNAPSHOT_ROOT` | Unset (off) | An existing directory whose `<tenant>/` subdirectories hold the SQLite snapshots `recall_sql_plan` may read; unset, the tool is not registered. A directory that does not exist stops the server at startup. Only the operator should place files there: the server reads them as given. Place unwritten copies: a database a process still writes to can have its `-wal` and `-shm` files recreated by a read. |
| `RECALL_MCP_REPAIR_CHECKS` | `0` (off) | Registers `recall_repair_checks`. Accepts 1/true/yes/on, and 0/false/no/off or empty for off; any other value stops the server at startup. |
| `RECALL_MCP_RECEIPT_SUM` | `0` (off) | Registers `recall_sum_receipt_items` when the configured tool surface includes it. Accepts the same boolean values as `RECALL_MCP_REPAIR_CHECKS`. |
| `RECALL_RELATIVE_DATES` | `0` (off) | Returns the real dates behind words such as "yesterday" beside the text of a hit whose memo states `said_at` (see [API](API.md#relative-dates)). State `said_at` only on memos in which people talk about their own days: on general chat with pasted text, more than half of the dates shown in our measurement were wrong (30 of 50). Read on each request. The server `recall setup` registers does not read `.env` and setup does not pass this on, so set it in that server's environment. Accepts 1/true/yes/on, and 0/false/no/off or empty for off; the MCP server refuses to start on any other value, and `recall search` refuses it before it searches. |
| `RECALL_TASK_DECISIONS` | `0` (off) | Experimental. Registers [`recall_task_decisions`](API.md#task-decisions), which sends the task and the full text of every cited source to OpenRouter, in up to three paid calls. Needs `OPENROUTER_API_KEY`; the server refuses to start when it is on without one. Accepts the same boolean values as `RECALL_MCP_REPAIR_CHECKS`. |
| `RECALL_TASK_DECISIONS_MAX_CALLS_PER_MIN` | `30` | Ceiling on those paid calls per process, in any 60 second span. Over it the tool answers `unavailable`. Servers in the same process must use the same rate. `off` removes the ceiling. `0` is refused. |
| `RECALL_STATED_FACT_SOURCES` | Unset: the folders refresh follows | Prefixes of the stored memo names whose stated facts are recorded, comma or space separated; `none` records none. On PostgreSQL it names URIs, absolute paths or paths under `RECALL_INDEX_ROOT`, and unset records none. An absolute path is matched after its symlinks are resolved, so name the folder the memos are stored under; a prefix that resolves elsewhere is logged as a warning. |
| `RECALL_PROBE_REGISTRY` | Unset (no probes) | A TOML file of the probes `recall_observe_fact` may run, written by the operator; the server reads it on every call and refuses a malformed one. A probe runs as the server's own user, so it must be read-only. See [PROVENANCE_CONTROLLER](PROVENANCE_CONTROLLER.md#observations). |
| `RECALL_LOCAL_PROBE_KEY_FILE` | Unset (signed observations refused) | The server's copy of the key `recall observe` signs local observations with (`~/.recall/probe.key` on the workstation, at least 32 bytes). Keep it readable by the server's user only. See [PROVENANCE_CONTROLLER](PROVENANCE_CONTROLLER.md#local-probes). |
| `RECALL_INDEX_MAX_FILES` | `2000` | File budget for automatic refresh and MCP indexing. |
| `RECALL_INDEX_MAX_BYTES` | `20000000` bytes | Byte budget for automatic refresh and MCP indexing. |
| `RECALL_EVAL_CLOCK` | Unset (wall clock) | For an evaluation that replays simulated days: a file holding one ISO 8601 time with an offset, re-read on every call as the server's "now". Lite stores only; a PostgreSQL store refuses it, and a missing or offset-less time fails the call. See [API](API.md). |

Both waits take seconds; `0` (or a negative number) tries once. An empty value, `nan` or `inf`
means the default, with a warning for the last two, and text that is not a number is refused. Set refresh overrides in the MCP server environment and restart the client. Manual
`recall lite refresh --store <file> --memory <folder>` warns and proceeds when the folder exceeds
the indexing budgets; `--check` writes nothing. A refresh failure appears in `refresh_warning`,
doctor, and `recall_stats`. See [API.md](API.md) for command results and refusal behavior.

## Atomic rescue

`recall setup --lite` and the PostgreSQL wizard register these for the MCP server; the CLI reads
them from its own shell. See [LITE.md](LITE.md#atomic-rescue), [GENERATIONS.md](GENERATIONS.md#atomic-rescue)
and [WIZARD.md](WIZARD.md).

| Variable | Default or setup value | Purpose |
|---|---|---|
| `RECALL_ATOMIC_RESCUE_MODE` | `off`; setup and the wizard write `active` | `off`, `shadow` (sampled) or `active`. |
| `RECALL_ATOMIC_RESCUE_SHADOW_SAMPLE_RATE` | `0` | Fraction of queries, from `0` to `1`, that `shadow` samples, chosen by a hash of the query; at `0` the shadow never runs. |
| `RECALL_ATOMIC_RESCUE_ARTIFACT` | Unset | Artifact manifest a sampled `shadow` query selects from; a sampled query without it reports an artifact error. |
| `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT` | Unset; Lite setup writes a folder beside the store, the wizard `<project_root>/.recall/atomic` | Absolute folder holding the artifacts; `active` refuses without it. |
| `RECALL_ATOMIC_RESCUE_MODE_BY_TENANT` | Unset | `tenant:mode,...` for a server that serves several tenants; the same modes apply here and in `RECALL_ATOMIC_RESCUE_MODE`. A tenant it does not name keeps the global mode. |
| `RECALL_ATOMIC_RESCUE_WHEN_MISSING` | `refuse`; the wizard writes `skip` beside the desktop app's Docker services | `skip` answers as with the rescue off when the artifact is missing, for another calibration or damaged, reports why in `atomic_rescue_skipped`, and lets a PostgreSQL server of one tenant build it in the background (a server of several tenants builds nothing, warns at startup, and needs `recall generation rescue`). |

## Live benchmark runners

Export the launcher variables in the shell that starts a live benchmark runner.

| Variable | Purpose |
|---|---|
| `RECALL_BENCHMARK_SSH_HOST` | Required SSH alias for the benchmark host. Query construction checkpoints bind to the alias without storing its literal value. Resume requires the same alias and a checkpoint with that binding. |
| `RECALL_BENCHMARK_INDEX_ROOT` | The served index directory on the benchmark host. Where supported, `--index-root` overrides this setting and is required when the variable is unset. The atomic fact active and production shadow live runners require the variable. |

Use the POSIX spelling of the index directory. In Git Bash, set `MSYS_NO_PATHCONV=1` when passing a
remote path to a Windows Python process.

On the embedding host, set the variable checked by the atomic fact script to `embedding-host`.
The variables are `RECALL_ATOMIC_PILOT_HOST`, `RECALL_ATOMIC_SHADOW_HOST`,
`RECALL_ATOMIC_SHORTLIST_HOST`, and `RECALL_ATOMIC_RELEASE_HOST`. The scripts also enforce their
existing lock and resource settings.

## Claude Code and Codex hooks

The `recall-hooks` and `recall-codex-hooks` entry points (package `recall_hooks`) read these from
the environment the client gives the hook process. None is needed for a normal install: the
installers write everything else into the hook config file (`recall-hook.json`).

| Variable | Default | Purpose |
|---|---|---|
| `RECALL_HOOK_CONFIG_HOME` | `CLAUDE_CONFIG_DIR`, else `~/.claude` | Where the hook config, its caches, logs and the write-time cooldown live. The Codex adapter sets it to the Codex integration folder for the duration of each event. |
| `RECALL_PROJECT_CONFIG_HOME` | `CLAUDE_CONFIG_DIR`, else `~/.claude` | Where the client's project memory stores (`projects/<slug>/memory`) and the general knowledge files are found. Independent of the hook config home on purpose. |
| `CLAUDE_CONFIG_DIR` | `~/.claude` | Claude Code's own config folder; the fallback for both homes above. |
| `RECALL_HOOK_CLIENT` | `claude` | The client name written into the general knowledge event log. The Codex adapter sets `codex`. |
| `RECALL_GENERAL_KNOWLEDGE_HOME` | `<project config home>/general-knowledge` | The general knowledge index folder. |
| `RECALL_GENERAL_KNOWLEDGE_LOG` | `<project config home>/logs/general-knowledge.jsonl` | The general knowledge event log. |
| `RECALL_AUDITOR_TYPES` | the built-in auditor list | Comma-separated subagent types that receive the auditor brief, matched case-insensitively. A value naming no type falls back to the default and logs. |
| `RECALL_AUDITOR_MEMOS` | `$CCA_BUGS_DIR/memos`, else `~/.claude/cca-bugs/memos` | The CCA memo folder the auditor brief reads. |
| `CCA_BUGS_DIR` | unset | The CCA ledger folder, read exactly as CCA reads it (no `~` expansion). |
| `RECALL_AUDITOR_BRIEF_BUDGET` | `3` seconds | Wall clock for the auditor brief, at most 4 (below the 5 s Codex SubagentStart timeout); an unusable value is logged and replaced. |
| `CLAUDE_PID` | set by Claude Code | The client process whose MCP transports SessionEnd closes. |
| `RECALL_MCP_CLIENT`, `RECALL_MCP_SESSION_ID` | set by the launcher that writes `.mcp.json`, outside this repository | MCP transport identity markers SessionEnd uses when no client pid is available. |

Two keys of the hook config file decide where the hooks act, and both are absolute paths:

- `project_root`: the one project the hooks serve. Write-time retrieval, the local memory index
  and the hosted sync all refuse an event whose working directory is outside it, and a config
  without it serves none (in hosted mode SessionStart says so). Prompt-time search applies
  `memory_root` only to an event inside it. The local installers write it;
  a hosted config needs it added by hand, or its sync stops.
- `memory_root`: an override for the client's project memory store, read by the prompt-time
  hook and by the index and sync path alike. With `project_root` set, prompt-time search uses it
  only for an event inside that project, and falls back to the event project's own store
  elsewhere. `prompt_time.store` is its deprecated alias, used only when `memory_root` is unset.
  A store that is itself a symbolic link or a junction is refused by prompt-time search and the
  hosted sync. Prompt-time search reads its subfolders, except hidden, linked and dependency folders.

A general knowledge entry scoped `project:<name>` matches the origin remote's `owner/name`
(for example `project:GiulioDER/RE-call`, spelled exactly as the remote is). A checkout with no origin
remote is matched by its folder name instead.

Test seams, never for a real environment: `RECALL_MCP_PS_FILE` (a process table read from a
file) and `RECALL_MCP_KILL_FILE` (a log written instead of a kill, with `RECALL_MCP_KILL_RC` as
its result) are honoured only together, and `RECALL_MCP_PATTERN` (which command lines count as
MCP transports) only while both of them are set.

## Unknown-term vocabulary gate

`RECALL_UNKNOWN_TERM_GATE` defaults to `1`. Set it to `0`, `false`, `no`, or `off` to disable it;
matching ignores case and surrounding whitespace. Other values enable it. Library callers may
pass an explicit environment mapping, which takes precedence over the process environment.

The gate checks entity-like query tokens against the entire Lite FTS5 vocabulary using its own
tokenizer and stemming. Tokens have at least three characters and contain a letter and a digit,
are all-capital names, or contain an inner capital. Plain words are not checked, and neither are
ordinals, decades and clock times (`5th`, `1990s`, `10am`, `10a.m.`, `14h`, `14h30`, the UTC hour
`12Z`; with four digits, decades from the 1100s to the 2190s). Timestamps such as
`2027-01-05T10:00:00.123Z` and the compact `20270105T100000Z` (years 1900 to 2099) are skipped too.
The match goes by shape, so a name with one of these shapes is skipped too, such as `45th` in "the
45th tournament". The period codes `FY27`, `2027Q1` and `1H27` are checked, and so are `14H` and
`1990S`, written with a capital, `24h` and `1030am`.
An absent token
demotes otherwise `ok` hits to `unknown_term` and abstains. `recall_search` then lists no upcoming
memories. The gate is a vocabulary heuristic and cannot establish that a passage states an answer,
resolve aliases, or reject every near-miss.

A PostgreSQL generation store checks the same tokens against the active generation's full-text
index (`tsv`) with that generation's text configuration. A token the configuration drops entirely
(a stop word in capitals) is never reported absent. A token the index misses is confirmed by a
case-insensitive whole-word match on chunk text before it is reported absent, for at most 8 tokens
per query; a miss beyond that is reported absent unconfirmed. The legacy PostgreSQL route lacks the
capability and reports `unknown_term_check="unavailable"`.
Constrained source, folder, facet or authorization searches also report `unavailable` because
consulting a global vocabulary could disclose excluded sources. Their verdicts stay unchanged.
Completed, disabled and unreached checks report `checked`, `disabled` and `not_run`, respectively.
Search and evidence responses carry these states plus `unknown_terms`; an unavailable check is
not a claim that a term is absent. Calibration and strict trust refusal remain independent.

## Answerability shadow spool

On Linux, initialize a separate SQLite database for each approved pilot. As the account running
the MCP server, create a directory with mode `0700` and a database file with mode `0600`. Use the
following schema and insert a single run row with the approved cutoff as finite Unix epoch seconds.

```sql
CREATE TABLE shadow_run (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    expires_at REAL NOT NULL
);
CREATE TABLE shadow_packets (
    query_sha TEXT PRIMARY KEY NOT NULL,
    payload_sha TEXT NOT NULL,
    captured_at REAL NOT NULL,
    tool TEXT NOT NULL,
    generation TEXT NOT NULL,
    profile TEXT,
    payload TEXT NOT NULL
);
INSERT INTO shadow_run (singleton, expires_at) VALUES (1, :expires_at);
```

Set `RECALL_ANSWERABILITY_SHADOW_FILE` to the absolute database path only on the consenting
session's server. Capture stores the canonical question and citable passages after successful
response rendering. The first captured packet for each exact question is kept, up to 250
questions. The cutoff stops new writes. At the end of the pilot, disable capture and remove
the spool and any SQLite sidecar files according to the approved retention schedule.

## Root Template Notes

Copy `.env.example` to `.env` and fill it in. The `.env` file is only read by local entry points via
`recall/_env.py`. It is never committed.

```dotenv

# Optional: enables cloud embedders. Everything else in the project runs key-free with the local
# FastEmbed embedder.
VOYAGE_API_KEY=
OPENROUTER_API_KEY=

# Deployment environment: development (default) | production. Selects the production
# code paths: the v1 GenerationStore for `search` and `forget`, generation mode in the MCP
# server, refusal of local-filesystem indexing, pinned-embedder verification, and the
# certification gate on `generation promote` (production promotes only a CERTIFIED generation and
# refuses --unsafe-development-promotion; development is the reverse). `generation rollback` is
# ungated in both, by design. It also governs MCP authentication: `production` REFUSES the
# static token file
# (RECALL_AUTH_TOKENS_FILE below), so an HTTP transport there must authenticate via OIDC.
# Readers strip surrounding whitespace and normalize letter case. An unset value selects
# development; unsupported names such as "prod" disable simple production checks and are
# rejected by generation and runtime-route validation. Use a documented environment name.
# The full table of what `production` enables is in docs/MIGRATIONS.md.
# RECALL_ENV=development
# RECALL_INDEX_MODE=legacy          # legacy or generation; one process uses one route

# Logging to stderr (defaults shown): standard Python logging level, with text or JSON output.
# RECALL_LOG_LEVEL=INFO
# RECALL_LOG_FORMAT=text

# Optional overrides (defaults shown):
# The serving/migration credential split (docs/MIGRATIONS.md): RECALL_SERVING_DSN is the
# unprivileged credential used by indexing, search, forget and MCP; RECALL_MIGRATION_DSN is
# the schema owner and belongs only in the migration job. Keep them distinct outside a
# disposable local database.
# RECALL_SERVING_DSN=postgresql://recall_server:...@localhost:5432/recall
# RECALL_MIGRATION_DSN=postgresql://recall_migrator:...@localhost:5432/recall
# RECALL_DSN=postgresql://recall:recall@localhost:5432/recall   # deprecated serving fallback
# RECALL_EMBEDDER=fastembed          # or "hashing" for the fully-offline embedder
# RECALL_EMBEDDER=gemini-embedding-2 # OpenRouter google/gemini-embedding-2
# RECALL_EMBEDDER=openrouter:<provider/model>  # any other OpenRouter embedding model
# RECALL_EMBEDDER=openai:<model>     # OpenRouter with OPENROUTER_API_KEY; api.openai.com with
#                                    # OPENAI_API_KEY when that is the only one of the two set
# RECALL_EMBED_DIMENSIONS=1536       # optional for OpenAI-compatible embedders
# RECALL_EMBEDDER=st-prompted:<hf-id>  # a local model with its published query/document prompts,
#                                    # pinned in recall/embedding_prompts.py; its own name and
#                                    # fingerprint, never the same identity as st:<hf-id>
# RECALL_EMBEDDER=sfr-code           # Salesforce/SFR-Embedding-Code-2B_R, research/Gemma terms
# RECALL_ACCEPT_RESEARCH_MODEL_LICENSE=1
# RECALL_ACCEPT_REMOTE_MODEL_CODE=1  # required only for models that need trust_remote_code
# RECALL_SOURCE_POLICY_FILE=/etc/recall/source-policy.json
# RECALL_PRINCIPAL=cli
# RECALL_CLEARANCE=internal
# RECALL_EGRESS_ALLOWED=0             # 1/true/yes/on or 0/false/no/off; malformed values are refused
# RECALL_INDEX_ROOT=/srv/recall/corpus  # corpus-only root for the MCP recall_index tool
# RECALL_INDEX_BATCH_CHUNKS=64           # chunks per embedding batch; lower this if the local
#                                        # embedder runs out of memory
# RECALL_CALIBRATION=./calibration.json  # never read by search, which resolves calibration from
#                                        # Postgres. It is the default file for `recall doctor`,
#                                        # `recall lint --semantic` and the enterprise readiness
#                                        # check. A legacy file is kept by importing it with
#                                        # `calibration import FILE`, which takes its own path.

# Content-addressed embedding cache, ON by default, under the platform cache directory
# (%LOCALAPPDATA%\recall\ or $XDG_CACHE_HOME/recall/, else ~/.cache/recall/). Every indexing entry
# point consults it before embedding: `recall index`, `generation build`, the MCP write path, the
# setup wizard and seeding. Semantic lint also looks up matching passage vectors in the existing
# cache without storing misses. An entry is keyed on the sha256 of the chunk text together with the
# COMPLETE embedder identity (profile fingerprint, dimension) and the encoder purpose, so it is
# correct across tenants, generations, corpora and machines by construction, and a re-index pays
# only for text that actually changed. Deleting the file costs one re-embed and nothing else.
# Set to a path to move it, or to 0/off/no/false/none (or empty) to switch it off.
# RECALL_EMBED_CACHE=0
# Ceiling on the cache's vector bytes; least recently used entries are evicted past it. 0 is
# unbounded. A vector costs 4 bytes per dimension, so 1024 dimensions is 4 KB per chunk.
# RECALL_EMBED_CACHE_MAX_MB=512

# Appends one record per search decision (answered, abstained, or refused) to the tenant's
# audit table, best-effort. Off unless enabled; a malformed value warns once and stays off
# rather than refusing searches. See docs/DECISION_LEDGER.md.
# RECALL_DECISION_LEDGER=0

# Exact PostgreSQL tenant names for redacted, unreviewed answerability capture.
# Configure retention before enabling. See docs/DECISION_LEDGER.md.
# RECALL_QUERY_REVIEW_TENANTS=

# --- Retrieval reasoning (see docs/REASONING_API.md) ---
# Bounded retrieval expansion through a cheap OpenAI-compatible model. Off unless the flag below
# is an explicit boolean; a value outside the boolean vocabulary refuses rather than guessing.
# Use a low-cost expansion model only: the model plans extra retrieval queries, it never answers.
# RECALL_REASONING_EXPANSION=0
# RECALL_REASONING_EXPANSION_MODEL=openai/gpt-5-nano   # required when expansion is enabled
# RECALL_REASONING_EXPANSION_API_KEY=                  # required when expansion is enabled
# RECALL_REASONING_EXPANSION_BASE_URL=https://openrouter.ai/api/v1
# RECALL_REASONING_EXPANSION_TIMEOUT=30                 # seconds; empty means the default
# The bare RECALL_REASONING_API_KEY, _BASE_URL and _TIMEOUT remain readable as legacy
# fallbacks; the infixed spellings above win when both are set, and are the names the
# resolver quotes when it refuses.
# RECALL_REASONING_EXPANSION_COST_PER_1K_TOKENS=       # optional, for cost accounting metadata
# RECALL_REASONING_EXPANSION_EFFORT=minimal            # none | minimal | low | medium | high
# RECALL_REASONING_EXPANSION_REVISION=unpinned
# RECALL_REASONING_EXPANSION_MAX_CALLS_PER_MIN=30      # ceiling on PAID expansion calls, per
#                                                      # PROCESS, as for the answer ceiling below:
#                                                      # no 60 second span admits more; `off`
#                                                      # removes it and 0 is refused. A refused
#                                                      # call keeps the initial retrieval and
#                                                      # names ExpansionRateLimited. The server
#                                                      # `recall setup` registers does not read
#                                                      # .env: set it in that server's environment.
#
# Optional answerability judge for `recall_search`, `recall_evidence` and `recall search`. Off
# unless RECALL_ANSWERABILITY_JUDGE=1. A `recall_search` response has citable evidence only while
# RECALL_SEARCH_EVIDENCE is on; with it off, search is not judged and query_support stays
# not_checked. With the judge on, each search with citable evidence SENDS THE QUERY
# AND THE FULL TEXT AND SOURCE OF EVERY CITED PASSAGE TO OPENROUTER, a third party (see
# docs/SECURITY_MODEL.md), in up to three paid calls when replies fail to parse. With a source policy
# (RECALL_SOURCE_POLICY_FILE), nothing is sent for a caller not allowed egress, in either mode: the
# egress_allowed claim over MCP, RECALL_EGRESS_ALLOWED=1 for the CLI commands and
# RecallAgentMemory. query_support is then not_checked and the calibrated threshold decides alone. A
# stdio caller never carries that claim, so a stdio server with the judge on and a source policy logs
# one startup warning that the judge never runs there. A library caller that does not pass the
# configured policy to the search is never judged either. The model is
# deepseek/deepseek-v4-pro-0813 (about USD 0.0023 and 1.4 s median per query as measured on
# 2026-11-28; source: recall-lab research/preregistrations/2026-11-27-as0-luna-deepseek-judges.md,
# result commit 2787ac36, rows in research/results/as0-ld/).
# query_support reports its verdict: stated or not_stated, or failed or unparsed when
# it gave none. In the default mode it annotates only: verdicts, abstention and citable evidence
# are unchanged (RECALL_ANSWERABILITY_JUDGE_MODE below changes that). A
# search waits at most 60 s for a verdict over all attempts, then reports failed; a call still
# running then finishes in the background, holding one of the 4 slots judge calls may use at once
# per process, and a search that finds all 4 busy reports failed. Needs OPENROUTER_API_KEY; the
# server refuses to start when the judge is on without it. The server `recall setup` registers
# does not read .env. Setup forwards OPENROUTER_API_KEY. Set the two judge variables in that
# server's environment.
# The CLI can use the judge in `recall search` and, in gate mode, `recall provenance apply`,
# `recall reasoning query`, `trace` and `audit`, and `recall calibration served-gap`, which can judge
# each labelled query and refuses to run with a source policy. `RecallAgentMemory` reads the judge
# settings from its own environment. With a source policy, it and the other commands need
# RECALL_EGRESS_ALLOWED=1 in their respective environments.
# RECALL_ANSWERABILITY_JUDGE=0
# RECALL_ANSWERABILITY_JUDGE_MAX_CALLS_PER_MIN=30      # ceiling on PAID judge calls, per PROCESS,
#                                                      # in any 60 second span; over it a search
#                                                      # reports failed. `off` removes it, never 0.
# RECALL_ANSWERABILITY_JUDGE_MODE=annotate             # or gate; gate needs the judge on, and a
#                                                      # server or CLI refuses it otherwise.
# RECALL_ANSWERABILITY_SHADOW_FILE=                     # optional private SQLite spool on Linux.
# Captures the exact final question and citable text of calibrated, single-code-tenant MCP text
# responses for an opt-in pilot. Set it only on a consenting session's server. It uses caller egress
# policy and is disabled in gate mode. See Answerability shadow spool above for initialization
# and retention. Capture itself does not run either judge.
# In gate mode, every trusted retrieval with an ok or low_confidence top hit SENDS THOSE TOP HITS
# to the judge. A not_stated verdict turns each judged ok hit into not_stated, and a result left
# with no ok hit abstains with the judge's reason. A stated verdict only annotates query_support:
# it never promotes a low_confidence hit. Failed and unparsed verdicts leave retrieval verdicts as
# they were. The removed admit mode is rejected.
# Gate behavior was measured 2026-12-01 on one code tenant (recall-lab
# research/preregistrations/2026-12-01-veto-loss-blind-audit.md): of 86 in-codebase unanswerable
# queries the stock gate answered, the judge said not stated on 79; of 105 gold queries answered
# with a gold hit it said not stated on 13, all 13 unstated on blind audit.
# `admit` is rejected. A stated verdict annotates query_support and cannot promote a low_confidence
# hit.
#
# Optional answer provider for `recall_reasoning_query`. Disabled unless
# RECALL_REASONING_ANSWER_ENABLED=1; with it unset the tool abstains with
# refusal_reason="no_answer_provider", which is the shipped default. Provider failures are
# sanitized and never promote evidence, and `recall_reasoning_audit` never uses a provider.
# With a source policy (RECALL_SOURCE_POLICY_FILE), the answer, expansion and proof models are called
# for a caller not allowed egress only at a localhost or loopback base URL, and never under an Ollama
# cloud name (tag `cloud`, or a tag ending in `-cloud`); otherwise the answer and the proof report
# egress_not_allowed (see docs/SECURITY_MODEL.md).
# RECALL_REASONING_ANSWER_ENABLED=0
# RECALL_REASONING_ANSWER_PROVIDER=ollama              # ollama | openrouter | openai; ollama is the default
# RECALL_REASONING_ANSWER_MODEL=                       # REQUIRED when enabled; no default
# RECALL_REASONING_ANSWER_BASE_URL=                    # empty picks the backend's own default
# RECALL_REASONING_ANSWER_TIMEOUT=60                   # seconds; empty means the default
# RECALL_REASONING_ANSWER_MAX_TOKENS=512
# RECALL_REASONING_ANSWER_CONTEXT_TOKENS=4096         # Ollama only (num_ctx, prompt plus output);
#                                                      # 512 to 32768 and above MAX_TOKENS
# RECALL_REASONING_ANSWER_REVISION=unpinned
# RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN=30         # ceiling on PAID answer calls, per PROCESS
#                                                      # (not per tenant: it guards one API key's
#                                                      # spend, which is a property of the
#                                                      # deployment). The word `off` removes it;
#                                                      # 0 is refused, because `0` reads as both
#                                                      # "no limit" and "nothing allowed". Applies
#                                                      # to both backends and to the CLI, and is
#                                                      # the only bound on the number of paid
#                                                      # answer and proof calls (expansion has
#                                                      # its own, above): the MCP scope budget is
#                                                      # tenant keyed and stdio has no limiter.
#                                                      # Exceeding it degrades to an abstention
#                                                      # carrying a sanitized provider failure.
#
# Experimental evidence proof mode for `recall_reasoning_query` (mode="evidence_proof"), off
# unless explicitly enabled. OpenRouter only; it returns a proof receipt, never an answer.
# RECALL_REASONING_PROOF_ENABLED=0
# RECALL_REASONING_PROOF_PROVIDER=openrouter
# RECALL_REASONING_PROOF_MODEL=                        # REQUIRED when enabled; no default
# RECALL_REASONING_PROOF_REVISION=                     # REQUIRED when enabled; `unpinned` is refused
# RECALL_REASONING_PROOF_API_KEY=                      # empty falls back to OPENROUTER_API_KEY
# RECALL_REASONING_PROOF_BASE_URL=https://openrouter.ai/api/v1
# RECALL_REASONING_PROOF_TIMEOUT=60
# RECALL_REASONING_PROOF_MAX_TOKENS=1024
# RECALL_REASONING_PROOF_CONTEXT_TOKENS=4096
# RECALL_REASONING_PROOF_REASONING_EFFORT=none
# RECALL_REASONING_PROOF_COST_PER_1K_TOKENS=           # optional; per THOUSAND tokens
#
# ollama: Ollama's native /api/chat endpoint, default base URL http://127.0.0.1:11434/v1.
# RECALL_REASONING_ANSWER_THINKING=0                   # explicit boolean; the model's think
#                                                      # switch. Ollama only: ignored by openrouter
#                                                      # and openai.
#
# openrouter and openai: OpenAI-compatible `/chat/completions` endpoints. OpenRouter defaults to
# https://openrouter.ai/api/v1 and requires `RECALL_REASONING_ANSWER_API_KEY` or
# `OPENROUTER_API_KEY`. The stdlib client sends bearer authentication and a JSON response format.
# RECALL_REASONING_ANSWER_API_KEY=                     # REQUIRED for openrouter or openai. The bare
#                                                      # RECALL_REASONING_API_KEY is a LEGACY
#                                                      # fallback for hand-written or pre-0.11
#                                                      # files. `recall setup` does NOT write it
#                                                      # (it writes the _EXPANSION_ spellings),
#                                                      # so a wizard-configured install must set
#                                                      # this variable explicitly.
# RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS=          # optional; unset records a NULL cost
#                                                      # rather than claiming the call was free.
#                                                      # USD per THOUSAND tokens. Divide a
#                                                      # per-MILLION quote by 1000 first.
#                                                      # Units cannot be inferred from a number;
#                                                      # pasting it unchanged overstates cost 1000x.
#                                                      # REFUSED under PROVIDER=ollama, where
#                                                      # inference is local and cost is 0.0.
# RECALL_REASONING_ANSWER_PROFILE=dated                # dated (default) | plain | dated-premise.
#                                                      # dated-premise is opt-in: a question that
#                                                      # assumes a state the evidence shows has
#                                                      # changed gets outcome `corrected` with a
#                                                      # cited `premise_correction` (docs/REASONING_API.md).
#
# For PROVIDER=openai the bare legacy RECALL_REASONING_BASE_URL and RECALL_REASONING_TIMEOUT are
# accepted as fallbacks alongside the legacy key, as a matched TRIO. Taking only the legacy key
# meant a pre-0.11 config naming a private gateway kept its credential and silently acquired the
# OpenRouter default, sending both the key and the retrieved evidence to a third party.
#
# A non-loopback RECALL_REASONING_ANSWER_BASE_URL must use https under PROVIDER=openai: this is
# the first backend to attach an Authorization header to that URL, so plaintext http would put
# the key on the wire. Loopback (localhost / 127.0.0.1 / ::1) may still use http, which is how a
# local OpenAI-compatible gateway is reached.
# The same rule holds for openrouter, the proof provider, query expansion, the compiled graph, the
# supersession arbiter and the openai extraction engine. A server on the local network or Tailscale
# that needs no key may use http when its key is set to `unused-local-key`.
# ollama has no key: http is for this machine, the local network and Tailscale, https for the rest.
# None of these sends a plain http request through HTTP_PROXY; https still uses HTTPS_PROXY, except
# for a server on this machine.

# --- Which tools the MCP server serves ---
# Unset serves the tools in `ALL_TOOL_NAMES` in `recall_mcp/tool_surface.py` that are available
# for this server's backend and configuration. `recall_decide_supersession` is available only on Lite. Under any preset, `recall_sql_plan` and
# `recall_repair_checks` also need RECALL_SQLITE_SNAPSHOT_ROOT and RECALL_MCP_REPAIR_CHECKS;
# `recall_sum_receipt_items` needs RECALL_MCP_RECEIPT_SUM, and `recall_task_decisions` needs
# RECALL_TASK_DECISIONS. The
# assistant tools need RECALL_ASSISTANT_MEMOS, and a lite store never serves recall_calibration_publish. Every tool definition is re-sent on every turn whether or not it is
# ever called: measured 2026-08-27 on claude-haiku-4.5, when the server had 18 tools, about
# 153 input tokens per tool per turn, so all 18 cost 5,727 input tokens against 3,731 for the
# `search` preset. A read-only client pays for the indexing and calibration tools regardless,
# because scopes gate EXECUTION and not LISTING.
# Presets: `all`; `search` (recall_search, recall_evidence); `read` (those plus recall_related,
# recall_current_state, recall_stats); `caller-model` (recall_sql_plan, recall_repair_checks,
# recall_sum_receipt_items).
# Explicit tool names compose with presets, separated by commas or spaces. A name that is neither
# a tool nor a preset REFUSES to start, rather than serving a smaller surface silently, and so does
# a surface that keeps no tool once the tools this server does not serve are removed.
# This narrows what is OFFERED and is not an authorisation boundary: scopes are that.
# RECALL_MCP_TOOLS=search

# --- MCP transport & authentication (see docs/AUTH.md) ---
# Default is stdio: a private pipe to one client, which needs no authentication.
# The HTTP transports open a socket and REFUSE TO START without either a token file or an OIDC
# issuer. Setting both refuses too, UNLESS RECALL_AUTH_MODE declares which one is active — that
# is the supported way to stage a cutover (see the bottom of this block).
# Which of the two is permitted depends on RECALL_ENV (documented above): `production` refuses
# the static token file, leaving OIDC as the only option there.
# RECALL_TRANSPORT=stdio                     # or streamable-http / sse
# RECALL_MCP_STATELESS=1                      # streamable-http only; defaults to 1 for HTTP
#                                             # transports, set 0 when session state is required
# RECALL_AUTH_TOKENS_FILE=/etc/recall/tokens.json   # chmod 600; there is deliberately NO
#                                            # env var that accepts a raw token
# RECALL_AUTH_ISSUER_URL=https://recall.example.com   # optional with OIDC: defaults to the issuer
# RECALL_AUTH_RESOURCE_URL=https://recall.example.com
# RECALL_TENANT=default                      # stdio only; on HTTP the token carries the tenant
# RECALL_POOL_SIZE=8                          # process-wide serving pool size
# RECALL_CONNECTION_BUDGET=8                 # hard ceiling; pool size cannot exceed it
# RECALL_STATEMENT_TIMEOUT_MS=15000           # limit on each database statement of the server's
#                                             # stores, and of the fact ledger, evidence cards and
#                                             # observations it opens for them; erasing a forgotten
#                                             # memo's fact values keeps its own, the
#                                             # `REBUILD_STATEMENT_TIMEOUT_MS` in
#                                             # `recall/fact_current.py`
# RECALL_MAX_TENANTS=1000                     # maximum configured authenticated tenants
# RECALL_READINESS_TENANT_PROBES=3            # representative tenant stores checked by readiness,
#                                             # not every configured tenant; max 10

# --- Bounded specialist federation, off by default ---
# The route planner supplies the selected tenant legs. Federation never discovers tenants from a
# request and never compares cosine values across profiles.
# RECALL_FEDERATION_MODE=off                  # off | shadow | active
# RECALL_FEDERATION_MAX_LEGS=2                # hard fanout bound
# RECALL_FEDERATION_MAX_CONCURRENCY=2         # worker bound, never above MAX_LEGS
# RECALL_FEDERATION_CANDIDATE_K=20            # MCP routes use primary_limit and rescue_limit
# RECALL_FEDERATION_RESULT_K=5                # maximum merged candidates
# RECALL_FEDERATION_PRIMARY_PREFIX=3          # protected primary result prefix
# RECALL_FEDERATION_RESCUE_SLOTS=1            # maximum secondary tail candidates
# RECALL_FEDERATION_RRF_K=60                  # rank damping constant, not a cosine weight
# RECALL_FEDERATION_INVALID_LEG=omit          # omit | fail_closed
# A green `/readyz` response proves only that shared dependencies and this bounded tenant sample
# passed. It is not exhaustive provisioning validation. Validate every configured tenant separately
# when a deployment or provisioning change requires that guarantee.
# Durable idempotency receipts remain replayable for 48 hours. Deploy retry/reconciliation
# automation within that window, and prune expired rows with the scheduled SQL in docs/API.md.
# RECALL_TABLE=chunks                        # stdio only, and only on the LEGACY store. The
#                                            # chunk table this server opens. `recall
#                                            # quickstart` writes to `quickstart_chunks`, so a
#                                            # server left on the default answers that corpus
#                                            # with zero hits and NO error. Refused outright
#                                            # under RECALL_ENV=production or authenticated
#                                            # routing, where the store is welded to
#                                            # `recall_chunks_v1` and could not honour it.

# Option 2, and the production one: identity from an OIDC provider, so revocation, rotation and
# expiry belong to the IdP. The tenant list is MANDATORY — absent is not "every tenant", and the
# IdP knows nothing about this deployment's topology.
# RECALL_OIDC_ISSUER=https://idp.example.com   # HTTPS host and optional path
# RECALL_OIDC_AUDIENCE=recall-prod             # the audience this server accepts
# RECALL_OIDC_TENANTS=acme,globex              # the tenants this deployment serves
# RECALL_OIDC_ALGORITHMS=RS256,ES256           # optional; defaults to the asymmetric set.
#                                            # HS*/none are refused: with a published key an
#                                            # HMAC algorithm IS the confusion attack
#
# WHO may name a tenant. The list above bounds WHICH tenants exist, not who may reach them, so
# exactly one of the next two is REQUIRED (the server refuses to boot without a decision).
# RECALL_OIDC_SUBJECT_TENANTS=alice@corp:acme,svc-etl:globex   # pin sub -> tenant(s) here
# RECALL_OIDC_TRUST_TENANT_CLAIM=1             # or: the IdP mints `tenant` from an AUTHORITATIVE
#                                            # subject-to-org mapping, never a user-editable
#                                            # attribute. Setting both refuses to boot.
#
# Staged cutover from the token file: set both mechanisms, then declare which is active.
# RECALL_AUTH_MODE=static                    # step 1: nothing changes. Then flip to `oidc`,
#                                            # then remove RECALL_AUTH_TOKENS_FILE.

# --- Abuse bounds (see SECURITY_MODEL.md) ---
# Per-request caps bound ONE call; the budgets below bound the aggregate, per TENANT, so a
# client staying under the per-request cap cannot simply issue it in a loop.
# RECALL_INDEX_MAX_FILES=2000        # per request: candidate file count
# RECALL_INDEX_MAX_BYTES=20000000    # per request: candidate bytes (~20 MB)
# RECALL_RATE_READ_PER_MIN=120       # per tenant: recall_search / recall_evidence / recall_stats calls
# RECALL_RATE_WRITE_PER_MIN=20       # per tenant: recall_index / recall_ingest / recall_calibration_run calls
# RECALL_RATE_FORGET_PER_MIN=10      # per tenant: recall_forget calls
# RECALL_RATE_ADMIN_PER_MIN=10       # per tenant: recall_calibration_publish calls
# RECALL_INDEX_BYTES_PER_HOUR=209715200  # per tenant: aggregate indexed bytes (200 MiB).
#                                    # Keep this >= RECALL_INDEX_MAX_BYTES, or requests between
#                                    # the two sizes can never succeed.
# Each of the five call budgets takes a number or the literal `off`. A malformed value, a
# non-finite one, or one too small to yield a non-zero rate falls back to its default rather than
# being read as "unlimited" — only `off` disables a limit.
# RECALL_RATE_AUTH_FAILURES_PER_MIN=60   # PROCESS-GLOBAL (not per tenant): the pre-auth failure
#                                    # throttle that caps a forgery storm's JWKS/RSA work on the
#                                    # OIDC path. `off` disables it. A sustained storm above this
#                                    # rate refuses valid OIDC tokens too (see docs/AUTH.md); the
#                                    # static token path is never gated by it.
# Read once at startup: changing a budget takes effect on restart.

# --- Fleet rate limiting ---
# Use Redis or Valkey for authenticated ECS deployments. The URL must include TLS and authentication
# in production. Redis outages fail closed for mutations and allow only the bounded read fallback.
# RECALL_RATE_LIMIT_BACKEND=redis       # local | redis | off; production requires redis
# RECALL_REDIS_URL=rediss://user:token@host:6379/0
# RECALL_REDIS_TIMEOUT_SECONDS=0.25
# RECALL_REDIS_MAX_CONNECTIONS=32
# RECALL_RATE_LIMIT_KEY_PREFIX=recall:rate
# RECALL_DEPLOYMENT=production
# RECALL_RATE_READ_FALLBACK_BUDGET=3

# --- AWS runtime secret mapping ---
# RECALL_AWS_REGION is the canonical AWS region setting. AWS_REGION is accepted only as a legacy
# fallback for library callers.
# RECALL_AWS_SECRET_MAPPING is a JSON object of approved environment destinations to Secrets
# Manager secret names. The allowlist includes RECALL_SERVING_DSN, RECALL_MIGRATION_DSN, RECALL_FACT_WRITE_DSN,
# RECALL_REDIS_URL,
# VOYAGE_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY, and the two reasoning provider keys. It
# cannot override RECALL_ENV, RECALL_TRUST_MODE, or authentication and OIDC settings.
# Secret values are loaded once during bootstrap and are never written to logs, receipts, task
# definitions, or Terraform configuration.
# RECALL_AWS_SECRET_MAPPING={"RECALL_SERVING_DSN":"recall/production/database","RECALL_REDIS_URL":"recall/production/redis","OPENROUTER_API_KEY":"recall/production/providers"}

# The generated runtime configuration reference is docs/ENVIRONMENT_GENERATED.md. Regenerate it
# with `python scripts/generate_env_docs.py` after changing the schema.

# --- Optional presentation localization ---
# Disabled unless explicitly enabled. `recall_search` and `recall_evidence` accept an optional
# locale argument and then add a `localized` object. The original fields, provenance, evidence
# items, system prompt, and user message remain canonical and unchanged.
# RECALL_TRANSLATION_ENABLED=0
# RECALL_TRANSLATION_ENDPOINT=https://api.translate.zvo.cn/translate.json
# RECALL_TRANSLATION_TIMEOUT_SECONDS=5
# RECALL_TRANSLATION_MAX_BATCH=32
# RECALL_TRANSLATION_MAX_TEXT_CHARS=20000
# RECALL_TRANSLATION_MAX_RESPONSE_BYTES=2000000
# RECALL_TRANSLATION_ALLOW_HTTP=0       # only needed for an explicitly permitted HTTP endpoint
#
# The integration calls the upstream text JSON endpoint only. It does not load the browser
# translator, remote scripts, or runtime-evaluated code. Provider failures fall back to canonical
# values and are reported as a fixed warning without exposing provider errors or corpus text.
# Enabling it sends selected retrieved passage text to the configured endpoint. Use a self-hosted
# endpoint when corpus confidentiality requires it, and treat localized values as display data,
# not as a replacement for the canonical evidence prompt.

# --- Schema DDL ---
# RECALL_SCHEMA_LOCK_TIMEOUT_MS=5000  # how long `recall schema apply` (recall.schema.
#                                     # apply_migrations, also run by the setup, quickstart and
#                                     # headless wizards and the ensure_schema and migrate_schema
#                                     # store wrappers) and `recall schema compact` may WAIT FOR A
#                                     # LOCK before giving up. The enterprise control plane's
#                                     # migrations (`recall-enterprise migrate`) do not read it.
#                                     # NOT a bound on the work (an HNSW build is deliberately
#                                     # unbounded), only on queueing behind another transaction.
#                                     # `0` waits forever. A timeout is not retried: the command
#                                     # fails, and the operator re-runs it once the lock holder
#                                     # is gone. A fast failure is diagnosable where a stall is not.
# Immutable process profiles. Registered identifiers live in recall/embedding_registry.py and
# nowhere else. They come in two kinds, and the kind decides which variables below apply.
#
# LOCAL profiles, from a provisioned artifact tree (set RECALL_EMBEDDER=fastembed):
#   bge-small-symmetric-v1, bge-small-asymmetric-v1, bge-small-context-document-v1,
#   bge-small-context-section-v1, bge-small-context-neighbor-v1,
#   bge-large-symmetric-v1, bge-large-asymmetric-v1, bge-large-context-section-v1,
# and qwen3-embedding-0.6b-384-v1, which is registered and REJECTED on CPU serving latency
# (docs/ENTERPRISE_RETRIEVAL.md records the measurement). Selecting it logs a warning.
# RECALL_MODEL_SHA256 is the SHA256 of the whole provisioned artifact tree. It is verified before
# anything loads, and a mismatch or a missing tree refuses startup. The BGE profiles read their
# tree from RECALL_MODEL_CACHE, the Qwen profile from RECALL_QWEN_MODEL_PATH.
#
# HOSTED profiles, served by a provider's API. They require an API key rather than a local
# artifact tree or digest. Environment adapters ignore RECALL_MODEL_CACHE and RECALL_MODEL_SHA256
# for hosted profiles. Direct RegisteredProfile.build calls refuse explicit artifact arguments.
#   voyage-code-3-v1, voyage-3-v1                      RECALL_EMBEDDER=voyage,     VOYAGE_API_KEY
#   voyage-4-retrieval-v1, voyage-4-large-retrieval-v1, voyage-code-3-retrieval-v1
#     The same RECALL_EMBEDDER=voyage selection, with Voyage's input_type sent ("query" for
#     queries, "document" for passages), which Voyage recommends for retrieval. Use these for a
#     NEW corpus or a model comparison. They are not interchangeable with the untyped ids above:
#     a corpus built under one is served under that same id. A `voyage:<model>` spelling with no
#     RECALL_EMBED_PROFILE stays untyped.
#   voyage-multimodal-3.5-v1                            RECALL_EMBEDDER=voyage-multimodal, VOYAGE_API_KEY
#   voyage-multimodal-3.5-v2                            fixed tenant profile for fitted image inputs
#     Some releases already fitted images under v1. A v1 generation must be rebuilt for v2.
#   openai-text-embedding-3-small-v1                   RECALL_EMBEDDER=openai      OPENROUTER_API_KEY
#   openai-text-embedding-3-large-v1                     or =openrouter
#   gemini-embedding-001-v1
#
# ⚠️ A hosted profile is SERVABLE but not ATTESTABLE, and the difference is deliberate. The
# provider can replace the weights behind a stable model name, so nothing this process can reach
# proves which weights wrote the vectors it searches. check_enterprise_readiness() therefore
# REFUSES a hosted profile unless the operator passes allow_legacy_profile=True, which is the
# same explicit escape a legacy unpinned profile uses. Retrieval and calibration work normally;
# what you do not get is an attestation. The declared vector width IS checked, at construction,
# against what the endpoint actually returns, so a provider changing the width behind a model
# name fails startup instead of quietly filling a store built at the other width.
# Re-check the declared widths at any time with:
#   python scripts/measure_hosted_embedding_widths.py
RECALL_EMBED_PROFILE=
RECALL_MODEL_CACHE=
RECALL_MODEL_SHA256=
RECALL_QWEN_MODEL_PATH=

# Multimodal retrieval is disabled by default and owns a separate physical tenant. Enabling it
# requires a deployment controlled object root and the registered profile below. Original media
# is addressed by s3:// or file:// references and is never written into vector metadata.
RECALL_MULTIMODAL_ENABLED=0
RECALL_MULTIMODAL_TENANT=re-call-multimodal
RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v2
RECALL_MULTIMODAL_OBJECT_ROOT=

# Optional vision ordering for trusted image hits in MCP search. Set RECALL_VISION_RERANK to
# an OpenRouter model. Candidate originals must match their indexed bytes and lie under a local
# file:// RECALL_MULTIMODAL_OBJECT_ROOT. At least two authorized originals among the first 20
# results are required. OpenRouter receives the query text and those images, fitted to 768 px.
# Enable this only for users who opt in. If the request has an access context, it must allow egress.
# With RECALL_SOURCE_POLICY_FILE set, a request without a context or without the policy keeps its order.
# A failed or invalid call leaves the order intact. OPENROUTER_API_KEY and the local root are
# required at startup. Use one call ceiling across servers in the same process. If four
# searches are already using vision ordering in that process, further searches keep their order.
# The process metric recall_vision_rerank_events_total counts attempted orders (calls), rate
# limits (failed_rate_limited), transport errors (failed_transport), invalid rankings
# (failed_validation), and applied rankings (reordered).
# The earlier build ran before the result cutoff. Measured on 2026-12-06 over 587 image questions,
# it moved Recall@10 from 0.7734 to 0.8041 and Recall@1 from 0.4259 to 0.5520, with 4.7 s median
# and 18.5 s p95 latency, about USD 0.0009 per search. Three orders cost three times as much and
# were no more stable or accurate. The measurement covered that build's placement
# (recall-lab research/preregistrations/2026-12-06-m5f-vision-rerank-build.md, result 21e584c9).
# RECALL_VISION_RERANK=
# RECALL_VISION_RERANK_ORDERS=1                 # or 3: three seeded shuffles merged by rank,
#                                               # three paid calls per search
# RECALL_VISION_RERANK_MAX_CALLS_PER_MIN=60     # ceiling on paid calls per process in any 60 s;
#                                               # over it the search keeps its order. `off` removes it.

# `RECALL_EMBED_PROFILE` is consumed consistently by the CLI, MCP service, setup, calibration,
# and generation builders. Selecting a section profile changes the passage sent to the embedder
# while leaving stored evidence text unchanged. The 384-dimensional BGE-small profile is useful on
# a 384-dimensional schema; a 1024-dimensional schema must use
# `bge-large-context-section-v1`. Either profile requires a new generation, reindexing the corpus,
# and independent profile-specific calibration. No database schema migration is required when the
# selected profile matches the installed vector dimension; profile and heading metadata are stored
# in JSONB.

# Fixed service cost profile. Run separate processes for fast, quality, and code traffic; a client
# cannot select the expensive path per request. Leaving this unset keeps the pre-profile
# behaviour, in which the legacy RECALL_RERANK switch still decides reranking. Setting BOTH to
# values that contradict each other refuses STARTUP, not the first search.
#
# unset   = 20 candidates/leg, RECALL_RERANK decides reranking, k not clamped,
#           NO budget (nothing is ever shed on time, budget_exceeded is always false),
#           4 concurrent + 16 queued.  <-- this is what the line below selects as shipped
# fast    = 20 candidates/leg, no reranker,       returns 5,   250 ms budget, 8 concurrent + 32 queued
# quality = 20 candidates/leg, pinned reranker,   returns 5,  1500 ms budget, 2 concurrent +  8 queued
# code    = 20 candidates/leg, CoREB code rerank, returns 5, 10000 ms budget, 1 concurrent  +  2 queued
#
# Set RECALL_REPAIR_RULES=shadow and RECALL_REPAIR_RULES_TENANT to one tenant to observe
# repair rules before evidence packing. The default RECALL_REPAIR_RULES=off disables it.
#
# Search evidence (RECALL_SEARCH_EVIDENCE, default on). recall_search carries `evidence`: the
# decision, reason code and the chunk ids of its own hits an answer may cite, built by the same
# rule as recall_evidence, plus the optional `historical` candidates. off, 0, false or no
# (any case) sets both to null and drops their citation advice; any other value leaves them on.
#
# Upcoming memories (RECALL_UPCOMING_EVIDENCE, default on). When on, recall_search lists its
# relevant, certified hits whose period has not started in `upcoming.candidates` (docs/API.md says
# which are left out), and its advice says to use one only for a date inside that period.
# recall_search lists none when the RECALL_UNKNOWN_TERM_GATE check reports a term of the question
# absent from the memory. With RECALL_UPCOMING_EVIDENCE=off, a model that follows `evidence.citable`
# can answer "unknown" about a stored plan. Needs RECALL_SEARCH_EVIDENCE on. Accepts 1/true/yes/on
# and 0/false/no/off; empty means on, and any other value refuses startup.
#
# Paged evidence depth (RECALL_PAGED_EVIDENCE, default off). When on, recall_evidence called
# WITHOUT k returns the profile's paged depth (20 on fast, quality, code and legacy) if at least
# three of the top five results come from PDF or PPTX documents, and the standard five otherwise.
# An explicit k is never widened, and hosted-quality does not opt in. See
# docs/ENTERPRISE_RETRIEVAL.md.
#
# Query-aware evidence packing (RECALL_QUERY_AWARE_EVIDENCE, default off; blank means off, any
# value other than on or off refuses startup). When on, recall_evidence packs its evidence by
# token budget instead of taking the ranked prefix. It needs recall-rag[evidence-packing] and
# loads the o200k_base tokenizer at startup; see "Query-aware evidence packing" in
# docs/PRODUCTION.md for the budgets and for TIKTOKEN_CACHE_DIR.
#
# The budget is enforced at the door: a request that cannot START within it is shed before the
# query is embedded. A request that queued and then ran fast is NOT reported over budget; the
# verdict is computed on the work the request itself did, because the budget is already spent as
# the admission timeout and charging it twice would label a fast retrieval slow.
#
# Each profile carries its OWN concurrency budget. The two overrides below are COMMENTED OUT
# rather than present-and-blank, deliberately: a blank value is read as unset by this release but
# as a malformed integer by earlier ones, so leaving them present would make a rollback fail.
RECALL_RETRIEVAL_PROFILE=
# shadow records the deterministic query class and route without changing retrieval;
# active opts into the preregistered fast or quality route after promotion gates pass.
RECALL_ROUTING_MODE=shadow
# Optional version one request aware route plan configuration. Keep this unset for the legacy
# single tenant behavior. The value is one JSON object with `version` (1), `routes` (1 to 64 route
# objects) and an optional `default_route` (a route id). A route takes `id`, `primary_tenant` and
# `allowed_tenants` (required; the primary must be in the allowed set), an optional
# `rescue_tenant` (in the allowed set and not the primary), `primary_limit` (1 to 50, default 5),
# `rescue_limit` (with a rescue tenant 1 to 50, default 2; without one, omit it or give 0),
# `latency_budget_ms` (1 to 60000, default 1000), and the matching lists `scopes`, `modalities`
# (each one of text, image, multimodal, unknown), `source_prefixes` and `query_any`. Route ids
# and tenants are identifiers: a letter or digit, then up to 127 letters, digits or `_.:-`. Each
# list, when present, is non-empty. Route ids are unique, and single-tenant-compat-v1 and
# data-gated-tenant-v1 are reserved. Any key not named here, a duplicated key, or any value that
# breaks these rules stops the server at startup with RetrievalPlanConfigurationError. A route
# with none of the four matching lists is never chosen by matching: it is used only as
# `default_route` or when a request names its id. Route selection order is in the docstring of
# RetrievalPlanResolver.resolve in recall/retrieval_plan.py.
RECALL_RETRIEVAL_PLANS_JSON=
# RECALL_SEARCH_CONCURRENCY=
# RECALL_SEARCH_QUEUE=
# Quality profile local artifact settings. The PATH is deployment specific; only the DIGEST is
# enforced, and it must equal the value pinned in recall/rerank.py. The model name and Hub revision recorded next to it
# (cross-encoder/ms-marco-MiniLM-L-6-v2, c5ee24cb...) are provenance, not a runtime check: the
# quality profile loads from a local tree with local_files_only, where the revision is unused.
# The digest is a hash of that whole provisioned TREE, so it identifies one provisioned directory
# rather than the model in general; a differently laid out copy of the same weights hashes
# differently and is refused.
RECALL_RERANK_THREADS=1
RECALL_RERANK_PATH=
RECALL_RERANK_SHA256=
# Hosted text re-ranker, off by default. With RECALL_RETRIEVAL_PROFILE unset or hosted-quality,
# RECALL_RERANK=1 and RECALL_RERANK_MODEL=voyage or voyage:<model> SEND THE QUERY AND THE FULL TEXT
# OF EVERY CANDIDATE TO VOYAGE, a third party (VOYAGE_API_KEY). With a source policy
# (RECALL_SOURCE_POLICY_FILE), only for a caller allowed egress: the egress_allowed claim over MCP,
# RECALL_EGRESS_ALLOWED=1 for RecallAgentMemory, for `recall reasoning query`, `trace` and `audit`,
# and for `recall provenance apply` on a managed or lite store when it needs a fresh search. With a
# source policy, any other search that would use this re-ranker is ordered by the local
# cross-encoder instead and counted in the metric recall_rerank_withheld_total (see
# docs/SECURITY_MODEL.md). `recall search` does not re-rank, so none of this applies to it.
# Code reranking uses the bounded `code` profile. `coreb-code` expands to the pinned
# hq-bench/coreb-code-reranker revision and uses the Qwen yes/no causal-LM scoring path.
# RECALL_RETRIEVAL_PROFILE=code
# RECALL_RERANK_MODEL=coreb-code
# RECALL_RERANK_BATCH_SIZE=4
# RECALL_ACCEPT_REMOTE_MODEL_CODE=1

# Candidate shadow artifacts may differ from the active generation.
RECALL_SHADOW_MODEL_CACHE=
RECALL_SHADOW_MODEL_SHA256=
RECALL_SHADOW_QWEN_MODEL_PATH=

# Enables database backed tenant generation routing and fail closed readiness.
RECALL_ENTERPRISE_CONTROL_PLANE=0
```

## MCP compact evidence

Set `RECALL_TEXTUAL_EVIDENCE_PACKING=voyage` and `RECALL_TEXTUAL_EVIDENCE_TENANT` to the exact
tenant approved for this feature. The default `off` mode preserves the ordinary projection. Install
`recall-rag[mcp,voyage,evidence-packing]`. Startup needs the `o200k_base` data in
`TIKTOKEN_CACHE_DIR` or network access to obtain it. Voyage mode requires `VOYAGE_API_KEY` and
`RECALL_SOURCE_POLICY_FILE`. The stage runs only with `RECALL_FEDERATION_MODE=off`; startup logs a
warning when federation is on or the tenant is not one this server serves, since compact evidence
then never applies.

The optional admission stage sends the query and candidate texts to Voyage only for a fresh,
certified, single-tenant retrieval when the principal allows egress and all candidate sources are
classified public by the active source policy. It runs only when a count or token limit binds.
Set the mode to `original` for the same compact projection without the rerank request.
