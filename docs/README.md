# RE-call documentation

This directory separates the product documentation from the evaluation record. Start with the
operating guides when you are deciding whether to use RE-call. Use the evidence sections when you
want to audit a claim or reproduce a benchmark.

Start with [Lite](LITE.md) for one project's local SQLite file, or `recall setup` for PostgreSQL.
Lite ships in the PyPI wheel from `0.15.0`; earlier wheels do not contain it.
`recall quickstart` is a separate PostgreSQL demo that needs Docker or an existing database.
[INSTALLATION.md](INSTALLATION.md) covers both installation paths. See the [latest release](https://github.com/GiulioDER/RE-call/releases/latest)
for changes and upgrade instructions. For 0.19.2, see the [production upgrade
notes](PRODUCTION.md#upgrade-to-0192).
[WIZARD.md](WIZARD.md) documents the scriptable `recall wizard --headless` PostgreSQL install, and
[FIRST_CALIBRATION.md](FIRST_CALIBRATION.md) is its manual calibration walkthrough.

## Product path

| Document | Use it for |
|---|---|
| [../README.md](../README.md) | Product overview and quickstart. |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Install, integrations, and the PostgreSQL demo. |
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | Architecture, optional modules, and what ships. |
| [FOR_AGENTS.md](FOR_AGENTS.md) | Why agents need persistent, trusted memory and the experience loop for using it safely. |
| [INSTALLATION.md](INSTALLATION.md) | Local SQLite and PostgreSQL installation, the wizard, headless provisioning, and integrations. |
| [LITE.md](LITE.md) | Lite installation, client wiring, automatic refresh, software updates, backups, and troubleshooting. |
| [API.md](API.md) | Supported Python, CLI, and MCP surface. |
| [Reviewed team decisions](TEAM_DECISIONS.md) | Set up a reviewed PostgreSQL project and publish its approved decision inventory. |
| [MEMO_CORRECTIONS.md](MEMO_CORRECTIONS.md) | Assistant memo correction preconditions, retry identities, receipts and compatibility. |
| [COMPATIBILITY.md](COMPATIBILITY.md) | Versioning, API and wire contracts, schema upgrades, and release evidence. |
| [REPOSITORY_MAP.md](REPOSITORY_MAP.md) | Product, evidence, benchmark support, and archive boundaries. |
| [FEATURE_MAP.md](FEATURE_MAP.md) | Where each feature lives: its commands, MCP tools, modules, tests and docs (generated, CI-checked). |
| [WIZARD.md](WIZARD.md) | The install wizard's headless and GUI front ends, config format, and refusals. |
| [FIRST_CALIBRATION.md](FIRST_CALIBRATION.md) | Walkthrough from an indexed folder to a trusted, certified corpus, with the traps named where you hit them. |
| [PRODUCTION.md](PRODUCTION.md) | Production posture, supported boundaries, and known limits. |
| [CALIBRATION.md](CALIBRATION.md) | Calibration workflow and generation-aware serving. |
| [GENERATIONS.md](GENERATIONS.md) | Immutable generations: build, validate, promote, roll back. |
| [MIGRATIONS.md](MIGRATIONS.md) | Migration roles, serving DSNs, and schema operations. |
| [TENANT_DATABASES.md](TENANT_DATABASES.md) | One database per tenant, so a stolen credential reaches one tenant: setup, check, restore and limits. |
| [OPERATING_MODES.md](OPERATING_MODES.md) | Local, production, quality, hosted, and evaluation operating modes. |
| [ENVIRONMENT.md](ENVIRONMENT.md) | Full environment variable reference behind the root template. |
| [DEPENDENCIES.md](DEPENDENCIES.md) | Dependency floors, ceilings, extras, and packaging rationale. |
| [MODEL_LICENSES.md](MODEL_LICENSES.md) | Licenses of the embedding and reranking models the extras pull in. |
| [AUTH.md](AUTH.md) | Authentication, scopes, tenant isolation, and deployment limits. |
| [SECURITY_MODEL.md](SECURITY_MODEL.md) | Detailed threat model behind the root security policy. |
| [MULTIMODAL.md](MULTIMODAL.md) | Isolated multimodal tenant, provenance contract, budgets, and activation boundary. |
| [FEDERATED_RETRIEVAL.md](FEDERATED_RETRIEVAL.md) | Bounded tenant and specialist retrieval federation. |
| [USING_WITH_CLAUDE.md](USING_WITH_CLAUDE.md) | MCP setup and tool behavior. |
| [CODEX_RECALL_INTEGRATION.md](CODEX_RECALL_INTEGRATION.md) | Automatic Codex installation, hooks, plugin layout, and shared memo contract. |
| [../integrations/hermes/](../integrations/hermes/README.md) | The Hermes Agent memory provider: per-turn recall with trust verdicts, supersession and abstention, on the shared Lite store. |
| [USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md) | In-process tools for a Claude Agent SDK application: no MCP server, the same tool surface, and the boundaries the server was providing for you. |
| [ENTERPRISE_RETRIEVAL.md](ENTERPRISE_RETRIEVAL.md) | The enterprise control plane: routes, profiles, and multi-store serving. |
| [REASONING_OPERATIONS.md](REASONING_OPERATIONS.md) | Opt-in reasoning commands, MCP tools, failure behavior, review policy, and metrics. |
| [DECISION_LEDGER.md](DECISION_LEDGER.md) | Opt-in append-only records of every search decision: trigger, evidence, verdicts, governing calibration, and refusals. |

## Architecture

| Document | Use it for |
|---|---|
| [WRITEUP.md](WRITEUP.md) | Architecture, trust semantics, and evaluation summary. |
| [diagrams/](diagrams/README.md) | Interactive diagrams of the system and of one `recall_search` call, each box linked to the source lines it describes. |
| [ENGINEERING.md](ENGINEERING.md) | Engineering decisions and the measurements behind them. |
| [../GLOSSARY.md](../GLOSSARY.md) | The project's concepts and the one word to use for each. |
| [adr/](adr/) | Architecture decisions, each with the options it rejected. |
| [Validity Frontmatter 1.0](https://github.com/GiulioDER/validity-frontmatter) | The open vocabulary RE-call implements (`valid_from`, `valid_until`, `supersedes`), its resolution rules and its verdict algorithm. MIT licensed and maintained in its own repository, so it stays implementable without RE-call. RE-call is the Python implementation; a zero-dependency TypeScript one ships alongside the spec. |
| [PRIOR_ART.md](PRIOR_ART.md) | How RE-call relates to existing memory and retrieval systems. |
| [COMPARE.md](COMPARE.md) | When to choose RE-call, Mem0, Graphiti or Zep, Letta, LangMem, or plain pgvector. |
| [REASONING_CONTRACT.md](REASONING_CONTRACT.md) | Reasoning vocabulary, invariants, Session 1 baseline fixture, and Session 6 evaluation controls. |
| [REASONING_API.md](REASONING_API.md) | Typed reasoning request and response surface, provider ports, serialization, and validation rules. |
| [REASONING_GRAPH.md](REASONING_GRAPH.md) | Generation-bound reasoning graph projection schema and invariants. |
| [REASONING_RELEASE_NOTES.md](REASONING_RELEASE_NOTES.md) | Experimental reasoning release notes, migration notes, and limitations. |
| [INFERENCE_PROPOSALS.md](INFERENCE_PROPOSALS.md) | Inference proposals: how review candidates are produced and constrained. |
| [TRUTH_EXTRACTION_DESIGN.md](TRUTH_EXTRACTION_DESIGN.md) | Model backed extraction of truth claims from prose, the validation ladder, and the reviewed write path back into corpus frontmatter. |

## Evidence and limits

| Document | Use it for |
|---|---|
| [EVIDENCE.md](EVIDENCE.md) | The shortest evidence path: claims, measurements, limits, and withdrawn claims. |
| [BENCHMARKS.md](BENCHMARKS.md) | The benchmark scorecard: published results, dated positions, and who ran each test. |
| [../results/FINDINGS.md](../results/FINDINGS.md) | What the measurements establish, where they stop, and which claims were corrected. |
| [../results/README.md](../results/README.md) | Map of committed result summaries and compact artifacts. |
| [../results/RESULTS.md](../results/RESULTS.md) | Published tables and result summaries. |
| [../results/ARTIFACTS.md](../results/ARTIFACTS.md) | Checksum and artifact map for readers auditing a claim. |
| [../CHANGELOG.md](../CHANGELOG.md) | Release notes and upgrade warnings moved out of the README. |

## Benchmarks and studies

| Document | Scope |
|---|---|
| [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) | Rules for benchmark runs, artifact retention, and post-run review. |
| [ATM_BENCH.md](ATM_BENCH.md) | ATM-Bench full-split results from the benchmark's own evaluator, what the numbers may be compared against, and where the remaining loss is. |
| [MTRAG_BENCHMARK.md](MTRAG_BENCHMARK.md) | MTRAG setup, the retrieval ladder, the abstention result, and the scope boundaries on it. |
| [ENTERPRISE_RAG_SUBMISSION.md](ENTERPRISE_RAG_SUBMISSION.md) | EnterpriseRAG-Bench answer artifacts, score summaries, and reproduction steps for leaderboard review. |
| [AML_MULTIMODAL_FULL2_DISCLOSURE.md](AML_MULTIMODAL_FULL2_DISCLOSURE.md) | The version and method disclosure registered for the second AML Multimodal Full run (`625b7138`). |
| [AML_CYCLE2_METHOD_SHORT.pdf](AML_CYCLE2_METHOD_SHORT.pdf) | Method description of the RE-call service submitted to AML Cycle 2: the evaluated builds, the Textual, Coding and Multimodal runs, and their disclosures. |
| [RAG_TRAINING_STUDY.md](RAG_TRAINING_STUDY.md) | When fine-tuning embeddings helps, and when it does not. |
| [ENTAILMENT_SUPERSESSION_STUDY.md](ENTAILMENT_SUPERSESSION_STUDY.md) | Near-miss abstention, entailment (historical: the judge was removed), and write-time supersession. |
| [their-harness-parity.md](their-harness-parity.md) | Running RE-call inside Mem0's benchmark harness. |

## Design notes

Live design records for shipped subsystems. They stay in `docs/` rather than the archive because
code, CI, or the claim gate reference them by path; retired one-shot designs move to
[archive/](archive/).

| Document | Scope |
|---|---|
| [REFERENCE_TIME_DESIGN.md](REFERENCE_TIME_DESIGN.md) | Reference-time handling for temporal retrieval. |
| [DERIVED_BLOCK_DESIGN.md](DERIVED_BLOCK_DESIGN.md) | Machine-owned regenerable block for `contradicts` and `same_entity`, isolated from extraction. |
| [UNCALIBRATED_FIRST_RUN_DESIGN.md](UNCALIBRATED_FIRST_RUN_DESIGN.md) | What an uncalibrated first run may serve, and every gate between it and production. |
| [EVAL_CALIBRATION_FLEET_DESIGN.md](EVAL_CALIBRATION_FLEET_DESIGN.md) | The calibration evaluation fleet design. |

## Archive

[archive/](archive/) holds the full historical changelog
([archive/CHANGELOG_FULL.md](archive/CHANGELOG_FULL.md)) and retired product design records.
Archived documents are frozen: the citation checkers deliberately skip them. Private project
history, outreach material, and deployment handoffs are not part of the public archive.

Generated binaries and local render outputs should stay out of narrative documentation unless a
document explicitly depends on them.

## How to read historical material

The current product contract is the root [README](../README.md), [INSTALLATION.md](INSTALLATION.md),
[API.md](API.md), [WIZARD.md](WIZARD.md), and [PRODUCTION.md](PRODUCTION.md). Check those pages
before copying a command, environment variable, tool name, or package version.

Some older documents deliberately preserve an earlier design, release surface, or measured result.
Their version labels, counts, thresholds, and benchmark outcomes are historical evidence. They are
not promises about the current implementation. A historical document now points back to the current
contract when the distinction could affect an installation or integration.
