# Repository Map

This repository contains the installable library, product documentation, examples, and the evidence
record behind the public claims. Use this map when deciding what is product surface and what is
retained for reproducibility.

## Machine checked map

`ARCHITECTURE_MAP_GENERATED.md` is the repeatable static import map for the maintained Python
packages. `scripts/check` rewrites it, and CI refuses a stale one. The import contracts run with
`make architecture-lint`; dead code and dependency checks run with `make dead-code` and
`make deps-audit`.

[architecture_layers.toml](architecture_layers.toml) assigns the numbered layers and records
the imports removed by the December 2026 review. The architecture check refuses upward runtime
imports, restored reviewed imports, and unclassified modules across the maintained packages.
Its `[layer_names]` table says what each rank holds, and
[ADR 0003](adr/0003-imports-point-down-between-ranked-layers.md) records the decision.
Imports under `TYPE_CHECKING` are outside the layer check. The `recall` package facade is in
layer -1 and exposes names lazily. The check evaluates imports of those exports against
their defining modules. Lite follows the same layer rules, from SQLite primitives through
store and calibration dispatch to the setup and refresh workflows. The cycle check also
covers function-local runtime imports.

`FEATURE_MAP.md` answers a different question: where each feature lives (its commands, MCP tools,
modules, tests and docs). It is generated from `feature_map.toml` by `scripts/check`, which refuses
a command, tool, console script or file that no feature claims.

The generated map is evidence for refactoring decisions, not a replacement for runtime tracing.
Dynamic imports, plugin loading, and environment selected providers still require focused tests.

For a pull request review, run `python tools/architecture_map.py --compare BASE HEAD`
with both refs available locally. It prints a Markdown report from the merge base to the head,
including added and removed runtime imports with line evidence, changes in layer and cycle
diagnostics, and static paths to affected features with their verification recipes.
Add `--direct` to compare the two revisions as given. The comparison reads committed Git
objects and uses the layer policy and feature map at each revision. It works independently of
the working tree and the generated map. [Verification recipe](verify/repo-gates.md).

The first service extraction seams are `recall.application.retrieval` for search and evidence, and
`recall_mcp.generation_admin` for generation ingest and calibration administration. New serving
callers should depend on those boundaries. `recall_mcp.service` keeps the legacy names while each
implementation moves gradually. `recall_mcp.compat` owns wire serialization shared by MCP and the
Agent SDK.

| Path | Role | Stability |
|---|---|---|
| `recall/` | Core Python library. | Supported API is listed in [API.md](API.md). |
| `recall/lite/` | Single-file SQLite storage, calibration, refresh, and write coordination. | Local project memory; see [INSTALLATION.md](INSTALLATION.md#local-memory-in-one-file). |
| `recall_mcp/` | MCP server and tool implementation. | Supported MCP tools are listed in [API.md](API.md). |
| `recall_agent/` | In-process tools for the Claude Agent SDK. | See [USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md). |
| `recall_hooks/` | Claude Code session hooks (deliberately import-light; shipped in the wheel). | Supported through the plugin. |
| `recall_rules/` | Credential token rules shared by the hooks and the library; standard library only, shipped in the wheel. | Internal; not a supported API. |
| `recall_interop/` | Interop adapters used by benchmark harnesses. | Repository support, not packaged library API. |
| `recall_consistency/` | Repository consistency checks. | Repository support, not packaged library API. |
| `plugin/` | The Claude Code plugin: MCP wiring, hooks, and the RE-call skills. | Supported; see [../plugin/README.md](../plugin/README.md). |
| `codex-plugin/` | The Codex plugin bundle and matching portable skills. | See [CODEX_RECALL_INTEGRATION.md](CODEX_RECALL_INTEGRATION.md). |
| `site/` | Source of the former project site, kept for reference. | Retired. |
| `hooks/` | Deployable copies of repository guard hooks. | Repository support. |
| `packaging/` | Windows installer packaging. | Release tooling. |
| `docker/` | Container build files. | Release tooling. |
| `examples/` | Runnable product examples. | Stable enough for users to copy and adapt. |
| `corpus/` | Small example corpus for local retrieval checks. | Example data only. |
| `docs/` | Product, operating, architecture, and evidence guides. | Product docs are the public entry path. |
| `benchmarks/` | Benchmark harnesses, protocols, and reproduction helpers. | Evidence support, not library API. |
| `benchmarks/archive/` | Older preregistrations and benchmark protocol records. | Audit archive. |
| `results/` | Published result summaries, the artifacts they cite, and claim baselines. | Evidence record; uncited run traces are kept privately. |
| `docs/archive/` | Historical changelog and program status records. | Audit archive. |
| `scripts/` | Reproduction and maintenance helpers. | Task specific. |
| `tests/` | Unit, integration, and regression tests. | Maintained gate. |

## Reader Paths

| Goal | Start here |
|---|---|
| Try the product | [README.md](../README.md#quickstart), then [examples/README.md](../examples/README.md). |
| Connect an agent via MCP, or set up CLAUDE.md/memory files | [USING_WITH_CLAUDE.md](USING_WITH_CLAUDE.md). |
| Integrate the library | [API.md](API.md), [PRODUCTION.md](PRODUCTION.md), and [OPERATING_MODES.md](OPERATING_MODES.md). |
| Configure deployment | [ENVIRONMENT.md](ENVIRONMENT.md), [MIGRATIONS.md](MIGRATIONS.md), and [AUTH.md](AUTH.md). |
| Audit public claims | [EVIDENCE.md](EVIDENCE.md), [../results/README.md](../results/README.md), and [../benchmarks/README.md](../benchmarks/README.md). |
| Reproduce benchmarks | [../benchmarks/README.md](../benchmarks/README.md), then the referenced result artifact. |
| Preview PR contract checks and investigate CI failures | [Repository gates](verify/repo-gates.md). |
| Reproduce CI checks | [Repository gates](verify/repo-gates.md). |

## What Is Not Product Surface

Benchmark modules, result builders, preregistrations, archived program ledgers, and generated
figures are retained so claims can be audited. They are intentionally visible, but they are not the
supported application API.
