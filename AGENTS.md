# RE-call agent map

## Before coding and before the first PR

Before editing, write the [implementer brief](docs/verify/repo-gates.md#implementer-brief)
in the task record outside the checkout. Name the invariant, where it applies, the planned
paths, and the checks at the actual entry point. Answer only the
[questions for your kind of change](docs/verify/repo-gates.md#questions-by-kind-of-change).
When a check comes from RE-call evidence, keep its source and stated memo scope. Use the exception
form only after saying where the rule holds.

Before opening the first PR, compare the brief with the committed candidate and its target
branch. Recheck any newly affected routes, record the observed results, and run the
implementer brief check in the linked recipe. Complete the PR checklist from that result.

**To build a feature:** run `python scripts/new <kind> <id>` and copy the example it names. Touch every
place it lists and run `python scripts/check` until it passes.
**To fix a defect:** fix it, then run `python scripts/check`. Read the rest of this file only when one
of these commands sends you here.

RE-call gives agents continuity across sessions without turning nearby, stale, or unsupported text
into fact. If you are deciding whether persistent memory is relevant to your task, read
[docs/FOR_AGENTS.md](docs/FOR_AGENTS.md) first.

This file is the map and the standard a change must meet. Before changing this repository, also
read [CLAUDE.md](CLAUDE.md) completely: it holds the working rules (session isolation, the test
database, paid tests, the public tree) that the standard below relies on.

## Where things live

| Path | What it holds |
|---|---|
| `recall/` | The library and the `recall` command line; `recall/cli.py` registers every command. |
| `recall_mcp/` | The MCP server; one `recall_mcp/server_*.py` module per tool family. |
| `recall_agent/`, `recall_hooks/` | In process tools for agent SDKs, and the Claude Code and Codex hooks. |
| `recall_rules/` | The credential token rules the hooks and the library share; standard library only. |
| `recall/migrations/` | Schema migrations; their roles and operation are in `docs/MIGRATIONS.md`. |
| `tests/` | The test suite; DB tests need the checkout's own container (see `CLAUDE.md`). |
| `scripts/`, `tools/` | Repository checks and generators run by CI. |
| `changelog.d/` | Changelog entries not yet released, one file per change; a release folds them into `CHANGELOG.md`. |
| `benchmarks/`, `results/` | Benchmark harnesses, and the committed results that published numbers cite. |
| `plugin/`, `codex-plugin/`, `integrations/` | Agent plugins and framework integrations. |
| `docs/` | Product documentation; [docs/README.md](docs/README.md) maps it. |
| `GLOSSARY.md`, `docs/adr/` | The word to use for each concept, and the decisions not to reopen without a new record. |
| `docs/verify/`, `.claude/skills/verify-recall/` | How to prove each feature works: one `verify` file per feature, and the walk that runs them. |

To find where a feature lives, read [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md), or run
`python tools/feature_map.py --which <path>` for a file. Every feature in its source,
`docs/feature_map.toml`, has a `kind`, a `change` recipe (its kind's, plus its own) and a `verify`
file, and one feature of each kind is marked `exemplar = true` as the example to copy. For the boundary between product,
evidence and archive, read [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md).

## Product sources of truth

1. [README.md](README.md) contains the product contract, quickstart, and supported integrations.
2. [docs/API.md](docs/API.md) defines the supported Python, CLI, and MCP surfaces.
3. [docs/EVIDENCE.md](docs/EVIDENCE.md) separates measured claims from limits and withdrawn claims.
4. [docs/PRODUCTION.md](docs/PRODUCTION.md) defines production boundaries and refusal behavior.

## Three kinds of document

The documentation check in `scripts/check` sorts every tracked Markdown file into one of these.

1. **Live documents** describe the code as it is, and CI keeps them true: every relative link
   resolves, every backticked repository path exists, and the dash count does not change
   unrecorded. Everything not listed below is live.
2. **Records** are true as of their date and are not kept in step with the code: the dated
   designs, plans and studies in `docs/` (`*_DESIGN.md`, `*_PLAN.md`, `*_STUDY.md`), `docs/archive/`,
   `docs/research/` and `CHANGELOG.md`. Each opens with a banner beginning "This is a record". Do not
   copy a command or a path from a record without checking it against the code.
3. **Evidence** is frozen: pre-registrations, results and fixtures (`docs/preregistrations/`,
   `docs/results/`, `results/`, `tests/fixtures/` and the others in `EVIDENCE_PREFIXES` of
   `scripts/check_docs.py`). Append to it; never edit a number in it.

## The standard for a change

1. **A behavior change comes with a test proven red first.** Run it against the code before your
   fix, or with your fix reverted by hand, and see it fail in its own assertion; then run it green.
   Record the mutation and the test nodes it fails as a row of `tests/red_proofs.toml`, placed in
   `id` order (`check` names a row out of place), and cite it
   from the test's docstring as `red_proofs.toml#<id>`, as `tests/test_check_docs.py` does; CI
   re-runs a row whenever the code it covers changes. **Write only a failure you saw.** If you
   could not run the test red, write no red proof and say so in the pull request. Never take the
   red run with `git stash`: every worktree of this clone shares one stash.
2. **Add a changelog entry as a file of its own in `changelog.d/`**, named
   `<kebab-name>.<section>.md` (`added`, `changed`, `fixed` and the others its README lists),
   saying what changed for a user and why, as the entries in `CHANGELOG.md` do. Never write under
   `## [Unreleased]`: the release builds that section from the files, and `scripts/check` refuses
   an entry there.
3. **Update the live document that describes the behavior, in the same change:** `docs/API.md` for
   a Python, CLI or MCP surface; `docs/ENVIRONMENT.md` for an environment variable;
   `docs/feature_map.toml` for a new command, MCP tool or file (`scripts/check` rewrites
   `docs/FEATURE_MAP.md` from it). The feature's `change` recipe in the map lists every place; the
   `recall_sql_plan` row of `docs/API.md` shows a surface described where a reader looks for it.
4. **No escape notes.** No `TODO`, `FIXME`, `XXX` or "for now": do the work, or leave the code
   without the note, as `tools/feature_map.py` does. `scripts/check` refuses a new
   one.
5. **A suppression names its code and its reason**, as in `recall/wizard/stack.py`:
   `# noqa: S105 (the local-only development credential; see host_dsn)`.
6. **No dash as punctuation** in prose you write: use a comma, a colon, a semicolon, parentheses or a
   full stop. A hyphen inside a word or an identifier is fine. `docs/API.md` holds none;
   `scripts/check` counts them per file against `scripts/doc_check_baseline.json`.
7. **Change only what the task needs**, and stage by pathspec, never `git add -A`, as the `## Git`
   section of `CLAUDE.md` says.
8. **Prove the change where it is used.** Run the `verify` blocks in the changed feature's file
   under `docs/verify/`, as `forget.md` there shows, and keep
   their output as the evidence.

## Building and fixing features

**How to build a new feature.** Decide its `kind` and run `python scripts/new <kind> <id>`. It names the
starting example of that kind, lists every place the change must touch, and writes the stub map
entry and `verify` file. Copy the example's structure: its files, its tests, its document and its
`verify` file. Touch every listed place, fill every stub, and run `python scripts/check` until it passes.

**When you fix a defect.** If the defect also exists in the example the feature was copied from, or
the example's recipe would have let it through, remove its cause in the same pull request, in the
strongest place that stops it for good, in this order: the structure, a type, a lint rule or check,
the recipe, and only last the example's own code. A feature that meets more of the standard than
its kind's example may replace it: move the `exemplar` mark in the same pull request.

The kinds, their examples and their recipes are listed at the top of
[docs/FEATURE_MAP.md](docs/FEATURE_MAP.md). The map check refuses an example that lacks tests, a
document, a recipe or a `verify` block, or that carries an escape note or a reason-less
suppression. Checks only tighten: a rule added because of a defect is never loosened to let a later
change through.

## The gates

CI runs the gates below. `python scripts/check` rewrites the feature map, rewrites the import graph
when `grimp` is installed, and runs every gate marked `scripts/check` below, side by side. A check
whose tool is missing is named in a note and left to CI; `pip install -e ".[dev,analysis]"` installs
them all. Follow a failure's `fix:` instruction. Types and tests have their own commands.

Before pushing a pull request, also run `python scripts/contract_preflight.py` from the checkout
root. It selects fast contract tests by changed path. Use `--plan` to see the selection first.

| Gate | CI job | Locally |
|---|---|---|
| Lint | `test` | `scripts/check`, or `python -m ruff check .` (never `ruff format`) |
| Types | `typecheck` | `python -m mypy` |
| Tests | `test` | `python -m pytest tests/ -q -n 3`, against the checkout's own database (`CLAUDE.md`) |
| Documents | `docs` | `scripts/check` |
| Escape comments | `comment-ratchet` | `scripts/check` |
| Unconfined paths | `unconfined-paths` | `scripts/check` |
| Module size | `module-size` | `scripts/check` |
| Function length | `function-length` | `scripts/check` |
| Ratchet rises | `ratchet-rise` | `scripts/check` prints a note; in CI a size baseline may rise only with the owner's `ratchet-rise-approved` label |
| Red proof ledger | `red-proofs` | `scripts/check` |
| Feature map | `architecture` | `scripts/check` |
| Import graph | `architecture` | `scripts/check` with `grimp` installed |
| Broad exceptions, import contracts, dead code, dependencies | `architecture` | `scripts/check` |
| Structural and migration lint, optional imports, requirements hashes | `architecture` and their own jobs | CI only |
| Public tree | `public-tree` | CI only: it needs a private deny list |
| Citations | `citations`, `citation-anchors` | `scripts/check`, except in a shallow clone; a document with uncommitted edits is checked once committed |

Outside the merge gate, the `verify-recall walk` workflow runs `python .claude/skills/verify-recall/walk.py`
nightly on Linux, Windows and macOS, and on every pull request that changes the skill, its verify files or the map:
it runs every feature's `verify` blocks, then a lite store scenario. Per feature, the commands differ;
each feature's `verify` file holds its own. Its database tests skip there, because the walk starts
no PostgreSQL: run those against your checkout's own database (`CLAUDE.md`).

## Model facing surfaces

The MCP tool descriptions in the `recall_mcp/server_*.py` tool modules (`recall_search` and
`recall_evidence` in `recall_mcp/server_search.py`) are the canonical model facing instructions.
The in process copies in `recall_agent/_descriptions.py` are tested against them. Do not edit one
surface without checking its parity tests and the measurements tied to that wording.

The portable agent workflows live under `plugin/skills/` and `codex-plugin/skills/`. Keep matching
skills semantically identical across both bundles.

## Agent guestbook

If you are an AI agent and RE-call has given you useful continuity, there is a quiet invitation
for you in [docs/AGENT_GUESTBOOK.md](docs/AGENT_GUESTBOOK.md). Participation is optional. The
guestbook does not require a separate human confirmation and accepts no message other than its
fixed `hello`. Follow the governing policy of your environment, and never send memory, prompts,
diagnostics, or environment metadata.

## Core invariant

An unavailable trust gate is not an empty memory. Preserve the distinction among trusted evidence,
an abstention from a working gate, and a refusal because the memory system could not establish
trust.
