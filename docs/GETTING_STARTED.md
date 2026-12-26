# Getting started

Use Lite for local project memory or PostgreSQL for shared serving. The published package and its
upgrade notes are listed in the [release changelog](../CHANGELOG.md). If you already have a store,
follow the [production upgrade guide](PRODUCTION.md#upgrading).

## Start with Lite

For one project's memory on your machine, start with **RE-call Lite**. It stores memory in
`.recall/memory.db`, refreshes changed memos automatically, and needs no Docker or database server.

Create an environment with the [Lite installation guide](LITE.md#install-a-build-that-contains-lite).
Then run this from your project with an existing folder of notes:

```bash
recall setup --lite --memory ./notes
```

Setup indexes the notes, attempts calibration, and prints its results and setup commands.
Check whether calibration certified, then review the client registration report and restart the
client in this project. A strict search refuses if it cannot establish trust. See
[client registration](LITE.md#connect-another-client) for Claude Code, Codex and manual wiring.

| Choose | Best fit | Maintenance |
|---|---|---|
| **Lite** | One project on one machine, using a local SQLite file | Automatic memo refresh and calibration; back up notes and the store. |
| **PostgreSQL** | Shared serving, immutable generations, multiple tenants, or authentication | Manage the database, schema migrations, generations, calibration, and backups. |

### Try Lite across two sessions

1. Ask your agent to recover a project decision from your notes and cite the source passage.
2. Record a revised decision in a new memo with `supersedes:` pointing to the old one.
3. In a fresh session, ask the same question. Check that the agent cites the replacement
   and that RE-call marks the old memo as superseded when it appears.
4. Ask a question the notes cannot answer. Check whether the search abstains and whether
   the agent verifies that any returned passage actually supports its answer.

A strict refusal means the gate could not establish trust. An abstention comes from a working gate.
If the response reports `UNCONFIRMED`, check whether its citable passages state the answer.
See [search outcomes](API.md#search-outcomes) and [calibration coverage](CALIBRATION.md#lite-near-miss-coverage).

### Try the PostgreSQL demo

Prerequisites: Python 3.11.5 or newer, Docker, and a Docker installation able to run PostgreSQL with
pgvector.

```bash
pip install "recall-rag[fastembed]"
recall quickstart
```

The demo starts a throwaway database and indexes a fictional corpus included in the package.
It shows an ordinary match, a superseded memo with its replacement, and an out-of-corpus
question. The queries run in development mode and carry `DEGRADED` diagnostics. To certify your
own corpus, use the PostgreSQL wizard. See [search outcomes](API.md#search-outcomes).

Remove the demo database when finished:

```bash
recall quickstart --remove
```

To run the demo against an existing PostgreSQL server, use
`recall quickstart --existing-dsn <dsn>`. This writes the bundled corpus into its dedicated demo
table and tenant.

## Install and integrate

### Local, with no database server and no Docker

After [Lite setup](#start-with-lite), use the printed doctor and dashboard commands and keep
`.recall/` out of version control. Accepting a dashboard review or saving an edit writes the memo
file. To use the CLI or wire a client yourself, add `--no-register` to setup.

The setup-managed MCP server refreshes changed memos. Run an explicit check or refresh with:

```bash
recall lite refresh --store .recall/memory.db --memory ./notes --check
recall lite refresh --store .recall/memory.db --memory ./notes
```

Use the same memo root and embedder as setup. The CLI does not read the MCP client's environment;
apply setup's printed settings before CLI searches or doctor. Strict trust remains enabled, and
successful indexing alone does not guarantee certification.

The [Lite guide](LITE.md) covers other clients, source updates, backup and restore, refresh
budgets, and queued writes. Keep the file on a local disk. Lite uses exact cosine search and
SQLite keyword retrieval; results can differ from PostgreSQL. Generations, multi-tenant serving,
and authentication require PostgreSQL. See [the API](API.md) for trust and retrieval limits.

### With PostgreSQL

Install the MCP and local embedding extras and connect to PostgreSQL with pgvector.
Then run the guided setup wizard for a calibrated generation:

```bash
pip install "recall-rag[fastembed,mcp]"
recall wizard
```

The wizard builds, validates, calibrates and promotes the corpus you install. Use `recall setup`
for guided legacy indexing and client registration. It does not calibrate: run `recall wizard`
to publish a calibration for the generation serving your corpus. The schema follows
an ordered SQL migration path, and pre-tenancy tables are migrated in place.

For Docker, headless provisioning and manual migrations, see
[PostgreSQL installation](INSTALLATION.md#guided-postgresql-setup) and [the wizard guide](WIZARD.md).
For shared production HTTP serving, see [production deployment](PRODUCTION.md) and [authentication](AUTH.md).

### Choose an integration

| Use case | Install | Next step |
|---|---|---|
| Lite CLI or MCP | [Install Lite](LITE.md#install-a-build-that-contains-lite) | Run `recall setup --lite --memory ./notes`. Add `--no-register` for CLI or manual client wiring. |
| PostgreSQL CLI and Python | `pip install "recall-rag[fastembed]"` | Run `recall setup`, then use `recall search` or the [Python API](API.md). |
| PostgreSQL MCP clients | `pip install "recall-rag[fastembed,mcp]"` | Use the wizard for a calibrated generation and follow [the MCP guide](USING_WITH_CLAUDE.md). |
| OpenCode | [OpenCode integration](../integrations/opencode/README.md#setup) | Point the plugin at the Lite store and memo folder. |
| Hermes Agent | [Hermes provider](../integrations/hermes/README.md#install) | Install and select its memory provider, then point it at the Lite store. |
| Claude Agent SDK | `pip install "recall-rag[agent,fastembed]"` | Use the in process integration in [USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md). |
| LangChain or LlamaIndex | Install the matching extra | Use the adapters described in [API.md](API.md). |
| Windows desktop UI | `pip install "recall-rag[desktop]"` | Run `recall-install` for the graphical PostgreSQL installer. See [the wizard guide](WIZARD.md). |

#### Claude Code

Inside Claude Code, install the plugin after installing the Python package:

```text
/plugin marketplace add GiulioDER/RE-call
/plugin install recall@re-call
```

The plugin supplies the MCP server, memory search skill, and lifecycle hooks. Lite setup already
registers a project server; the plugin is optional. If you add it, configure its Database DSN with
the SQLite DSN printed by setup and avoid enabling duplicate servers for the same memory. The
plugin's server does not refresh memos by itself; run `recall lite refresh` yourself or keep the
server setup registers.
For PostgreSQL, run `recall setup` against the project and database Claude should use.
Details are in [plugin/README.md](../plugin/README.md).

#### Codex

Lite setup can register a project server and install hooks and skills for Codex. Review the project
trust and hook prompts before restarting it. For PostgreSQL, use the client registration
described in the [Codex integration guide](CODEX_RECALL_INTEGRATION.md). See
[Lite client wiring](LITE.md#connect-another-client) for the configuration paths.

#### Claude Agent SDK

The SDK integration runs the same tools in process and does not start an MCP server:

```python
from recall_agent import RecallAgentMemory

with RecallAgentMemory.from_env() as memory:
    options = memory.options()
```

See [docs/USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md) for the complete example and
write-tool boundaries.

#### LangChain and LlamaIndex

Both adapters use the same trusted retrieval path. If trust abstains, they return no document by
default, and returned documents retain verdict, confidence, cosine, and supersession metadata.
See [docs/API.md](API.md) for the supported classes and methods.

##### Source policy in a retriever

The retrievers do not read `RECALL_SOURCE_POLICY_FILE`. To apply a
[source policy](SECURITY_MODEL.md#the-corpus-is-the-asset), pass it to `from_store` together with the
caller it is decided for. Here `store` and `embedder` are your application's open store and the
embedder it was indexed with:

```python
from recall.integrations.langchain import RecallRetriever  # or recall.integrations.llamaindex
from recall.security_policy import AccessContext, load_source_policy

retriever = RecallRetriever.from_store(
    store,
    embedder,
    security_policy=load_source_policy(),  # reads the file RECALL_SOURCE_POLICY_FILE names
    access_context=AccessContext(principal="alice", tenant=store.tenant),
)
```

`load_source_policy()` returns `None` when the variable is unset or blank, and a retriever built
with `None` searches every source without a warning. An application that requires a policy must
refuse `None` itself. With a policy:

- Sources it denies to that caller are left out of the returned documents or nodes and of
  `evidence()`, `include_untrusted=True` included. When a rule allows a folder and another rule
  denies this caller something below it, everything in that folder without an allowing rule of its
  own is left out too. The [Agent SDK guide](USING_WITH_AGENT_SDK.md#configuration) says how to
  arrange the rules.
- `document_expansion` and `structural_expansion` do nothing, as in every search under a policy.
- A query raises `ValueError` without an `access_context`, and `PermissionError` when the context
  names another tenant than the store.
- Content indexed without the policy, or under any other version of it, is not found until it is
  indexed again under this same policy, by a caller the policy admits:
  - `recall index` with `RECALL_SOURCE_POLICY_FILE` set. It acts as the caller that
    `RECALL_PRINCIPAL` (default `cli`), `RECALL_CLEARANCE` and `RECALL_EGRESS_ALLOWED` name, for the
    `indexing` purpose, which the rules must list. If the policy denies that caller any file of the
    run, it refuses the whole run before it changes the index.
  - `Indexer`, with the policy as `security_policy` and the caller as `security_context`.
  - For a corpus served from immutable generations, where neither of those works,
    `recall generation build` with the same variables, then validate, calibrate and promote the
    result ([GENERATIONS.md](GENERATIONS.md)).

A retriever acts for the one caller it was built with. An application that serves people with
different rights builds one for each; they can share the store and the embedder.

The retrievers do not read `RECALL_PRINCIPAL`, `RECALL_CLEARANCE` or `RECALL_EGRESS_ALLOWED` either.
An `AccessContext` defaults to `clearance="internal"` and `egress_allowed=False`, so the caller
above is denied a source classified `confidential` or `restricted`, and one whose rule sets
`allow_egress`, which requires a caller with `egress_allowed=True`. Set both for each caller. A
process that acts for one operator can pass `access_context_from_environment(store.tenant)`, from
the same module, which reads the three variables.

### If an install is not working

```bash
recall doctor
```

For Lite, first apply the environment printed by setup so doctor inspects the SQLite store.
For PostgreSQL, the doctor checks the interpreter, console scripts, embedder, Docker, database,
pgvector, schema,
configured table and tenant, calibration, and agent registration. It changes nothing and prints the
repair command for each problem.
