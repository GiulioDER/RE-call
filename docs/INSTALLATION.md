# Install RE-call

This page contains the longer installation path that does not belong in the root README. Use it
when you are installing RE-call for your own corpus, provisioning it without prompts, or debugging
an existing setup. The [latest release](https://github.com/GiulioDER/RE-call/releases/latest) has the upgrade notes.

For 0.19.2, follow the [production upgrade guide](PRODUCTION.md#upgrade-to-0192) when updating an
existing deployment. After installing or upgrading, use `python -m pip show recall-rag` in the same
environment and restart your MCP clients.

## Choose a path

| Goal | Command or guide |
|---|---|
| Keep one project's memory in a local file | [Install Lite](LITE.md), then `recall setup --lite --memory ./notes` |
| See the PostgreSQL demo | `pip install "recall-rag[fastembed]"` then `recall quickstart` |
| Install your own PostgreSQL corpus | `pip install "recall-rag[fastembed]"` then `recall setup` |
| Provision from a reviewed JSON file | `recall wizard --headless --config wizard.json` |
| Configure Lite MCP clients | Setup wires Claude Code and Codex; see [Lite client wiring](LITE.md#connect-another-client) |
| Configure PostgreSQL clients | Run `recall setup`, then see [the Claude guide](USING_WITH_CLAUDE.md) or [the Codex guide](CODEX_RECALL_INTEGRATION.md) |
| Configure Claude Desktop or another MCP client | See [USING_WITH_CLAUDE.md](USING_WITH_CLAUDE.md) |
| Diagnose without changing anything | `recall doctor` |

The distribution name is `recall-rag`; the command and Python package name are `recall`. Do not
install the unrelated PyPI package named `recall`.

## Prerequisites

- Python 3.11.5 or newer
- For the PostgreSQL path, PostgreSQL with the pgvector extension
- Docker, if you want RE-call to start PostgreSQL for you, including for the bundled quickstart
  (`recall quickstart --existing-dsn <dsn>` uses an existing PostgreSQL with pgvector instead)

The Lite path uses SQLite on a local disk and needs neither PostgreSQL nor Docker. It ships in
the PyPI wheel from `0.15.0`; earlier wheels do not contain it.

The default `fastembed` extra provides a local embedding backend. Hosted alternatives are available
through the `voyage` and `openai` extras. Optional retrieval and integration extras are listed in
the [dependency guide](DEPENDENCIES.md).

## Local memory in one file

Use [the Lite guide](LITE.md) for installation, client wiring, refresh, upgrades, and backup
and restore. After installing from PyPI, run from your own project:

```bash
recall setup --lite --memory ./notes
```

Use an existing folder of Markdown memos. Setup creates `.recall/memory.db`, indexes the folder,
fits calibration when the corpus has enough text, and registers a Claude Code MCP server at local
scope (this project only, stored in your user-level Claude Code config, not in `.mcp.json`). With a
hosted embedding profile, the provider API key is copied into that registration. Restart Claude
Code after setup. Add `.recall/` to `.gitignore`.

Setup prints doctor and dashboard commands configured for this file. Use those commands: the CLI
does not read the MCP client's registered environment. Re-running setup indexes changed memos and
keeps calibration current: an unchanged corpus keeps its fit, a small change carries the certified
fit forward, and a refit runs only when the carry fails or the change is large. A corpus that did
not certify is refitted only after its memos change. Once the server is running, it refreshes changed memos automatically;
the following commands check and refresh the same folder explicitly:

```bash
recall lite refresh --store .recall/memory.db --memory ./notes --check
recall lite refresh --store .recall/memory.db --memory ./notes
```

Leave strict trust enabled: an uncertified store refuses trusted answers. Successful indexing does
not guarantee certification. The CLI does not inherit the server's registered environment; apply
setup's printed settings before CLI searches and diagnostics.

Lite supports one project on one machine. Generations, multi-tenant serving, and authentication
require PostgreSQL. The [Lite guide](LITE.md) explains refresh limits, write queues, and the
update routine. Keep backups of both the original memos and the SQLite store, including fact
ledger data; stop clients before making a file copy.

## PostgreSQL database

RE-call keeps the corpus in your PostgreSQL database. If you need a disposable local database, save
this as `docker-compose.yml`:

```yaml
services:
  db:
    image: pgvector/pgvector:pg18-bookworm
    environment:
      POSTGRES_USER: recall
      POSTGRES_PASSWORD: recall
      POSTGRES_DB: recall
    volumes:
      - recall_pgdata:/var/lib/postgresql
    ports:
      - "127.0.0.1:5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U recall"]
      interval: 2s
      timeout: 3s
      retries: 30

volumes:
  recall_pgdata:
```

Start it with:

```bash
docker compose up -d --wait
```

If PostgreSQL with pgvector already exists, set `RECALL_SERVING_DSN` or pass `recall --dsn "$DSN"
setup`, with `DSN` set to its connection string. Setup applies the schema after you choose the
embedder, which determines the vector dimension.

## Guided PostgreSQL setup

```bash
pip install "recall-rag[fastembed,mcp]"
recall setup
```

The interview chooses the embedder, so `recall setup` refuses the global `--embedder`. It sets up
the `default` tenant and refuses `--tenant` with any other value; `--table` is applied. The Lite
options `--memory`, `--store` and `--no-register` are refused without `--lite`.

Plain setup can:

1. select the embedder, reranker, and retrieval profile
2. apply pending PostgreSQL migrations
3. index the selected corpus in the legacy chunk table
4. point you to `recall wizard` to build and publish an immutable generation and its calibration
5. register MCP servers and offer memory scaffolding for the selected agent

The provider API keys you enter are also written into the Claude Code registration's environment
block and, when Codex is wired, into the `server_env` block of Codex's `recall-hook.json`, because
the server does not read `.env`.

To calibrate, run `recall wizard`, which calibrates against the same corpus being installed. A
calibration made from the bundled sample corpus demonstrates the mechanism but is not valid for
your own corpus.

For PostgreSQL, the scriptable equivalent of interactive setup is documented in
[WIZARD.md](WIZARD.md), including the JSON configuration, resume behavior, GUI front end, and
two-role database deployments.

## Headless setup

Create a configuration file with absolute corpus paths:

```json
{
  "dsn": "postgresql://recall_server:PASSWORD@127.0.0.1:5432/recall",
  "migration_dsn": "postgresql://recall_migrator:PASSWORD@127.0.0.1:5432/recall",
  "serving_role": "recall_server",
  "embedder": "fastembed",
  "corpus_version": "2026-09-05",
  "docs_root": "C:/projects/myapp/docs",
  "code_root": "C:/projects/myapp/src",
  "memory_root": "C:/projects/myapp/memory",
  "project_root": "C:/projects/myapp",
  "project": "myapp"
}
```

Then run:

```bash
recall wizard --headless --config wizard.json
```

The wizard builds, validates, calibrates, publishes, and promotes in that order. It records state
next to the configuration and can resume a completed install. Use `--fresh` to rebuild after corpus
content changes.

## Manual schema and corpus path

Use the manual path when the serving role cannot create tables. Apply global migrations to the
default `chunks` target first, then prepare `recall_notes` with the owner DSN. Index and search
with the serving configuration:

```bash
recall --migration-dsn postgresql://recall:recall@localhost:5432/recall schema --dim 384 apply
recall --table recall_notes --migration-dsn postgresql://recall:recall@localhost:5432/recall schema --dim 384 apply
RECALL_TRUST_MODE=development recall --table recall_notes index ./notes
RECALL_TRUST_MODE=development recall --table recall_notes search "what did we decide about caching?"
recall lint ./notes
recall check ./notes/new-memo.md --strict
```

Development mode is for local evaluation of an uncalibrated corpus. For production, query an active
generation with a published calibration. See [OPERATING_MODES.md](OPERATING_MODES.md) and
[CALIBRATION.md](CALIBRATION.md).

Use separate credentials when possible:

- `RECALL_SERVING_DSN` for application and MCP traffic
- `RECALL_MIGRATION_DSN` for schema changes
- `RECALL_TENANT` and `RECALL_TABLE` for the corpus scope in the legacy local path

Never commit passwords or API keys to MCP configuration, `.env` files, or the repository. See
[MIGRATIONS.md](MIGRATIONS.md), [AUTH.md](AUTH.md), and [ENVIRONMENT.md](ENVIRONMENT.md).

## Integration setup

The package installs the core CLI and Python API. Lite installs use the client wiring above;
the following package commands and automatic installer refer to the PostgreSQL path:

| Integration | Extra and follow-up |
|---|---|
| MCP | `pip install "recall-rag[fastembed,mcp]"`; use [USING_WITH_CLAUDE.md](USING_WITH_CLAUDE.md) |
| Claude Code | Install the MCP package, install the [plugin](../plugin/README.md), and run `recall setup` |
| Claude Desktop | Install the MCP package and add the server block from [USING_WITH_CLAUDE.md](USING_WITH_CLAUDE.md) |
| Codex | Install `recall-rag[fastembed,mcp]` and run `recall setup`; see [CODEX_RECALL_INTEGRATION.md](CODEX_RECALL_INTEGRATION.md) |
| Claude Agent SDK | `pip install "recall-rag[agent,fastembed]"`; see [USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md) |
| LangChain | `pip install "recall-rag[langchain,fastembed]"` |
| LlamaIndex | `pip install "recall-rag[llamaindex,fastembed]" llama-index-core` |
| Windows desktop UI | `pip install "recall-rag[desktop]"`, then run `recall-install`; the current release does not ship a standalone Windows binary |

All integrations share the same trust and provenance behavior. They differ only in how the result
is delivered to the host application.

## Troubleshooting

For Lite, use setup's printed doctor command and [Lite troubleshooting](LITE.md#common-problems).
For PostgreSQL:

```bash
recall doctor
```

The doctor is read only. It checks the interpreter, console scripts on `PATH`, embedder backend,
Docker, database, pgvector, schema, configured table and tenant, calibration, and client
registration. It prints a repair command for each problem it finds.

If an agent starts successfully but finds no memory, first verify `RECALL_TABLE` and `RECALL_TENANT`.
An incorrect table or tenant is intentionally isolated and can look exactly like an empty corpus.

## AWS production reference

Install the AWS extra in the immutable container image, then apply the reference stack from
`infra/aws/` in a staging account. It provisions ECS, the ALB, Aurora PostgreSQL, RDS Proxy, Valkey,
KMS, IAM, CloudWatch, and versioned S3 backup receipts. Production runtime secret values belong in
Secrets Manager and are referenced by ARN from the ECS task definition. See
[AWS_OPERATIONS.md](AWS_OPERATIONS.md) for the restore, rotation, cutover, and seven day drill
runbooks.
