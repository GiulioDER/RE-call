# Dependency Policy

This file keeps the package metadata readable while preserving the rationale behind pinned floors,
ceilings, and optional extras.

## Distribution Name

The distribution name is `recall-rag`; the import name is `recall`. The plain `recall` name on PyPI
belongs to an unrelated Python 2 era RPC framework, so the package cannot use that distribution
name. The intended `re-call` name is also rejected by PyPI's similarity guard because separators are
collapsed during normalization.

Install `recall-rag`, not `recall`. Installing both into one environment is unsafe because both
provide a top-level `recall` module and the last installed distribution wins the import path.

## Runtime Floors

Lite uses SQLite on a local disk and needs no PostgreSQL, pgvector server, or Docker. Install
`recall-rag[fastembed,mcp]` 0.16.0 or later for local embeddings and MCP; wheels before 0.15.0 do
not contain Lite. See [LITE.md](LITE.md) for the installation and maintenance path.

PostgreSQL 16, 17, 18, and 19 are supported with pgvector. The local Docker default tracks PostgreSQL
18 through `pgvector/pgvector:pg18-bookworm`, while CI keeps migration coverage for 16 and 17 as
older supported majors and runs the complete suite on 19 as well as 18.

Keep a database on the Debian release it was created on. The plain `pg18` tag moved from bookworm to
trixie with pgvector 1.0.0, and their C library versions may sort some text differently. A database
opened on the other one logs a collation version mismatch: run `REINDEX DATABASE <name>;` and then
`ALTER DATABASE <name> REFRESH COLLATION VERSION;` in it, with writers stopped.

PostgreSQL 19 updated eight Snowball stemmers, English among them, which now "produce different
stems for some words" (19 release notes). A database moved to 19, by `pg_upgrade` or by dump and
restore, keeps the `tsvector` values its generations stored under the old release, so sparse search
can miss words whose stem changed. A generation built on the new server derives every `tsvector`
there, including those of unchanged sources it reuses (0.16.1 and earlier copied them), so building
and promoting a new generation for each tenant refreshes them. A generation built under the old
release and still serving keeps its old values. If the release that built it records the server's
stemmer, strict search refuses it with `LINEAGE_MISMATCH` until it is replaced; one built by 0.16.1
or earlier records nothing and is served as before. To refresh in place instead, and always for the
legacy `chunks` table, which no generation build writes, run the block below once after the move,
with the servers and indexers stopped.

Run the block below as the role that applied the migrations (the tables' owner) or as a superuser.
These tables force row level security even on their owner, so if the owner runs the block without
the `NO FORCE` lines, each `UPDATE` reports `UPDATE 0` and changes nothing. Each `UPDATE` should
report its table's full row count, which a superuser can read with `SELECT count(*)`. If
`RECALL_TABLE` is set to a name other than `chunks`, use that name in every `ALTER TABLE chunks`,
in `UPDATE chunks` and in `VACUUM ANALYZE chunks`; `recall_chunks_v1` keeps its name.

```sql
BEGIN;
ALTER TABLE recall_generations NO FORCE ROW LEVEL SECURITY;
ALTER TABLE recall_chunks_v1 NO FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks NO FORCE ROW LEVEL SECURITY;
UPDATE recall_chunks_v1 c
   SET tsv = to_tsvector((g.pipeline_identity #>> '{fts_configuration,language}')::regconfig, c.text)
  FROM recall_generations g
 WHERE g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id;
UPDATE chunks SET text = text;
ALTER TABLE recall_generations FORCE ROW LEVEL SECURITY;
ALTER TABLE recall_chunks_v1 FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;
COMMIT;
```

The `ALTER TABLE` lines lock the three tables until `COMMIT`. Each `UPDATE` writes a new version of
every row and its index entries, so the tables and their indexes grow until vacuumed: afterwards,
outside the transaction, run `VACUUM ANALYZE recall_chunks_v1;` and `VACUUM ANALYZE chunks;`. The
`UPDATE chunks` statement recomputes the generated `tsv` column of the legacy table that
`recall index` writes. It is needed after `pg_upgrade` only, since a restore recomputes generated
columns itself.

The Compose file declares a named `recall_pgdata` volume for new PostgreSQL 18 containers. Existing
local data created by a PostgreSQL 16 Compose container is not upgraded in place by changing the
image tag; dump it from the old container and restore it into the PostgreSQL 18 container.

`pgvector>=0.4` is required because `from pgvector import Vector` is a top-level export starting in
0.4. On 0.3.x, importing `recall.store` fails.

`psycopg-pool` is optional because CLI use can run on a single connection. Server processes should
install the `pool` extra or an extra that includes it.

The optional OpenAI SDK dependencies require version 1.10 or later because configurable embedding
dimensions are passed to `embeddings.create`, which older SDK versions do not accept.

The `rerank` extra requires Transformers 5.6 or later, below 6, to preserve the pinned `coreb-code`
model's configuration, including its `rope_parameters`. Transformers 4.51 recognizes Qwen3 but
uses a different RoPE base for this configuration. PyTorch 2.4 or later, below 3, is declared
directly because Transformers 5.6 requires it for model loading.

## Capability diagnostics

Optional capabilities are planned without importing or constructing their models. `recall doctor`
checks the selected embedder's Python modules without downloading weights, while runtime failures
are classified as missing package, native loader failure, missing executable, or other capability
failure. The diagnostic includes the phase, platform, and a remediation command. This keeps a
missing `fastembed` package, an ONNX DLL problem, and a missing LibreOffice executable distinct
instead of presenting all three as an opaque embedder traceback.

## MCP Extra

`mcp` is **held at the 2.2 minor** (`~=2.2.0`, any 2.2.x patch; exactly 2.2.0 until 2026-11-06). RE-call uses the MCP 2 server import path,
context injection, and snake_case tool annotation fields. The boundaries below are why the floor
sits where it does; they are kept as a record of what each version added, and as the map for a
future bump:

| Version boundary | Why it matters |
|---|---|
| `>=1.10.0` | Adds the resource-server auth split needed by `recall_mcp.auth`. |
| `>=1.27.2` | Adds `AccessToken.subject` and `.claims`, used to carry tenant identity. |
| `>=2.0.0` | Provides `MCPServer`, typed request `Context` injection, and snake_case `ToolAnnotations` fields used by `recall_mcp.server`. |
| `<3` | Next major is reserved as a port until its server, auth, and context APIs are tested here. |
| `~=2.2.0` | The pin itself: the minor is fixed, patch releases are allowed. See below. |

### Why this one is pinned rather than ranged

Changed 2026-08-25, from `>=2,<3`. A minor release is enough to change behaviour this project
asserts on: **2.1.0 redacts a tool exception's message** unless the exception derives from the
SDK's `ToolError`, so the refusal raised by `recall_mcp.limits.RateLimited` reached clients as a
bare `Error executing tool recall_search` instead of its retry guidance. Three tests in
`tests/test_rate_limit_http.py` caught it, but only after it had broken master three times
(#497, #498, #499), because nothing in the range said "2.1.0 is new here".

Two things made the drift invisible:

- **CI installed with `pip install -e`, which ignores `uv.lock`.** The lock said 2.0.0 the whole
  time, and it constrained `uv sync` and nothing else. Corrected 2026-10-28: this stopped holding
  for the main suite on 2026-10-01 (#837). The `test` and `test-py314` jobs now install the
  hashed, frozen export of `uv.lock`, so a new release reaches them only through a lock change.
  Jobs that still install with `pip install -e` (`architecture`, `optional-import-profiles`,
  `clean-install`, `schema-migrations`, `desktop`, `resilience-redis`) still resolve the newest
  release in range.
- **A range admits a version no one has run the suite against.** The pin converts that into a
  deliberate bump: a version change is now a diff, reviewed, with a full CI run behind it.

🔁 Changed 2026-11-06, owner decision: the pin allows 2.2.x patch releases (`~=2.2.0`). An exact
pin in a published extra kept a downstream security patch from installing next to RE-call until
RE-call released. The 2.1.0 change that motivated the pin was a minor release, and the minor stays
fixed; the main CI suite still installs the exact version in `uv.lock`.

`RateLimited` keeps its `ToolError` base regardless. The pin controls *when* a new SDK arrives,
not whether the code survives it.

**To bump:** change the three sites in `pyproject.toml` (`mcp`, `dev`, `desktop`) together, run
`uv lock`, and run the suite. Watch `tests/test_rate_limit_http.py` in particular: it is the file
that fails when the SDK changes how tool errors surface.

`PyJWT[crypto]` is declared directly rather than inherited transitively from `mcp`, because
`recall_mcp.oidc` imports RSA support at module import time.

Keep the `mcp`, `dev` and `desktop` extras in step so CI exercises the same API surface users install.

## Cloud Embedding Extras

`voyage` installs the Voyage SDK for `VoyageEmbedder`. `openai` installs the OpenAI SDK used by
`OpenAICompatEmbedder`, including OpenRouter-backed embedding models such as
`gemini-embedding-2`. Both are opt-in because they send corpus text to third-party embedding APIs.

## Sparse, Rerank, and Fine-tuning

Learned sparse retrieval uses `transformers` directly rather than `sentence-transformers`. That
keeps the SPLADE experiment from raising the reranker and fine-tuning floor as a side
effect. Model weights are downloaded or provisioned by the user, never vendored into the package.

`transformers` is capped below 6 because this project has already been broken by a major release
walking in through an unbounded floor. The current range is a compatibility claim for the APIs used
here; raising the cap should be treated as a port and tested separately.

There is no `finetune` extra since 2026-11-07: the fine-tuning study under `benchmarks/finetune/`
installs `rerank`, which carries the same `sentence-transformers`. Neither installs `accelerate`:
CVE-2026-69112 affects its checkpoint loading helpers, and upstream has not published a fixed
release. The reproducible benchmark uses Sentence Transformers' `old_fit` path, so the vulnerable
optional package is not part of a RE-call install or its dependency audit. Do not re-add `accelerate` until a fixed upstream
release is available and reviewed against the advisory.

## Framework Adapters

The adapters expose compatibility extras, but do not install their host frameworks. This keeps a
framework's dependency vulnerabilities out of a RE-call install while allowing an application to
choose the framework in its own environment:

| Extra | Dependency | Reason |
|---|---|---|
| `langchain` | `langchain-core` | The adapter needs `BaseRetriever` and `Document`. |
| `llamaindex` | *(none)* | Compatibility marker; applications supply `llama-index-core` themselves. |

`langchain` remains a normal optional dependency. LlamaIndex is deliberately not mirrored in
`dev`: its current NLTK dependency has no patched release for `PYSEC-2026-3740` /
`GHSA-8mgp-746c-j5xp`. Install `llama-index-core` separately only in an environment that accepts
that upstream dependency, then run the adapter tests there.

## Benchmark dependencies

There is no `bench` extra since 2026-11-07. It served only the repository's own benchmark harnesses,
which the wheel does not ship, so it published an exact competitor pin and heavy packages that
nothing installed from PyPI imports. A benchmark run installs them in its own environment, from a
checkout:

```bash
pip install -e ".[dev,openai]" "mem0ai==2.0.13" "pyarrow>=23.0.1"
```

`mem0ai` stays pinned exactly because it is the competitor being measured. Its extraction prompt,
retrieval defaults, and API move between releases, so a range would let a fresh install silently
change a published comparison. Bumping it requires a deliberate re-run.

`pyarrow` is required because the BEAM benchmark ships as parquet; 23.0.1 is the first release
without a published advisory. `numpy` and `tiktoken` come with `dev`.

## Development Tools

`pytest-timeout` is part of the dev extra so a nonterminating test fails instead of hanging CI.

`python-dotenv` is part of the dev extra because mypy checks the benchmark harnesses and two MTRAG
modules import `dotenv_values` for optional `--dsn-env-file` support. It is not a runtime dependency
for the library or MCP server.

`ruff` is capped below 0.17. Ruff 0.16 is supported, but the project pins the pre-0.16 default rule
selection explicitly in `pyproject.toml` so a linter upgrade is not also a repository-wide style
rewrite. Adopting additional 0.16 rules should be a targeted cleanup.
