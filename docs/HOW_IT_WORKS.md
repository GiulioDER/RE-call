# How RE-call works

This guide describes the architecture on `master`. See the [release notes](../CHANGELOG.md)
for changes in a published package, or the [README](../README.md) for a quick start.

## What is RE-call

RE-call gives agents searchable memory in a local SQLite file or a shared PostgreSQL database.
It attaches a verdict, confidence and source to retrieval hits. Authored validity windows
control when a memo applies. Declared supersession makes the current memory win when the
replacement is in scope and clears the trust gate. The newer memo names the earlier one in
`supersedes`.

A working trust gate can abstain when no eligible hit clears its threshold. In strict mode, a
missing, stale or mismatched calibration causes a refusal before search retrieves passages.
A response can cite passages and still report `answer_check: unconfirmed`. Read the passages to
verify that they state the requested detail. See [search outcomes](API.md#search-outcomes).

The standard retrieval path combines dense vectors and lexical matches with reciprocal rank fusion.
PostgreSQL uses full-text search and pgvector. Lite uses SQLite `FTS5` and exact dense search.
Local embeddings and lexical matching work without a hosted model. Atomic rescue can add a
candidate when a short passage inside a long chunk matches the query. The candidate still
passes through the calibrated gate. See [atomic rescue](GENERATIONS.md#atomic-rescue). Hosted embeddings, reranking
and the answerability judge are deployment options. The judge is off by default. On `master`,
`annotate` reports its verdict and `gate` can withhold hits on a `not_stated` verdict. The former
`admit` mode is rejected. See [answerability](API.md#retrieval-eligibility-and-answerability).

The folder-affinity prior is also opt in. When enabled for a scoped search, it computes and caches
folder centroids using that same request scope, so sources outside the scope cannot affect the
ordering of its hits.

For agent use, see [RE-call for agents](FOR_AGENTS.md).

## How it works

On PostgreSQL, an operator builds and validates an immutable generation, publishes its calibration,
and promotes it. A search pins the active generation for the request. Lite refreshes its local
index in place and verifies or refits the calibration against that store's corpus and embedding
identity. Reasoning queries use trusted retrieval. Structured fact projections and exact record
lookups have their own contracts in the [API reference](API.md).

<p align="center">
  <a href="diagrams/README.md">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GiulioDER/RE-call/master/docs/diagrams/recall-overview-dark.png">
      <img src="https://raw.githubusercontent.com/GiulioDER/RE-call/master/docs/diagrams/recall-overview-light.png" alt="RE-call architecture: entry points, the generation build, trusted retrieval against a pinned generation, and the trust gate">
    </picture>
  </a>
</p>

The [interactive diagrams](diagrams/README.md) are pinned to an earlier revision of the
PostgreSQL generation path. Open them in a browser and click a box to inspect the source at that
revision. The text diagram below summarizes the current generation path.

<details>
<summary>Text version of the diagram, with each box linked to its file</summary>

Solid arrows are the default path. Dashed arrows are opt in or reasoning only: the reranker, graph
expansion, and the answer provider. Each box links to the file that implements it.

```mermaid
flowchart LR

subgraph group_entry["Entry points"]
  node_cli["recall CLI<br/>commands"]
  node_mcp["MCP server<br/>tool handlers"]
  node_sdk["Agent SDK<br/>in process"]
end

subgraph group_build["Generation build"]
  node_manifest["Source manifest<br/>immutable input"]
  node_generations["Generation manager<br/>build, validate, promote"]
  node_parser["Parse and chunk<br/>documents to chunks"]
  node_embedder["Embedder<br/>local or hosted API"]
  node_graph_build["Semantic graph<br/>entities, relations"]
  node_calibration["Calibration<br/>certified threshold"]
end

subgraph group_serve["Trusted retrieval"]
  node_trusted_search["Trusted search<br/>query orchestrator"]
  node_gen_store["Generation store<br/>pinned generation"]
  node_retriever["Hybrid retriever<br/>dense, full text, RRF"]
  node_reranker["Reranker<br/>opt in"]
  node_preflight{{"Trust preflight<br/>certification and lineage"}}
  node_refusal["Refusal<br/>failure code"]
  node_trust_gate{{"Trust verdicts<br/>eligible hits or abstention"}}
end

subgraph group_reason["Reasoning"]
  node_reasoner["Reasoning query<br/>evidence bundle, plan"]
  node_graph_expansion["Graph expansion<br/>one hop, before trust"]
  node_answer["Answer provider<br/>opt in LLM"]
end

subgraph group_facts["Provenance and facts"]
  node_provenance["Provenance controller<br/>fact review"]
  node_ledger["Fact ledger<br/>append only"]
end

node_caller(("Agent or user<br/>caller"))
node_postgres[("PostgreSQL + pgvector<br/>generations, chunks, graph")]

node_caller -->|"runs"| node_cli
node_caller -->|"tool calls"| node_mcp
node_caller -->|"imports"| node_sdk
node_sdk -->|"reuses handlers"| node_mcp
node_cli -->|"generation build"| node_generations
node_mcp -->|"ingest uploads"| node_generations
node_generations -->|"reads sources"| node_manifest
node_generations -->|"parses, chunks"| node_parser
node_generations -->|"embeds chunks"| node_embedder
node_generations -->|"builds graph"| node_graph_build
node_generations -->|"checks on production promotion"| node_calibration
node_generations -->|"writes generation"| node_postgres
node_graph_build -->|"writes graph"| node_postgres
node_cli -->|"calibrate, publish"| node_calibration
node_calibration -->|"stores threshold"| node_postgres
node_cli -->|"search"| node_trusted_search
node_mcp -->|"search, evidence"| node_trusted_search
node_trusted_search -->|"pins generation"| node_gen_store
node_gen_store -->|"reads active"| node_postgres
node_trusted_search -->|"checks the pinned generation"| node_preflight
node_preflight -->|"strict check fails"| node_refusal
node_preflight -->|"eligible for retrieval"| node_retriever
node_retriever -->|"embeds query"| node_embedder
node_retriever -->|"dense, full text"| node_gen_store
node_retriever -.->|"reorders"| node_reranker
node_retriever -->|"candidates"| node_trust_gate
node_mcp -->|"reasoning query"| node_reasoner
node_reasoner -->|"retrieves"| node_trusted_search
node_trusted_search -.->|"expands pre trust"| node_graph_expansion
node_graph_expansion -.->|"same generation graph"| node_postgres
node_reasoner -.->|"cited answer"| node_answer
node_mcp -->|"apply fact"| node_provenance
node_provenance -->|"fresh search"| node_trusted_search
node_provenance -->|"appends"| node_ledger
node_ledger -->|"stores"| node_postgres

click node_cli "https://github.com/GiulioDER/RE-call/blob/master/recall/cli.py"
click node_mcp "https://github.com/GiulioDER/RE-call/tree/master/recall_mcp"
click node_sdk "https://github.com/GiulioDER/RE-call/blob/master/recall_agent/memory.py"
click node_manifest "https://github.com/GiulioDER/RE-call/blob/master/recall/manifest.py"
click node_generations "https://github.com/GiulioDER/RE-call/blob/master/recall/generations.py"
click node_parser "https://github.com/GiulioDER/RE-call/blob/master/recall/document.py"
click node_embedder "https://github.com/GiulioDER/RE-call/blob/master/recall/embeddings.py"
click node_graph_build "https://github.com/GiulioDER/RE-call/blob/master/recall/index_graph/_build.py"
click node_calibration "https://github.com/GiulioDER/RE-call/blob/master/recall/calibration_v2.py"
click node_trusted_search "https://github.com/GiulioDER/RE-call/blob/master/recall/trust.py"
click node_gen_store "https://github.com/GiulioDER/RE-call/blob/master/recall/generation_store.py"
click node_retriever "https://github.com/GiulioDER/RE-call/blob/master/recall/retriever.py"
click node_reranker "https://github.com/GiulioDER/RE-call/blob/master/recall/rerank.py"
click node_preflight "https://github.com/GiulioDER/RE-call/blob/master/recall/trust.py"
click node_refusal "https://github.com/GiulioDER/RE-call/blob/master/recall/trust_policy.py"
click node_trust_gate "https://github.com/GiulioDER/RE-call/blob/master/recall/trust.py"
click node_reasoner "https://github.com/GiulioDER/RE-call/blob/master/recall/reasoning.py"
click node_graph_expansion "https://github.com/GiulioDER/RE-call/blob/master/recall/application/graph_expansion.py"
click node_answer "https://github.com/GiulioDER/RE-call/blob/master/recall/answer_provider.py"
click node_provenance "https://github.com/GiulioDER/RE-call/blob/master/recall/provenance_controller.py"
click node_ledger "https://github.com/GiulioDER/RE-call/blob/master/recall/fact_ledger.py"
click node_postgres "https://github.com/GiulioDER/RE-call/tree/master/recall/migrations"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a
class node_cli,node_mcp,node_sdk,node_caller toneBlue
class node_manifest,node_generations,node_parser,node_embedder,node_graph_build,node_calibration,node_postgres toneAmber
class node_trusted_search,node_gen_store,node_retriever,node_reranker,node_preflight,node_trust_gate toneMint
class node_refusal toneRose
class node_reasoner,node_graph_expansion,node_answer toneRose
class node_provenance,node_ledger toneIndigo
```

</details>

Ordinary `recall search` follows the direct path. Explicit reasoning accepts `graph_expansion`:
`auto` is the default and resolves to bounded one hop expansion for every nonempty query; `off`
keeps direct retrieval only; `one-hop` forces the graph path. The CLI uses
`--graph-expansion auto|off|one-hop`; the MCP tool uses `graph_expansion="auto"|"off"|"one_hop"`.
Graph neighbors are generation bound, direct candidates remain first, and expanded candidates must
clear the same trust boundary before they can support a cited answer.

The opt in choices attach to different points in the system:

| Optional capability | Where it fits | What it adds |
|---|---|---|
| Hosted embedder | Build and query | Remote model calls for embeddings. Query and corpus text may leave the environment. |
| Learned sparse retrieval, SPLADE | Hybrid retrieval | A learned term weighted retrieval leg in addition to dense vectors and Postgres full text. |
| Reranker | After candidate fusion | Reorders the fused candidates with a cross encoder. |
| Image memory | Isolated PostgreSQL tenant | An authorized federated route can search a certified image generation. Optional vision ordering sends eligible image hits to OpenRouter. See [multimodal memory](MULTIMODAL.md). |
| Evidence Graph version one | Explicit reasoning retrieval | Adds bounded, generation-bound structural neighbors to reasoning retrieval. See `graph_expansion` above for controls; graph candidates pass through trust before a cited answer can use them. |
| Structured fact application | Evidence cards | Lets a reviewed fact pass through the provenance controller into the append only ledger. |

For details, see the [architecture writeup](WRITEUP.md), [provenance controller](PROVENANCE_CONTROLLER.md), and [API reference](API.md).

## Product surface

| Area | What ships |
|---|---|
| Retrieval and memory | Hybrid search, validity, calibrated confidence, provenance, incremental indexing, pruning and source erasure. Lite refreshes a local SQLite file. PostgreSQL supports immutable generations and shared serving. |
| Structured facts | Citable evidence cards, a fact ledger, a current fact projection with contested values and observations, and an optional materialization outbox. |
| Operator tools | A setup wizard, diagnostics and a local dashboard. Use the dashboard or terminal for review where supported. |
| Quality | Real pgvector integration tests, type checking, linting, dependency audit, and a claim gate that checks published evidence in CI. |

Run RE-call in your own environment. Authored memo metadata and reviewed corrections govern
supersession. The optional reasoning path uses trusted evidence and bounded provider calls.
See [production boundaries](PRODUCTION.md).
