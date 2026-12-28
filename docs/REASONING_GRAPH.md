# RE-call Reasoning Graph Projection

Version: 0.1.0

Status: Evidence Graph V1. Semantic expansion uses bounded global one hop by default on public
reasoning surfaces, and inference is not enabled by this document.

## Two graphs, and which one `one_hop` walks

**This document describes two separate structures with two separate relation vocabularies, and
`graph_expansion=one_hop` traverses only the second.** Read this before carrying anything from
"Purpose" or "Schema" below over to expansion; that half of the document is about the other graph.

| | Reasoning graph projection | Semantic graph (Evidence Graph V1) |
|---|---|---|
| Built by | `build_reasoning_graph()` / `project_store_graph()` | `build_semantic_graph()` |
| Edges | `authored_supersedes`, `inferred_candidate_supersedes` | `SemanticRelation` over `RelationKind` |
| Vocabulary | supersession only | `supports`, `contradicts`, `references`, `depends_on`, `caused`, `same_entity`, `supersedes` |
| Read by | `recall_reasoning_projection`, `recall_current_state` | `one_hop` expansion |
| Traversed by `one_hop` | **no** | yes |

Three consequences that are invisible from either half alone.

**1. Authored supersession is represented in both projections.** The semantic graph carries a
`supersedes` relation directed from the replaced file to the replacement file. Its `effective_at`,
`valid_from`, and `valid_until` fields are persisted in relation metadata and are checked during
one hop expansion.

Supersession is still enforced **upstream**, by the trust layer. The traversal check is an earlier
admission guard that prevents stale neighbors from consuming the graph node budget or cosine
ranking work. `recall.trust.evaluate` gives a superseded memory the verdict
`superseded`, `is_trusted` admits only `ok`, and expansion seeds exclusively from
`is_trusted(hit)`. So a superseded document cannot seed a traversal, and every chunk expansion
admits is sent back through the same trust layer before it becomes evidence. Supersession bounds
the graph stage on both sides rather than being walked inside it.

**2. A corpus can report a healthy `authored_edge_count` and still see
`graph_relations_inspected: 0`, with nothing wrong.** Those two numbers count edges in the two
different structures in the table above. This has already produced a wrong inference in the field
— eleven authored edges, zero relations inspected, read as a mis-tuned gate. The gate was fine;
those edges were never candidates for traversal.

**3. `references`, `depends_on`, and `supersedes` have deterministic automatic paths.** There are
three extraction paths, and they are not equally reachable:

- **Links and wikilinks** are extracted automatically, always as `references`. Every corpus that
  is written in Markdown gets these for free.
- **Authored dependency metadata** under `recall_graph.depends_on` is projected as a typed
  `depends_on` edge when its exact target resolves to one unique file. The declaring chunk is
  retained as evidence, and malformed, missing, or ambiguous targets become diagnostics.
- **The `recall_graph` frontmatter object** can declare any of the seven kinds, but only where a
  human hand-wrote that one-line JSON. Nothing infers `supports`, `contradicts`, `caused` or
  `same_entity` from prose; the projection deliberately has no model or embedding extractor. A
  top level `supersedes` claim is also projected as an authored supersession edge. A list
  declares one claim per reference, and targets resolve as the trust layer resolves them. A
  compiled record (`record_type = compiled`) declares record ids rather than files and is read as
  declaring no supersession here, exactly as the trust layer reads it.

Measured 2026-09-01 against the live serving database, **every tenant, every relation row**:

```text
 tenant_id    |  relation  |  status  | count
--------------+------------+----------+-------
 memory       | references | authored | 56536
 re-call-docs | references | authored |   395
```

Zero rows of the other five manually declared kinds anywhere in that measurement. So unless a
corpus authors `recall_graph` relations deliberately, **`one_hop` is a reference traversal plus
any authored supersession edges**, and that is the fact that decides whether reaching for it is
worth anything. Re-measure before relying on either direction:

```sql
SELECT tenant_id, relation, status, count(*)
FROM recall_graph_relations_v1 GROUP BY 1, 2, 3 ORDER BY 1, 4 DESC;
```

## Evidence Graph V1

RE-call also projects a deterministic semantic graph into PostgreSQL migration `0016`. It is a
derived evidence structure, not a replacement for authored corpus truth. The projection contains
immutable `SemanticEntity`, `SemanticMention`, `SemanticRelation`, `SemanticGraphDiagnostic`, and
`SemanticGraphProjection` values bound to one tenant and generation.

The current projection schema recognizes the entity kinds `person`, `project`, `service`, `file`, `decision`, `event`,
`concept`, and `unknown`. Supported authored relations are `supports`, `contradicts`, `references`,
`depends_on`, `caused`, `same_entity`, and `supersedes` — *supported* meaning the vocabulary a `recall_graph`
declaration may name, not the vocabulary a corpus is likely to hold. `references` is produced by
the link extractor, `depends_on` is projected from exact authored dependency metadata, and a top
level `supersedes` claim is produced from authored frontmatter; see **Two graphs, and which one
`one_hop` walks** above. Every relation has supporting chunk identifiers,
extraction method, confidence, uncertainty, tenant and generation identity, pipeline and corpus
fingerprints, and authored or candidate status.

Extraction is deterministic. It reads filenames, Markdown headings, frontmatter, explicit metadata,
and explicit relation declarations. A heading is read only from a file with a Markdown suffix
(`recall.frontmatter.MARKDOWN_SUFFIXES`), so a `#` comment in code is not one. Exact Unicode normalized aliases are resolved; fuzzy merging and
embeddings are deliberately absent. Ambiguous candidates remain separate and produce diagnostics.
Model extraction remains an ingest proposal path and cannot drive V1 graph expansion. The one
exception is a tenant whose compiled graph mode is `active`: mentions an LLM-compiled record copied
are merged into the projection at query time, onto entities the stored graph already has, and the
chunks reached only through them are labelled `graph_link: llm_compiled` (see
[COMPILED_GRAPH.md](COMPILED_GRAPH.md)). The stored graph itself stays deterministic.

### Authoring deterministic relations

Markdown frontmatter can carry one namespaced, one line JSON object under `recall_graph`. The
object may contain `entities`, `aliases`, and `relations`:

```text
---
recall_graph: {"entities":[{"name":"Rate Limits V2","kind":"decision"},{"name":"API Gateway","kind":"service"}],"relations":[{"relation":"supports","subject":"Rate Limits V2","object":"API Gateway","confidence":1.0}]}
---
The decision supports the API Gateway policy.
```

The supported entity kinds and relation names are the V1 vocabularies above. Relation endpoints
may be declared or mentioned in the supporting chunk, or may resolve to an exact unique file
basename or Markdown stem in the same generation. This permits authored typed links between
documents without inventing entities from prose. Every accepted relation keeps the declaring
chunk as its evidence. Missing endpoints, ambiguous names, and duplicate file basenames become
graph diagnostics and never become trusted relations. `aliases` uses the canonical name to list
of exact aliases form:
`{"Rate Limits V2":["rate limits","RL v2"]}`.

A relation reads `effective_at`, `valid_from` and `valid_until` through the same Validity
Frontmatter 2.0 reader as a memo (`recall.frontmatter.parse_bound`). It accepts calendar dates
such as `2026-02-01`, `2026-2-1` or `20260201`, and ISO week dates such as
`2026-W49-6` or `2026W496`. An instant adds `T`, `t` or a space, a clock time and
an offset. The clock accepts basic and colon-separated forms with optional minutes and seconds.
A fraction after seconds can use a full stop or comma. `24:00` marks the end of the local day.
Offsets include `Z`, `z` and signed forms such as `+01`, `+0100`, `-01:00`
or `+01:00:30`. An instant requires its offset to identify a UTC time. A bare date in
`valid_from` or `effective_at` starts at midnight UTC. A bare `valid_until` includes the
whole UTC day. Explicit bounds round inward when finer than a microsecond.
A `supersedes` edge takes
`effective_at` from `effective_at`, else `effective_date`, else `valid_from`. A malformed date, or
a `valid_until` at or before `valid_from` in an authored relation, becomes an `invalid_relation`
diagnostic. The reader checks authored order before rounding. A positive authored interval that
contains one supported UTC instant is kept with equal UTC bounds. Memo supersession is
inclusive and stays inactive whenever its ordered window contains no supported UTC instant.
The Python validity reader raises `NoRepresentableValidityInstant` for such a window.
Callers can catch it as `ValueError` or `RecallError`.

Markdown links and wikilinks are also extracted conservatively as authored `references` relations.
They are accepted only when the target resolves to exactly one file in the generation. Missing and
ambiguous targets do not drive expansion. This provides useful structure without treating a
similar sentence as an authored semantic claim.

The four persistence tables are `recall_graph_entities_v1`, `recall_graph_mentions_v1`,
`recall_graph_relations_v1`, and `recall_graph_relation_evidence_v1`. They are tenant scoped,
generation scoped, protected by RLS, and linked to chunks and generations with cascading foreign
keys. Source erasure removes unsupported derived rows and invalidates the generation graph marker.

New generations build and verify the semantic graph before promotion. Existing generations remain
valid for ordinary retrieval, but a reasoning query that expands the graph, which `auto` does for
every nonempty query, abstains with `GRAPH_NOT_READY` until an operator runs:

```text
recall graph rebuild --generation <generation_id>
```

The generation marker records the graph schema version the graph was built with. A graph built by
an older builder still serves, under the version it was built with, and the server logs that it
wants a rebuild; `recall graph rebuild` replaces it with the current builder's graph. Validating a
generation whose graph an older builder wrote (an upgrade between `recall generation build` and
`recall generation validate`) rebuilds the graph in the same transaction instead of failing the
generation. The other direction is refused: a graph a newer builder wrote is not ready for older
code, and validating it fails, so after a rollback run `recall graph rebuild` with the older code.

A new PostgreSQL graph request reads the current readiness marker, so it sees a completed
rebuild without a server restart.

Validity Frontmatter 2.0 advances the graph to schema 6. A Lite graph built with an older schema
reports `GRAPH_NOT_READY` until it is rebuilt. A successful Lite refresh with graph upkeep
rebuilds it automatically, even when the memo files are unchanged. `recall graph rebuild`
also rebuilds it directly.

Graph expansion defaults to `auto` on public reasoning surfaces. It selects bounded `one_hop` for
every nonempty query. The MCP `one_hop` path now follows the benchmark shaped ordering:
`hybrid top 20 -> graph expansion from top 8 -> score all bounded candidates -> protect the direct
prefix -> cap the final context at 10 -> run trust evaluation`. The graph seeds are provisional
retrieval seeds, not trust verdicts. The final ten item context is the only payload sent through
the ordinary trust layer, so calibration and validity still decide which items become evidence.
The path cannot bypass calibration, use model proposals, or change ordinary `recall_search` and
`recall_evidence` behavior.

### Precision admission policy

The MCP server reads graph precision controls from the settings it validated at startup. When
source policy requires a scoped graph, a scan that exceeds the row or text size limit is refused.
Requests for the same graph and source scope reuse that refusal while the corpus fingerprint is unchanged.

The production `one_hop` path uses the combined precision policy. Positive traversal is directional
for `supports`, `references`, `depends_on`, and `caused`. `contradicts` is retained as a diagnostic
and `same_entity` is identity resolution only. Relation evidence must intersect the trusted seed
chunks, and reverse traversal is refused. Candidate ranking combines four bounded features: the
calibrated query cosine, relation confidence, inverse path length, and distinct trusted seed and
relation corroboration. The current weights are `0.60`, `0.20`, `0.10`, and `0.10` respectively.
The rerank score is used only for ordering graph candidates. The original query cosine remains on
each hit and is the only relevance score passed to trust calibration. In MCP graph first mode, the
first eight hybrid hits are protected as a direct prefix. The highest scored admitted graph
candidates fill the remaining context slots, with lower ranked direct hits used as fallback when
the graph cannot fill them. A graph candidate cannot displace a protected direct prefix item. Direct hits do not take any of the candidate slots.
The experimental `RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN` setting permits one additional change to
this policy: a graph candidate may replace only the first unprotected direct tail item when its
calibrated query relevance exceeds that tail by the configured margin. The setting is off by
default, accepts `0.05`, `0.10`, `0.15`, or `0.20` (or `on`, meaning `0.05`), and never permits
more than one replacement. Without an unprotected tail, graph candidates still fill vacant slots.
Post-trust expansion can consider a bounded set of candidates for replacement when the evidence window is full.
If the graph hop resolves a different calibration binding from the trusted seeds, it keeps the
direct evidence.

An entity mentioned by more than 32 distinct chunks is a hub and cannot seed traversal unless the
normalized query contains an exact entity alias. Selective expansion refuses to traverse when at
least two trusted initial items exist without a retrieval gap. There is no hard relative cosine
admission margin. Every scored candidate is ordered by the bounded rerank and then sent through
the ordinary trust layer again. `RECALL_GRAPH_COSINE_MARGIN` remains accepted for compatibility
with older diagnostic runners, but it does not affect admission or ranking.
The tail replacement margin is a selection rule, not a trust shortcut, and the final context still
passes through the ordinary trust layer.

Projection reports zero filled relation coverage by kind and status. Expansion diagnostics report
per kind seed activations, candidate admissions, and newly trusted evidence. These counts make a
typed ingestion result distinguishable from a ranking result and preserve the authored versus
candidate boundary.

The internal evaluation harness can isolate each policy component and run shuffled or removed
relation controls with `RECALL_GRAPH_PRECISION_VARIANT` and
`RECALL_GRAPH_RELATION_CONTROL`. The active policy fingerprint and sanitized rejection counters
are included in reasoning diagnostics. These controls are not public graph modes.

## Purpose

The reasoning graph is a derived, immutable projection over one index generation. It is a typed
Python value used by future reasoning APIs to inspect authored relationships and diagnostics
without mutating corpus metadata, active generation state, calibration state, or trust decisions.

## Schema

The public schema lives in `recall.reasoning_graph`.

`ReasoningGraphProjection` contains:

* `schema_version`.
* `graph_id`.
* `tenant_id`.
* `generation_id`.
* Optional `pipeline_fingerprint`.
* Optional `corpus_fingerprint`.
* `nodes`.
* `authored_edges`.
* `authored_dependency_edges` (see "Authority and dependency invalidation" below).
* `inferred_candidate_edges`.
* `diagnostics`.

`ReasoningGraphNode` represents a projected source or chunk. Every node carries tenant identity,
generation identity, source identity, optional chunk identity, file metadata, provenance, validity,
calibration metadata, and original metadata.

`ReasoningGraphEdge` separates authored supersession edges from inferred candidate edges through
the `kind` field. Session 2 builds only `authored_supersedes` edges. `inferred_candidate_edges` is
present as a separate channel so later inference proposals cannot be confused with authored corpus
metadata.

An authored supersession with an ordered window that contains no supported UTC instant carries
`empty_validity_window: true` in its metadata and a descending pair of `valid_from` and
`valid_until` bounds. The marker means the edge is inactive at every evaluation time. At the
limits of the UTC clock, the pair can be synthetic.

`ReasoningGraphDiagnostic` represents:

* `unresolved_reference`.
* `ambiguous_reference`.
* `cycle`.
* `conflicting_authored_claim`.
* `orphaned_node`.
* `duplicate_entity_candidate`.
* `malformed_metadata`.

## Authority and dependency invalidation

Generation bound dependency invalidation is a separate authored channel, implemented in
`recall.dependency_invalidation`. A source may declare an `authority` tier and exact canonical
`depends_on` source identities in its `recall_graph` object:

```text
---
recall_graph: {"authority":"user_confirmed_decision","depends_on":["policy/retry-policy.md"]}
---
```

The authorable authority vocabulary is closed: `policy`, `user_confirmed_decision`,
`tool_observation`, and `model_inference`. A source that declares none is `unknown`, which cannot
be written. Authority is carried as provenance and decides only whether a lifecycle fact may
create a hard invalidation: a `model_inference` source whose own state is superseded, expired, or
otherwise not current does not invalidate the sources that depend on it.

Dependencies resolve against exact `metadata.file` values only. Unlike the semantic relation
endpoints described above, there is no basename or Markdown stem resolution. A self reference, a
malformed list, an unresolved reference, inconsistent authority across one source's chunks, and a
cycle all fail closed and are recorded as deterministic diagnostics.

The same `depends_on` metadata also feeds the semantic graph's `depends_on` relation, which is used
for discovery. The two are separate structures: `authored_dependency_edges` is its own channel in
`ReasoningGraphProjection`, never merged with semantic relations, inferred edges, or supersession
edges, and invalidation reads only the dependency projection. When a prerequisite is superseded,
expired, not yet valid, not yet known at the replay instant, malformed, ambiguous, missing, or part
of a cycle, the closure records a bounded invalidation reason naming the path to it. No successor
is substituted: a dependent must be edited to point at a replacement source. In the current state
projection only a `current` record is relabelled `dependency_invalidated`; a record in any other
state keeps its more specific state, and the diagnostic and invalidation chain are recorded either
way.

The projection identity is bound to tenant, generation, corpus fingerprint, schema version,
`as_of`, and `known_as_of`. `trusted_search` enforces it only when dependency mode is `enforce`,
selected by its `dependency_mode` argument, the store, or `RECALL_DEPENDENCY_INVALIDATION`; the
default is `off`, which preserves existing trust behavior. Enforce mode fails closed: with
`DEPENDENCY_GRAPH_NOT_READY` when the generation has no projection, and with
`DEPENDENCY_UNAVAILABLE`, under every policy, when reading the projection raises.

A memory whose own period has not started keeps its `not_yet_valid` verdict in enforce mode. With
`RECALL_UPCOMING_EVIDENCE` enabled, search lists one in `upcoming.candidates` only when, now, neither its
own source nor any prerequisite, direct or transitive, is invalid for any cause other than not having
started; a prerequisite that has not started does not hide the ones behind it. For one that declares
dependencies, the dependency projection at the memory's own `valid_from` must also give no
invalidation reason for it. This second check reads one more projection per distinct `valid_from`,
about the cost of the search itself, and only for a memory that would otherwise be listed. If that
projection is missing or cannot be read, the memory is left out and the search still answers.

## Identity Rules

Every graph identity is deterministic. Node, edge, diagnostic, and graph identifiers are derived
with `recall.lineage.canonical_sha256()` over canonical JSON payloads that include schema version,
tenant identity, generation identity, and the identity fields for that object.

Identical corpus and pipeline inputs produce identical node, authored edge, diagnostic, and graph
identities. Changing tenant or generation changes identities. Inferred candidate edges are not
folded into authored edge identity.

## Construction Rules

`build_reasoning_graph()` is pure and accepts chunks plus explicit tenant and generation identity.

`project_store_graph()` reads through the existing store APIs. If the store supports generation
snapshots, projection pins one snapshot and builds from that immutable view. Whole-corpus
projections call `supersession_all()` to reuse the authored resolver and its dated candidate map.

Under a source security policy, MCP reasoning authorizes stored rows against the caller's access
context before deriving nodes, edges, and diagnostics. Cached projections use that same access
context, and deterministic proposals use the scoped graph. Supersession edges retain the first
write time of authorized rows. Scoped projections use the live rows available to the caller.
Trusted retrieval applies its own withdrawal records when evaluating evidence.

Graph construction does not write to the corpus, does not promote a generation, does not edit
frontmatter, and does not call trust evaluation.

## Equivalence Report

Authored graph edges are compared against `resolve_supersession_candidates()` and
`supersession_all()`. The control test
`tests/test_reasoning_graph.py::test_authored_edges_reproduce_current_supersession_resolution`
asserts that `ReasoningGraphProjection.authored_supersession_map()` equals the existing resolver's
winner map.

The projection intentionally exposes more diagnostics than retrieval. Ambiguous references,
duplicate basename candidates, cycles, conflicts, orphaned source nodes, and malformed validity
metadata are represented as graph diagnostics. They are not converted into trusted corpus metadata.

## Determinism Results

Verified locally on 2026-08-10 with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_reasoning_graph.py tests\test_supersession_edge_dating.py tests\test_trust.py tests\test_reasoning_session1.py
```

Result: 94 passed in 12.60 seconds.

Also verified:

```powershell
ruff check recall/reasoning_graph.py tests/test_reasoning_graph.py
.\.venv\Scripts\python.exe -m mypy recall\reasoning_graph.py recall\__init__.py
```

Result: ruff passed, mypy passed.

## Safety Notes

Existing trust decisions remain unchanged when the graph is absent because no retrieval or trust
entry point consumes the graph. A graph can report stale, conflicting, or ambiguous structure, but
it cannot promote a stale hit into `ok`.

Known limit: source and chunk graph projection uses chunk metadata and store supplied supersession
candidate dates. If a caller bypasses the store and calls `build_reasoning_graph()` with only bare
`Chunk` values, authored edge dates are unknown unless passed through `authored_edge_candidates`.

## Session 3 Proposal Edges

Session 3 fills the previously reserved candidate channel through `recall.reasoning_proposals`.
`proposal_to_graph_edge()` converts only `supersedes` proposals into
`inferred_candidate_supersedes` edges. Candidate edges keep proposal provenance, provider identity,
confidence, uncertainty, and explanation in edge metadata. They do not enter
`authored_supersession_map()` and are not consumed by trust evaluation.

Chunk projection carries chunk text only when a caller explicitly passes `include_text=True`.
The body text is stored under a reserved metadata key so corpus metadata cannot shadow the evidence
body. The default projection remains lightweight for graph callers that do not run proposal rules.
Node and graph identities remain derived from the same stable identity fields, not from proposal
output.
