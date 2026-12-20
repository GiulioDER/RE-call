# Production posture, and what this does not do

Itemised status of every property "enterprise-grade" is usually meant to cover, the limits that
are known and measured, and the upgrade notes that can break a working deployment.

This deployment posture describes PostgreSQL unless a section explicitly names Lite.
[RE-call Lite](LITE.md) is a local SQLite store for one project on one machine. Its strict trust
policy does not add server authentication, multi-tenant isolation, or immutable generations.
Use the Lite guide for its own update and backup procedure; use PostgreSQL for shared serving.

## Production posture

"Enterprise-grade" is not a single property, so here is the itemised version — verified on a real
host (PostgreSQL 17, pgvector 0.8.2, Python 3.12, connecting as an **unprivileged** role), not only
on a laptop. Unless a row says otherwise, every figure here was measured on the default
configuration: `bge-small` via fastembed, hybrid dense+sparse, no reranker, nothing leaving the
machine. See
[which configuration to run](EVIDENCE.md#so-which-configuration-should-you-actually-run).

Configuration is part of the product surface. A deployment can stay fully local for legal or data
residency reasons, choose a hosted embedder when quality is worth the dependency, enable reranking
when a human is waiting for the answer, or run the fast profile when hardware and throughput matter
more. Those choices are explicit profiles and startup checks, not silent per-request tuning.

| Property | Status | Evidence |
|---|---|---|
| **Multi-tenancy** | ✅ `tenant_id` on every row and every query, plus a row-level-security policy (`ENABLE` + `FORCE`) | Verified as a `NOSUPERUSER NOBYPASSRLS` role — a superuser bypasses RLS, so testing it as one would have passed vacuously |
| **Concurrency** | ✅ async MCPServer tools + `psycopg_pool`; blocking embedder, database, reranker and indexing work is explicitly offloaded | Tool schemas keep the injected MCP context out of client arguments, and blocking bodies use AnyIO's worker-thread limiter |
| **Timeouts / resilience** | ✅ `statement_timeout`, `connect_timeout`, narrow reconnect-and-retry | The retry refuses to re-run a `QueryCanceled`, which would escape the very timeout that fired. The server's shared pool sets `idle_session_timeout = 0` on its own connections, so that setting does not end them |
| **Security posture** | ✅ fail-closed on published default credentials; index-root confinement that survives symlinks on 3.11/3.12 | `pathlib` only gained `recurse_symlinks` in 3.13 |
| **Observability** | ✅ `logging` (text/JSON), counters and latency percentiles for abstention, verdicts, reconnects; surfaced through `recall_stats` for local stdio stores | The library never attaches handlers — that is the host's job |
| **Incremental indexing** | ✅ content-hash skip, bounded-memory batched writes, prunes files deleted from disk | 5,100 chunks / 1,120 files: full **7.4 s**, unchanged re-index **0.22 s** |
| **Scale characteristics** | ✅ measured at **50,600 chunks**: recall@5 1.00 filtered and unfiltered, search p50/p95/p99 | Templated text; absolute retrieval quality is optimistic |
| **Real-corpus operation** | ✅ 794 hand-written memos → 6,491 chunks, p50 **78 ms** (pre-fix, see `archive/CHANGELOG_FULL.md` `latency_ms`) | Works at this size; see the retrieval row for how well |
| **Retrieval quality, real questions** | ✅ **hit@5 0.705** [0.56, 0.82] on a public 746-doc corpus with the free local embedder · ⚠️ **0.348** on an idiosyncratic private one — see [the tables in EVIDENCE](EVIDENCE.md#retrieval-quality-it-depends-on-your-corpus-and-here-is-the-rule) | Measured on 110 hand-labelled questions per corpus, not on headings. The +0.28 and +0.02 cloud-embedder gains are historical corpus results; their vocabulary explanation was withdrawn. The later study found corpus size predicted the measured gap. Measure the target corpus before choosing an embedder; see the restated evidence linked here |
| **Data erasure** | ✅ `recall forget` / `recall_forget` permanently delete a source's chunks; previews by default, `--yes` to act | The right-to-erasure path — irreversible, so it refuses to act unattended without the flag. It also erases the fact values only the source supplied: such a fact is retracted, then its value and the evidence cards citing the source are rewritten in place under fresh ids, and the replay receipts naming it are deleted (`recall provenance erase` does the same for a whole tenant, and takes the value out of each [observation](PROVENANCE_CONTROLLER.md#observations) that measured one of the erased values; a forget leaves observations alone). A forget keeps the validity window only of an erased successor whose window the projections read, and of a DUPLICATE that can take its place, because that window bounds what it hides; a tenant erase keeps none, and removes the window an earlier forget kept. A value another memo still supports stays current; only the forgotten memo's cards citing it are erased (forget that memo too to erase the value). A value a memo gc removed also supported is retracted but its value is kept: name that memo in the forget too. On a lite store the erase also drops the queued deliveries of the erased events from a `SQLiteMaterializationOutbox` in the store's own file; an outbox in a file of its own cannot be reached, so deliver what it holds before the erase, then delete that file ([PROVENANCE_CONTROLLER.md](PROVENANCE_CONTROLLER.md#forgetting-erases-fact-values)). A lite file's freed bytes are zeroed. A file made before 0.15.0 can still hold, in free pages, text its earlier deletes freed (an edited memo's old chunks), so the first forget on a file made before 0.16.0 also runs VACUUM once, which needs about the file's size again in free disk. Matching vectors are erased from the embedding cache selected by the forgetting process's current settings, with incomplete erasure reported. Alternate cache paths, legacy rows without a recorded digest and checkpoint limits are described in [LITE.md](LITE.md#keep-memory-current). On PostgreSQL 19<!--@ citation-pending: REPACK's first release; REPACK_MIN_SERVER_VERSION_NUM in recall/schema.py --> or later, `recall schema compact` (migration role, nightly after generation gc) rewrites the chunk and fact tables so the dead row versions leave the table files; on older servers they stay until the operator rewrites the tables. Outside RE-call's reach, and the operator's to manage: PostgreSQL's WAL, replicas and backups, a Redis replay copy (about two hours), and caches outside the database (calibration query sets, an enabled decision ledger, the supersession arbiter's answer cache (`RECALL_ARBITER_CACHE`, which holds verbatim memo quotes; delete the file), and the atomic rescue root (`RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT`), which PostgreSQL forget checks via the configured root and roots recorded by the tenant's builds. Lite also checks the default setup root beside the store and every root its builds recorded. A legacy Lite artifact with unknown ownership is reported for review. See [LITE.md](LITE.md#atomic-rescue) and [GENERATIONS.md](GENERATIONS.md#atomic-rescue)) |
| **Abuse bounds** | ✅ `recall_index` refuses before embedding anything if a request exceeds `RECALL_INDEX_MAX_FILES` / `RECALL_INDEX_MAX_BYTES` | A client-callable indexer with no cap is an unbounded spend on a cloud embedder |
| **Authentication** | ✅ bearer tokens on the HTTP transports, six scopes, one tenant per principal — see [docs/AUTH.md](AUTH.md) | Starting an HTTP transport without tokens **refuses to boot** rather than warning. stdio stays unauthenticated by design: it is a private pipe, not a listener |
| **Schema migrations** | ✅ ordered SQL, committed cryptographic checksums, advisory lock, resumable concurrent indexes, separate migration/serving roles | MCP startup is SELECT-only and refuses pending, drifted, or unknown versions; supported PostgreSQL majors 16<!--@ citation-pending: CI schema matrix in .github/workflows/ci.yml -->, 17<!--@ citation-pending: CI schema matrix in .github/workflows/ci.yml --> and 18<!--@ citation-pending: CI schema matrix in .github/workflows/ci.yml --> are tested |
| **Trust policy** | ✅ **fails closed**: an absent, stale, mismatched or uncertified calibration refuses the search rather than answering from the 0.50 <!--@ citation-pending: source constant, not a measurement — `DEFAULT_GAP_THRESHOLD` in recall/guards.py --> default. Seven stable failure codes; development mode must be asked for by name | The refusal is raised *before* retrieval runs, so it cannot carry corpus bytes — asserted with a store whose read methods raise if they are reached at all. See [docs/CALIBRATION.md](CALIBRATION.md) |
| **Readiness** | ✅ reported per tenant and per process, separately | One tenant's stale calibration cannot fail the process probe and evict a pod that is still serving every other tenant |
| **Index generations and cutover** | ✅ registered generations, shadow route, dual write behind a durable ordered outbox, transactional route swap with a content-free `NOTIFY`; `cutover` refuses while any event is pending or the shadow is not ready | `parity` now **refuses** two empty generations rather than printing `OK`, because two empty generations cannot disagree and that vacuous pass was indistinguishable from a real one; there is no override flag. A shadow partially filled relative to the active still fails parity on missing sources or differing chunk counts. ⚠️ What nothing catches is a pair that agrees with **each other** while both are short of the corpus on disk, so read the chunk counts `parity` prints against your own measurement; nor does parity detect two generations whose rows all lack a content hash, which compare equal while certifying nothing. `_prune_vanished` keys its candidate set on the active generation, so a source only the shadow holds survives the prune and rides the cutover |
| **Retrieval cost profiles** | ✅ `fast`, `quality`, and `code` chosen per process, never per request; a request's `k` is clamped down and never raised (one exception, off by default: `RECALL_PAGED_EVIDENCE=on` widens an unset `k` for PDF and PPTX results, see [docs/ENTERPRISE_RETRIEVAL.md](ENTERPRISE_RETRIEVAL.md)); contradictory configuration refuses **startup**, not the first search; over-budget requests are shed at the door, before the query is embedded | ⚠️ Quality now has a supplementary measured SLO and load boundary in [docs/RETRIEVAL_SLO.md](RETRIEVAL_SLO.md); fast and code concurrency remain policy until separately measured. The profile values remain in `recall/profiles.py`. The quality reranker digest pins one provisioned **tree**, path names included, so it identifies a directory rather than the model in general |
| **Generator-neutral evidence boundary** | ✅ fixed system prompt with no interpolation site, every corpus byte JSON-escaped inside a delimiter whose own `<` and `>` are escaped, citations must resolve to supplied chunk IDs, abstention bypasses the generator entirely | ⚠️ **No generator is chosen, shipped or configured**, so the end-to-end path is exercised against a stub only. Validation is structural: it does not claim a cited passage entails the answer |
| **Serving latency** | ❌ **PENDING, and PENDING blocks promotion** | No idle reference host exists. `decide` emits `latency_p95_ms=None` unless a certified number is passed, observed timings are recorded as `observed_diagnostic_only` and are not a gate input, and no timing taken on a loaded host is cited for any promotion decision |
| **HA / replication** | ✅ AWS reference stack | ECS tasks in two AZs behind an ALB, Aurora PostgreSQL, RDS Proxy, Valkey, and deployment rollback alarms are in `infra/aws/` |

> **Upgrading to the strict trust policy.** This is a breaking change. Retrieval against a corpus
> with no published, exactly-bound calibration now raises `TrustRefusal` rather than answering with
> uncertified confidence numbers. Local and research workflows opt in with
> `TrustPolicy.development()`, or `RECALL_TRUST_MODE=development` for the CLI, which still
> retrieves but marks every hit `unverified` and refuses to claim an abstention. See the
> [CHANGELOG](../CHANGELOG.md).

## What this does not do

Stated plainly, because the failure mode this library exists to prevent is confident overreach.

- **Calibrated relevance has limits.** The trust gate can abstain when no candidate clears its
  threshold. A close passage can clear that threshold and still leave a detail unanswered.
  A relevant passage can also fall below it. Verify that every passage you cite supports the claim.
  The historical LongMemEval and LoCoMo runs measured these failure modes on specific corpora and
  configurations. Their rates belong to the [study record](../results/FINDINGS.md#10-longmemeval-the-retrieval-result-and-the-abstention-failure-underneath-it).
  The [calibration guide](CALIBRATION.md#lite-near-miss-coverage) explains the separate near-miss
  diagnostics and when they are available.
- **Validity is authored, not inferred.** On the reference corpus, **2** of 792 memos declared
  `supersedes:` while **60** closed a decision only in prose. `recall lint --fix` was built to close
  that gap and, after review, could safely declare **zero** of them — narrating vs declaring, part
  vs whole, augmenting vs replacing are invisible to a pattern and obvious to the author. It ships
  as a reviewing aid; `recall check` moves the question to write time.
  → [#29](https://github.com/GiulioDER/RE-call/issues/29), closed; the limitation stands
- **Gap detection is bounded by the embedder.** With a weak one, no threshold separates answerable
  from unanswerable — measured, not assumed.
- **Successor and abstention accuracy are unmeasured on generated corpora.** Every synthetic
  document is the same sentence with a different opaque token, so those columns measure token
  discrimination, not the trust layer. STR, latency and scale figures are unaffected.
- **Filtered ANN search stopped truncating — which is not better recall.** An HNSW walk is
  filter-blind, so a `source`-filtered query exhausted its candidate list before finding `k`
  matches: at pgvector's defaults, **40/40** queries silently returned fewer results than asked
  for. `hnsw.ef_search=200` + `hnsw.iterative_scan=relaxed_order` fix that unambiguously (0/40 and
  0/30 in two measurements). Those two **disagree on recall** — 0.36–0.43 → 0.88–0.94 on the test
  fixture, **0.523 → 0.483** on a normally-built corpus — because `relaxed_order` fills to `k` with
  approximate matches. It trades truncation for approximation. `relaxed_order` may also return the
  walk's rows slightly out of distance order, so `query_dense` sorts them by distance (ties by root-relative file, ordinal, then id)
  after the walk: the approximation is in which rows come back, never in their order. The
  unfiltered path still runs at the defaults. The tenant-and-generation filtered walk was measured on a copy of a production
  multi-tenant table in #847 and lost true neighbours at every tuning tried, so generation-scoped
  search (what production serves) is an exact scan by default; the walk is opt-in with
  `RECALL_GENERATION_DENSE_SEARCH=hnsw`, measured first with `scripts/check_hnsw_recall.py`.
  Note the pathology is a **statistics race**, not graph shape: an unanalyzed table takes a
  `Seq Scan` and reports recall 1.0000 under any `ef_search`.
  → [#57](https://github.com/GiulioDER/RE-call/pull/57), [#98](https://github.com/GiulioDER/RE-call/pull/98)
- **Static token revocation still needs reload.** Production should use OIDC. The AWS reference
  stack also supports Secrets Manager versioned runtime configuration and rolling task replacement.
  Local and stdio keep the static file path for development.
- **Centralized rate limiting is available for fleet deployments.** Redis or Valkey enforces the
  tenant budget atomically across tasks. Writes, forget, and admin fail closed during an outage;
  reads use only a small bounded process fallback and emit limiter metrics.
- **AWS changes require staging evidence.** Apply `infra/aws/` in a nonproduction account, execute
  snapshot, point in time restore, staged smoke, cutover, rollback, and secret rotation drills,
  then record measured RPO and RTO before production approval.
- **Production promotion is gated on certification, not blocked.** Immutable lineage, atomic
  blue-green generations, and exact tenant/generation-bound calibration artifacts ship, and
  `generation promote` under `RECALL_ENV=production` now succeeds for a generation whose calibration
  resolves CERTIFIED and refuses every other status. `--unsafe-development-promotion` is refused
  outright there rather than ignored, so the development escape hatch cannot be carried into
  production by habit.

  **`generation rollback` is deliberately NOT gated**, because it is the incident path: it activates
  the previous generation whatever its calibration status, and records that status plus the
  operator's reason in the audit event. The reasoning is under "Decisions on the eleven questions"
  in `docs/UNCALIBRATED_FIRST_RUN_DESIGN.md`. Expect a rollback to be able to downgrade a
  tenant from certified to provisional, visibly.

  Strict refusal at *read* time has also landed: under the default strict policy, a search
  against an active generation that is not certified refuses before any corpus text is fetched.
  Only development mode answers, marked `degraded`. This repository does not yet claim the
  seven-session enterprise target is complete.

## Upgrading

Recent release detail is in [CHANGELOG.md](../CHANGELOG.md), and the full historical changelog is in
[archive/CHANGELOG_FULL.md](archive/CHANGELOG_FULL.md). The general compatibility contract and
operator sequence are in [COMPATIBILITY.md](COMPATIBILITY.md). Only the changes that can make
something currently working start failing are listed here.

**→ 0.15.0: upgrade a PostgreSQL deployment in the order below.** The full list, with the reason for
each step, is under "Upgrade notes" in [CHANGELOG.md](../CHANGELOG.md).

* Pin `voyageai`, `fastembed`, `onnxruntime`, `tokenizers` and `sentence-transformers` on serving
  hosts at the versions that built your generations, or plan to rebuild (the embedding library
  note below).
* Upgrade pgvector to `0.8.0` or later; migrations refuse an older extension.
* Check configuration that now refuses: a source policy file may hold only the keys its schema
  lists, the enterprise control plane needs `RECALL_SOURCE_POLICY_FILE`,
  `RECALL_OIDC_JWKS_REFRESH_SECONDS` may not exceed `3600`, and `RECALL_ENTAILMENT` must be unset or
  false (the QNLI judge is removed).
* Stop the servers, then run `recall schema apply --with-migrations` with the migration role
  (migrations `0026` to `0035`). A non-enterprise multi-tenant server no longer migrates on its first
  request, so this step cannot be skipped.
* Re-apply the grants (`recall schema grants --controller` for the controller role and `--strict`
  for the serving role) and run `recall provenance rebuild` per tenant (the note below).
* Rebuild atomic rescue artifacts made by `0.14.0`: they lack `embedding_fingerprint` and are
  refused.
* Re-index or rebuild generations whose identity moved (every FastEmbed profile, `st:` models
  from a local directory or a pinned revision, structured documents, Python code chunks and
  document extraction), recalibrate a `v2` calibration that `recall calibration import` now
  refuses, and deduplicate labelled query sets.
* Start the servers and check `recall doctor` and `recall schema status`.

**Source policy upgrade.** The new source identity stamp makes rows written under the old
stamp ineligible. Reindex a legacy store or build a replacement generation with the updated
binary before directing traffic to it. On certified deployments, validate and certify the new
generation before promoting it. Check that an authenticated smoke query returns a known allowed
source and that a denied source is withheld. Couple the binary and generation when switching
traffic or rolling back. For a legacy store, preserve a matching pre-upgrade index for rollback.

Review existing staged-upload rows for earlier cross-tenant copies. Rebuilding an affected
tenant from its authorized source set removes those old copies from the serving index. Protected
desktop ingest refuses carry-forward when it would relabel an existing source. An operator
rebuild can establish the intended source labels before uploads resume.

**→ 0.15.0: a ledger that already holds facts needs `recall provenance rebuild`.** The
current-facts migration creates its tables empty and nothing fills them from existing events, so after
`recall schema apply` every fact read and conflict check replays the tenant's ledger until it is
rebuilt. Answers stay correct; the speedup never arrives. On a two-role deployment re-apply
`recall schema grants --role <controller role> --controller` and `recall schema grants --role
<serving role> --strict` first, then run `recall provenance rebuild` once per tenant and confirm
`recall provenance rebuild --check` reports `current: true` ([MIGRATIONS.md](MIGRATIONS.md)).

**→ 0.15.0: `recall forget` refuses a name that matches more than one stored source.** A
tenant built as `docs/FIRST_CALIBRATION.md` describes holds each memo twice: the path `recall
index` stored and the `file://` URI the generation stored. A short name such as `notes.md` that
matches both is refused as ambiguous, and the refusal lists the exact names; pass all of them. A
script that forgets by the short name now exits non-zero with that refusal.

**→ 0.15.0: an embedding library upgrade can refuse existing generations.** Serving and
calibration compare a generation's recorded embedding profile and its fingerprint with the
runtime embedder. The fingerprint includes the version of the client library the profile names
(`voyageai`, `openai`, `fastembed` or `sentence-transformers`, plus `transformers` for
`st-prompted:` models), for fastembed also the installed `onnxruntime` and `tokenizers` versions
and its ONNX providers, and for a hosted profile its backend, base URL and output dimensions.
Changing any of these on a serving host turns every generation that
recorded a profile into `LINEAGE_MISMATCH`: refused in strict mode, served degraded and
uncalibrated in development mode. Recalibrating does not clear it, because calibration applies
the same check. Pin the library on serving hosts, or build and calibrate a new generation under
the new version before switching traffic. Generations that recorded no profile are unaffected;
legacy fastembed generations record a fallback profile and are covered.

**→ 0.15.0: generation hits now carry their first write date (#835).** A generation-backed
store used to report the last rebuild as every passage's `first_indexed_at`, and now reports the
stored first write, so `known_as_of` replay, the dated answer profile and supersession edge dates
can change on an existing corpus. Dates a rebuild already overwrote are not repaired: a later
build recovers one only while a generation written before that rebuild is still retained by
`gc`, and otherwise keeps the rebuild's time. Rebaseline any measurement that depends on these
dates before comparing it with an earlier one.

**→ 0.14.0 — reasoning and indexing behavior can change on an existing corpus.** Public reasoning
graph expansion now defaults to bounded `auto` for nonempty queries. Select `graph_expansion=off`
to retain the previous no-expansion behavior, or rebaseline answer ordering, latency, and
calibration evidence before relying on previous measurements. `as_of` now affects temporal graph
traversal. Voyage Context 4 <!--@ citation-pending: profile identifier, not a benchmark measurement --> is an opt-in registered profile and requires a new generation plus
calibration. A production build may now use a local generation manifest, provided an allowlist,
SHA256 <!--@ citation-pending: digest algorithm identifier --> digest, and byte size are supplied. Outside production the digest and size stay optional,
while `RECALL_LOCAL_ALLOWLIST` is required for any `file://` manifest in every environment, and
versioned S3 <!--@ citation-pending: storage service identifier --> manifests remain the preferred production path. Apply any pending SQL migrations with
the migration DSN and run readiness before serving the new package. These changes do not silently
rewrite existing chunks or calibration artifacts.

Existing deployments keep atomic fact rescue off by default. Eligible fresh Lite and PostgreSQL
wizard installs enable it and build the initial artifacts, as described in [WIZARD.md](WIZARD.md#atomic-rescue).
Leave `RECALL_ATOMIC_RESCUE_MODE=off` unless every generation
that may serve, including the immediate rollback generation, has a validated manifest at
`<RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT>/<generation_id>.<calibration_id>/manifest.json` (an artifact
built before 2026-11-17 at `<generation_id>/manifest.json` keeps serving). A process serving several
tenants can set a tenant's mode with `RECALL_ATOMIC_RESCUE_MODE_BY_TENANT=tenant:mode,...`, which
overrides the process mode for that tenant in either direction; the manifest rule then applies to
the generations of each tenant whose resolved mode is `active`. Active mode applies only to
unscoped requests without a source security policy. Artifact or lineage failures refuse the request
instead of silently falling back to baseline retrieval. Application rollback is
`RECALL_ATOMIC_RESCUE_MODE=off`, with every `active` entry removed from
`RECALL_ATOMIC_RESCUE_MODE_BY_TENANT` (or set to `off`), followed by a process restart; no database
route change is needed.
When active mode is part of a generation refresh, build and validate the matching artifact after
the generation receives a published certified calibration and before promotion. Refuse promotion
if artifact construction or validation fails. `recall generation promote` and `rollback`, the
installation wizard and desktop uploads do this themselves under an active rescue, and
`recall generation rescue [generation-id]` builds one by hand ([GENERATIONS.md](GENERATIONS.md#atomic-rescue)).
The production memory refresh follows this order and its read-only `--check` reports whether the
active generation artifact is ready.

**Micro views and the content-addressed view store.** The production atomizer is `micro`: short
overlapping word windows inside each stored chunk (`MICRO_VIEW_SIZE` and `MICRO_VIEW_STRIDE` in
`recall/atomizer.py`), each chunk embedded as its own contextual group
(`recall.atomizer.chunk_micro_views`). It was confirmed on the memory tenant against both
dense-only retrieval and the earlier memo paragraph atomizer; the measured gains and the
generation churn are recorded in `docs/preregistrations/2026-09-23-memory-atomizer-check.md` and
`docs/preregistrations/2026-09-23-atomizer-production-rollout.md`. Build the artifact with
`recall generation rescue`, or in a repository checkout with
`scripts/build_atomic_micro_artifact.py`, which requires the host's `embed.lock`. Both ASSEMBLE it
from `recall.atomic_view_store`: a
SQLite store keyed by the embedder's profile fingerprint and a digest of the chunk text and view
parameters, never by chunk id or generation. Only chunk texts the store has not seen are embedded,
so a refresh embeds the chunks that changed rather than every view of the corpus. Keep one store
per host and hold `embed.lock` while building, since the builder is the store's only writer.

**Placement.** `RECALL_ATOMIC_RESCUE_PLACEMENT=dense` (the default) inserts the winner at dense rank
six before fusion, where it receives a full fusion vote and can reach the final top five.
`fused` places it at final rank six after fusion and reranking, so the retriever's top five are
exactly what fusion produced. An unknown value is refused.

**Score, not only rank.** The rescued parent is served with its own chunk cosine against the query,
read from the generation-bound store, never with the score of the view that selected it. The trust
layer orders hits that clear the certified threshold ahead of those that do not, and that threshold
was fitted on chunk cosines; a view score, which runs higher than its chunk's, once let the rescue
move ahead of the top five and turn abstentions into answers. With the chunk cosine, the served
order differs from the retriever's only where the parent earns its place as a chunk, exactly as
any other rank-six hit would. The measured case is recorded in the rollout preregistration.

**Threads.** The view-matrix product runs inside a bounded BLAS thread pool (`threadpoolctl`, part
of the `atomic` extra). The product is memory-bound, and a pool sized to every core stalls under a
CPU quota. Measure the stage under the same limits the server runs with.

**Latency budget.** The `micro` matrix is roughly an order of magnitude larger than the memo
atomizer's, and its selector is correspondingly slower. The operator accepted a larger budget for
the atomic stage than the earlier active-serving limit; the accepted figure and every measurement
against it are recorded in the rollout preregistration above. Measure it live after every rollout
rather than assuming it.

**Memory mapping and immutability.** Artifacts are loaded memory-mapped and read-only, so every
serving process on a host shares one copy through the page cache. An artifact directory is
therefore immutable by contract: the writer creates it once and never rewrites it. On Linux a
mapped artifact may be deleted by generation gc while a process still maps it; on Windows a mapped
file can be neither rewritten nor deleted until every process releases it.

**→ 0.6.0 — your retrieval results will change on the same corpus and the same queries.** The first
non-additive release since 0.5.1, because three defects each made retrieval return *less* than it
should have: the lexical leg ANDed every query term (so `hybrid` was in practice dense-only); the
dense leg was silently capped at 40 candidates by `hnsw.ef_search`, ignoring any larger
`candidate_k` without error; and a freshly-indexed table did not use its vector index until
autovacuum caught up. All three make results **better**, and none changes an API — but baselines,
thresholds calibrated against retrieval scores and golden-output tests will move. That is the point
of the fixes. Nothing needs reconfiguring. Two of this project's own published claims rested on the
capped dense leg and were corrected in the same pass
([FINDINGS §7, §9a](../results/FINDINGS.md)).

**→ 0.5.1 — five changes that can break a working deployment.** `RECALL_ALLOW_INSECURE_DSN` became
an explicit allowlist, so only `1|true|yes|on` disable the guard and **every other value, including
`0`, keeps it ON** — the likeliest of these to bite. The `mcp` extra now requires `mcp>=2,<3`;
1.10-1.27.1 installed cleanly but does not expose the MCPServer API this server uses. `recall index`
refuses a re-index that would prune ≥50% of a root (`PruneGuardTripped`; re-run with `--allow-prune`), so a
*missing* corpus stops being indistinguishable from a *deleted* one. The MCP HTTP transports refuse
to boot without `RECALL_AUTH_TOKENS_FILE` and meter per tenant by default; `stdio` is unchanged.
Schema DDL gives up after 5 s of lock contention (`RECALL_SCHEMA_LOCK_TIMEOUT_MS`).

**→ 0.5.0 — the chunks table gains `tenant_id` and its primary key becomes `(tenant_id, id)`.**
`ensure_schema()` migrates in place and assigns existing rows to the `default` tenant, which is also
the default `tenant=`, so a single-tenant deployment upgrades without noticing (there is a test that
builds an old-shape table and asserts the row survives). The key had to change: chunk ids derive
from the file path, so two tenants indexing the same layout produced the *same id* and one tenant's
re-index silently overwrote the other's row. Two behavioural changes ride along — the abstention
threshold is now fitted mid-gap rather than on the lowest answerable sample, so it abstains more and
more accurately (re-run `recall calibrate` and re-check any pinned threshold); and `supersedes:`
matching accepts `name`, `name.md`, `[name]` and `[[name]]`, so previously-dangling edges may start
applying and memories served as `ok` can correctly come back `superseded`.

0.5.2 (LOCOMO benchmark) and 0.5.3 (LangChain / LlamaIndex retrievers) are purely additive.

## Repair rule shadow selection

Set `RECALL_REPAIR_RULES=shadow` and `RECALL_REPAIR_RULES_TENANT` to one exact tenant
on a single-tenant retrieval route. The default `off` disables the observer.

A repair query names one of bug, fail (failed, failing, failure), fix (fixed, fixing), patch,
regression, repair or retry. The observer runs only for such a query on the configured tenant,
with `RECALL_FEDERATION_MODE` off; reasoning queries with one-hop graph expansion and the source
admission benchmark audit set their own candidate pool and skip it. A request it skips records
no counter event. The tenant is an exact, case-sensitive match, and startup logs a warning when it
names a tenant the server does not serve or federation is not off.
A rule matches when it shares two task terms with the query, or when both name the same file with
one of the extensions .py, .js, .ts, .sh, .go, .rs, .java, .sql, .json, .yaml, .yml or .toml. A task
term is a word of three or more characters that is not a common word; fix, patch, repair and retry
are common words, so a query needs two other terms or a filename.

For repair queries, the observer examines the candidate pool before evidence packing,
using the same source authorization, calibration and validity checks as the serving
path. It selects explicitly labelled rules with matching task terms or a source filename and abstains
when distinct applicable passages remain. The observer leaves returned evidence and
prompts as served and runs locally.

Use the `recall_repair_rule_shadow_total{decision,in_returned_hits}` counter to track
selection outcomes and whether the selection was present in the returned hits. `decision` is
`selected`, `no_rule`, `ambiguous` (distinct applicable rules), `ineligible` (an abstained,
uncalibrated or stale result, or a candidate pool from another tenant, generation or
calibration) or `trace_unavailable` (no candidate pool was captured); `in_returned_hits` is
`true` or `false`. Selection logs carry a
chunk ID hash, trusted candidate rank, character offsets and the source span digest.

## Query-aware evidence packing

Install the `recall-rag[mcp,evidence-packing]` extra and set
`RECALL_QUERY_AWARE_EVIDENCE=on` on an MCP deployment to enable this policy for
`recall_evidence`. The process loads the `o200k_base` tokenizer from tiktoken's cache at startup
and never downloads it, so a cold cache refuses startup at once with an error naming
`TIKTOKEN_CACHE_DIR`. Set `TIKTOKEN_CACHE_DIR` to a persistent directory in the service's
environment and prewarm it there during provisioning, with the same value, using
`python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"`. Without it tiktoken looks
under the system temporary directory, which a reboot may clear. Setting
`RECALL_QUERY_AWARE_EVIDENCE=off` restores ranked prefix selection.
Concurrent cold loads are serialized so the offline guard remains in effect.

The policy takes a ranked prefix up to
4,000<!--@ citation-pending: source constant _ANCHOR_TOKENS in recall/evidence.py --> tokens,
protects up to 3,000<!--@ citation-pending: source constant _PROTECTED_TOKENS in recall/evidence.py -->
more tokens of ranked passages, and offers up to
1,000<!--@ citation-pending: source constant _NEIGHBOUR_TOKENS in recall/evidence.py -->
tokens to independently trusted passages at the
immediate predecessor and successor ordinals of each anchor. An ordinal is a stored chunk
position within its source. The policy stops looking up neighbours when the remaining allowance
falls below the lower bound for adding an item. Backfill uses remaining space for ranked passages, rewarding
query-linked words absent from the selected passages in that same source. The cap of
8,000<!--@ citation-pending: source constant _EVIDENCE_TOKENS in recall/evidence.py -->
tokens covers the serialized evidence array, including citation metadata and JSON escaping. The
request's item cap and the retrieval profile's depth still apply. If the first ranked passage
exceeds the anchor allocation, ranked passages can still fill the packet up to the final cap.
Related expansion (`include_related`, or related expansion under active routing) is still
returned in `related_items`, but it is not packed into the evidence while this policy is on.

Use `recall_evidence(explain=true)` to check for
`selection_reason: query_aware_evidence`. Compare request latency and complete evidence
coverage with the flag off on the same corpus and profile before wider use.

## Native Jira related evidence

For a dedicated Jira connector, `RECALL_JIRA_LINK_FOLLOW=on` enables one-hop native link expansion in both search and evidence. Supply `RECALL_JIRA_NATIVE_LINKS_FILE` as a local, operator-managed JSON object with `site`, `tenant_id`, `generation_id`, and `links`. Map each seed issue key to its Jira-native destination keys. `tenant_id` and `generation_id` must equal the served tenant and its certified generation, `site` must be a canonical HTTPS Jira base (and must equal `RECALL_JIRA_EXACT_ID_BASE_URL` when that is set), `links` must be an object that maps each key to a list, every key and destination must be an uppercase Jira key such as `OPS-42`, a key may list at most 64<!--@ citation-pending: source constant, not a measurement: MAX_LINKS_PER_KEY in recall/application/jira_native.py --> destinations, and the file may be at most 1<!--@ citation-pending: source constant, not a measurement: MAX_EXPORT_BYTES in recall/application/jira_native.py --> MiB. An export that breaks any of these rules is ignored as a whole, with no log line. Generate a new export when the certified generation changes. Link following also needs `VOYAGE_API_KEY`: without it, the expansion returns nothing.

The route uses up to eight trusted seeds and four independently authorized destinations. It calls Voyage `rerank-3` only when the caller is authorized for egress, and only with text that caller may read. One call sends the query (at most 4,096<!--@ citation-pending: source constant, not a measurement: MAX_QUERY_CHARS in recall/application/trusted_retrieval.py --> characters), the first 1,000<!--@ citation-pending: source constant, not a measurement: DOCUMENT_CHARS in recall/application/jira_native.py --> characters of the top linking seed, and, for each destination, its first 1,000<!--@ citation-pending: source constant, not a measurement: DOCUMENT_CHARS in recall/application/jira_native.py --> characters followed by the first line (at most 160<!--@ citation-pending: source constant, not a measurement: TITLE_CHARS in recall/application/jira_native.py --> characters) of the seed that links to it. Destinations linked from different seeds therefore carry different seed titles. The call runs while the request holds its admission slot, so each Jira-seeded request occupies that slot for up to one Voyage connect and one read (0.9<!--@ citation-pending: source constant, not a measurement: RERANK_TIMEOUT_SECONDS in recall/application/jira_native.py --> s each, plus DNS); size the profile's concurrency for it. Ranked destinations appear in `related_items`. Link expansion is skipped for a scoped query, for a query the exact ID route served, and for a query that names an issue key written in uppercase, as Jira writes it. A missing export, missing or restricted target, or unavailable Voyage service leaves primary retrieval intact.
