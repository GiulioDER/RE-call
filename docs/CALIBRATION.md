# Generation-bound calibration

> New to this? [docs/FIRST_CALIBRATION.md](FIRST_CALIBRATION.md) walks the whole path from an
> indexed folder to a trusted answer, including why indexing alone reports `INDEX_NOT_READY`
> and why `recall calibrate`'s file is never read back. This page is the reference.

RE-call v1 stores calibration as immutable evidence for one tenant and one exact index generation.
It never treats a threshold measured on another corpus, model revision, chunker configuration, or
labelled query set as applicable merely because the vector dimensions match.

The multimodal specialist follows the same rule. `re-call-multimodal` requires its own generation,
profile identity, labelled query set, and calibration artifact. The operational MM2 result is not
an official quality calibration and cannot certify the tenant.

## Lite near-miss coverage

Lite auto-calibration adds a report of unknown-entity and in-vocabulary near-miss probes. It
stores the report with the calibration ID and exposes it through the calibration outcome and
status. This report does not change the fitted threshold or the certified decision and does not
claim accuracy on realistic unanswered questions.

Each class includes its probe count, rejected count, display rate and `measured` or `unmeasured`
state. Fewer than `MIN_PROBES` (10) is unmeasured. In-vocabulary coverage is reported as
provisional when unmeasured or when the actual rejection fraction is below `PROVISIONAL_BAR`
(0.90). Rates are rounded for display only; the warning uses the unrounded fraction. Probe
generation also works without Markdown headings.

Unknown-entity rejection includes the optional Lite vocabulary gate described in
[API.md](API.md); unsupported or constrained stores report that capability as unavailable.
Failure of this additional report cannot defeat a successfully saved calibration. An absent or
unreadable report is explicitly unavailable and provisional for in-vocabulary near-misses.
Failed fitting, stale calibration and strict trust refusal retain their existing behavior.

## Which population a certificate covers

A calibration certifies that its labelled answerable queries outrank its labelled unanswerable
ones by top cosine. The unanswerable queries are off-topic by construction: the offline generator
(`recall.wizard.queryset`) draws them from subjects the corpus never touches, because perturbed
in-domain negatives were not separable at all, and authored sets follow the same pattern. So the
certified separability is that of the far-gap class. It does not cover in-domain near-misses:
questions that use the corpus's own vocabulary and still have no answer in it. Where that class
has been measured it separates far worse (LongMemEval per-question haystacks: AUC 0.753,
`results/FINDINGS.md`). Status prints this as `certificate_population`.

Near misses are the job of the optional answerability judge, which reads the passages instead of
comparing a score. In its `gate` mode a search abstains when the judge finds that the passages do not
state the answer. It is off by default because it sends the question and the passages to a hosted model
and is paid per question. With a source policy configured, a search by a caller not allowed egress is
never judged, in `gate` mode too, and answers on the calibrated threshold alone
([security model](SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary)).
[EVIDENCE.md](EVIDENCE.md) holds the judge's measured accuracy and
[ENVIRONMENT.md](ENVIRONMENT.md) its settings.

## PostgreSQL near-miss coverage

Every PostgreSQL fit (`recall calibration calibrate`, the refit inside `recall calibration auto`,
and desktop ingest) measures the same synthetic near-miss coverage as a Lite fit, right after the artifact is
saved: unknown-entity and in-vocabulary probes built from the generation's own chunks and the
fit's answerable questions, scored at the threshold just fitted with the unknown-term check. The
report has the Lite shape and rules (`MIN_PROBES`, `PROVISIONAL_BAR`), is stored as one
`calibration_near_miss_coverage` audit event bound to the calibration ID (counts only), and is
reported as `near_miss_coverage` in `recall_calibration_status`, in the status message, and as
`calibration_coverage` beside every search. Measuring it embeds about twice as many probe
questions as the fit has answerable ones. It never changes the threshold or the certification
decision, and a failure to measure leaves the saved fit untouched. A carried-forward calibration
is not measured, as on Lite. Either way no report exists until the next fit: the status message
says `near-miss coverage unavailable; provisional for in-vocabulary near-misses`,
`near_miss_coverage` is null, and `calibration_coverage` on a search reads `unmeasured`
(`unavailable` there means the stored report could not be read). A report measured with the
unknown-term check says so in the status line when the process printing it has the check
switched off or runs under a source policy, since a PostgreSQL fit usually runs in another
process than the server.

## PostgreSQL near-miss certificate

A second certificate can be measured for any PostgreSQL calibration against a held-out set of
in-domain near-miss questions: plausible, about the corpus, unanswerable from it, and reviewed by
a person. The file is a labelled query set whose every entry is `"answerable": false`.

```bash
recall calibration near-miss --queries near_miss.json          # the serving calibration
recall calibration near-miss --calibration cal_... --queries near_miss.json --no-record
recall calibration near-miss                                    # print the stored report
```

The questions are scored by the calibration sampling rule (the exact best cosine over the
calibration's own generation) and compared with the answerable scores the artifact stores, at its
threshold. The report keeps the Lite near-miss shape: the held-out questions are its
`in_vocabulary` class, with the same `provisional_in_vocabulary` rule, and `unknown_entity` is
`unmeasured` because held-out questions are not built around invented codes. It adds `separability` with its
95% interval against the stored answerable class, `false_confirm_rate` (the fraction of near-miss
questions at or above the threshold, which serving would answer), and `certified` under the same
bars as the calibration itself (20 per class, interval lower bound at least 0.90).

Each measurement appends one `calibration_near_miss_measured` audit event bound to the
calibration ID. It holds counts, scores and the set's digest, never a question's text, because a
near-miss set written over a private corpus carries that corpus's content. A carried calibration
has a new ID and inherits no measurement. `recall_calibration_status` reports the newest one as
`near_miss_certificate`, with a one-line `near_miss_certificate_summary`; an unreadable report is reported as
unavailable and never fails status.

**This certificate never gates.** Calibration resolution, carry-forward, drift and strict trust
mode do not read it, and it is expected to fail: a gate on it would make strict mode refuse every
tenant. The same near-miss set must never be used both to tune a score and to certify it. It is a
property of the calibration, read through status and the CLI; what search results carry as
`calibration_coverage` is the synthetic coverage measured at each fit (above), not this certificate.
The questions are scored by cosine alone, without the unknown-term check, so `false_confirm_rate`
can only overstate what a gated search confirms.

## Served versus exact maximum

Calibration samples each labelled query's exact best cosine over the whole generation. Serving
thresholds the cosines of the hits it returns, after fusion, optional reranking and the cut to `k`.
When the exact top chunk is fused out of the returned hits, serving reads a lower score than the
one the threshold was fitted on.

```bash
recall calibration served-gap                       # the calibration serving the active generation
recall calibration served-gap -k 5 --tolerance 0.002 --json
```

For every stored labelled query of the calibration, it runs the MCP service search under the current
environment (so the retrieval profile, reranker and rescue settings are the ones a server started
there would use) and compares the best served cosine with the exact one. It reports how many agree
within the tolerance (per labelled class in `--json`), the median and largest gap below the exact
maximum, the queries the gap moves across the threshold (a served score equal to the threshold
clears it), and how often the served abstention disagrees with the exact score. A served abstention
is the whole serving verdict, so an unknown-term refusal of a query whose exact score clears the
threshold counts as an abstain disagreement too; the verdict flips are the score-only measure. On an
unconstrained
search a fused-out chunk only lowers the served score, so this slack can add false abstentions near
the threshold and never false confirms; a served score above the exact one (two embeddings of the
query that differ) is counted apart as a disagreement. When the two sides embed the query separately
on a hosted model whose repeated calls differ, widen `--tolerance`. It refuses to run when
`RECALL_SOURCE_POLICY_FILE` is set, because a policy-filtered search is not the population
calibration sampled, and it never writes search decision rows to the ledger.

It reads only: nothing is stored, and the threshold, certification and trust policy are untouched.
It refuses a calibration bound to any generation other than the active one, and a Lite store,
which keeps no labelled query set.

## Binding and lifecycle

`CalibrationArtifactV2` records the tenant and generation IDs, full embedder identity, pipeline and
corpus fingerprints, canonical labelled-query-set digest, measured scores, threshold, scale,
separability interval, sample counts, certification decision, creation metadata, and artifact
checksum. The labelled questions are stored separately from their measurements. This permits reuse
of human labels while requiring retrieval to be measured again for every new generation.

Artifacts move through these states:

```text
certified measurement: draft -> published -> superseded
failed certification:  rejected
legacy JSON import:    legacy_unbound
```

Publication is serialized with a PostgreSQL advisory lock. At most one artifact is published for a
tenant and generation, while superseded artifacts and their audit events remain available.
Uncertified evidence is retained as `rejected`; publication refuses it without deleting it.
When generation garbage collection deletes calibration records, it also deletes labelled query
sets with no remaining calibration reference. A set reused by a surviving calibration remains.

## Labelled query set

The input is a JSON array. Each entry requires a nonempty query and a boolean `answerable` field.
`relevant_ids` is optional evidence and is canonicalized when supplied.

```json
[
  {"query": "What is the current API limit?", "answerable": true},
  {"query": "Which habitat is used on Mars?", "answerable": false}
]
```

Array order and `relevant_ids` order do not change the digest. Duplicate labelled entries are
refused. Certification still applies the existing minimum sample and separability confidence rules;
a thin or overlapping set produces a preserved rejected artifact.

## Create and publish

The generation must be `ready`, `active`, or `retired`, and the selected embedder implementation
must match its stored model and dimension.

```bash
recall --tenant acme --serving-dsn "$RECALL_SERVING_DSN" \
  calibration calibrate --generation gen_... --queries queries.json

recall --tenant acme --serving-dsn "$RECALL_SERVING_DSN" \
  calibration calibrate --generation gen_... --queries queries.json --publish
```

Publishing is explicit. Creating a certified draft does not make it active. Creating with
`--publish` first stores the measurement, then attempts publication, so failed certification still
leaves inspectable evidence.

## Carry a threshold across a rebuilt generation

A calibration binds to one `generation_id`. Rebuild the generation to absorb new documents and the
child has no artifact, so `resolve` returns `STALE`, strict policy refuses every query and
development mode degrades every query. Without a way to re-verify, a corpus that grows at all costs
a full manual recalibration, and the practical result is that live indexes stop being rebuilt.

```bash
recall --tenant acme --serving-dsn "$RECALL_SERVING_DSN" \
  calibration carry-forward --generation gen_child --publish
```

**This is not a tolerance and it does not loosen the gate.** Nothing is carried because the corpus
delta looked small. The parent's own stored labelled query set is re-scored against the child
generation, and the inherited threshold must pass on those fresh scores. What is inherited is the
threshold, not the certification.

Two conditions must both hold, and the second exists because the first cannot see the failure that
matters here.

| Check | Question it answers |
|---|---|
| separability CI lower bound `>= MIN_SEPARABILITY` | are the two classes still ordered? |
| false-abstain and false-confirm rates `<= --max-error` | is the fixed threshold still between them? |

⛔ **Separability alone is not sufficient, and this is the whole reason carry-forward needs a rule
`calibrate` does not.** Separability is threshold-free. Documents that lift every unanswerable
score by the same amount leave the ordering perfect, so AUC stays at 1.00 and certification passes,
while the entire unanswerable class slides above a threshold that is no longer allowed to move. A
refit cannot be fooled that way because it puts the cut back between the classes. Carry-forward
holds the cut still, so it has to check the cut. `tests/test_calibration_carry_forward.py` builds
exactly that corpus and asserts the refusal.

Three refusals happen before any embedding work:

- **a different pipeline fingerprint**, refused outright at any delta. A threshold is a property of
  an embedder's cosine regime: 2026-08-17 measured `voyage-4` at 0.269 to 0.413 on one corpus where
  `voyage-code-3` returned 0.480 to 0.834 on another. No delta is small enough to make that safe.
- **a delta above `--max-corpus-delta`** (default 0.25). Re-scoring a query set says nothing about
  the queries nobody labelled, so past some point the labelled set describes a corpus that no
  longer exists.
- **an unchanged corpus fingerprint**, which means the caller named the generation the calibration
  is already bound to.

An uncertified or unpublished parent is refused too, so a draft threshold cannot acquire a
certification by being copied forward.

⚠️ **Both defaults are ceilings on the mechanism, not measured safe distances.** The only delta
this has been measured at is recorded in
`docs/preregistrations/2026-08-20-calibration-carry-forward.md`. Lower them per tenant; do not read
the defaults as evidence.

The artifact records where its threshold came from, inside the checksum, so provenance cannot be
edited away afterwards. `calibration list` reports `threshold_was_measured_here`,
`carried_forward_from` and `corpus_delta`, because after a chain of rebuilds an operator's real
question is which of these thresholds anyone actually measured.

The output also prints `refit_threshold`: what a fresh fit on these scores would have chosen. It
**changes nothing**. It is there so that an operator watching the inherited number drift away from
the data gets the warning before the drift is large enough to fail.

## Watch for drift between rebuilds

Carry-forward answers the drift question *after* a rebuild, and `resolve` answers it as a yes/no
about identity. Neither can be asked the question an operator actually has: **the corpus on disk has
moved on, is the threshold serving it still deciding anything?**

```bash
# a rebuilt generation: compared and re-scored
recall --tenant acme calibration drift --generation gen_child

# a live directory: compared only, because nothing has indexed it
recall --tenant acme calibration drift --path ./docs --strict
```

Use `--glob` only with `--path` to select files from that directory. With `--no-probe`, a fired screen yields at most `recalibrate_recommended`. `--strict` exits with status 1 on a recommendation.

Two tiers, and which one produced the verdict is always visible in the output.

| Tier | Cost | What it establishes |
|---|---|---|
| **screen** `corpus_delta` over `(uri, sha256)` | a manifest comparison, no embedding, no retrieval, no model load | an upper bound on how much *could* have moved |
| **probe** the calibration's own stored labelled query set, replayed | one retrieval per labelled query | what the frozen threshold costs now, per class |

⛔ **The screen firing is never reported as a verdict.** Where the probe cannot run, the strongest
verdict is `recalibrate_recommended`, and the report names the check that was not made. A directory
therefore can never reach `recalibrate_required`, however total its delta, because nothing has
scored it.

### Why there is no delta at which recalibration is demanded outright

An earlier draft demanded it past `--max-corpus-delta`, reasoning that the labelled set had stopped
describing the corpus. **Measured 2026-08-21 over 57 snapshots of three real corpus histories**
(`docs/preregistrations/2026-08-21-calibration-drift-trigger.md`,
`results/calibration_drift_2026-08-21.json`), that reasoning is wrong:

- the frozen threshold first crossed the 0.10 error bound at a corpus delta of **0.945**, and never
  below it;
- a delta-only rule at 0.25 fires on **56 of 57** snapshots and is right about **5**, a precision of
  **0.09**;
- the labels were durable where the argument assumed rot. At delta 0.981 only **27.5%** of the
  answerable queries' original evidence chunks still existed, and false abstains were **0.025**;
- what moved was the **false-confirm** rate, tracking corpus **growth** rather than change (Spearman
  0.95 against growth on `docs`, where growth and delta are collinear at 0.98, so this measurement
  cannot tell them apart). A top-1 cosine is a max over the index: added documents can only raise an
  unanswerable query's score, and how much of a corpus was rewritten predicts nothing about that.

⚠️ **This does not license raising `--max-corpus-delta` on carry-forward.** That bound governs
whether a threshold may be *inherited*, on one repository, one embedder, generated queries and exact
rather than approximate search. What the numbers above establish is that a delta is a poor alarm,
not that a large delta is safe.

### Automatic recalibration

`RECALL_AUTO_CALIBRATE` decides what happens after a successful `recall generation validate`, once the generation can be scored. Use the same embedder configuration as the build.

| value | after generation validation |
|---|---|
| `off` | no drift check or recalibration |
| `warn` (default) | measure drift, print the report, leave the decision to the operator |
| `auto` | additionally re-establish the calibration for a new generation, including when drift is stable |

Under `auto`, two paths are tried cheapest first, and **neither loosens certification**:

1. **carry the threshold forward**, keeping an operating point the operator has already seen;
2. **refit on the same stored labelled evidence** when the threshold has to move, which is exactly
   the case carry-forward refuses.

```bash
recall --tenant acme calibration auto --generation gen_child
```

It **will not invent a first calibration**. A tenant with no published artifact reports `skipped`,
because deciding what the labelled questions should be is not a decision to make unattended, and a
post-validation hook that failed on every fresh install is a hook that gets removed. For the same reason
a missing calibration reports `unknown` rather than `stable`: an uncalibrated tenant has zero
measured drift by every arithmetic definition, and calling that stable would say a threshold which
does not exist is holding up fine.

## Inspect and transfer

```bash
recall --tenant acme calibration list
recall --tenant acme calibration show cal_...
recall --tenant acme calibration export cal_... --output calibration-v2.json
recall --tenant acme --embedder <the generation's embedder> calibration import calibration-v2.json \
  --labels my-labels.json
```

Exports include the versioned artifact, reusable labels, artifact checksum, and a checksum over the
whole bundle. Export stages the complete bundle before replacing an existing file, using the same atomic output rules as `recall manifest create`. Import verifies both checksums, the tenant, generation lineage, embedder identity, and
query-set digest. None of that authenticates a bundle (the checksums are unkeyed), so import also:

- requires **your own labelled query set** with `--labels`, which must be the set the bundle was
  fitted on (its digest is checked). A bundle's labels are not evidence: whoever wrote it chose
  which queries count as answerable.
- **scores those queries again** on the named generation with `--embedder`, which must be the
  embedder that wrote the generation's vectors. That is one embedding call per labelled query, so
  a hosted embedder needs its credentials at import time.
- refuses a bundle whose recorded scores differ from the fresh ones by more than 0.01 on any query,
  or whose certification the fresh scores do not earn. A carried bundle is judged at an error bound
  no looser than the default 10%, whatever bound it recorded.

An imported v2 artifact returns to `draft` or `rejected`; import never publishes it automatically.
A legacy file needs neither `--labels` nor a working embedder.

On a lite store (a `sqlite:///` DSN), `list`, `show` and `export` work and the rest are refused by
name: a lite store calibrates itself when it is indexed, on questions it generates. It keeps those
questions as evidence for carrying the calibration forward, and a forget, or a re-index that drops
a memo, deletes them with the sources they came from, so the calibration cannot be carried. The
forget, withdraw, index or refresh that deleted them requests a refit. Strict search requires a
current certified calibration for the store's embedding profile. The CLI completes upkeep before
returning. An MCP erasure can replace an existing fit in the background. A lite store also carries
further than the 0.25 bound above:
up to a corpus delta of 0.25 it carries a fit with no refit due, from 0.25 to 0.75 it keeps
serving the carried threshold, while it still re-verifies, with a refit due, and above 0.75 it
refuses until it is refitted. A PostgreSQL store stops carrying at 0.25. A lite store's export is the artifact alone, flagged `artifact_only`, with
no labels, and no `import` accepts it. `list` reports every calibration but the newest as `superseded`,
because a lite store serves only its newest one. A stored calibration that does not verify is
skipped and reported, and when it is the one the store serves, none is reported in force.

An old `calibration.json` can be imported for audit continuity. It is stored as `legacy_unbound`
because it cannot prove tenant, generation, pipeline, corpus, or query-set identity. Library, CLI,
and MCP search paths never select that file automatically.

## Search resolution

`GenerationStore` pins the tenant's active generation for the whole search and resolves calibration
inside that snapshot. A match is usable only when tenant, generation, pipeline fingerprint, corpus
fingerprint, stored query-set contents, query-set digest, checksum, and certified publication state
all agree. Python and MCP results carry these identities in-band. The compatibility property
`calibrated` is true only for that exact certified match.

A privacy erasure changes the effective corpus fingerprint of every affected generation. This
immediately makes prior calibration stale, prevents it from being republished, and carries the
same tombstone-derived fingerprint into replacement generations built from the old manifest.

🔁 **Corrected 2026-08-25.** This paragraph read *"Strict refusal before returning corpus text is
still deferred: a missing or stale artifact produces a result marked uncalibrated rather than an
error."* That was true before `TrustPolicy` landed and has not been true since, and it contradicted
the section **"Why the refusal happens before retrieval"** forty lines below it in this same
document. The stale sentence came first, so a reader who stopped there concluded that strict mode
did not protect them.

**Strict refusal has landed, and it happens before any corpus text is fetched.** The gate sits
above `retriever.search(...)` in `trusted_search`, so a refusal cannot leak chunk text, source
names or previews, because none were ever retrieved. `TestStrictRefusesBeforeAnyCorpusRead` in
`tests/test_strict_trust_search.py` asserts this structurally, with a store whose retrieval methods
raise if they are reached at all, rather than by inspecting the refusal's message.

What the old sentence described is now **development mode only**: it retrieves, marks the result
`trust_state=degraded` with `calibrated=false`, and names the reason in `failure_code`. Strict is
the default for both the library and the MCP service, and omitting a policy cannot open the gate.

Refusal at **promotion** time has landed. For a tenant served under production (see
`GenerationManager.certification_required`, which reads the serving environment rather than the
build one), `generation promote` resolves the generation's calibration and raises `UnsafePromotion`
unless the status is CERTIFIED,
so an absent, stale, mismatched, rejected or superseded artifact cannot be made active. The check
runs inside the promotion transaction, after the generation's existence and state are established,
and a calibration that cannot be resolved fails closed.

⛔ **`generation rollback` is exempt, on purpose.** It is the incident path, and a gate there blocks
recovery exactly when recovery is needed. It activates the previous generation whatever the status,
and records that status plus the operator's `provisional_reason` in `generation_rolled_back`. The
argument is in `docs/UNCALIBRATED_FIRST_RUN_DESIGN.md` section 6, decision 2, and its shortest form
is: prevented, no; hidden, never.

## Operations and privacy

Apply schema migrations before starting the serving process. Startup performs only compatibility
checks. Grant the serving role DML on `recall_calibrations` and
`recall_calibration_query_sets`, without schema ownership or DDL privileges, as shown in
[MIGRATIONS.md](MIGRATIONS.md).

Calibration exports contain questions and raw retrieval scores. Treat them as corpus data. Creation,
rejection, publication, import, and supersession are appended to `recall_audit_events`; administrative
tools should use a meaningful actor identifier.

## Strict trust policy: what happens when calibration is absent, stale or uncertified

Before this, an absent or uncertified calibration was not an error. `trusted_search` fell back to
the library's 0.50 default and answered anyway, so the caller received a normal-looking result
whose verdicts came from a threshold nobody had certified for that corpus.

That fallback is gone. `TrustPolicy` decides what happens instead, and **strict is the default**
for the library and for the MCP service. Omitting a policy cannot open the gate.

### The eight failure codes

| Code | Meaning | Remedy |
|---|---|---|
| `INDEX_NOT_READY` | No active generation for this tenant | Build and promote a generation |
| `LITE_REFRESH_NOT_READY` | Strict Lite MCP retrieval could not confirm that the index matches the memo folder | Retry after automatic refresh completes. If it keeps failing, run `recall lite refresh --check` |
| `LINEAGE_MISMATCH` | The runtime embedder (model, dimension or profile) is not the one the active generation was built with | Search with the generation's embedder, or rebuild with this one |
| `CALIBRATION_MISSING` | No artifact bound to this tenant and generation | Calibrate against a labelled query set and publish |
| `CALIBRATION_UNCERTIFIED` | An artifact exists but was never certified | Certify and publish a replacement; the rejected evidence is retained |
| `CALIBRATION_STALE` | A certified artifact no longer binds to the current lineage | Try `calibration carry-forward` first: after an ordinary rebuild it re-verifies the existing threshold against the new generation and needs no new labels. Recalibrate if it refuses, or after a privacy erasure |
| `DEPENDENCY_UNAVAILABLE` | A dependency the gate needs was unreachable, including a dependency projection read that raised. Refused under every policy | Retry once healthy |
| `DEPENDENCY_GRAPH_NOT_READY` | `RECALL_DEPENDENCY_INVALIDATION=enforce` and the active generation has no dependency projection | Rebuild the generation graph and retry |

These are an API. Automating on them is the intended use, so their spelling is pinned by test.

`DRAFT` maps to `CALIBRATION_UNCERTIFIED` deliberately. A draft artifact is certified in the
statistical sense but has not been published, so it is not the artifact an operator chose to serve.

### Why the refusal happens before retrieval

The gate sits above `retriever.search(...)`. A refusal raised before any `query_dense` call cannot
leak chunk text, source names or previews, because none were ever fetched. The alternative,
filtering the payload afterwards, would leave a sanitiser that someone eventually forgets to call.
The regression test asserts this structurally, using a store whose retrieval methods raise if they
are reached at all, rather than by inspecting the refusal's message.

### An outage is not an empty answer

`DEPENDENCY_UNAVAILABLE` exists because "the gate ran and found nothing" and "the gate could not
run" are the same shape on the wire and opposite in meaning. Collapsing them is how a downstream
agent concludes there is no prior decision on a question that was in fact settled. Every code's
`advice` states that no trustworthy decision was possible; none of them says an answer was not
found.

### Development mode

```python
from recall.trust_policy import TrustPolicy

result = trusted_search(store, embedder, "…", policy=TrustPolicy.development())
```

Development mode retrieves, but it cannot claim anything:

- `trust_state=degraded`, and `calibrated` is `False` regardless of what the status says
- `calibration_status` names the specific reason, and `failure_code` carries the stable code
- with no threshold at all, every hit is `verdict=unverified` and `abstained` is forced `False`,
  since an abstention is itself a trustworthy decision
- if you pass an explicit `Calibration`, the verdicts it produces are kept (this is what abstention
  benchmarks measure), but the result is still `degraded` and still not `calibrated`

The CLI **and the MCP server** both read `RECALL_TRUST_MODE`. The value is matched after
`strip().lower()`, so `development`, `Development` and `  DEVELOPMENT  ` all relax the gate and
anything else is strict. A **misspelling** such as `developmnet` therefore cannot open it, which is
the property this is here for; a capital letter is not a typo, and refusing it would only produce a
strict server its operator believes is relaxed. In development the CLI prints the uncertified
threshold it is using rather than inheriting one silently, and the server logs at ERROR on every
start that its gate is open.

### What this does not protect against

Strict mode constrains what the library will *claim*. It does not verify the corpus, and it cannot
help if an operator publishes a certified artifact measured on a query set that does not represent
production traffic. A certified calibration means the binding is exact and the statistics were
computed on a labelled set; it does not mean the labelled set was a good one.
