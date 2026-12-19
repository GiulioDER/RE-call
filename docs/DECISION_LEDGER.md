# The decision ledger

Opt-in, append-only records of what the trust layer decided and why, one row per search, in the
tenant's existing audit table. Off by default; nothing about retrieval, trust, evidence, or MCP
behaviour changes when it is off, and nothing about verdicts, ordering, refusals, or the
decision to abstain changes when it is on.

## The gap it closes

`trusted_search` already assembles a complete account of every decision at the moment it makes
one: the query that triggered it, every hit's verdict, cosine and calibrated confidence, the
calibration artifact and generation that governed the thresholds, the demoted hits that lost, and
the reason it abstained when nothing won. Until now that account lived exactly as long as the
`TrustedResult` object. The aggregate counters in `recall.observability` answer *how often* the
system abstains; nothing answered *why it abstained on Tuesday*, or which calibration was in
force when it confirmed something that later proved stale.

That second question is the operationally expensive one. Studying calibration drift today means
replaying history against old generations; a decision ledger accumulates the real decisions, with
the thresholds and identities that governed each one, as a side effect of serving.

## Witness, not enforcer

The trust layer is the enforcer: strict mode refuses, degraded mode demotes, and the gate sits
above retrieval so a refusal leaks nothing. The ledger only records what that boundary returned.
Three consequences are load-bearing, and tested:

- **A ledger failure never fails the search.** Writes are best-effort: a failed insert costs one
  counter increment (`recall_ledger_write_failures_total`) and one warning per failure kind per
  process, never an exception. `tests/test_decision_ledger.py` breaks the store on purpose and
  asserts the search result is unaffected.
- **A refusal is recorded and still raised.** A `TrustRefusal` is a decision too — whether the
  strict gate refused or a dependency fault ended the call in any mode — and the
  ledger appends a `search_refusal` record and re-raises the exception unchanged.
- **Records are appended after the decision is complete.** The write happens once, on the final
  outcome (after entailment demotion, after successor promotion), so the ledger cannot become a
  step inside the mechanism it documents.

## What a record holds, and what it never holds

Records land in `recall_audit_events` — the same append-only, RLS-isolated table the write side
(generation and calibration lifecycle) has used since migration 0008 — under two event types:

| `event_type` | When |
|---|---|
| `search_decision` | the call completed with an answer, abstention, or out of scope result |
| `search_refusal` | the search raised `TrustRefusal` before retrieval: the strict-mode gate, or a `DEPENDENCY_UNAVAILABLE` fault in any mode |

The JSONB payload (`record_version: 1`) carries:

- **the trigger**: the query, bounded at 2,000 characters with the true length and a truncation
  flag recorded beside it, plus `k`;
- **the outcome** is `answered`, `abstained`, `out_of_scope`, or `refused`, with the reason or the
  `TrustFailureCode`. Decision rows also carry `decision_state`. The dashboard counts
  `out_of_scope` separately from abstentions;
- **the authority that governed it**: `calibration_id`, `calibration_status`, `generation_id`,
  `pipeline_fingerprint`, `corpus_fingerprint`, `query_set_digest`, `trust_state`,
  `failure_code`;
- **the evidence, winners and losers**: every hit's chunk id, source, file, ord, cosine,
  confidence, verdict, validity window, successor, and last-index timestamp (`indexed_at`; the
  first-write axis, `first_indexed_at`, is not recorded in record version 1). Scores are stored
  raw (unrounded, non-finite becomes null), and corpus-controlled identifiers are bounded at 512
  characters, the same reasoning as the query bound applied to the corpus author. The demoted
  hits are recorded on purpose — a ledger showing only supporting evidence is justification,
  not audit;
- **both time axes**: `valid_time` (the `now` the verdicts were judged against) and
  `known_as_of` (the transaction-time replay instant, non-null exactly when the record is about
  a reconstruction of the past), with `created_at` stamped by the database on the row. Both
  event types carry both fields. A refusal row written before refusals recorded `valid_time` has
  no such key, which means unknown; a null means the wall clock.

**Chunk text never enters a record.** References only, so enabling the ledger cannot create a
second, unguarded copy of the corpus. The query *is* recorded — it is the trigger, and the
record is unreadable without it. That deliberately differs from `TrustRefusal`, which excludes
the query because an exception leaks into every log line that touches it; a ledger row lands
only in a tenant-isolated table behind serving credentials.

## Enabling it

Per process, for the CLI `search` command and the MCP service:

```bash
RECALL_DECISION_LEDGER=1 python -m recall.cli search "your question"
```

A malformed value warns once and stays off: raising would turn a typo in an env var into a
refusal of every search, which is enforcement, and the one thing the witness must not do.

For a **stdio MCP server**, set the variable in the client's `env` block for that server (the
server's `.mcp.json` entry), not in your shell: a stdio server
launched with an explicit `env` does not inherit exported variables, and an absent variable is
simply "off", with no warning — the same silent mismatch this repository already met once with
`RECALL_TRUST_MODE`.

Per call, from the typed API:

```python
from recall.decision_ledger import DecisionLedger
from recall.trust import trusted_search

result = trusted_search(store, embedder, query, ledger=DecisionLedger(store))
```

## Reading it back

```sql
SELECT created_at, actor, payload->>'outcome' AS outcome,
       payload->>'failure_code' AS failure_code, payload->>'query' AS query
FROM recall_audit_events
WHERE event_type IN ('search_decision', 'search_refusal')
ORDER BY created_at DESC LIMIT 20;
```

The table is tenant-isolated by row-level security, so read through a connection whose
`recall.tenant_id` GUC is set, exactly as for every other table here.


## Reviewing answerability

Set `RECALL_QUERY_REVIEW_TENANTS` to a comma-separated list of exact PostgreSQL tenant names
on the CLI or MCP process serving those tenants. Leave it empty to disable collection. For a
listed tenant this enables the ledger in review mode, even when RECALL_DECISION_LEDGER is off.
Enable it only on a tenant whose operators are authorized to retain and review its queries.
The review commands use the same tenant audit table and database role. They are operator CLI
commands. Review captures use private event types so the existing search dashboard does not
list them. Configure retention before enabling collection.

In review mode the ledger screens the full query before bounding it. It withholds recognized
credentials and redacts common identifiers including email addresses, URLs, IPv4 addresses,
phone numbers and home paths. It applies its own patterns together with the shared rules: the
source policy's `secret`, `email` and `phone` rules and the hosted upload screen's token rules
(`recall_rules`). It hides what any of them reads, so a run of digits such as a card number, a
dotted date or a list of versions can be redacted as a phone number. A calendar date written
`YYYY-MM-DD`, years 1000 to 2999, is kept with its hour, and the text on each side of it is
screened as if no date stood there; a date inside a URL, an address or a path is hidden with it. A
phone number written in the form of a date is therefore kept. Regex screening can miss sensitive
wording. The review queue
admits complete queries only. A call under a caller supplied `now` or `known_as_of`, whatever its
outcome, is recorded as `historical_replay` with its query withheld. The ledger keeps chunk IDs,
verdicts and scores, and omits hit paths, successor names, corpus text and free-form reason prose.
The trust outcome, failure code, calibration identity, generation, fingerprints and time remain
available for provenance.

Every capture starts at unreviewed. A completed call records answered, abstained, or out of scope.
A trust refusal records refused. These are observations at the trust layer. In particular,
answered can precede later evidence packing or answer generation. The signed score margin is
the largest finite dense cosine among visible hits with verdict ok or low_confidence, minus
the exact certified cosine cutoff used for that call. Structural hits and other verdicts do
not enter that calculation. The margin can disagree with the observed decision. A refusal,
a missing applicable cutoff, or a call without an eligible dense hit has no measured margin.
This margin is a sampling signal. It is independent of evidence judgments.

### Sample and label

In a private shell connected to the appropriate database:

```bash
recall --tenant example calibration query-review sample --band above --calibration CAL_ID --include-query
recall --tenant example calibration query-review sample --band below --calibration CAL_ID --include-query
recall --tenant example calibration query-review sample --band unmeasured
recall --tenant example calibration query-review record --reviewer reviewer-01 --human-reviewed private-reviews.json
recall --tenant example calibration query-review sample --reviewed --include-query
```

Each signed band orders by distance from the cutoff. The recent band also includes farther
examples and cases without margins. Sample both sides within a single calibration and review
cases outside the cutoff band for controls. Keep the sampling rule with any resulting evaluation.
The next pending batch omits reviewed cases. Use limit and offset to page through reviewed output
while the set is stable. Query text is emitted only with include-query. Keep query-bearing output
and input files private, subject to the source tenant's retention and deletion policy.

A record input is an array of up to 1,000 objects:

```json
[{
  "event_id": "evt_example",
  "label": "in_domain_near_miss",
  "review_ref": "review-001",
  "call_ref": "trace-001",
  "corpus_ref": "snapshot-001",
  "evidence_refs": ["scope-check-001", "chunk-001"]
}]
```

The reviewer verifies the original request was a genuine use of RE-call, the authorized corpus
and request scope at that time, and the evidence for the label.

* **answerable** means evidence in that corpus and scope supports the requested answer. Record
  supporting chunk or source references. An abstention can still belong to this class.
* **in_domain_near_miss** means the question fits that corpus and scope and seeks information the
  reviewer could not substantiate after checking relevant material. Record the related evidence
  and the check for the missing fact.
* **off_topic** means the question falls outside the intended domain. Record the corpus or scope
  evidence that establishes that boundary.
* **unreviewed** covers insufficient evidence, uncertain provenance, ambiguous wording, and
  withdrawals of earlier labels.

The references are opaque IDs pointing to private evidence kept in the same authorization scope.
Use a new review reference when correcting a label. Repeating an identical batch is idempotent.
Generated probes, paraphrases and automatic model judgments belong in separately identified
evaluation data. A real user or agent call can still contain a generated probe. Check the original
interaction before adjudicating. For paraphrase evaluation, keep each paraphrase with its original
call ID and split by the original question so variants cannot cross training and evaluation sets.

### Archive intake and expiry

Use the import command on the source side with the original tenant, only for records whose
original use, scope and retention can be established. Supply a private JSON array of row_ref,
observed_at, query, and k, with an optional client ID. Use the original timezone-aware call
time or its calendar date when only the date was recorded. Date-only intake preserves that
precision and computes expiry from the earliest possible instant for the date. Use null if the
caller omitted k. The archive reference identifies a private manifest or checksum and the row reference locates
one record inside it. Intake applies the live redaction rules. It starts at unreviewed and carries no
original decision or score. A later replay's outcome belongs to that replay only.

```bash
recall --tenant example calibration query-review import --archive-ref manifest-001 \
  --genuine-calls --retention-days 30 private-calls.json
```

Expiry is measured from the original call. Set retention-days to the source policy or 30,
whichever is shorter. Expired calls are skipped. A repeated archive reference and row reference
cannot create a second observation. For historical decision-ledger rows with legacy raw text,
review origin and source policy before any private archive extraction. The Ask RE-call question
log is an owner-local UI log with its own redaction, expiry and capacity. A question and UI outcome
alone cannot establish a specific RE-call call and its request scope.

Run deletion as the database retention role, using the existing tenant-scoped operator process.
The review commands enforce a 30-day maximum visibility window. Storage expiry also needs the
scheduled deletion below. Run it within each approved tenant scope and shorten the live window
where the tenant policy requires it. Purge expired observations before deleting their review
receipts. Apply equivalent expiry to any extracted private review files.

```sql
DELETE FROM recall_audit_events
WHERE tenant_id = current_setting('recall.tenant_id')
  AND payload->>'review_version' = '1'
  AND event_type IN ('search_review_decision', 'search_review_refusal', 'search_review_archive')
  AND (created_at < now() - interval '30 days'
       OR (event_type = 'search_review_archive' AND (payload->>'expires_at')::timestamptz <= now()));

DELETE FROM recall_audit_events r
WHERE r.tenant_id = current_setting('recall.tenant_id')
  AND r.event_type = 'search_answerability_review'
  AND NOT EXISTS (
    SELECT 1 FROM recall_audit_events d
    WHERE d.tenant_id = r.tenant_id AND d.event_id = r.payload->>'decision_id'
  );
```

## Limits, stated rather than implied

- **Best-effort means missing rows are possible.** A dead database, a schema predating
  migration 0008, or a revoked grant loses records silently apart from the counter and the
  first warning. If the audit trail is compliance-mandatory rather than operational, this
  mechanism is not sufficient on its own.
- **No cryptographic custody.** Append-only is enforced by the code surface (the store exposes
  no update or delete for audit events) and by grants, not by hashes or signatures. A superuser
  can rewrite history.
- **The write is synchronous, on the search path.** It runs after the decision completes and
  before the call returns — in the MCP service, inside the admission slot — so with the flag on,
  ledger latency is search latency: one INSERT per request when healthy, and up to the store's
  single reconnect-retry when the database is degraded. Failure cannot fail the search; slowness
  is the cost that remains.
- **The table grows without bound while the ledger is on.** One row per search, typically a few
  KB of JSONB plus two index entries, in the same `recall_audit_events` table the generation and
  calibration lifecycle writes to. The library ships no retention mechanism on purpose (append is
  the only verb on its surface), so retention is the operator's, outside the library — for
  example, on a schedule:

  ```sql
  DELETE FROM recall_audit_events
  WHERE event_type IN ('search_decision', 'search_refusal')
    AND created_at < now() - interval '90 days';
  ```

  Watch `recall_ledger_records_total` against `recall_ledger_write_failures_total`: together they
  are the write rate and the loss rate, and the failure counter alone cannot tell you either.
- **It witnesses observation, not omniscience.** A record proves what was retrieved, judged,
  and refused under which authority — not that the corpus contained everything relevant. If the
  world changed and nothing indexed the change, the ledger holds a flawless account of a
  decision that was already wrong. That gap belongs to indexing and drift detection, not to the
  record.

The record's shape follows the "reasoning ledger record" pattern described by K. W. Alger
(dev.to, 2026): trigger first-class, authority provenance, losing evidence preserved, bitemporal
axes, and mechanisms (revalidation, retrieval obligations) kept outside the record itself.
