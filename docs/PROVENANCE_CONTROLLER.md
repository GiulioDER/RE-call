# Deterministic provenance controller

The provenance controller is the write authorization boundary for structured RE-call facts. It is
not the existing retrieval trust gate and it is not the human-reviewed corpus rewrite path.

## Contract

`recall_evidence` returns compact `EvidenceCard` records. A card contains a stable `card_id`, the
source and source digest, valid time, recorded time, tenant and generation lineage, trust and
calibration identity, rank, authored links, and deterministic structured facts. The model may cite
the card ID, but it cannot supply or alter any of those fields at application time.

`recall_apply_fact` accepts one `AtomicFact`, card IDs, and a request ID. It re-resolves each card
from the durable tenant-scoped card projection, checks the active tenant and generation, checks the
current source digest, and requires a certified `ok` card with a structured fact matching the
requested claim. Arbitrary prose is not sufficient for an automatic write.

Cards without structured support are not classified as usable write evidence, even when their
retrieval hit was otherwise trusted. The evidence path omits those cards, and the controller treats
an absent or unusable support record as `UNSUPPORTED_CLAIM` before any ledger append.

`cards_from_trusted_result` preserves each `ok` hit's original retrieval rank while omitting hits
without usable structured support. `recall_current_facts` and `recall provenance current` expose the ledger projection. They return
only facts that are asserted, valid at the requested point in time, and not hidden by a successor
then.

A successor hides only the assertions recorded before it (so a value asserted again after its
successor is current again), and only while the successor's own fact holds: a successor dated
from next quarter leaves today's value current, and once a bounded successor expires the old value
is current again (the window rule, owner decision 2026-10-21). What hides a successor hides what
it hid, each inside its own window. A claim conflicts with a value only where that value is in
force inside the claim's window, judged as if the claim were already recorded, and the controller
and every ledger refuse on that one rule (`unresolved_conflicts`). A predicate is single-valued
unless the fact declares a `cardinality` (`set` or `event`) or the predicate is a known set-valued
or event predicate (`DEFAULT_PREDICATE_CARDINALITY`, for example `email`); two values of a
set-valued or event predicate never conflict.

For an offline local corpus, `recall provenance apply --sqlite-path PATH --source-root ROOT`
uses the SQLite card and fact stores. `--source-root` is mandatory in this mode; each card source
is resolved beneath that root and hashed again before authorization; without `--sqlite-path`,
`--source-root` is refused, since no other path reads it. `apply` creates the file; `recall provenance
current --sqlite-path PATH` refuses one that does not exist or holds no fact ledger. PostgreSQL remains the default
CLI backend. The MCP service uses PostgreSQL, or, on a lite `sqlite:///` store, the ledger and cards
kept in that file (`recall.lite.facts`), with the same event ids and projection. On either managed CLI
backend, apply honors `RECALL_SOURCE_POLICY_FILE` using the CLI caller's retrieval context.
Evidence can support an apply only if the caller can read its whole source. Invalid policy or
access context configuration stops apply before opening the managed store.

The low level ledger adapters also require a single use permit minted by the controller. A direct
ledger assertion without one is refused. The permit guards against accidental direct appends by
in-process code; it is not a boundary against code that imports the controller module, which can
mint one. That boundary is the controller database role and the protected append functions
described below.

Before application, the service also rebuilds source-derived card fields from the current
generation. A changed source identity, validity window, structured fact, authored link, or
malformed source record changes the card identity and fails closed. Rank and calibrated trust are
retrieval-time fields bound to the immutable card projection. They are not recomputed from a card
ID alone because rank requires the original retrieval context; a changed generation must instead
produce a fresh evidence search.

The decision code vocabulary is fixed: `APPLIED`, `DUPLICATE`, `CARD_NOT_FOUND`, `CARD_TAMPERED`,
`SOURCE_CHANGED`, `VALIDITY_EXPIRED`, `VALIDITY_NOT_STARTED`, `GENERATION_MISMATCH`,
`LINEAGE_MISMATCH`, `TRUST_UNAVAILABLE`, `UNSUPPORTED_CLAIM`,
`CONTRADICTION_WITHOUT_SUPERSESSION`, `FRESH_SEARCH_UNAVAILABLE`, `FRESH_SEARCH_INSUFFICIENT`,
`LEDGER_UNAVAILABLE`, `MATERIALIZATION_UNAVAILABLE`, `REQUEST_ID_REUSED`,
`REQUEST_ID_RESERVED`, `CONTRADICTS_OBSERVATION` (returned, never recorded; see
[Observations](#observations)), and the codes of the events forget, generation gc and withdraw write:
`SOURCE_FORGOTTEN`, `SOURCE_REMOVED` and `WITHDRAWN`.

A request id names one application, a fact on a set of cards. Reusing it for another fact is
refused `REQUEST_ID_REUSED`. The same fact on the same cards as a recorded assertion is the
request sent again: it is answered with the recorded event as `DUPLICATE`, without revalidating
the evidence or the conflict set, so a retry after the memo changed, the card expired or a later
value superseded it still learns that its fact was applied. The same fact on other cards (an
original that a fresh search completed) passes normal revalidation and authorization, and the
ledger then answers it as `DUPLICATE` or refuses it `REQUEST_ID_REUSED`. For the same fact, a
recorded refusal instead replays its original decision before comparing cards; a corrected
attempt needs a new request id. An id of a form the ledger mints for its own events (ending
`:supersession`, or starting `retraction:`, `withdrawal:` or `stated:`) is refused
`REQUEST_ID_RESERVED` before the ledger is read. Neither refusal is recorded: the id already names
another event, or belongs to one the ledger will write.

With a source policy (`recall_mcp.provenance.apply_fact_memory`), a card is the caller's to cite
only when its memo is readable whole: allowed, with no redaction, the rule current facts are listed
by. A cited card the caller may not read is refused `CARD_NOT_FOUND`, as a card that does not
exist. So is a request id whose recorded event cites such a card, before any replay: it is
answered with no event and records nothing, so a resend never reveals an application or refusal
that cites a memo the caller may not read. A recorded refusal that cites no card (a request whose
cards were not found, a ledger outage, a failed fresh search) is still replayed to whoever sends
its id. An access context for another tenant is refused with `PermissionError`
before anything is read.

The check covers the cards a request cites, not the conflict set. Contradiction and supersession
are judged on the tenant's whole history, so a `CONTRADICTION_WITHOUT_SUPERSESSION` or `DUPLICATE`
answer can tell a caller, who holds a readable card supporting a guess, that a memo they may not
read states another value or the same one (`docs/SECURITY_MODEL.md`, Known gaps). Supersession is
judged the same way: a readable card whose `supersedes:` link names a memo the caller may not read
retires that memo's fact. Narrowing the
conflict set to readable memos would let two callers hold contradicting facts, so it is left as
documented rather than changed.

The MCP request shape is `{claim: AtomicFact, evidence_card_ids: string[], request_id: string,
writer: string}`. The response shape is `{allowed: boolean, decision_code: string, request_id:
string, fact_id: string, retried: boolean, detail: string, event_id: string|null,
evidence_card_ids: string[]}`. `AtomicFact` contains `namespace`, `subject`, `predicate`,
`object`, optional object `context`, and optional ISO 8601 `valid_from` and `valid_until`.
`EvidenceCard` contains its canonical `card_id`, chunk and source identity, source digest,
validity and index timestamps, tenant and generation IDs, pipeline and corpus fingerprints,
calibration status, trust state, verdict, confidence, rank, authored links, support references,
structured facts, and schema version. Card payloads are server created and are not accepted as
authorization input.

## Conflict policy

Facts are canonicalized with stable JSON and Unicode NFC normalization. Current fact listing groups
assertions by canonical value before comparing groups, so repeated assertions of the same value do
not create pairwise comparison work. Two facts conflict when
namespace, subject, predicate, and context match, object values differ, validity intervals
overlap, and they are not both of one multi-valued cardinality. Values differ as an observation
compares them ([Local probes](#local-probes)): `5432` and `"5432"` are one value, so two memos that
write it both ways do not contest each other. Each stays a fact of its own in the listing, one may
supersede the other, and superseding either supersedes both. A fact repeating one already in
force is a DUPLICATE when it adds nothing; one that names a fact to supersede which the earlier
assertion did not is recorded anew. A conflicting fact is accepted only when an authored
supersession link names the prior fact, prior card, prior chunk, or prior source, or when what
it names already hides the prior value wherever the new fact holds. Model-inferred links are
never authorization evidence.

Predicates are single-valued by default. A fixed table makes a few multi-valued
(`DEFAULT_PREDICATE_CARDINALITY`: `email`, `phone`, `alias`, `citizenship`, `author` and similar,
and lower-cased Wikidata ids such as `p27` and `p50`, are `set`; `visited`,
`attended` and similar are `event`), and a fact may declare its own `cardinality`. Two values
conflict unless both are `set` or both are `event`, so declaring `set` cannot slip a second
value past a single-valued one. Multiplicity is never inferred from retrieval output.

## Ledger

`recall_fact_ledger_events` is append-only and tenant-isolated. It stores asserted, superseded,
retracted, withdrawn, rejected, and abstained events, including immutable evidence-card
snapshots. Current facts are a
projection over the event stream, so generation garbage collection cannot remove the provenance of
an applied fact.

PostgreSQL is the production adapter. `SQLiteFactLedger` is the durable local adapter and
`SQLiteEvidenceCardStore` provides the matching durable local card projection. On a lite
`sqlite:///` store the MCP service uses `LiteFactLedger` and `LiteEvidenceCardStore`
(`recall.lite.facts`), which keep the same tables in the store's own file and mint PostgreSQL's
event ids. `InMemoryFactLedger`
and `EvidenceCardStore` are deterministic test adapters. Evidence cards are persisted in
`recall_evidence_cards`; applied facts retain card snapshots in
`recall_fact_ledger_events`. Database application serializes on the canonical conflict key and
uses the same tenant boundary as the chunk store.

`recall_fact_materialization_outbox` stores an immutable snapshot of every authorized event that
has a downstream materializer. Delivery state is separate from the append-only fact ledger, with
short leases, retry attempts, and failure diagnostics. `MaterializationRecovery.run_once()` claims
bounded pending work and retries it without re-running fact authorization. It claims the least
attempted events first, and the oldest first among equals, so events that keep failing do not hold
back newer ones. Deliveries are therefore not in ledger order: an older event that failed can arrive
after a newer one, and a materializer must not let the later arrival win. Compare the events'
`created_at`, or read the ledger's current facts. A process crash after
claiming is recoverable when the lease expires. The controller enqueues and claims the event before
calling the materializer, so a successful replay never creates a second fact event.
An outbox of your own must give every event it claims a `lease_token`, and implement
`leased_event(event_id, lease_token)`: the event as it stores it now, or None when that token holds no
lease on it. `MaterializationRecovery` refuses an outbox without them.
An event ID names one immutable snapshot: re-enqueueing that ID with a different tenant or event
payload is refused by the durable outbox adapters. For a tenant that had a redaction, the PostgreSQL
outbox, and a `SQLiteMaterializationOutbox` in a lite store's own file, also refuse an event the ledger
does not hold as given: an event read before the erase would put the value back. An enqueue on
PostgreSQL takes the same conflict key locks as an erase of its fact, so it waits for one that is
running. A role that cannot read `recall_fact_redactions` queues without this
check: renew its grants with `recall schema grants` (below).

If a process crashes after the ledger commit but before the outbox insert, a recovery job calls
`MaterializationRecovery.reconcile(ledger.events)`. It re-enqueues the immutable events of the types
the materializer names in its `materializes` attribute (asserted events when it names none) in
canonical order and then runs the same bounded delivery pass. This closes the delivery gap without
granting the recovery job authority to assert facts. Read `ledger.events` immediately before the
call: if facts were erased since the read, `reconcile` raises `ValueError` at the first event the
erase changed, and delivers nothing (a SQLite outbox in a file of its own cannot check). Read the
events again and repeat the call. The pass reads each event from the outbox again when its turn comes,
and skips one it no longer holds the lease of. So an event erased while the pass runs is not delivered,
one that lost only an evidence card never arrives with that card, and the rest of the pass goes on. The
one being delivered at that moment may still arrive with what was erased; if the erase took the event
from the outbox, it is not counted, and if another worker has queued it again by then, the pass ends
with `ValueError`. A pass over a SQLite outbox in a file of its own cannot see the erase. Reopen a
`SQLiteFactLedger` that was held open before each `reconcile(ledger.events)`: its `events` do not show
what another handle committed since it loaded them.

The preregistered deterministic fixture is runnable with
`python -m benchmarks.provenance_controller_eval --out results/provenance_controller_eval.json`.
It exercises current, stale, changed, cross-lineage, absent support, supersession, duplicate,
fresh-search, outage, materialization, and concurrent-conflict cases and reports the safety and
latency metrics declared in `docs/preregistrations/2026-09-04-provenance-controller.md`.

The PostgreSQL controller path uses `apply_assertion_with_outbox`, which commits the fact event and
outbox snapshot in the same transaction. Reconciliation remains necessary for legacy or external
writers and for the SQLite adapter, whose standalone local connections cannot share a transaction.

For production least privilege, generate serving grants with
`recall schema grants --role recall_server --strict`, generate separate controller grants with
`recall schema grants --role recall_fact_writer --controller`, and set `RECALL_FACT_WRITE_DSN` on
the controller process. The serving role always receives read-only ledger, card, and outbox
access, so a raw SQL connection using the serving DSN cannot append a fact event. The controller
grants also cover migration 0029's `recall_redact_fact_values`, through which `recall_forget`
erases fact values (below), and migration 0046's `recall_erase_tenant_facts`, through which
`recall provenance erase` does; re-run them after applying either. Migration
`0022_provenance_protected_append.sql` removes raw `INSERT` from the
isolated controller role as well. Its ledger and outbox appends go through owner-controlled
`SECURITY DEFINER` functions with a tenant-context check, while outbox delivery updates remain
available to the controller worker. The functions are revoked from `PUBLIC` and exposed only by
the generated controller grants. This protects the table boundary; the controller role remains a
trusted deployment credential and must be kept separate from model-facing serving credentials.
MCP fact tools use the validated settings captured by the server. With a separate fact writer DSN,
MCP verifies that both connections resolve the managed fact schema in the same PostgreSQL database
before opening the fact backends. On both connections, every managed fact relation that exists
must resolve in the `public` schema; a deployment that keeps them in another schema is refused.
Use a single explicit target in each DSN, with matching host or host address, port, and database
name. Use explicit connection fields in place of a libpq service.

The headless wizard also accepts an optional `fact_write_dsn` config key. When it is present, the
wizard verifies that it reaches the same database through a distinct controller role, requires the
serving and migration connections to be distinct as well, applies read-only serving grants and
controller grants over the migration connection, creates the controller login role when it is
absent, and carries the controller DSN into each registered MCP server. Existing roles are never
silently altered, and a role that cannot log in is refused. The key is excluded from resumable
corpus identity, so changing credentials rewires the deployment without rebuilding corpus
generations. The interactive question surface offers this as an optional field for existing
PostgreSQL installs; leaving it blank preserves legacy single-role behavior. Operators can also add
it to a saved wizard JSON or use the grant CLI for an explicitly managed deployment.

## Materialized current facts

A read used to decode and resolve the tenant's whole history, and a write's conflict check did so
twice more. Migration 0030 adds three derived tables
(`recall.fact_current`): `recall_fact_current_events` files every ledger event under the conflict
key it bears on, `recall_fact_current` holds one row per effective interval of each applied
assertion that no retraction or withdrawal takes back (its own window less the windows of the
successors that hide it, so a retroactive correction splits an open-ended fact into two rows), and
`recall_fact_current_state` marks a tenant whose tables may not answer. They hold ids and
hashes only, never a fact value. The rows of a key are computed by the ledger's own rule functions
over that key's events, so the tables are always rebuildable from the ledger.

`current()` and the conflict check (`ProvenanceController` through `conflict_history`, and each
ledger's `apply_assertion` under the key's lock) read the tables only when, in one snapshot, they
file every event the ledger holds for the tenant and every id they name still resolves; otherwise
they replay the history, which is the definition the tables must equal. A lag falls back to replay
rather than failing closed because the replay can never answer differently, and a lag is routine:
an older build writing the same database feeds nothing. `PostgresFactLedger` and `LiteFactLedger`
materialize what each append wrote inside its own transaction, in a savepoint, so a materialization
failure leaves the tables behind and never fails the append. `recall provenance rebuild` rebuilds a
tenant from its ledger; `--reconcile` files only what the derived tables lack. On PostgreSQL,
reconciliation uses bounded batches of direct repairs and preserves external materializer delivery
state; `--check` reports. An event that names a fact of another
conflict key, which no write path produces, puts the tenant in replay for as long as the ledger holds
that event: a rebuild derives the same answer from it again. On
PostgreSQL, an application that arrives during a rebuild waits for it, up to `ERASURE_LOCK_WAIT_S`
(300 seconds), before it takes the erasure lock (below). Past that it goes on, and is refused
`LEDGER_UNAVAILABLE` if its conflict check then waits for the rebuild longer than the ledger's
statement timeout (15 seconds by default). A rebuild that starts after the wait can still refuse it
in the same way.

On PostgreSQL these waits also last up to `ERASURE_LOCK_WAIT_S`, whatever the statement timeout: an
application, a forget's retraction or an outbox enqueue that waits for the writer holding its request id
or conflict key, and an erase or a rebuild that waits for a running rebuild.

The tables are writable by the role that appends the ledger (the controller role, or the single
role of a non-strict install), so an edit to them changes what a read returns without leaving a
trace in the append-only ledger. That grants no new capability: the same role can append any
assertion through the protected function, which checks an event's shape and not its authorization.
It does remove tamper evidence, which `recall provenance rebuild --check --verify` restores on
demand: it recomputes every row from the ledger in one snapshot, compares, reports the ids that
differ, and exits 1 on a difference. A strict serving role can only read the tables.

## Forgetting erases fact values

The ledger is append-only, and a fact applied from a memo used to keep its value in it after the
memo was forgotten. Since migration 0029, `recall_forget` (CLI, MCP, and the assistant's
`recall_forget_memo`) and `recall_withdraw` erase it, in `recall.fact_redaction`, after the retraction it appends.
A forget retracts a fact when no remaining memo supports a statement of it still in force; a statement another
value has replaced over its whole window is no support, nor is a DUPLICATE that repeats it.
It then retracts the replaced statements of the fact whose own memos are all gone too, so withdrawing the
replacement does not list them again.
One exception: a replaced statement that a remaining memo's DUPLICATE repeats, with any on its evidence
card, is retracted only once that memo is forgotten too.
`facts_retracted` counts the facts this takes off the ledger's listing for every date, so a replaced
statement counts none.
A memo that generation gc removed states its facts again when it returns, except a value another had replaced
over its whole window: that one is recorded again only once the replacement is withdrawn, and the withdrawal
(`recall withdraw`, `recall_withdraw`) records it before it returns; when that record fails or is interrupted,
running the same withdrawal again records it. A keyed `recall_withdraw` sent again with the same
`idempotency_key` returns its stored receipt instead, so there a new key or the next stated reconcile records it.
The erasure then follows these rules:

- Every evidence card citing a forgotten memo, in `recall_evidence_cards` and inside every ledger
  event, becomes a marker keeping only its tenant, generation and memo name.
- On a lite store and the legacy table a card is decided by the memo its chunk belongs to, stored or
  recorded, and by its name only when the store knows nothing of the chunk: a card citing a
  chunk the forget erased counts as forgotten even when another root still serves a memo under
  the same root-relative name, and the forget records the erased chunk ids first, so a re-run
  after a failure completes the erasure. The memo's full source path completes it. While the memo stays
  gone, so does a file name recorded for it that no other memo has or had. One that another memo has or had
  completes it only if it is the name the memo had when it was erased, and a card cited it or the call gave
  it, or, for a memo already pruned then, a recorded name a card cited; under a source policy the caller must
  also be allowed every memo recorded under it, as for a card a redaction left, below. A name only the card
  holds does not complete it, except for some memos an older release removed. Under a source policy these rules
  do not all hold for an erasure that RE-call 0.19.2 or older left unfinished: see the known limits in
  [SECURITY_MODEL.md](SECURITY_MODEL.md#source-policy-operation-purposes). A generation store reads chunks one
  generation at a time, so there a card is decided by its memo name, and a namesake under another root keeps it.
- A memo deleted from disk and pruned by an index is not forgotten. On those same stores the index
  records the chunk ids lost under the memo's own absolute source, for a deleted memo and for a memo
  indexed again with fewer chunks, so a card citing one stays evidence until its own memo is
  forgotten. It records the memo's file names with them, as an erasure does. An index run from another
  folder, which gives the memo another file name, records the name it loses. Rows another root held for
  the same project file are not recorded. On the legacy
  PostgreSQL table, with `RECALL_FACT_WRITE_DSN` set, an index that prunes a memo, makes one lose
  chunks or changes its recorded file name connects with that DSN, and stops with the rows kept if it
  is refused, cannot be reached or names another database.
- A pruned memo that no card cites is named only by its absolute source: forgetting it so deletes the
  stored tool receipts naming that source. One a card cites is named by its root-relative name too,
  when no other memo is served under that name, was forgotten under it, or was pruned, erased or
  renamed while it had it, cited or not (owner decision 2026-11-07). Any of its recorded names will do,
  not only the one the card cites; a withdrawal by any of them also takes back what the memo superseded.
  A name only cards hold decides no fact, except for some memos no longer indexed, mainly those an older
  release removed.
  A card a redaction left holds a name and no chunk, so a withdrawal by any memo that had the name can
  take back its fact on every store. Under a source policy a file name does so only when a memo is recorded
  under it and the caller may erase each one, by its path or, for a forgotten memo, by every name recorded for
  it; [SECURITY_MODEL.md](SECURITY_MODEL.md#source-policy-operation-purposes) gives the check, what it
  leaves out of reach and its known limits. On a generation store a source policy does not separate memos that
  had the same name: allow the `erasure` purpose only to callers who may erase all of them.
  On a lite store and the legacy table, a name that two memos no longer
  served carried erases the facts of neither: use the absolute source. On a generation store, once no stored
  memo has the name, it erases the facts of every memo that had it, with no note, and an absolute source does
  not separate them. On the other two stores, whenever a name the call gives is
  or was a memo's, by the records or by a card, and a fact or saved evidence citing that memo stays, the
  message says so and asks for the full source path, whichever name the card cites. That includes a name an
  index took from a memo still stored, and a name whose served memo the call erases while another
  memo that had it keeps a fact or saved evidence. A call whose fact step failed asks for a repeat instead. Under a source
  policy that may deny the caller one of the memos that had the name, the message is the one for an
  unknown name, since the note would tell that the memo exists. On every store, a
  withdrawal refuses a name that several memos have or had when one whose `supersedes:` was in effect is no
  longer served. A forget or a withdrawal also refuses a name that several memos had and none has now while one
  of them still waits for a person: it was pruned from a lite store or the legacy table while its `supersedes:`
  waited, and has not been erased or indexed again since. The refusal says the name is ambiguous and lists
  the sources, under a source policy only to a caller who may erase each by its path; any other caller is told only
  that the name is not authorized (see [SECURITY_MODEL.md](SECURITY_MODEL.md)). An erasure that failed
  after the deletion can be refused by that name when it is repeated: use the absolute source. Any other
  name that one served memo alone carries stands for that memo, whose facts are erased. On a generation store that refusal
  sees a memo no generation holds any more only by a name it was erased by, a name a fact cited when it was erased, or its
  last name if its `supersedes:` was in effect. On the other two stores, a name a stored memo had before an index
  renamed it erases neither that memo nor its facts, whether or not another memo had the name: use the
  absolute source. A memo pruned or erased by a release that
  did not record file names counts only when a card cites it or a forget recorded that name; so does one
  such a release indexed again under another name, stored or not. Beside a memo that still waits for a
  person, or in a withdrawal one whose `supersedes:` was in effect, a card does not make it count: see the known limits in
  [SECURITY_MODEL.md](SECURITY_MODEL.md#source-policy-operation-purposes). A memo pruned before 0.15.0 left no record
  at all, so the name its fact cites erases that fact even when another memo had the name.
- A withdrawal of a memo whose rows are gone, with no record of its chunks, cannot find a fact that
  cites it under a name the call did not use. Its message names each such memo as the caller did,
  whatever other memos the call withdrew. On a generation store, which keeps no such records, it does not.
- A fact value is erased when every card on every event holding it (asserted, DUPLICATE, rejected,
  abstained, and a `superseded` event written by an older SQLite ledger) cites a forgotten memo:
  its payload becomes `{fact_id, redacted, redaction_id}`. A value another surviving memo states stays.
- On a lite store and the legacy table, another memo's erasure whose fact step failed can leave cards of the
  same fact. A forget or withdrawal that takes that fact back also erases those of them whose chunk supports
  no statement that still stands. The others stay: repeat that memo's own erasure. A generation store
  records no chunks, so there each card is decided by its memo name.
- When a forget erases a fact that supersedes another, its marker keeps the fact's `valid_from`
  and `valid_until`, each only when the fact had a value for it (migration 0043, owner decision
  2026-12-18). The window bounds what the fact, as a successor, hides: an erased successor still
  hides what it superseded inside its own window and nowhere else, so erasing its value does not
  change when the fact it superseded is current. Only a successor whose window the projections read
  when it is erased keeps it: the marker of a fact that supersedes nothing, of a refusal or
  abstention, and of a successor already withdrawn when it is erased keeps none. A DUPLICATE of
  such a successor keeps its own, because it takes the successor's place if the successor is
  withdrawn, even after both values were erased. A successor withdrawn after a forget erased it
  keeps the window on its marker, which nothing reads any more, until `recall provenance erase`.
  `recall provenance erase` keeps no window on any marker, and rewrites a marker an earlier forget
  left with one to the bare marker of the same fact id: it erases every value, so no fact is left
  for a window to bound. A marker written before migration 0043 (on a lite file, before the version
  that ships it), or by an earlier version after it, has no window. The window cannot be recovered:
  the erased fact itself still hides what it superseded at every instant.
- Every id that hashes erased content (fact, card, event and request ids) is replaced by a fresh
  random one, consistently, so a retraction still pairs with its assertion and every projection
  lists what it listed before. Unkeyed hashes would leave a low-entropy value (a four-digit code)
  recoverable by enumeration.
- A `retracted` or `withdrawn` event names its assertion by event id, and its own id hashes that
  name, so both follow the renamed assertion; a `superseded` event follows its holder.
- A `supersession_links` entry that a surviving memo's card holds is kept as written. A memo that
  named an erased fact by its fact id therefore still carries that id, which hashes the erased value:
  forget that memo too. Editing it is not enough: its earlier card and its ledger event keep the id.
- Replay receipts whose result names an erased id, or an erased memo as a whole JSON string
  value (its card name or its absolute source), are deleted; a receipt that mentions the memo
  only inside a longer string is kept (owner decision 2026-11-07). A card name counts only when
  the name itself is erased: a card erased by its chunk while another root still serves its name
  leaves receipts naming that name, which the surviving namesake shares, and only its absolute
  source deletes them (owner decision 2026-11-07, CCA BUG-002 of run 20261106T121445Z). A tenant
  erase deletes every receipt, also when no value is left to erase. One row per redaction is
  appended to `recall_fact_redactions`; on PostgreSQL every tenant erase appends one.
- `recall_apply_fact` writes its receipt after the fact is committed, so an erasure can come between
  the two. The receipt is stored only while the ledger and the card table still hold the event and
  card ids it names and, on PostgreSQL, no erasure is running. Otherwise the caller gets its answer,
  no receipt or Redis copy is kept, and the same `request_id` can be sent again. A refusal the ledger
  did not record keeps no receipt at all, because no event of its own says whether its fact was erased.
- A receipt of `recall_report_use` or `recall_report_stale` that names a memo is stored only while
  no forget or withdrawal has recorded that memo (by its stored source), unless the store serves it
  again, and, on PostgreSQL, while no erasure of the tenant is running. Otherwise the caller gets
  its answer, no receipt or Redis copy is kept, and the same key can be sent again. A stale report
  that only the local queue took names its memos by file, so the check for a forgotten memo can miss
  it, and its receipt is then kept unless, on PostgreSQL, an erasure is running. If writing the
  receipt fails with an error, nothing is cached and a reserved key stays reserved until its
  reservation expires. [API.md](API.md) says what a retry does in each case.
- The receipts of `recall_index` and `recall_ingest` leave `ambiguous_references`, the list that
  names memos, empty. They are therefore stored without this check, also while an erasure runs.
- The materialized current facts are rebuilt from the rewritten ledger in the same transaction.
  A PostgreSQL tenant erase with no ledger or card rewrites may keep the existing projection.
  Under the exclusive tenant lock, it derives the projection from the ledger, compares every filed
  event row, and checks that neither side has current intervals or replay state. Receipt,
  observation, and delivery cleanup still runs.
  A read would replay rather than trust rows naming ids that no longer resolve, but those ids hash
  the erased values, so leaving them would leave what the redaction removes.
  An erased fact has no conflict key of its own; its assertion stays filed under the key of the
  facts it superseded, and an event naming the erased fact (its retraction, its withdrawal) is
  filed under that key too, so the key's history still sees the successor taken back.

The tables stay append-only: their triggers refuse every DELETE and every UPDATE except one made
while the transaction-local `recall.redaction` setting (on a lite file, a row of
`recall_redaction_session` that exists only inside the redaction transaction) names a redaction,
changing only what a redaction erases into the marker shape. On PostgreSQL the setting counts only
for the table's owner, and the only functions that raise it as the owner are `recall_redact_fact_values` and
`recall_erase_tenant_facts` (migration 0046), which a tenant erase runs and which calls the first, so a role
granted UPDATE on the outbox's delivery columns cannot raise it for itself. Nor does `recall_redact_fact_values` take
the controller's plan on trust: it derives which fact and card ids the plan replaces and refuses any
row that is not exactly what those replacements make of it (an event renamed although its value is
not erased, a superseded id remapped). It refuses a tenant erase that leaves the tenant a fact value,
an evidence card or a kept window, or that does not delete the replay receipts (migration 0044). It also
refuses one that leaves an observation unerased whose value equals a value it erases (migration 0046). That
check covers equal texts, equal numbers, `true`, `false` and null, and a number against a text only when the
text is the number's own spelling. Finding lists, objects and other spellings is left to the client's plan. It
also rebuilds each outbox snapshot from its rewritten ledger
row, the only change of a snapshot the outbox's trigger takes. A delivery's recorded error may quote
the value, even when the delivery is another event's, so on PostgreSQL and lite the same transaction
clears every delivery error of the tenant. The events stay queued, and their next failure is recorded again.
A materializer that is delivering an event at that moment may still fail with an error that quotes
the value. The transaction therefore leaves a fixed note as the error of every event that a worker has
claimed, and `mark_failed` keeps the note instead of the error it is given, even when the delivery itself began after
the erase. `mark_applied` and the next claim of the event remove the note, so a later failure is recorded
as usual. A worker of RE-call 0.18.0 or earlier overwrites the note: stop it before the erase.
On PostgreSQL one window remains: an event queued while the erase is committing, and delivered before that
commit, can still record an error that quotes the value. The tenant's next forget that erases something
clears it.

A lite redaction deletes, in its own transaction, every queued event of the tenant in a
`SQLiteMaterializationOutbox` kept in the store's own file that the rewritten ledger does not hold
exactly as queued, its recorded error with it, whatever its delivery status. The delivery is
dropped, and a delivery in flight ends as a lease another worker took over: `mark_applied` and
`mark_failed` raise `ValueError`. The event being delivered during the erase may still reach its
materializer, and so may every event a worker of your own had claimed, unless it delivers what
`leased_event(event_id, lease_token)` returns at that moment instead of the claimed copy. `reconcile(ledger.events)`
queues the rewritten event, under its new id when the value was erased, so a materializer may be
given an event again in its redacted form. The outbox's triggers refuse every other DELETE
statement, and every UPDATE of a queued event, and skip an `INSERT OR REPLACE` of one, as the
`recall_evidence_cards` trigger skips one of a card. A file made by an earlier release gains these two
skips with the next event queued and the next card stored. They do not protect a row stored at rowid -1,
which only an edit of the file makes, from an insert that names that rowid.

An event whose id the ledger never held belongs to a ledger in another file: a forget or withdraw
keeps it until a redaction of the tenant was recorded. After that every forget and withdraw drops it,
since it can no longer be told from one an earlier erase left behind, and so does every
`recall provenance erase --yes`. The outbox then also refuses to queue another such event, so keep an
outbox in the file of the ledger it serves.

A RE-call process of 0.18.0 or earlier that has the file open during an erase can queue an erased
event again, or write a cleared error back: stop such processes first. Repeating the same erase after
them drops an event that was queued again. An error written back is cleared by the tenant's next forget
that erases something (a value or an evidence card) or drops a queued event, but not by a repeated
forget that finds nothing to erase or drop.
`recall provenance erase --yes` clears it too, and erases every fact value of the tenant for good.

A lite erase by 0.18.0 or earlier left the queued events as they were. Any later forget of the tenant
drops them: repeat an earlier one, whose memo may be gone. Do not run the tenant erase only for this,
because it erases every fact value of the tenant for good. Delivery updates made by those releases can
also have left copies in the file's free space: running SQLite's `VACUUM` on the file after the forget
removes them. `recall provenance erase --yes` reports how many queued events it dropped as
`deliveries_dropped`; its preview does not read the queue, and a forget does not report them. An outbox in a file of its own cannot be reached: deliver what it holds before
the erase, then delete that file.

A redaction that fails reports
`facts_redacted: -1`, and the same forget re-run completes it; a name that matches no chunk still
does. `recall provenance erase` erases every value of a tenant, and from the
[observations](#observations) those that measured one. A memo forgotten on a lite store or
the legacy table and indexed again byte for byte states its facts again, with its chunks: the
ledger keeps nothing that could recognize it. Production's tombstone keeps such a memo out.

A forget or withdraw and a fact application are ordered by the ledger's erasure lock, one per
tenant. An application holds it shared from its card checks to its append (the stated-facts
reconcile for each hold of at most 100 statements and about 30 seconds, from that hold's
served-memo check to its last write, so on PostgreSQL a forget waits for about 30 seconds plus
one append; on lite, where the index or refresh holds the file's write lane for the whole run, it
waits for the run), and a forget or withdraw holds it
exclusively for its whole erase, so an assertion is either in the forget's plan or checked after
its memo is gone. Without it, an assertion checked before a forget deleted its memo was appended
after the forget's retraction: never retracted, its value never erased. On PostgreSQL the lock is a
session advisory lock on a connection of its own, waiting up to `ERASURE_LOCK_WAIT_S` (300
seconds); on a lite store it is the file's write lane, so applications there also take turns with
each other and with index runs. The fresh search an application may make runs outside it.
On PostgreSQL the append of an [observation](#observations) holds the lock shared too.

## Observations

An observation records what a check measured for one fact key at one instant. It is kept in
`recall_fact_observations` (migration 0037), append-only like the ledger. On PostgreSQL rows are added only
through `recall_append_fact_observation`, and only a tenant erase rewrites them, through
`recall_erase_tenant_facts` (migration 0046): it replaces a value with the redaction marker, clears an
output's SHA256, and changes nothing else. On PostgreSQL a `context` or `value` holding a number that jsonb
would spell otherwise (`1e16`, `-0.0`) is stored as an object of two fields: `value`, the data, and
`__recall_json`, the original text of the object `{"value": data}`. Only a captured observation
judges facts, of two provenances: `captured-server`, a probe the serving host ran ([Probes](#probes)), and `captured-local`, a probe
the owner's workstation ran and signed ([Local probes](#local-probes)). Each stores the probe
definition's SHA256, the raw output's SHA256 and the value a fixed parser read from it. A value
an agent merely reports does not retire anything. The MCP current-facts listing includes captured
observations. The ledger-only `recall provenance current` CLI view does not apply observation
refutations. It asks no store which memos are served, and cites no memo a forget erased.

A fact fits an observation when the observed instant is outside the fact's validity window or the
two values are equal: the same JSON value, or a number and a text that reads as that number (`5432`
and `"5432"`). A number or a text also equals the float it rounds to, unless that float is zero:
`json_pointer` reads a JSON number with a fraction or an exponent as a float, and any other JSON
number exactly. This does not reach a float inside a list or object. Two texts are equal only when
they are the same text, so `"3.1"` does not fit `"3.10"`, and `true`, `false` and null fit no text.
The key's predicate decides that it is single-valued, so a fact that declares its own `cardinality` as `set`
or `event` is checked all the same.
An observation is live until it is removed, also after its `expires_at`; one whose `expires_at` is
null never expires. While an observation is live:

- a served fact it misfits, last claimed before the expiry, is not served, and
  `recall_current_facts` lists it under `refuted` with the observation that retired it.
  Nothing is written about the fact, so the refutation is computed whenever facts are read;
- a claim it misfits, made before the expiry, is refused `CONTRADICTS_OBSERVATION`, and the
  refusal is not recorded;
- a value it refutes does not conflict with a new value of the key, so the measured value can be
  applied without a supersession link.

An expired observation judges no later claim, and keeps a fact it refuted retired, and out of
conflict with a new value, until the fact is claimed again after the expiry. That claim
establishes the fact even when it is answered `DUPLICATE`, for as long as its memo is served.
`recall observations remove <id>` appends a removal row that undoes all of it: the retired
facts are served again, and a value applied as their successor is contested with them until a
supersession settles it.

Removing an observation keeps its value in the table. `recall provenance erase --yes` is the only
command that erases one, and `recall forget` and `recall_withdraw` leave observations alone. The
erase takes the value and the output's SHA256 out of every observation of the tenant, live, expired
or removed, whatever its key, that measured a value it erases from the ledger; equal means what it means
above. It reports them as `observations_redacted`. An observation of another value measured in the
byte-identical output keeps its value and loses only the output's SHA256, which would give the erased
value back to anyone who tries the candidates; a different output that merely contains the value keeps
its hash. The erase touches no other observation of another value, nor one whose list, object or longer
text only contains an erased value, nor one that measured a value an earlier forget or erase had already taken out of the ledger: nothing is left to compare it with. The
key of an erased observation (its subject, predicate and context), its instant, its probe and the hash
of the probe's definition stay. On PostgreSQL an observation is recorded under the tenant's erasure lock, held
shared: one that finishes measuring during an erase waits for it up to `ERASURE_LOCK_WAIT_S` (300 seconds), and
past that the call fails and nothing is recorded. On a lite store there is no such wait: the append and the
erase are one write transaction each, so one comes after the other. In both stores an observation recorded after
the erase is a new one the erase did not cover.

An erased observation still counts as live, and no claim can be shown to agree with it. So it
refuses every claim of its key that holds at its instant, the value it measured included, with
`CONTRADICTS_OBSERVATION`, and a value it had refuted cannot return because of the erase. This lasts until
it expires or until `recall observations remove <id>` takes it back, as the refusal says. Probing the
key again does not lift it.

A private study of agents reusing stored lessons measured a gain from checking a lesson against
the live system before reusing it. That result was measured for observations the system captured
itself and applies to the captured tier only (both provenances); nothing here claims it for
values an agent reports.

### Probes

`RECALL_PROBE_REGISTRY` names an operator TOML file; nothing an agent sends can add a probe. Each
`[[probe]]` binds one `id` to one `tenant` and one single-valued fact key (`namespace`, `subject`,
`predicate`, optional `context`), a `kind` (`command` with an `argv` list run without a shell, or
`file` with a `path`), a `parser` (`exact`, `number`, `regex` with exactly one group, or
`json_pointer`), an optional `encoding`, and an optional `ttl_seconds`, after which the observation judges no
new claim. `path` and the first item of `argv` must be absolute; a relative one makes the whole registry refused. An entry that
holds a setting its kind or its parser does not use (`path` on a command, `argv` on a file,
`pattern` for `exact` or `json_pointer`, `pointer` for any parser but `json_pointer`), also an
empty one, is refused, and with it the whole registry: a registry that loaded before may now be
refused as a whole until the setting is removed. The client is told only that the registry is
malformed, since the entry may be another tenant's; the server's log names the entry. A command runs in the
root directory of its executable's path (`/`, or the drive's root on Windows), never in the
caller's working directory, so name absolute paths in its arguments too. A `file` probe reads a
regular file only, so a directory, a FIFO or a device is refused, and one that is not read after 10
seconds, as on a mount that stopped answering, is refused too. A command is stopped after 10
seconds, or as soon as its output passes 64 KB, and refused. Every process it started is killed
when the probe ends, also after a success, and on Windows also when the server dies; on Linux and
macOS a process that moved to a process group of its own is not. Output is read in the probe's
`encoding`, an optional setting, less a leading byte order mark: `utf-8` (the default), `utf-16-le`
(what many Windows tools write to a file or a pipe), or `nul-separated`, UTF-8 fields with a NUL
between them, as in `/proc/<pid>/environ`. Output that holds a NUL is refused unless the probe is
`nul-separated`, because UTF-16 or UTF-32 text read as UTF-8 can give a pattern one digit of a
number: `10℃` in UTF-16 read as `1`. **A probe that reads NUL separated output needs the line
`encoding = "nul-separated"`**; without it each observation is refused. An unknown `encoding` refuses the
whole registry. A `regex` or `number` pattern is matched in a child process of the interpreter that runs
the server (`python -I`, or the frozen Windows installer run with `--probe-pattern`), killed with
everything it started after 5 seconds, its start included; the probe is then refused and nothing is
recorded, so a pattern that backtracks cannot stop the server. A server that dies while its
pattern matches does not leave the child running: on Windows the child dies with it, and on Linux
and macOS the child stops itself one second of CPU time past the limit. The `python -I` child
costs each observation about 0.1 s (measured 2026-12-17 and 2026-12-18 on a Windows workstation);
the frozen installer's start was not measured. **A probe must be read-only**: it runs as the server's own user on the
serving host, which may run other services. The format is documented in
`recall/fact_probes.py`.

### Local probes

Most commands an agent relies on run on the owner's workstation, not on the serving host. The
owner keeps a second registry of the same shape there, `~/.recall/probes.toml`, and a key,
`~/.recall/probe.key` (at least 32 bytes). `recall observe <id>` runs the probe, parses its output
and prints the observation with `signed`: its payload and an HMAC-SHA256 of it under the key. The
agent passes that text to `recall_observe_fact(signed=...)`. The server holds a copy of the key
(`RECALL_LOCAL_PROBE_KEY_FILE`) and records the observation as `captured-local` only if the HMAC
verifies, it is for the server's tenant, it was observed in the last five minutes, and its id was
never recorded. A `captured-local` observation retires facts and gates writes exactly as a
`captured-server` one does; the stored provenance lets that be narrowed later without a migration.

The server reserves a minute for each tenant and probe before starting a measurement. The
reservation persists across restarts. A failed measurement still starts the cooldown, and a
cooldown refusal adds no observation. PostgreSQL deployments apply the
[fact probe migrations](MIGRATIONS.md#migrations-0039-and-0040-fact-probe-cooldowns) and reapply
the controller grants to the fact-writing login. When the deployment uses only the serving DSN
for fact operations, the serving login receives those controller grants.

The agent chooses only the probe id. The command, the parser and the value are fixed by the
registry and the signature, so this stops a misread, a value the model typed and an instruction
injected into text. It does not stop an agent that deliberately forges a value: `recall observe`
runs as the owner's own user, as the agent does, so an agent that edits the registry or reads the
key can sign anything. A guard that refuses agent commands touching the registry or the key
raises the bar and makes such an attempt visible; it is not a security boundary.

## Failure behavior

The controller makes at most one fresh search. The query is generated from canonical fact fields,
not supplied by the model. If refreshed cards still cannot support the write, the controller records
a stable refusal or abstention code and performs no assertion. Ledger or source-store failure is
not reported as evidence absence. The ledger read that establishes the conflict set is part of
authorization: when it cannot answer, the controller refuses with `LEDGER_UNAVAILABLE` before
minting a permit. On a ledger with a key-scoped read (`conflict_history`) that read is the one, and
the tenant's `current()` is not read at all; a ledger without one is read through `current()` first.
An erasure lock that cannot be taken in time raises instead of refusing: nothing was checked or
recorded, so the same request id can be sent again.

The existing `PromotedFact` and `apply_rewrite` path remains human reviewed and unchanged. It is a
separate mechanism for corpus metadata rewrites, not an alternate route to structured fact
application.

## Downstream materialization

Library callers that maintain a second fact store may provide a `FactMaterializer` together with a
durable materialization outbox. The controller invokes it only after the append-only ledger event
and outbox row exist, and reports `MATERIALIZATION_UNAVAILABLE` rather than claiming success when
the writer fails. Materializers must be idempotent by event ID. Replaying the same request reuses
the existing ledger event and skips an already applied outbox row. `MaterializationRecovery` is the
bounded replay path for failed or interrupted downstream writes.
