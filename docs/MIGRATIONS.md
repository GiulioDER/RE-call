# Database migrations and roles

RE-call v1 never executes DDL from normal library data operations, CLI data commands, or MCP
startup. Schema changes are ordered SQL files shipped in `recall/migrations/sql`; their SHA-256
values are committed in
`recall/migrations/checksums.json` and recorded in `recall_schema_migrations` when applied.

## Configuration

- `RECALL_SERVING_DSN`: unprivileged credential used by indexing, search, forget, and MCP.
- `RECALL_MIGRATION_DSN`: schema-owner credential used only by `recall schema apply`.
- `RECALL_DSN`: deprecated development fallback for BOTH, kept so single-variable
  deployments keep working.

`recall-enterprise` follows the same split. Its DDL subcommands (`migrate`,
`create-generation`) read `RECALL_MIGRATION_DSN`; `readiness`, `status`, `parity`,
and `replay` read `RECALL_SERVING_DSN`; both fall back to `RECALL_DSN`. `replay` is a
write operation: it updates generation tables and completes migration outbox records.
That split is load-bearing for `readiness`, which reports whether row level security
constrains "the runtime database role": the check reads `current_user` of the connection
it was given, so run on the migration role it would certify a credential that never
serves a request. The command prints the role it evaluated, so the verdict names its own
subject.
- `RECALL_DSN`: deprecated development fallback for the serving DSN.
- `RECALL_ENV`: `development` (default) | `test` | `production`.

Keep the two credentials distinct outside a disposable local database. The MCP process never reads
the migration DSN.

`RECALL_ENV` is what selects the production code paths, and it **fails open**. Set it explicitly on
every production process: left unset, it resolves to `development` and silently disables all of the
following. Readers normalize surrounding whitespace and letter case, so ` production ` still
selects production. Unsupported names such as `prod` are handled inconsistently: simple production
checks return false, while generation and runtime-route validation raise `ValueError`. Use a
documented environment name explicitly.

| Set to `production` | Left at the default |
|---|---|
| `recall search` / `recall forget` use the v1 `GenerationStore` | they use the legacy v0.8 `chunks` table |
| MCP server serves generation-routed reads | serves the legacy table |
| `recall index` / `demo` / `code` and the MCP `recall_index` tool refuse local-filesystem indexing | accepted |
| generations require a pinned, verified embedder identity | an unverified embedder can build one |
| `generation promote` requires a CERTIFIED calibration, and refuses `--unsafe-development-promotion` | promotion requires `--unsafe-development-promotion` and no calibration |

⚠️ **The promotion row keys on where the tenant is SERVED, which is not always where the build
runs.** For the CLI the two are one value and this distinction never shows. The installer is the
exception, and it is the ordinary case rather than a corner: it builds every corpus under
`development`, because a production build demands a verifiable embedder identity that a bundled
model does not have, and then writes `RECALL_ENV=production` into the server block that serves those
same tenants. `GenerationManager` therefore takes a separate `serving_environment`, defaulting to
`environment`, and the gate reads `certification_required`. Before that split the gate ran on no
tenant the installer creates.

`generation rollback` is **not** in that table, because it behaves the same in both: it is the
incident path and never refuses on certification grounds. It records the target's calibration
status and the operator's reason in the audit event instead, so a recovery onto an uncertified
generation is visible rather than prevented (`docs/UNCALIBRATED_FIRST_RUN_DESIGN.md`, section 6).

```bash
recall --serving-dsn "$RECALL_SERVING_DSN" --table chunks schema --dim 384 status
recall --serving-dsn "$RECALL_SERVING_DSN" --table chunks schema --dim 384 plan
recall --migration-dsn "$RECALL_MIGRATION_DSN" --table chunks schema --dim 384 apply
```

`status` and `plan` execute SELECT statements only. `apply` takes a PostgreSQL advisory lock,
rejects changed checksums, runs ordinary DDL transactionally, and records concurrent index phases
so an interrupted `CREATE INDEX CONCURRENTLY` can be validated and resumed.

### Adding a migration

A new file in `recall/migrations/sql/` is named `NNNN_name.sql` (four digits, then lower case,
digits and underscores) and its first line declares exactly one execution mode:

- `-- recall:transactional` runs the whole file inside one transaction;
- `-- recall:concurrent-index <name>` runs it outside one, for a `CREATE INDEX CONCURRENTLY`.

The runner refuses a file with neither marker or with both, and never applies a file whose name
does not match. Add the file's SHA-256 to `recall/migrations/checksums.json`.

CI lints every migration after 0025 with squawk (`scripts/lint_migrations.sh`, in the
`architecture` job) and refuses a constraint added without `NOT VALID` or a non-concurrent index
on an existing table inside a transaction. Validate a constraint in a later migration, as 0032 and
0033 do. The lint also refuses a file in that directory whose name the runner would not accept.
squawk does not see DDL inside a `DO` block or an `EXECUTE` string, nor a whole-table `UPDATE` or
an explicit `LOCK TABLE`, so review such a migration by hand. To accept one finding on purpose, put
`-- squawk-ignore <rule>` on the line before that statement, with the reason; never add a rule to
`.squawk.toml` for a single migration. To run it locally:

```bash
pip install squawk-cli==2.66.0 && bash scripts/lint_migrations.sh
```

`PgVectorStore.ensure_schema()` remains as a deprecated, explicit v0.8 compatibility wrapper for
disposable test/evaluation stores; it delegates to this same migrator. Production code should call
`check_schema()` and keep the migration credential out of the serving process.

The first migration adopts a v0.8 table in place: existing rows stay in the same table, are assigned
to tenant `default`, and retain their text, metadata, vectors, and timestamps. The legacy table is
not renamed or converted into a generation table. Migration 0008 records its tenants as
`legacy_unverified` evidence, but never copies or activates those rows. Every migration from 0008
on is database-global and is recorded once under the `__global__` ledger target. Apply them
through the default `chunks` target before provisioning custom evaluation tables.

## The second ledger: `recall_schema_versions`

There are **two** migration ledgers, deliberately, and a deployment running the optional
enterprise control plane has both.

| | `recall_schema_migrations` | `recall_schema_versions` |
|---|---|---|
| SQL | `recall/migrations/sql/*.sql` | `recall/sql/001_enterprise_control_plane.sql` |
| Applied by | `recall schema apply` (`RECALL_MIGRATION_DSN`) | `recall-enterprise migrate` (`RECALL_MIGRATION_DSN`) |
| Scope | per target table, plus a `__global__` bucket | database-global |
| Checksums | committed in `recall/migrations/checksums.json` | computed from the shipped file |
| Verified at startup | `check_schema` | `ControlPlane.ledger_state`, through readiness |

They stay separate for three reasons. Merging is a one-way door: both sets are checksum-immutable
by design, so renumbering the control-plane SQL into the first ledger's numbered sequence changes
what every already-migrated database must agree with, with `MigrationChecksumMismatch` waiting at
the end of it. They have different lifecycles: the control-plane tables must exist before any generation
does, while generation chunk tables are created per generation by `recall-enterprise
create-generation`, which is exactly why the first ledger is scoped per target table. And the
enterprise deployment is opt in (`RECALL_ENTERPRISE_CONTROL_PLANE` defaults off), so merging would
impose control-plane tables on every deployment that does not want them.

Two ledgers need two things a single one would have given for free, and both are now present
rather than assumed:

- **Both are locked.** `recall-enterprise migrate` takes a PostgreSQL advisory lock
  (`recall-control-plane-migrations-v1`) for the same reason `recall schema apply` takes
  `recall-schema-migrations-v1`, and refuses rather than waiting when another migrator holds it.
  Two concurrent `migrate` jobs previously interleaved, and `CREATE TABLE IF NOT EXISTS` followed
  by a ledger `INSERT` is not atomic across sessions.
- **Both are verified.** Enterprise readiness checks `recall_schema_versions` as well as
  `recall_schema_migrations`. Verifying only one is how a process boots against a control plane
  that is behind, or whose applied SQL no longer matches the bytes the installed package ships.

`recall-enterprise status` prints the control-plane ledger's state, and
`recall-enterprise readiness <tenant>` exits non-zero when either ledger is not current.

## Role split

The exact bootstrap syntax varies on managed PostgreSQL. The intended privileges are equivalent to:

```sql
CREATE ROLE recall_migrator LOGIN NOINHERIT NOBYPASSRLS;
CREATE ROLE recall_server LOGIN NOINHERIT NOBYPASSRLS;

-- Run as the database/schema owner. Install pgvector through the provider's supported admin path
-- if CREATE EXTENSION is reserved to a managed-service administrator.
GRANT CONNECT ON DATABASE recall TO recall_migrator, recall_server;
GRANT USAGE, CREATE ON SCHEMA public TO recall_migrator;
GRANT USAGE ON SCHEMA public TO recall_server;
REVOKE CREATE ON SCHEMA public FROM recall_server;
```

After `recall schema apply`, grant the serving role only the objects it uses. The command includes
the operational idempotency receipt table with `SELECT`, `INSERT`, and `DELETE` only; it does not
grant `UPDATE` on that table:

Do not copy a list from this page. Generate it, so it cannot drift out of step with the tables
the code actually creates:

```bash
recall schema grants --role recall_server
recall schema grants --role recall_server --enterprise   # if RECALL_ENTERPRISE_CONTROL_PLANE is on
```

The command prints SQL and runs nothing, so it needs no DSN. Run the output as the object owner.

The table named by `--table` receives `SELECT`, `INSERT`, `UPDATE` and `DELETE`, so `grants` refuses
the name of any relation RE-call manages itself, in any letter case: the migration ledger
(`recall_schema_migrations`), the generation, fact, learned sparse and receipt tables, and the
control-plane tables and their sequence. `status`, `plan`, `apply`, `compact` and the serving schema
check refuse the same names. If an earlier version printed grants for such a name and they were
applied, revoke the writes from the serving role, for example
`REVOKE INSERT, UPDATE, DELETE ON recall_schema_migrations FROM recall_server`, then apply the output
generated for your real chunk table.

Treat applying migrations and applying this generated grant output as one deployment gate. The
serving process checks at startup that the receipt table exists with forced row level security and
its tenant policy. It does not check table privileges, so a skipped grant step is not caught at
startup: the first keyed mutation fails with a permission error instead.

Migration 0024 moved durable receipts from `recall_audit_events` into `recall_idempotency_receipts`
and changed the key hash, and it copies no earlier receipt. A keyed mutation that completed before
the upgrade and is retried after it is not recognized and runs again. Let in-flight keyed retries
finish before upgrading across 0024.

`--enterprise` adds the four control-plane tables (`recall_index_generations`,
`recall_schema_versions`, `recall_tenant_routes`, `recall_migration_events`) and, critically,
`GRANT USAGE ON SEQUENCE recall_migration_events_sequence_id_seq`. The serving process reads the
first two on every routed request and appends to `recall_migration_events` on every shadow flush.
That table is the one object in the schema with a `bigserial` key, so table privileges alone are
not enough: the INSERT fails with `permission denied for sequence` until the sequence is granted.
An earlier version of this section listed ten objects and omitted all of these, which meant an
operator who followed it exactly got `permission denied` at startup readiness.

The migration role must own the managed objects (or be a member of their owner role) and have
`CREATE` on the target schema. The serving role must not own the table, be a superuser, carry
`BYPASSRLS`, or receive schema `CREATE`.

This serving role reads every tenant in the database. To give each tenant a credential that reaches
only its own data, set up [one database per tenant](TENANT_DATABASES.md) instead.

## Startup and readiness

MCP startup checks the ledger before constructing the pgvector store. A missing ledger, pending or
failed phase, unknown future version, or checksum mismatch fails startup/readiness; startup never
tries to repair it. Apply migrations as a separate deployment job, then start or roll the serving
pods.

## Failure recovery

- `a RE-call schema migrator or compaction is already running`: wait for the active migration or
  compaction job; both hold the same lock. Do not run multiple jobs against the same database.
  Each keeps trying for `MIGRATION_LOCK_WAIT_SECONDS` (2s) before reporting this, because the
  advisory lock is released when PostgreSQL reaps the holding backend rather than when the
  holding process exits: a job restarted straight after a kill, a Ctrl-C or a container restart
  would otherwise be refused on account of its own predecessor. Seeing the error after that wait
  means a migration or a compaction really is holding the lock.
- `checksum drift`: restore the released migration bytes. Never edit an applied SQL file; add a new
  ordered migration. One pre-release exception has already been taken: `0008_generation_foundation.sql`
  was corrected in place before v1 shipped, because the bug it carried aborted the migration on any
  database that held v0.8 data, so no populated install could have applied it and a later migration
  could never have been reached to repair it. A database that applied the *earlier* 0008 (which means
  an empty local or CI database) fails here and must be recreated. There is no in-place repair,
  because the drift check runs before any work.
- failed/interrupted concurrent index: rerun `schema apply`. An invalid index is dropped
  concurrently and rebuilt; a completed-but-unrecorded index is validated and adopted.
- schema too new: deploy application code that knows the recorded versions. Do not delete ledger
  rows to force an older binary to start.
# Migration 0016: Evidence Graph V1

Migration `0016_semantic_graph_foundation.sql` creates the tenant and generation scoped semantic
graph tables used by Evidence Graph V1. It adds entities, mentions, relations, and normalized
relation evidence links. Every graph row is protected by row level security and linked to the
corresponding generation and chunk. The relation evidence table stores chunk identifiers only and
never duplicates source text.

The migration is additive. Existing generations remain valid for ordinary retrieval. Run
`recall graph rebuild --generation <generation_id>` after applying the migration to opt an existing
generation into graph expansion. New generations build the deterministic graph before validation
and promotion. A fingerprint mismatch or missing graph marker returns `GRAPH_NOT_READY` for graph
expansion and does not affect `recall_search` or `recall_evidence`.

### Migration 0025: Allow authored supersession relations

Migration `0025_allow_supersedes_graph_relations.sql` extends the semantic graph relation check to
include the documented `supersedes` relation. This matches the deterministic supersession edges
already produced from frontmatter metadata and allows graph rebuilds to persist them.

### Migrations 0030 and 0031: Materialized current facts

Migration `0030_fact_current_table.sql` creates the current-facts tables empty; nothing fills them
from the events a tenant's ledger already holds. Until they file every event, every read and
conflict check replays the ledger, so answers stay correct but the speedup never arrives. After
migrating a database whose ledger already holds events, run once per tenant:

```bash
recall provenance rebuild
```

Generate and apply the grants first, as two separate commands:
`recall schema grants --role <controller role> --controller` and
`recall schema grants --role <serving role> --strict` (see CHANGELOG.md). Then
`recall provenance rebuild --check` reports `current: true`. Migration 0031 adds the ledger's
ordering index, built CONCURRENTLY.

### Migrations 0039 and 0040: Fact probe cooldowns

Migration `0039_fact_probe_reservations.sql` installs a tenant-scoped reservation for registered
server probes. Migration `0040_fact_observations_probe_cooldown_index.sql` builds the index for
the recent observation lookup concurrently. After applying the migrations, generate and apply
`recall schema grants --role <fact writer> --controller` for the login that writes facts. With a
single fact-serving login, use that login as the grant target.

### Migration 0041: Current facts read by instant

Migration `0041_fact_current_instant_index.sql` builds `recall_fact_current_instant_idx`
concurrently. A read of the current facts asks for every interval of a tenant that holds one
instant, and this index lets it skip the intervals that closed before that instant. The index needs
no new grants and no rebuild of the tables. Apply it before starting a serving build that ships it,
which refuses a database at an earlier migration. A lite file gets the same index when its fact
ledger is next opened, or at its next `recall provenance rebuild`. A command that only reads the
file, such as `recall provenance current`, does not add it.

The release that ships this migration does need one rebuild for each tenant whose current facts
tables an older build wrote. A rebuild by an older build, which erasing a forgotten value also runs,
could misfile a withdrawal stamped before the assertion it names when that assertion's value had
been erased, so the older value it superseded stays hidden.
After the migration, and after every writer runs the new build, run once per tenant:

```bash
recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild
```

Set `RECALL_FACT_WRITE_DSN` for it on an install with a separate controller role. For a lite store,
pass `--serving-dsn sqlite:///<path>`. An older build that rebuilds later misfiles the rows again.

To find the affected tenants, run the same command with `--check --verify`, which compares every row
with the ledger and exits 1 on a difference. `--check` alone compares only counts and does not see
them, and `--reconcile` does not repair them, because their events are already filed.

### Migration 0042: Queued events an earlier erase missed

Before 2026-12-16 an event read before an erase could enter `recall_fact_materialization_outbox` after
it, with the erased evidence. If the event kept its id and the erase had taken one of its cards, every
later forget that rewrote it failed with `recall materialization event snapshot is immutable`, and so
did `recall provenance erase --yes`.
Migration `0042_outbox_snapshot_follows_ledger.sql` lets an erase bring such a row up to date, and
cleans up, once, the outbox of every tenant that had an erase:

- A queued event the ledger no longer holds under that id is deleted, whatever its delivery status. To
  deliver its erased form, call `MaterializationRecovery.reconcile(ledger.events)`.
- A queued event that differs from its ledger row gets what the ledger holds, and its recorded delivery
  error is cleared. If it is being delivered, its lease ends, so that delivery cannot record an error
  that quotes the old copy; its pass may stop with `outbox lease lost`, and the next one delivers the
  event again.

It does not clear the error of an event that an earlier erase did bring up to date. Version 0.18.0 and
earlier left that error in place, and it may quote an erased value. The tenant's next forget that erases
something clears it, and so does `recall provenance erase --yes`. To remove it at once, set `last_error` to
NULL in the tenant's rows, after `SELECT set_config('recall.tenant_id', '<tenant>', false);`.

The deletion also takes the events of a ledger kept in another database, if the tenant had an erase in
this one: deliver them first. Stop every process of 0.18.0 or earlier that queues or delivers events
before the migration, for it can queue or send an erased event again. The migration locks the fact
ledger and the outbox, reads included, until it commits, and needs no new grants. On a large ledger
run `ANALYZE recall_fact_ledger_events, recall_fact_materialization_outbox;` first: 300,000 rows in
each took 37 s with statistics and more than two minutes without (2026-12-17, one CPU, 1 GB). What a delivery
already sent out is not called back. After the migration, repeat any forget or erase that failed.

### Migration 0043: An erased fact keeps its validity window

A forget or an erase replaces the value of a fact it erases with a marker. Before this migration the
marker held only `fact_id`, `redacted` and `redaction_id`, so the fact's validity window was lost.
An erased successor then hid the fact it superseded at every instant, not only inside its own
window: a successor dated from next quarter, once forgotten, removed today's value as well.

Migration `0043_redaction_marker_keeps_window.sql` lets the marker a forget writes for an erased
successor, or for a DUPLICATE that can take its place, keep the fact's own `valid_from` and
`valid_until`, each only when the fact had a value for it. It replaces the ledger's trigger function
`recall_fact_ledger_append_only` and `recall_redact_fact_values`, both from migration 0029. The
trigger admits a kept key only when its value equals the erased fact's own, and the function admits
only the marker with no window or with the fact's whole window; it also lets `recall provenance
erase` rewrite a marker that kept a window to the bare marker of the same fact id, and refuses that
to a forget. The function keeps its owner and its grants, the migration rewrites no row and needs no
new grants. Apply it before serving a build that ships it: that build refuses a database still at
0042, so a server does not start and `recall forget` stops before it deletes anything.

Stop every process of an earlier version that writes the database or the lite file before the first
forget by the new build. An earlier version ignores the window a marker keeps. Any forget it makes
that erases something rebuilds the tenant's current facts tables, and any fact it applies refiles
that fact's key, under the old rule, where the erased successor hides its predecessor at every
instant; the new build then serves those rows. Its `recall provenance erase` also leaves the kept
window on the marker. Nothing stops an earlier version from opening an upgraded lite file.

If an earlier version wrote after that forget, first make sure every writer runs the new build. Then
run `recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild` once per tenant. The section on
migration 0041 gives the lite form of the rebuild, its controller role setting, and the
`--check --verify` run that finds the tenants whose rows are misfiled.

A tenant erase the older process made may have left kept windows on markers. Only another
`recall provenance erase --yes` removes them, and it permanently erases every fact value the tenant
holds, including facts applied since that erase. Repeat it only if the tenant must hold no fact
values.

A marker written before this migration, or by a forget an earlier version made after it, has no
window. No rebuild can recover it, because the value it came from is gone. The erased fact still
hides what it superseded at every instant.

A lite file needs no migration. Its redaction trigger is replaced when a build that ships this
change next opens its fact tables. From then on its markers can keep the window too. A command that
only reads the file, such as `recall provenance current`, does not replace it.

### Migration 0044: A tenant erase covers the whole tenant

Migration 0043 lets `recall_redact_fact_values` strip the window a marker kept when the caller gives
`tenant_erase` as its reason, and took that reason on trust. Migration
`0044_tenant_erase_covers_tenant.sql` replaces the function so that it checks the result. Once it has
applied a tenant erase, the tenant must hold no fact value, no evidence card, in the ledger or in the
card table, and no kept window, and the call must ask for every replay receipt to be deleted.
Otherwise the function raises `this tenant erase does not cover the tenant` and the whole erase is rolled back. A forget is
judged as before.

`recall provenance erase --yes` plans a full erase, so it passes the check. Current writers wait for
it. A process of an earlier version, or a direct SQL session, does not: if it writes a fact or an
evidence card during the erase, the erase is refused, and you run it again. The check sees only what
is committed when it runs, so stop such processes before the erase. The migration rewrites no row and needs no new grants. Apply it before serving a
build that ships it. A lite file needs no migration: its erase reads and writes in one transaction
and goes through no such function.

### Migration 0045: A redaction marker is `redacted: true` and nothing else

Stored facts and evidence cards are JSON. One that an erase replaced holds `redacted: true`, and the
Python code takes only that boolean for a marker. `recall_redact_fact_values` took any value with a
`redacted` key for one, so a value holding `false`, `1` or `"true"` there would have been refused by a
forget or left in place by a tenant erase. Migration `0045_redaction_marker_is_json_true.sql` adds the
function `recall_is_redaction_marker`, which states the rule once, and replaces
`recall_redact_fact_values` so that it uses it. No writer of RE-call stores such a value.

The migration rewrites no row and needs no new grants. Apply it before serving a build that ships it.
A lite file needs no migration: its two redaction triggers, which took `1` for `true`, are replaced when
a build that ships this change next opens its fact tables.

### Migration 0046: A tenant erase covers the observations

`recall_fact_observations` is append-only, so a value erased by `recall provenance erase --yes` stayed
readable there when a probe had measured it. Migration `0046_tenant_erase_covers_observations.sql`
makes four changes:

- The table's trigger admits one UPDATE, made by the table's owner inside a redaction: it replaces the
  `value` of an observation with the redaction marker and clears its `output_sha256`, or clears the
  hash alone. Every other UPDATE and every DELETE is refused as before.
- The new function `recall_erase_tenant_facts` erases the planned observations, clears
  their `output_sha256` from every other observation of the tenant that holds the same one, and then
  calls `recall_redact_fact_values`, in one statement. It refuses an observation that is not one of the
  tenant, is erased already, or is named twice.
- `recall_redact_fact_values` refuses a tenant erase that leaves an observation whose value equals a
  value it erases. Nothing is erased then; run the erase again. The check covers equal texts, equal
  numbers, `true`, `false` and null, and a number against a text only when the text is the number's own
  spelling. Finding lists, objects and other spellings (`5432` and `"5432.0"`) is left to the client's
  plan.
- The new function is given to the owner of `recall_fact_observations`. Where different roles own that
  table, `recall_redact_fact_values` and `recall_is_redaction_marker`, the owners of the two erase
  functions are granted exactly what they reach there: EXECUTE on a function or SELECT on the table. If
  the role that applies the migration may not do this, the migration stops with a permission error and
  changes nothing, with one exception: when that role holds EXECUTE on `recall_is_redaction_marker`
  without the grant option, PostgreSQL only warns, the migration is recorded as applied, and the grant
  is missing. An erase that needs it is then refused and erases nothing. Apply the migration as a
  superuser, or as the owner of all these objects, to rule this out.

An earlier version of RE-call plans no observation, so its tenant erase can pass that check and leave a
list, an object or another spelling readable. Upgrade every client that can run
`recall provenance erase` before the next tenant erase.

A value that an earlier erase, a forget or a withdrawal already took out of the ledger can still be
readable in an observation. Running the erase again does not remove it, because the ledger no longer
holds a value to compare the observation with, and no command erases it. `recall observations list`
prints every stored observation of the tenant with its value, removed and expired ones included.

The migration rewrites no row. Apply it before serving a build that ships it, then run
`recall schema grants --role <role> --controller` again and apply its output: without EXECUTE on the new
function, a tenant erase through the controller role fails and erases nothing. A forget is unchanged.
A lite file needs no migration: the erase replaces its trigger. Nothing refuses an erase by an earlier
version there, and it leaves the observations as they are. A process started before the upgrade keeps
running the old code, so stop such processes before you erase.

### Migration 0047: Replay receipts match whole JSON string values

A forget compares erased memo names and absolute sources with decoded JSON string values in replay
receipts. It deletes matching receipts even when it rewrites no fact or evidence card. A source
mentioned only in an object key or inside a longer string leaves its receipt in place. Replaced IDs
still match anywhere in the stored text, including legacy non-JSON receipts. Nonfinite numeric
metadata accepted by Python does not prevent matching the source of an otherwise valid receipt.
A tenant erase deletes all its receipts.

Apply this migration as the owner of the existing `recall_redact_fact_values` function before
serving the new build. The replacement accepts the same arguments from earlier clients and retains
the existing grants. Lite uses the same matching rule when it runs the new build.

### Migration 0048 preserves pending supersession holds during pruning

PostgreSQL stores pending holds for pruned sources in a tenant-isolated table. Apply migration 0048
as the schema owner. Before starting the updated services, rerun `recall schema grants --role <role>`
for each designated serving role. Use the same `--table` setting and `--enterprise` or `--strict`
flags as in that role's current setup, and apply the printed SQL as the schema owner.

### Migration 0049 adds reviewed project storage

The migration adds tenant-scoped proposals, project state and reviewed-candidate metadata.
Existing serving grants cover the new withdrawal fields on the existing tenant pointer.
Run `recall schema grants --team-decisions --role ROLE` separately to grant the dedicated
reviewed decision server access to proposals and review state. Those grants are additional to the
normal strict serving grants. See [Reviewed team decisions](verify/team-decisions.md).
