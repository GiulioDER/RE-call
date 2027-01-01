# Immutable index generations

RE-call v1 identifies every index by the complete retrieval pipeline and builds replacements as
immutable generations. It never treats equal vector dimensions as proof that embeddings are
compatible.

## Identity boundary

`PipelineIdentity` canonically hashes all inputs that can change retrieval semantics:

* embedder provider, model, immutable revision or artifact digest, and dimension;
* chunker algorithm, schema version, and complete canonical configuration;
* PostgreSQL text-search configuration;
* pipeline schema version.

Production rejects embedders without an immutable revision or artifact digest. Development can
use one only with `--unverified-development`; the stored generation remains visibly unverified.
A source can reuse chunks only when its SHA-256 and the complete pipeline fingerprint both match.

## Corpus manifests

Production corpus inputs are canonical JSON manifests containing one exact S3 object version per
URI. Every entry records tenant, corpus version, URI, object version ID, media type, byte size, and
SHA-256. Before indexing, RE-call verifies the returned object version, declared length, actual
length, and digest. A missing or changed object fails the generation.

Configure deployment-owned access with:

```text
RECALL_S3_ALLOWLIST=corpus-bucket/tenant-prefix/,archive-bucket/released/
RECALL_S3_ENDPOINT_URL=https://s3.example.internal
```

The endpoint is optional. Credentials use the normal SDK credential chain and are never accepted
from a manifest or request. A URI outside the configured bucket and prefix allowlist is refused.

Create and verify a manifest:

```bash
recall --tenant acme manifest create --corpus-version 2026-08-03 \
  --objects inventory.json --output manifest.json
recall --tenant acme manifest verify manifest.json
```

`inventory.json` is an array of objects with `uri`, `version_id`, `media_type`, `size`, and
`sha256`. A manifest stored in S3 must itself be supplied with its exact version ID, size, and
SHA-256. A local manifest file may be pinned with `--sha256` and `--size` (for `generation build`,
`--manifest-sha256` and `--manifest-size`), and each pin given is compared with the file. The
pins are the values `manifest create` and `manifest verify` print as `file_sha256=` and `size=`;
the `sha256=` they print first is the manifest's canonical digest, which is not the file's SHA-256.
A local file has no object version, so `--version-id` and `--manifest-version-id` are refused for
one.

## Lifecycle

The lifecycle states and step declarations live in `recall/generation_lifecycle.py`.
`tests/test_generation_lifecycle.py` compares the state pairs below with those declarations and
checks the declared destinations against the production SQL writes.
`recall/generations.py` uses the step guards to check input states and applies the transitions in SQL.

```text
building   -> validating   build (the chunks are written)
validating -> ready        validate
building   -> failed       fail
validating -> failed       fail
failed     -> failed       fail again (the newer reason replaces the older)
ready      -> failed       abandon (refused for the active or previous generation)
ready      -> active       promote, or rollback to a previous generation left ready
active     -> retired      promote (the generation it replaces)
retired    -> active       rollback (to the previous generation)
active     -> ready        rollback (the generation it replaces)
```

A `legacy_unverified` generation, registered by migration 0008 for a v0.8 table, takes no step.

Build, validate, and inspect with:

```bash
recall --tenant acme generation build manifest.json \
  --embedder-provider local --embedder-revision <immutable-revision>
recall --tenant acme generation validate <generation-id>
recall --tenant acme generation list
```

Promotion updates active and previous pointers in one transaction. Searches pin the active pointer
for the whole retrieval operation, so a concurrent promotion or rollback cannot mix generations.
Rollback atomically restores the previous ready generation.

### What an activation changed

After a promotion or a rollback commits, RE-call compares the generation it activated with the one it
replaced and appends one `generation_state_changes` event to `recall_audit_events`. The command prints
its counts: memos added, removed, with another state (for example `current` to `superseded`), with the
same state and other content, and unchanged.

The payload's `changes` list holds up to 1,000 memos; `changes_omitted` counts the rest. Each entry
has the state before and after, and a content id before and after that stays the same while the
memo's file does, its dates and links included. It names the memo by `source_id`, a digest of its source
URI, never by its path, and holds no text. `pipeline_changed` is true when the two generations were
built by different pipelines, which changes every content id.

The replaced generation is read as of its own activation, so a memo that expired since then is listed
too. Both generations are read when the event is written, so an erasure or a supersession recorded
between the two activations counts on both sides and is not listed as a change. A comparison that
fails is logged and leaves the activation in place. The lite store has no generations and records no
such event.

To read the last refreshes of a tenant:

```sql
SELECT created_at, generation_id, payload->'counts'
FROM recall_audit_events
WHERE tenant_id = 'acme' AND event_type = 'generation_state_changes'
ORDER BY created_at DESC LIMIT 20;
```

Generation-bound calibration artifacts are documented in [CALIBRATION.md](CALIBRATION.md).

The registered multimodal profile is a separate physical specialist. Its generation and calibration
must use tenant `re-call-multimodal` and profile `voyage-multimodal-3.5-v2`; matching dimensions are
not sufficient for reuse.

**In production**, promotion requires the generation's calibration to resolve CERTIFIED, and
`--unsafe-development-promotion` is refused there rather than honoured:

```bash
recall --tenant acme calibration calibrate --generation <generation-id> --queries labels.json --publish
recall --tenant acme generation promote <generation-id>
```

**In development**, there is no calibration requirement and the conspicuous flag is mandatory,
so the unchecked path always names itself:

```bash
recall --tenant acme generation promote <generation-id> --unsafe-development-promotion
```

**Rollback is ungated in both**, because it is what an operator reaches for when the active
generation is the problem. It records the target's calibration status and an optional reason
instead of refusing (`docs/UNCALIBRATED_FIRST_RUN_DESIGN.md`, section 6):

```bash
recall --tenant acme generation rollback
```

With an active atomic rescue, the CLI prepares the rollback target's artifact and refuses if the
build fails. A direct Python rollback can still restore a provisional target. For a certified
target that needs rescue to serve, the transaction checks the artifact under the refuse policy
([below](#atomic-rescue)).

Strict refusal at **read** time has landed too: under the default strict policy, a search against
an active generation whose calibration is absent, stale or uncertified raises `TrustRefusal`
before any corpus text is fetched. Only development mode still answers, marked `degraded` with
the reason in `failure_code` ([CALIBRATION.md](CALIBRATION.md#the-eight-failure-codes)).

A store configured to read a fixed generation also checks that the generation is still readable
when it starts a new read.

## Atomic rescue

When `RECALL_ATOMIC_RESCUE_MODE` resolves to `active` for a tenant (`RECALL_ATOMIC_RESCUE_MODE_BY_TENANT`
overrides it per tenant), an unscoped search loads
`<RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT>/<generation_id>.<calibration_id>/manifest.json` (or, for an
artifact built before 2026-11-17, `<generation_id>/manifest.json`) and refuses when it is missing or
was built for another calibration, unless `RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip` (a desktop install,
[WIZARD.md](WIZARD.md#atomic-rescue)) lets it answer without the rescue. A certified generation
with five or fewer chunks has no sixth candidate and serves ordinary trusted results without an
artifact. Every promotion and rollback (`recall generation promote` and `rollback`, the wizard, an
upload through an MCP server) goes through `recall.generation_promotion`, which builds the target
generation's artifact first when the rescue is active and the generation has a published certified
calibration, and refuses when it cannot: the CLI says how to turn the rescue off, and an upload
fails instead of activating. The embedder must be the one that built the generation. A
development-mode promotion of a generation without a certified calibration builds no artifact.
When rescue is inactive for the tenant, development preparation skips the rescue calibration lookup.
Under `RECALL_ATOMIC_RESCUE_WHEN_MISSING=refuse`, the transaction requires an absolute artifact
root and a manifest matching the generation and calibration when the certified target has more
than five chunks. The rescue check uses the calibration already resolved by the transaction.
This applies to direct calls to `GenerationManager.promote` and `rollback`.
Publishing a calibration (`recall calibration calibrate --publish`,
`carry-forward --publish`, `auto` unless `--no-publish`, the MCP publish tool) rebuilds the artifact for it,
since the artifact names its calibration. If the rebuild fails, the publication stands and the
warning includes the rebuild error and the command to retry. An invalid
`RECALL_ATOMIC_RESCUE_WHEN_MISSING` setting also appears as a configuration error in the warning.
The mode is read from the environment of the process doing this, so the CLI must see the same
settings as the server (the wizard writes them into the project's `.env`). `recall wizard` does it between publish and promote ([WIZARD.md](WIZARD.md#atomic-rescue)).

```bash
recall --tenant acme generation rescue                  # the active generation
recall --tenant acme generation rescue <generation-id>  # any generation
```

`rescue` builds whatever the mode, with only the root set, so an existing deployment can build the
artifacts of its active and previous generations before it turns the rescue on, the order in which
no search refuses. Run it when a publish reported that its rebuild failed: until the artifact is rebuilt
unscoped searches that need the artifact refuse under the default missing-artifact policy.
Views already embedded are reused from `<root>/micro-views.sqlite`, so a rebuild for a new
calibration embeds nothing. An
artifact already in force is reported and kept.

`gc` removes the artifacts of the generations it collects, and a forget removes every artifact of
the tenant's generations that names the forgotten source and erases its views, whatever the mode.
It does so under `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT` when it is set, and under every root a build
of the tenant recorded in the audit trail (event `atomic_rescue_built`), so a `recall forget` run
outside the project directory, which does not load its `.env`, still erases them. A recorded root
this process cannot reach (another host, a container, a folder it may not read) is named in the
forget's result, since a re-run finds no rows to erase by. A recorded root that no longer exists
anywhere is named on every forget, because nothing here can tell it from one on another host:
create an empty folder at that path to retire it. An empty folder there is skipped.

## Retention and erasure

Garbage collection retains two previous generations for at least seven days by default. Capacity
planning must allow **2.2 times** steady-state index storage during a blue-green rebuild. Change
retention only through an explicit administrative command:

```bash
recall --tenant acme generation gc --retention-days 7 --retain-previous 2
```

The `--retain-previous` order is by absolute retirement time, falling back to creation time
when no retirement time is recorded.

Cleanup permanently retracts a fact only when no remaining generation holds its supporting memo.
For a tenant, the final evidence check and retraction run together. Publishing fresh or reused
chunks for that tenant waits until this part of cleanup finishes.

`gc` records in the audit trail the chunk ids and file names each memo loses, never its text, so
that a later erasure can tell [which memo a fact came
from](PROVENANCE_CONTROLLER.md#which-memo-a-file-name-stands-for). `gc` and an erasure of the same
tenant wait for each other, up to 300 seconds. If the erasure lasts longer, `gc` collects nothing
and says so; run it again when the erasure has ended. Once it has deleted generations, `gc` can wait
again, up to 300 seconds, before it retracts their facts. If that second wait runs out, the
generations stay deleted, `gc` prints a warning, and the next `gc` retries the retraction.

To keep one generation past both limits, for an experiment pinned to it, hold it. A held
generation is never collected and takes none of the `--retain-previous` places; the hold is an
audit event naming its actor and reason, `generation list` marks it `held=`, and `gc` names it.
Release it when it is no longer needed, and the next gc applies the limits again:

```bash
recall --tenant acme generation hold gen_0123 --reason "pinned by the placement experiment"
recall --tenant acme generation release gen_0123
```

Forget acquires a source-specific transaction lock, deletes the source from active, previous,
ready, building, validating, retired, and failed v1 generations, then commits an audit event and a
persistent tombstone. A concurrent build observes the tombstone and cannot reintroduce the source.
Rollback and garbage collection do not remove tombstones. The tombstone also changes each affected
generation's effective corpus fingerprint, so a calibration measured before erasure becomes stale
and a replacement generation cannot recover the old binding.

Deleted and rewritten rows stay in the table files as dead versions, and a `VACUUM` only marks
their space reusable. On PostgreSQL 19 or later, run a compaction nightly after garbage collection,
with the migration role, which owns the tables:

```bash
recall --migration-dsn "$RECALL_MIGRATION_DSN" schema compact
```

It runs `REPACK (CONCURRENTLY)` on the legacy table, `recall_chunks_v1` and the fact tables that
`recall forget` and `recall provenance erase` rewrite, the observations included, so the live rows
move into new files and the old ones are removed. Reads and writes continue during it, more slowly.
It rebuilds every index, the HNSW index included, so on a large chunk table it takes minutes:
schedule it for a quiet hour, and raise the migration role's `maintenance_work_mem` so the HNSW
graph fits in memory while it is rebuilt. It holds the migration lock, so it cannot overlap
`recall schema apply`. Before PostgreSQL 19 it refuses: the only rewrite there is `VACUUM FULL`,
which blocks each table for its whole run. A rewrite does not reach the WAL, replicas, backups, or
the filesystem blocks the old files occupied.

Rows from a v0.8 table remain readable through the legacy API and are registered as
`legacy_unverified` evidence. They are never copied into `recall_chunks_v1`, selected as an active
generation, or exposed through strict v1 generation search.

## Generations and the strict trust gate

A generation without a published, exactly-bound calibration cannot serve under the strict policy.
Two consequences worth planning around:

- **Promotion is not the last step.** A newly promoted generation has a fresh corpus fingerprint,
  so any calibration bound to its predecessor is `CALIBRATION_STALE`. Calibrate and publish
  against the new generation before promoting it, or the promotion will refuse every search.
- **Privacy erasure stales calibration.** Erasure changes the effective corpus fingerprint by
  design, which is what makes the old measurement no longer applicable. Expect `CALIBRATION_STALE`
  after an erasure and recalibrate.

A tenant in either state refuses only that tenant: `process_readiness` reports it under
`tenants_unready` but stays ready, so the pod continues serving everyone else.
