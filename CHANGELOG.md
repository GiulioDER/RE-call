# Changelog

> This is a record. Each entry is true as of its release and is not revised afterwards; the code
> and the live documents describe what ships now.

This file keeps the release surface short. The full historical changelog lives at
[docs/archive/CHANGELOG_FULL.md](docs/archive/CHANGELOG_FULL.md).

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning is pre-1.0
`0.MINOR.PATCH`, so a minor bump may still break schema or API.

## [Unreleased]

Each change not yet released is a file in [changelog.d/](changelog.d/README.md).

## [0.19.2] (2026-12-24)

RE-call 0.19.2 makes the agent hooks safer and corrects the published evidence. The prompt hook now
quotes notes as data to check, where before it told the agent to follow a note that seemed to settle
the question. The README and evidence pages now show current results and state their limits.

One new MCP tool, `recall_task_decisions`, is experimental and off by default. It sends note text to
OpenRouter when you turn it on.

The release adds no database migration and needs no re-index. Check four things before upgrading:

* A fact writer or dashboard connection that uses the published `recall:recall` credentials on a
  non-local host is now refused. Set a real password first.
* `recall dashboard` also refuses a `--db-dsn-file` that names a connection service, unless it can
  check the credentials. The entry under Security gives the exceptions.
* 24 internal modules that only passed old import paths on are gone. None is in the supported API.
* A rule's status in `recall.lessons` can change, because an observation from outside the rule's
  scope no longer counts.

### Added

* Experimental, and off unless `RECALL_TASK_DECISIONS=1`: the MCP tool `recall_task_decisions` lists
  the past decisions in memory that govern the task an agent is starting, each with its source and
  the passages cited from it. Each call sends the task and the full text of cited sources within the
  memory limits to OpenRouter, in up to three paid calls, and needs `OPENROUTER_API_KEY`. The gain
  was measured on transcripts of coding sessions; the effect on a collection of memos is not
  measured. See [Task decisions](docs/API.md#task-decisions).
* The experimental `recall_task_decisions` tool checks source egress permission before hosted
  answerability admission and blocks hosted processing when the caller lacks that permission.

### Changed

* The MCP server no longer loads numpy or the compiled graph's artifact code while the compiled graph
  is off, which is the default. Importing the server, validating its settings, and the compiled graph
  check of a search or a graph expansion all leave them unloaded. A tenant in `shadow` or `active`
  mode loads them on first use. pgvector 0.4.0 still imports numpy itself; 0.5.0 does not.

* **The Claude directory plugin is now RE-call Notes (`recall-rag-notes`), and installs nothing.**
  The directory refused RE-call Setup because its text told Claude to install a local MCP server
  that the plugin does not declare, which only Verified organizations may ship. The plugin now holds
  two skills that work on a project's own Markdown notes: `check-project-notes` and
  `write-project-note`. To install RE-call itself, follow [the Lite guide](docs/LITE.md).

* Apply the import layer rules to the package facade and eight more Lite modules.

* Share hook entry records and type the graph compiler against its budget operations to reduce import cycles.

* The architecture layer check now gives every rank a name and a description, shows the name in its
  errors, and tells the author of a new module how to choose a rank.

* In `recall.lessons` an observation from outside a rule's `scope` no longer supports or contests the
  rule. It is outside when its `instance` gives, for a name the scope fixes, a value the scope does
  not allow; `*` allows every value, and an instance that does not state the name still counts.
  Names and values match in any Unicode spelling. An observation whose `instance` gives one name in
  two Unicode spellings with different values no longer supports any rule, even one with no `scope`;
  it can still contest a rule and still match as a case.
  Before, a failure in one repository contested a rule scoped to another, and a pass there helped
  to establish it. A rule's status and support count may change on upgrade: one contested only from
  outside its scope is no longer `contested`, and one that needed support from outside its scope
  drops from `established` to `candidate`.

* Type Lite calibration resolution against its store operations to remove a circular dependency on the concrete store.

* Enforce the import layer rules across all Lite modules and share offline calibration query generation with the wizard.

* Import the pool vector adapter and headless wizard types from their defining modules to reduce import cycles.

* Read the rescue build version from the shared version module to keep its imports independent of the package facade.

* Share reasoning request, provider and graph result types across the reasoning services to remove circular type dependencies.

### Removed

* Remove 24 internal modules that only passed old import paths on. None is in the supported API
  ([docs/API.md](docs/API.md)), and no behavior changes. Code that imported one of them should
  import the same name from its defining module:
  * `recall.dashboard.edit` is now `recall.application.memo_edit`.
  * `recall.dashboard.review` is now `recall.application.memo_review` and `recall.memo_folder`.
  * `recall.semantic_graph` is now `recall.index_graph`, and its `_build`, `_model` and `_store`
    submodules moved with it.
  * `recall.supersession_record_types` is now `recall.supersession_model`.
  * `recall.supersession_references` is now `recall.supersession_model`.
  * `recall_mcp.lifecycle` is now `recall.memory_lifecycle`.
  * `recall_mcp.memory_inspection` is now `recall.memory_inspection`.
  * These `recall_mcp` modules are now the modules of the same name in `recall.application`:
    `evidence_cards`, `graph_expansion`, `graph_projection`, `graph_ranking`, `jira_native`,
    `models`, `reasoning_admin`, `reasoning_api`, `reasoning_common`, `reasoning_diagnostics`,
    `reasoning_engine`, `repair_rules`, `response_shaping`, `retrieval`, `semantic_graph_cache`,
    `textual_evidence`, `trusted_retrieval`.
* The compatibility modules that remain no longer pass private names (those starting with `_`) on.
  Their public names still import from the old paths. The private names live in:
  `recall.atomic_artifact` for `recall.atomic_rescue`; `recall.application.generation_promotion` for
  `recall.generation_promotion`; `recall.generation_rescue_store` for `recall.generation_rescue`;
  `recall.object_access` for `recall.manifest`; `recall.calibration_near_miss_certificate` for
  `recall.near_miss_certificate`; `recall.scope_predicates` for `recall.scope`;
  `recall.application.supersession_proposals` for `recall.supersession_proposals`;
  `recall.corpus_inventory` for `recall.wizard.inventory`; `recall.application.provenance` for
  `recall_mcp.provenance`.

* Remove `recall.fact_retraction.prepare_retraction`, which nothing in RE-call called. It took no
  redactor, so a caller retracted a forgotten memo's facts but could not erase their values from
  the ledger. Use `prepare_fact_erasure` from the same module, which returns `retract`, `redact`
  and `withdrew`.

### Fixed

* **On Windows, two Codex installs that run together no longer fail with `PermissionError`.** The installer's
  own lock wrote to its file before taking it, and Windows refuses that write while another install holds
  it. The installer now takes the same lock as the rest of setup: it waits up to 30 seconds, then says that
  the configuration is busy.

* A connection timeout below one second is no longer dropped. `SharedPool` cut `connect_timeout_s`
  to whole seconds, so `0.5` reached psycopg as `0`, which psycopg 3.3.4 replaces with its own
  130 second default. `SharedPool`, `PgVectorStore`, `ControlPlane` and `CalibrationRepository` now round
  the value up to whole seconds and refuse zero, a negative value, NaN and infinity with a
  `ValueError`. `PgVectorStore(connect_timeout_s=None)` still sends no timeout of its own.

* A forget or withdrawal of many memos holds the erasure lock for less time. It read every name it
  had resolved again for each memo it erased, to record the names that memo was known by; it now
  reads them once for the whole call. The records it writes are unchanged.

* On PostgreSQL a forget or a withdrawal now releases its lock before it returns. It only closed the
  connection that held the lock, and the server frees that a few milliseconds later, so a replay
  receipt stored right after a forget could be refused although the forget had ended.

* With `RECALL_FACT_WRITE_DSN` set, one forget or withdrawal on PostgreSQL opens four connections to
  verify the fact relations before it deletes anything, where it opened six: it resolves the fact
  ledger once, for its erasure lock, and plans the retraction with that same ledger.

* When the check of a separate fact writer cannot reach a database, the refusal now names the
  connection that failed, the serving DSN or `RECALL_FACT_WRITE_DSN`, and the class of the error.
  It named `RECALL_FACT_WRITE_DSN` for both, so an unreachable serving database sent the operator to
  the wrong setting. The message still holds no host, user or password.

* Fact writes, retractions, redactions and reading current facts (`recall_current_facts`) now
  refuse a `RECALL_FACT_WRITE_DSN` that points the published `recall:recall` credentials at a
  non-local host, before connecting, as the server already refuses such a serving DSN. A forget
  then stops with nothing deleted, and an index of the legacy PostgreSQL table that prunes a memo
  or makes one lose chunks stops with the rows kept. Set a real password, or
  `RECALL_ALLOW_INSECURE_DSN=1` on a private network where you accept the risk.

* **On Windows, two hooks that start together no longer fail on a new lock file.** The first use of a hook
  lock wrote to its file before taking the lock, and Windows refuses that write once another process holds
  it. A hosted sign-in refresh could then fail with `PermissionError` instead of waiting for the other one.

* `recall_report_use` and `recall_report_stale` no longer keep a replay receipt or Redis copy that
  names a memo forgotten before the receipt was written, unless the store serves the memo again, or,
  on PostgreSQL, one that names any memo while an erasure runs; the caller still gets its answer,
  and the idempotency key can be sent again. A stale report that only the local queue took names its
  memos by file, so the check for a forgotten memo can miss it, and its receipt is then kept unless,
  on PostgreSQL, an erasure is running. When the receipt of a report that names a memo cannot be
  written, its answer is no longer kept in Redis either, so on a server with the shared Redis rate
  limiter a retry is answered `reconciliation_required` while the key stays reserved; before, it
  could be answered from the Redis copy. New receipts of `recall_index` and `recall_ingest` leave
  `ambiguous_references` empty, so an answer replayed from one lists none.

* The architecture layer checker now follows lazy `recall` imports to their defining modules and catches upward dependencies through the facade.

* `recall.lessons.task_lessons` refuses a `max_rules` or `max_cases` that is negative, a boolean or
  not an integer with a `ValueError` that names the parameter, also when no hit has verdict `ok`.
  Before, `-1` served every entry but the last, more than `0` did. `None`, which happened to mean no
  limit, is now refused too. `0` still gives an empty block.

* A later failure now contests the rule it followed however `follows` spells the rule's file name:
  with capitals, with its extension or folder, or in `[[ ]]`. Before, only the lower case file stem
  matched, so a rule that had failed could still be served as `established`.

* A later observation that names a rule's `rule_key` but states no `value` no longer contests the
  rule, and a rule that states no `value` is no longer contested by one that does. Before, the
  missing value was read as a disagreement, so a passing observation could withdraw an established
  rule. An explicit `value: null` is a stated value, and a failure that followed the rule still
  contests it with or without a value.

* `recall.lessons.task_lessons` matches a task's `scope` and `instance` with a rule's `scope` and an
  observation's `instance` in any Unicode spelling. Before, a task that spelled a name or value
  another way than the memo was shown no rule and no case.
* A new claim whose `scope` or `instance` gives one name two values under two Unicode spellings is
  refused, as one with two values under the same spelling already was. An exact retry of a request
  already published still returns its receipt, and a stored claim is read as before.

* `recall.lessons` compares the `value` of a rule and an observation by what it says. `true` and `1`,
  like `false` and `0`, no longer agree, and two Unicode spellings of one string no longer differ,
  also inside lists and mappings. A `rule_key` now matches in any Unicode spelling. Before, a later
  observation of `true` left a rule valued `1` uncontested, and a pass that spelled the same text
  another way contested the rule. `1` and `1.0` still agree. A rule's status and support count may
  change on upgrade.

* Strict Lite `recall_current_facts` now returns `LITE_REFRESH_NOT_READY` while automatic refresh cannot confirm the index is current. The plain and assistant views both withhold stale facts.

* **RE-call Notes no longer tells Claude to leave a guessed reason unmarked in a note.** Asked to
  record that a release failed over a local-time date, `write-project-note` could invent how the
  date caused the failure and save it under **Why** as fact, with the caution only in the chat. The
  skill now fills **Why** only from the user's words, a file or observed output, writes "Not known
  yet." otherwise, and gives an unconfirmed explanation its own labelled line in the note.

* The prompt hook finds memos in subfolders. It listed only the top level of the memory folder, while
  the index reads every level, so a memo `recall_remember` saved in a subfolder such as `handoffs/`
  was never offered and nothing said so.
* The prompt hook marks a record that a later one replaces. It ignored `supersedes:`, so the old
  record could be listed first, as if it were current. It now comes last, with the path of the record that
  replaced it, by the same rules as `recall_search`. If the check cannot run, the hook says so.

* **Forgetting by a bare name no longer picks one of two removed memos.** When two indexed folders each held
  a memo with the same name and both files were deleted, `recall forget x.md --yes` forgot the one a fact cited and
  retracted that fact, though the name stood for two memos. An index now records the name of each memo it
  prunes, so such a name forgets neither; give the memo's absolute path instead. The reply of
  `recall forget` and `recall withdraw` now says when a name was declined for this reason.
  A memo pruned by an earlier version has no recorded name, so its namesake is still not seen.

* On PostgreSQL, `recall_sum_receipt_items` no longer fails on an eligible receipt when
  `RECALL_DECISION_LEDGER=1` is set or the tenant is listed in `RECALL_QUERY_REVIEW_TENANTS`, and the
  search it makes is now recorded. The tool writes the audit row after the read snapshot closes.
  The evidence and completeness checks still see the same receipt if erasure commits mid-request.
* Remove circular runtime imports between the maintained Python modules and reject new cycles in CI.

* A memo that was shortened, indexed again and later removed from disk no longer loses its facts
  for good when another memo stating the same fact is forgotten. Indexing now records the chunk ids
  a memo loses under its own absolute source, as a prune already did for a deleted memo, so its
  evidence cards stay valid until that memo itself is forgotten. If the record cannot be written,
  the index fails and the memo's old rows stay in place. This covers lite stores and the legacy
  table; chunks lost before this release have no record and still count as forgotten, and rows
  another root held for the same project file are not recorded. On the legacy PostgreSQL table, with
  `RECALL_FACT_WRITE_DSN` set, an index that makes a memo lose chunks now connects with it, as an
  index that prunes already did, and stops with the rows kept if it is refused, cannot be reached or
  names another database. Forgetting a pruned memo that no evidence card cites by its absolute
  source now deletes the stored tool receipts naming that source; its root-relative name does not.

* With fact stating on, checking whether a stated fact is still current reads only the content
  hashes of the memos the facts name, by the source index. `recall_current_facts` and
  `recall_apply_fact` read the hash of every source the tenant or served generation holds whenever
  they met a stated fact, and when that read timed out no stated fact was listed.

* In `recall.lessons` a superseded observation no longer supports a rule, and no longer contests one
  once its chain of corrections reaches a valid one that nothing supersedes at that time. A
  correction since forgotten or pruned counts; a withdrawn one does not. Before, a rule stayed
  `established` after one of its episodes was corrected to a failure, and stayed `contested` after
  the failure that contested it was corrected to a pass. Failures that only supersede each other
  still contest the rule. To keep support from a corrected episode, a rule's `evidence` must name
  the replacement memo.

* On Windows, `recall setup` and `recall setup --lite` now register the server where Claude Code looks
  for it when the project was never opened in Claude Code. Setup wrote the project's path with
  backslashes and reported `registered recall-memory`, but Claude Code reads the path with forward
  slashes, so `claude mcp list` showed no server. If you were affected, run setup again.
* When Claude Code has never been opened and so has no configuration file, setup now says what to do:
  open Claude Code once, then run setup again.

### Security

* `recall dashboard` refuses a `--db-dsn-file` that holds the published `recall:recall` credentials
  for a non-local host, before it opens a connection, as most other commands that open a database
  do. It also refuses a DSN that names a connection service (`service=NAME`), whatever its host,
  unless the DSN itself holds both a user and a password other than the published pair, or
  `PGSERVICE` names the same service, in which case the resolved values are checked as above. Set a
  real password, or `RECALL_ALLOW_INSECURE_DSN=1` on a private network where you accept the risk;
  that setting turns off both refusals. The published credentials check does not affect a database
  reached with `--tunnel`, because it is on this machine's address.

* The prompt hook no longer tells the agent to follow a note that seems to settle the question. It
  matches notes by keyword, without the trust check, so a planted or outdated note could steer the
  agent with the hook's own authority. It now says the notes are quoted data, and asks the agent to
  open the file and check it before using it. The write-time hook labels its notes the same way.
* A line break or a hidden direction character in a note's name or summary can no longer start a line
  that reads as the hook's own text.

### Evaluation and limits

* **The README leads with RE-call's first place on ATM-Bench, and the scorecard now agrees.** The
  scorecard still gave the August run, second at 90.10; the November run is first on Recall@10 at
  94.05. The scorecard also gains LegalBench-RAG mini, with Hindsight's better score under original
  file names beside it, and the README adds the paired agent test. Each figure on these lines now
  resolves to a file in `results/`.

* **The near-miss limit now names the option that addresses it.** The evidence page said that
  abstention fails on near misses. That is true of a similarity threshold alone. The optional
  answerability judge, shipped since, rejected 208 of 221 near misses and wrongly rejected 18 of 358
  answerable questions on a private memory corpus. The README, evidence, calibration and production
  pages now say so, and say that the judge is off by default and sends the question and passages to
  a hosted model.

* **The README's Agent Memory Leaderboard line gives the size of each board and the Textual
  placing.** It listed the Multimodal and Coding placings only, without saying how many entries
  each board has. It now also reports 22nd of 89 in open-source Textual (59.11, first place 61.22).

* **The scorecard no longer lists the author's own coding-task benchmark.** It is a development
  tool for stressing memory layers: in most of its tasks memory does not hold the needed fact, so
  its average, where RE-call 0.11.0 tied the arm with no memory, does not measure everyday use. The
  evidence page now cites the paired agent test, where an agent with RE-call avoided known mistakes
  it made without it, and states that test's narrow scope.

## [0.19.1] (2026-12-20)

RE-call 0.19.1 adds `recall_source_status`, an exact-source lookup that requires `recall:forget`.
It returns only `remembered`, `erased` or `unknown`. New Lite and PostgreSQL generation tests
check all three states and verify that erased values and evidence stay unavailable.

Strict Lite MCP retrieval now waits for startup refresh to establish freshness and returns
`LITE_REFRESH_NOT_READY` if it cannot confirm the index is current.

### Added

* Add `recall_source_status` for callers with erasure permission. It distinguishes remembered,
  erased and unknown sources on Lite and PostgreSQL generation stores. The response carries
  only the status.

### Fixed

* Strict Lite MCP retrieval now waits for a verified current index and returns `LITE_REFRESH_NOT_READY` when startup or automatic refresh leaves the memo folder unconfirmed. This keeps superseded memos out of current evidence during refresh.

### Evaluation and limits

* Add raw MCP results and replay steps for the Juniper staging command comparison and the separate
  MemorySync preference control.

## [0.19.0] (2026-12-20)

RE-call 0.19.0 adds fact observations that can retire a contradicted current fact. Search can
return the scope an author wrote in a memo, and generation promotion and rollback report which
memos changed. This release also improves forget and tenant erase on Lite and PostgreSQL. Read
the upgrade notes before replacing a process that writes facts or delivers fact events. If you
configured answerability judge mode `admit`, change the configuration before starting the new
build.

### Upgrade notes

* PostgreSQL upgrades from 0.18.0 need migrations 0037 through 0047. Stop old processes that
  write facts or queue or deliver fact events before upgrading. Run `recall schema apply`
  before starting the new build. Apply migration 0047 as the owner of the existing
  `recall_redact_fact_values` function.
* After migrating, generate and apply `recall schema grants --role <fact writer> --controller`
  for the login that writes facts. This also covers a single login that serves and writes facts.
  Migrations 0039 and 0040 need the updated grants for fact probes, and migration 0046 needs them
  for tenant erasure. See the [PostgreSQL migration guide](docs/MIGRATIONS.md).

* Migration 0041 adds an index for reading the current facts at an instant. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0041
  refuses to start.
* Rebuild the current facts once per tenant if an older build wrote them. Rows it misfiled keep
  hiding a value that is current again: one superseded by a fact whose value was later erased and
  which was withdrawn, where the withdrawal is stamped before the assertion it names. After the
  migration, and after every writer runs this version, run
  `recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild` for each tenant, with
  `RECALL_FACT_WRITE_DSN` set on an install with a separate controller role. For a lite store, pass
  `--serving-dsn sqlite:///<path>`. An older build that rebuilds later misfiles the rows again. To
  find the affected tenants, add `--check --verify`, which exits 1 on a difference. `--check` alone
  compares only counts and does not see them, and `--reconcile` does not repair them, because their
  events are already filed.

* Migration 0037 adds the append-only `recall_fact_observations` table and its append function.
  Run `recall schema apply` before serving this version; a server whose database has not reached 0037
  refuses to start.

* On Lite, the first refresh after the upgrade reads each memo folder once in full, to pick up the
  new `scope:` line. Files that did not change are not embedded again, except memos that already
  have a `scope:` line, which are indexed again. The next `recall index` of a PostgreSQL store
  indexes the same memos again.
* The next `recall generation build` rebuilds once every memo that declares `scope`, `supersedes` or
  `recall_record`. The last two are included because two earlier changes to how they are stored
  never reached memos indexed before those changes. Vectors come from the embedding cache where it
  is on and still holds the text for the same model. A contextualized embedder, which encodes a
  document's chunks together, does not use that cache, so it embeds the rebuilt memos again, with
  any memo that shares their context group.
* A rollback, or two versions working on one store, costs extra indexing. On a generation store,
  once this version has built a generation, a build by an earlier version cannot reuse that
  generation's chunks. It derives every source again, except one it can still reuse from an older
  generation, and embeds again any text that is not in the embedding cache.
* Do not run this version and an earlier one against one store on Lite or with `recall index`. After
  one has indexed a memo that has a `scope:` line, the other indexes it again, and the earlier
  version stores it without its scope. With `recall index` this happens every time they alternate.
  On Lite it happens after the earlier version refreshes a folder that changed, and the next refresh
  by this version also reads the whole folder again.

* Migration 0042 repairs the PostgreSQL delivery queue after an erase. Run `recall schema apply` before
  serving this version; a server whose database has not reached 0042 refuses to start. Stop every
  process of 0.18.0 or earlier that queues or delivers events first: it can queue or send an erased
  event again. The migration deletes, in each tenant that had an erase, the queued events its ledger no
  longer holds. Then repeat any `recall forget` or `recall provenance erase` that failed. An error that
  0.18.0 or earlier left on a correctly erased event stays: `docs/MIGRATIONS.md` says how to clear it.

* A probe that reads NUL separated output, such as `/proc/<pid>/environ`, now needs one more line in its
  `[[probe]]` entry: `encoding = "nul-separated"`. Without it each of its observations is refused and
  nothing is recorded. Other entries need no change, and keep their definition digest.

* Migration 0045 makes PostgreSQL recognise an erased value by `redacted: true` alone. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0045
  refuses to start. It rewrites no row and needs no new grants. A lite file needs no migration.

* Migration 0043 lets a redaction marker keep the erased fact's validity window on PostgreSQL. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0043
  refuses to start. The migration rewrites no row. A lite file is upgraded when its fact tables are
  next opened. Stop every process of an earlier version that writes the database or the lite file
  before the first forget by this version: it ignores the kept window, so its forgets and fact
  applications file current facts under the old rule, and its `recall provenance erase` leaves the
  window in place. Nothing stops it from opening an upgraded lite file. If one wrote afterwards,
  then once every writer runs this version, run
  `recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild` once per tenant. The rebuild
  cannot restore the window of a fact the earlier version forgot. Repeating a tenant erase the older
  process made removes the windows it left, but permanently erases every fact value the tenant holds,
  including facts applied since.

* `RECALL_RETRIEVAL_PLANS_JSON` is now checked strictly at startup, so a configuration that used
  to load may stop the server with `RetrievalPlanConfigurationError`. Refused now: an unknown or
  misspelled key (at the top level or in a route), a duplicated key, an empty `scopes`,
  `modalities`, `source_prefixes` or `query_any` list, a route id of `single-tenant-compat-v1` or
  `data-gated-tenant-v1`, a `primary_tenant` missing from `allowed_tenants`, and a `rescue_tenant`
  equal to `primary_tenant`. Each of these used to start cleanly and then route wrongly or fail
  on every request that selected the route. An object or list inside `allowed_tenants` is refused
  with the same error instead of a bare `TypeError`. A `query_any` token with repeated inner
  spaces now matches the query as written, and tokens that are equal once case and inner spaces
  are normalised count as one query signal when routes are ranked.
* A route with no `scopes`, `modalities`, `source_prefixes` or `query_any` no longer matches
  every request. It is used only as `default_route` or when a request names its id, so a
  configuration that relied on such a route as an unnamed catch-all should name it as
  `default_route`.

* Migration 0046 lets a tenant erase rewrite an observation and adds `recall_erase_tenant_facts`. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0046
  refuses to start. Then generate the controller role's grants again
  (`recall schema grants --role <role> --controller`) and apply them: without the new grant,
  `recall provenance erase --yes` through that role fails and erases nothing. The migration rewrites no
  row. A lite file needs no migration.
* Upgrade every client that can run `recall provenance erase` before the next tenant erase: an earlier
  version does not erase observations, and PostgreSQL refuses its erase only in part of the cases. For
  a lite file nothing refuses it, and a process started before the upgrade keeps running the old code,
  so stop such processes before you erase.
* A value that an earlier erase, a forget or a withdrawal already took out of the ledger can still be
  readable in an observation. Running the erase again does not remove it, because the ledger no longer
  holds a value to compare the observation with, and no command erases it. `recall observations list`
  prints every stored observation of the tenant with its value, removed and expired ones included, so
  you can check what is left.

* Migration 0044 makes PostgreSQL check that a tenant erase covers the whole tenant. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0044
  refuses to start. It rewrites no row and needs no new grants. A lite file needs no migration.

### Added

* Add the [decision replacement example](examples/agentic-memory-decision-replacement/README.md)
  with the tested MCP calls and the evidence returned before and after the correction.

* Add a [Claude Code to Codex handoff example](examples/claude-codex-handoff/README.md)
  with the tested seed notes and both prompts.

* Add fact observations. `recall_observe_fact` runs a probe the operator registered in the
  `RECALL_PROBE_REGISTRY` file and records what it measured; while that observation is live a
  served fact it contradicts is retired and listed under `refuted`, a claim it contradicts is
  refused `CONTRADICTS_OBSERVATION`, and the measured value can be applied without a supersession
  link. `recall observations list|remove` shows and undoes them. For commands that run on the
  owner's workstation, `recall observe <id>` runs a probe of `~/.recall/probes.toml` and signs the
  observation, which `recall_observe_fact(signed=...)` records once it verifies under
  `RECALL_LOCAL_PROBE_KEY_FILE`. Only values a probe measured judge facts; a value an agent
  reports does not. See [the provenance controller](docs/PROVENANCE_CONTROLLER.md#observations).

* `recall generation promote` and `rollback` record what the activation changed: which memos were
  added, removed, changed state (for example `current` to `superseded`, or expired since the last
  activation) or changed content. The counts are printed, and one `generation_state_changes` event
  goes to the audit table, with ids and states but no memo name or text. See `docs/GENERATIONS.md`.

* Automatic federation in `recall_search` omits the image tenant (`re-call-multimodal`) for text
  questions that ask when something happened. A direct image tenant search returns
  `decision_state: out_of_scope` with no hits. The CLI labels it `OUT OF SCOPE` and exits with status 6.
  The decision ledger and dashboard track this outcome separately. A search that sends an image remains eligible. See [the multimodal guide](docs/MULTIMODAL.md#temporal-questions).

* Add optional vision ordering for trusted image hits in MCP search responses. It sends query
  text and authorized candidate originals to OpenRouter and preserves the existing trust decision
  and result membership. See the [multimodal guide](docs/MULTIMODAL.md#searching-image-memories).

* A memo can say where its rule applies: add one `scope:` line to its front matter. The text is
  stored on every chunk of the memo and returned with every search hit from it, whichever chunk
  matched, so a rule arrives with the limit its author stated. It is `rule_scope` in the
  `recall_search` answer (null when absent, left out of the compact assistant answer), a line under
  the hit in `recall search` and in the OpenCode and Hermes plugins, and metadata in the LangChain
  and LlamaIndex adapters. It changes no ranking, verdict, confidence, chunk text or vector. A bad
  line is left out with a warning that names the file and the reason, and the memo is still indexed.
  See [Memo scope](docs/API.md#memo-scope).

* Add a Python extractor for source-bound receipt fields and an opt-in MCP tool for whole-receipt item sums. The calculator requires a single chunk and falls back when the quantity or footer layout is ambiguous or a recognized tax, service, tip, delivery or fee row precedes the total.

* An agent can say where a fact's rule applies when it saves one: `recall_remember` takes an optional
  `scope`, at most 500 characters on one line (counted after trimming), and writes it as the memo's
  [`scope:` line](docs/API.md#memo-scope), so later searches return it with the memo as `rule_scope`. A
  scope with a line break or a control character, or one that exceeds the limit after trimming, is
  refused with the reason and nothing is written. A call without one writes the same memo as before. The Hermes and
  OpenCode plugins offer the parameter, and Hermes's write approval shows it.

* A memo can now declare whether it is an observation of one episode or a rule, in
  `recall_graph.claim`, and `recall.lessons.task_lessons` serves a rule as a rule only once enough
  distinct episodes support it and no later observation contradicts it. An observation reaches a
  task only when they share an instance key, and a memo without a valid claim is never served as a
  rule. An agent memory study (DejaVuBench, arXiv 2612.10884) found that task-specific notes and
  wrongly generalised rules were the memories that most often misled later tasks; this keeps the
  two apart. `remember` takes the claim as an optional argument ([API](docs/API.md)).

* The write-time hook shows where a memo's rule applies. When a memo it injects before a write
  states a [scope](docs/API.md#memo-scope), the hook prints it as a `Scope:` line above the memo's
  text. The line is printed whole and does not count toward the limit on the text, so a rule cut
  short still arrives with the limit its author stated. A memo without a scope is printed as before.

### Changed

* The CLI, dashboard and MCP share application workflows for graph retrieval, memory lifecycle
  and memo review. Storage and indexing use lower-layer records and interfaces, and serving
  reads compiled graph artifacts without loading the graph compiler.
  CI checks the numbered layers and prevents the reviewed imports from returning.

* The auditor brief renderer takes `whole_files`, the number of whole files a scope names. For a
  whole-file scope it shows every matching bug, with a character budget of 4000 per scoped file,
  where a fixed cap of five bugs had dropped the rest without a word. Lessons keep their cap of
  three, and the hook and a diff scope (`whole_files` 0) are unchanged.
* When a whole-file brief still runs out of room, it keeps the most severe bugs first (P1, then P2,
  then P3, then a bug with no severity), and the newest within a severity, rather than the first by
  id.

* Verify ECS secret rollout versions from batched task descriptions, avoiding a separate tag
  request for every task.
* Semantic lint reuses cached passage embeddings without storing new ones and skips temporary
  indexing when the corpus has no eligible closed decision.
* Clarify when setup saves its answers and how the generated memory starter's type field is used.

* Find the Claude Code setup guide and restart checklist together in the README.

* Link the [Codex integration docs](docs/CODEX_RECALL_INTEGRATION.md) to the tested fresh-session
  memory comparison.

* Refresh the architecture, setup, Lite, API and evidence guides for current RE-call behavior.
  Clarify strict trust, answerability, client registration, Lite upgrades and which embedding
  models the historical retrieval studies measured.

* Dense and learned sparse searches over a shared connection pool apply their planner settings in
  the pool's tenant transaction instead of a nested savepoint, saving two database round trips per
  query.

* The help and the closing preview line of `recall forget` and `recall withdraw` no longer use a dash
  as punctuation: the preview now ends `nothing deleted: re-run with --yes to actually delete.`

* `recall provenance rebuild` writes the current facts of all conflict keys in bulk instead of key
  by key, and an index serves reads of the current facts at an instant. A lite file gets the index
  when its fact ledger is next opened, or at its next `recall provenance rebuild`. A command that
  only reads the file, such as `recall provenance current`, does not add it.

* Filing a batch of fact events, as `recall provenance rebuild --reconcile` does, reads the events
  and the facts they name, and writes the current facts of all the conflict keys it changes, in bulk
  instead of key by key. A read of restated facts no longer costs one query per key.

* Near miss coverage, measured at calibration, now embeds every probe the vocabulary check lets
  through in one call where the embedder can batch queries: on the standard Voyage embedder
  (`voyage:`) that is one request per batch instead of one request per probe. Other embedders,
  `voyage-context:` included, embed each probe as before, so their vectors do not change.
  `recall.embeddings.embed_queries` is the batched counterpart of `embed_query`.

* Two facts of one key whose values are a number and the text of that number (`5432` and `"5432"`) no
  longer conflict: neither is refused or listed as `contested`, as an observation already compared
  them. A `supersedes:` link between the two still works, and superseding one supersedes both. A text
  with leading zeros agrees with its number too, so `"007"` and `7` no longer show as a conflict; two texts
  that differ, `"007"` and `"7"`, still do.

* PostgreSQL fact erasure and other fact writers acquire free conflict keys in batches ordered by
  key. A contested key still waits under the existing lock limits before any later key is attempted.

* The PostgreSQL images RE-call sets up now carry pgvector 1.0.0 and stay on Debian bookworm. The
  plain `pg18` tag moved to trixie, whose C library may sort some text differently, so an existing
  database opened on it logs a collation mismatch and asks for its text indexes to be rebuilt. A
  database first created between 2026-12-08 and this release may be on trixie and log the mismatch
  once it moves to bookworm: [the dependency guide](docs/DEPENDENCIES.md) has the two statements to
  run.

* A probe registry entry that holds a setting its kind or its parser does not use (`path` on a
  command probe, `argv` on a file probe, `pattern` for `exact` or `json_pointer`, `pointer` for any
  parser but `json_pointer`) is refused, also when the setting is empty, and the error names the
  entry, the setting and the kind or parser. Before, the setting was ignored, so the probe measured
  something other than its author meant. One such entry refuses the whole registry, so a registry
  that loaded before may now be refused: remove the setting the error names, or change the kind or
  parser to the one that uses it.

* The [production guide](docs/PRODUCTION.md) covers the 0.18.0 upgrade and labels the
  additional migration, compatibility and rollout steps for builds from master. The
  [engineering writeup](docs/WRITEUP.md) and [agent guide](docs/FOR_AGENTS.md) describe
  current storage, trust checks, and how to read and write memory.

* The README links the memory guides for Claude Code, Codex, OpenCode and Hermes on re-call.dev, so
  a reader can go straight to how their agent's built-in memory works and how to add RE-call.

* Lead the README with persistent memory for AI coding agents, link the practical guide, and
  put the existing quickstart near the top.

* The README opens with why an agent needs memory and how to install it, in short points, and its
  new Proof section adds RE-call's ATM-Bench board result (Recall@10 94.05) and its LegalBench-RAG
  mini result through the AMB harness (character recall@5 89.50, AMB's default file names), with the
  AMB submission that is still open, beside the AML Cycle 2 placings.

* The credential token rules of the hosted upload screen moved out of `recall_hooks.screening` into
  a new package, `recall_rules`, that imports only the standard library and ships in the wheel and
  the sdist. The screen finds the same tokens as before, and now reads a long run of signed token
  prefixes in linear time. `recall_hooks` needs an install that includes `recall_rules`.

* A red proof ledger row's `symbol` can name a module or class level assignment, such as a compiled
  pattern or a table of redaction rules, as well as a function or a `Class.method`. A proof that
  mutates a constant was refused as outside its symbol before, so it had to stay prose in the test
  docstring. CI's changed rows selection re-runs such a row when its own assignment changes, and
  not for an edit elsewhere in the file.

* `recall schema migrate` now reports a held migration lock as "a RE-call schema migrator or compaction is already running", as `recall schema compact` already did, because a compaction holds the same lock. Both commands now share one lock protocol, so `schema compact` also restores the connection's `statement_timeout` and `lock_timeout` before releasing the lock, as migration always did.

* The `keep-memory-current` and `re-call` skills, in the Claude and Codex plugins, now tell an agent
  when to add a [`scope:` line](docs/API.md#memo-scope) to a memo it writes: when the main rule or
  finding holds only in some place, naming where it applies and the nearest place it might wrongly be
  applied, on one line, and not for a side detail or for status. Whether the extra parameter changes how small models
  write memos has not been measured.

* `scripts/encode_sparse.py` records the SHA-256 of each encoded text as `text_sha256` in its
  artifact. An artifact without it, which is every one saved by an earlier version, is refused by
  `scripts/load_sparse.py` and by `--resume`: encode the passages again. A load also exits with
  status 1 when a chunk's text has changed since it was encoded.
* `PgVectorStore.upsert_sparse` takes `(text_sha256, weights)` for each chunk id instead of the
  weights alone. `recall.types.source_content_digest` computes the digest of the encoded text.

* `scripts/load_sparse.py` exits with status 1 when a vector in the artifact has no chunk in the
  table for the tenant, says so on stderr, and does not write that vector. Index the corpus before
  loading: a load that ran first used to keep its vectors for the chunks indexed later, and now has
  to be run again after indexing. A load into the wrong tenant used to exit 0 and look complete
  although no search could return its vectors. The `done` event reports `written` and `skipped`
  beside `sent` and `rows_in_table`.

* A trusted search in dependency `enforce` mode no longer builds the whole current state
  projection to read its dependency graph. The new `recall.current_state.project_dependency_state`
  reads the same rows and graph and returns the same dependency projection. It still builds each
  source's authored state, which the dependency projection is built from, but skips each source's
  served record and the projection id the trust gate discarded. Over 2000 in-memory sources the read fell
  from 362 to 941 ms to 226 to 306 ms per search.

### Removed

* `recall.query_anchor_admission` is removed. No code path imported it since the spare slot
  evaluation it served, and its query anchor policy was referenced nowhere.

### Fixed

* The supersession arbiter now discards model proposals with nonfinite confidence scores, so an
  infinite score cannot become a certain recommendation.

* Validate structured fact and evidence card validity bounds chronologically across daylight
  saving time transitions while preserving their original offsets in serialized payloads.
  Bounds whose custom timezone supplies no UTC offset retain Python's native comparison rules.

* Use the same accepted atomic rescue modes for global and per-tenant settings.

* Atomic memo edits refuse files with multiple hard links so every alias retains the same contents.

* Atomic writes use a bounded temporary name so long destination names fit the filesystem's filename
  limit.

* Fix Aurora point-in-time restore requests while retaining the configured KMS key. Require the restore drill tag before deleting a temporary cluster or writer, interpret restore timestamps without offsets as UTC, and send checksums with S3 backup receipts.

* Bound outstanding federation work across requests while preserving each request's latency budget.

* Clarify the durable idempotency required for retrying writes and identify the candidate limits used by configured MCP federation routes.

* Backup creation verifies encryption before requesting a snapshot and before reporting success or uploading a receipt. Backup help distinguishes receipts from snapshot metadata verification.

* Aurora backup restore refuses a missing confirmation before opening the backup manager.

* The BM25 baseline's `search` now orders tied chunks by id, as its index does, so two runs give
  the same ranking. It sorted by score alone, so chunks with equal scores kept the order the store
  returned the rows in, and the evaluation harness's BM25 arm could report a different second
  result for the same question between runs. A store that yields one chunk id twice is now refused,
  since a ranking that breaks ties by id needs the ids to be unique.

* Bulk forget indexes saved card aliases once for the pruned sources it removes.

* The CLI command inventory includes the top-level calibrate command.

* `CalibrationArtifactV2` converts overflow in external carry forward numbers into a named
  validation refusal and rejects cumulative deltas smaller than their current step. Generation
  garbage collection removes labelled query sets only after their last calibration reference is
  gone.
* BREAKING: answerability judge mode `admit` is rejected. A judge can annotate support or, in
  `gate` mode, withhold confident hits on a `not_stated` verdict; it cannot promote a
  `low_confidence` hit to `ok`.

* Check the embedder against the generation pipeline before scoring a calibration drift probe.

* Calibration drift rejects an explicit glob unless a directory path is selected.

* Screen-only drift help explains the recommendation and the strict exit status.

* Report invalid drift screen fractions as a usage error before reading the corpus.

* Keep an existing calibration bundle intact if a replacement export fails before publication.

* Calibration commands reuse the scoring embedder for publication upkeep, and automatic calibration skips loading a model when no scoring is needed.

* Calibration carry-forward and auto rebuild serving rescue artifacts after publication even if command output cannot be written.

* Calibration registers served-gap through its shared parser helper.

* Bind restore validation to the restored writer and check the configured checksum format before
  provisioning a drill. Use the same source name for drill targets and their IAM resource patterns.
* Verify secret rotation against explicit version expectations and label tasks with the versions
  loaded at bootstrap. Preserve SDK binary secret values and reject ambiguous destination mappings.
* Make setup preserve literal dotenv values, conceal interactive credentials, pin the selected
  reranker, and validate calibration labels and the database used for schema preparation.
* Make semantic lint ignore directory matches and ambiguous reference stems while allowing enough
  retrieval candidates for long memos.

* Keep control characters out of memo prompts and omit pasteable suggestions that would change the candidate identifier.

* Keep global CLI option abbreviations working with lazy command registration and display a safe
  diagnostic for database driver errors.
* Reject invalid Aurora restore timestamps and empty receipt destinations before starting a cloud
  operation.
* Validate object lists consistently in manifest verification and generation builds, and reuse the
  build embedder for the drift advisory.
* Reap dashboard-owned SSH processes after startup failures and shutdown.
* Open Lite erasure with the stored vector width and defer embedder construction until any
  required calibration upkeep after deletion.

* Report invalid runtime route settings as CLI errors and validate audit record anchors even when
  the Lite database is absent.
* Report unusable routed generations in enterprise status and read the registry once.
* Check migration credentials and Docker Compose before schema inference or quickstart
  provisioning, and reject repeated secret names before ECS verification.

* Receipt reconciliation now refuses scratch tables and reports a concurrent receipt conflict with a clear CLI error. Manifest creation publishes complete bytes and prints pins for that publication. Verification refuses empty manifests from both local and S3 sources. Lite fact erasure reports the committed operation even if explicit compaction fails. Graph compile estimates no longer initialize an embedder. Lite graph compile validates the selected store before a build or estimate. Forced Lite refreshes, prune overrides, and binding changes wait for their own write turn. Lite refresh refuses if its embedder binding changes while it waits. Lite review checks its tenant and table before acting, and Lite commands stop on a broken dotenv file before selecting a store. Lite rebuild checks and erase previews leave the schema untouched. PostgreSQL provenance validates the selected controller connection.

* Clarified CLI help for lint, manifests, and JPEG images. Shared the provenance decision response and the query review retention rule across their callers. Receipt reconciliation bounds result file reads and checks the replay limit before parsing JSON. Applying reviewed lint edges reuses the corpus graph while checking each write in order.

* Schema commands validate the connection they use and explain how to generate grants for separate
  serving and controller roles. Quickstart serializes provisioning and removal for the same Compose
  file and explains where to find plugin connection settings. Verified fix selection accepts a
  legacy PostgreSQL read snapshot. Enterprise retirement warns that it affects the whole database
  and refuses when the named tenant still has pending migration events for the generation.
* Enterprise status reads the registry, migration ledger, route and pending event count from one
  snapshot so concurrent routing changes cannot mix versions in the report.
* Quickstart uses a unique Compose project for each stack and pins its operations to a local
  Docker engine. It records the project and engine before provisioning. Earlier or unreadable
  Compose files stay in place for manual recovery.

* The calibration, generation, extraction, and rewrite CLI command families now live in focused
  modules. `recall extract run --recheck` without `--cache` refuses before reading the corpus, and
  dashboard startup reaps the SSH process when its tunnel times out.

* The CLI no longer runs the PostgreSQL credential check on a lite store's `sqlite:///` address.
  The check reads a DSN with libpq's parser, and it let a lite address through only because
  psycopg rejected it with one particular exception class. In a process where psycopg had been
  imported twice (a test run under coverage measuring a `recall.lite` module was one), the
  rejection arrived as another class and every lite command stopped with
  `OperationalError: missing "=" after "sqlite:///..."`. A lite store carries no credentials, so
  there is nothing for the check to judge; PostgreSQL DSNs are checked as before.

* The CLI command package describes the Lite parser’s deferred dependency on the main CLI.

* Correct the internal documentation for on-demand CLI runtime route resolution.

* Lite index rechecks the embedder binding under the write lock and finishes upkeep after an output failure.
* Lite refresh check avoids redundant corpus inspection. Review exits 1 when a decision requires reconciliation.
* PostgreSQL erase and writable rebuild verify the controller database and fact relations, and use pinned operation sessions when a separate controller DSN is configured.
* Prune and reconcile help describe the configured limits and repair behavior. Search help documents the out-of-scope exit code.

* The configuration report (`recall_mcp.config_report`) scans a long run of URL scheme characters
  once. A 16 KB setting value such as `a.a.a.` took over a second, four times as long for each
  doubling. What the report withholds is unchanged.

* Heading context now advances through each document’s headings as chunks move forward, avoiding repeated scans for documents with many headings and chunks.

* **Current facts no longer list a restated fact whose memo is not served.** When a fact had been
  superseded and then stated again from another memo, a read from the current-facts tables also
  counted the memo of the retired statement, so the fact stayed listed after the store stopped
  serving the memo that states it now. The read now gives the same answer as replaying the ledger.

* Current facts respect the MCP server's configured stating rule when it differs from the process
  environment.

* `project_current_state` now reports the same generation id as `recall records` for the same store.

* A current state record's `state_id` now covers everything the record holds. Two records that
  differed only in validity dates, chunk ids, successors or diagnostics shared one id, so a client
  comparing ids at one `as_of` could miss the change. Ids from `project_current_state`, and from
  `recall_current_state` without a source policy, change once with this release.
* When one chunk of a source has no validity end and another has one, current state now reads the
  source as open ended. It took the dated end, and could report the source `expired`. A missing
  start is read the same way.

* A supersession cycle's graph diagnostic now has the same id, edge order and message however the
  graph walk reaches it. The diagnostic was built from the cycle as the depth first walk entered
  it, so adding an unrelated file that sorted earlier and led the walk into another member of the
  cycle changed the diagnostic's id, the order of its edges and the member list in its message,
  and the id was hashed from a different member than the diagnostic's own reference. It is now
  built entirely from the cycle's canonical rotation.

* If its port is busy, the dashboard asks the operator to choose an available port.

* Dashboard startup refuses to use the current directory when dotenv loading failed and no root was selected.

* Dashboard help describes its optional database and SSH connections.

* The dashboard reports invalid UTF-8 in the DSN file without displaying its contents.

* The dashboard honors an explicit SQLite serving store when no DSN file is supplied.

* Dashboard tunnel startup reports an SSH launch error and exits with usage status.

* Report malformed dashboard tunnel ports as a usage error.

* A decision ledger refusal record now stores `valid_time`, the caller's `now`, as a decision record
  already did. Before, a refused search under `now` without `known_as_of` did not say which instant
  it was judged against, and query review mode recorded it as a `serving_call` with its screened
  query, where the same search answered is a `historical_replay` with the query withheld.

* Erasing a tenant's data now scrubs the sparse vectors of exactly the chunks its DELETE removed.
  A chunk written while the erasure ran was deleted with the rest, but its sparse term weights
  stayed behind, so the erasure was incomplete.

* A filtered dense search now returns its rows in ascending distance order, ties broken by
  root-relative file, then ordinal, then id, as lexical search breaks them.
  Under the default `hnsw.iterative_scan = relaxed_order` the HNSW walk may return rows slightly
  out of order, and fusion ranks by position, so a misordered row got the wrong weight. The walk
  now runs in a materialized subquery and its rows are sorted by distance outside it, as pgvector
  recommends; recall is unchanged.

* A dependency invalidation chain names each hop once. When the failing prerequisite lay two or
  more hops below a document, the chain that `recall_current_state` shows, and that a withheld
  search hit carries, repeated its first hops: `c.md`, `b.md`, `c.md`, `b.md`, `a.md`,
  `missing.md` instead of `c.md`, `b.md`, `a.md`, `missing.md`. A chain cut at the depth limit
  also repeated its last node. Which documents are invalidated, and why, is unchanged.

* Document the evidence card fields and canonical SHA-256 format used to derive immutable card IDs,
  so maintainers can assess identity changes before making them.

* Keep the production trust warning when doctor receives an explicit development override. Skip scanning watched folders after a successful lite refresh.

* `recall doctor --table` with the name of a table RE-call manages itself, such as
  `recall_chunks_v1`, now says to point `--table` at a chunk table. Before, it advised
  `recall schema apply`, which refuses that name, or upgrading or downgrading RE-call, which
  cannot help.

* Make `recall doctor` inspect the selected PostgreSQL serving route, preserve connection options, and reuse its bounded session for migration and calibration reads. Report malformed configuration and missing embedder capabilities without aborting the report, and keep tenant identifiers outside copyable commands when they require shell-specific quoting. The dashboard also skips malformed MCP entries while listing valid registrations.

* Keep the first spelling of a case-insensitive environment variable in Windows dotenv files. Roll back earlier additions if the platform rejects a later assignment.

* Error messages scrubbed of a URI DSN's password now find that password as libpq reads it: a query `password=` ends at the next `&`, a percent-encoded key such as `pass%77ord` counts as `password`, the userinfo ends at the first `@`, a `#` stays part of the password, and a host that Python's URL parser refuses no longer hides the userinfo password. Each of these used to leave the password visible in the error text the doctor, the installer and the desktop app show.

* Connection diagnostics recognize TLS private-key passphrases in PostgreSQL URI DSNs.

* `recall-enterprise cutover --allow-divergent-corpus` no longer promotes a shadow generation whose
  index is invalid or whose row level security is not forced. The flag waives the corpus comparison
  only; before, it skipped these catalog checks too and could promote a generation the serving
  store refuses to open. A refusal caused by those checks no longer suggests the flag, and it
  names the generation that fails (active, shadow or both).
* Generation parity (`recall-enterprise parity` and the cutover check) now compares chunk counts
  per source, so a chunking change whose per-source differences cancel in the total is refused.
* The [enterprise runbook](docs/ENTERPRISE_RETRIEVAL.md) now says that the content hash control in
  `benchmarks/check_generation_parity.py` ships only in a repository checkout, and gives the
  command to run it with the DDL credential.

* Read one outbox payload at a time during enterprise replay so a large queue does not accumulate in client memory.

* `recall-enterprise status` now reports the outbox depth as `pending_event_count` without loading or returning pending event summaries, keeping corpus text and vectors out of status output.

* An erasure no longer leaves a replay receipt that names an erased fact. `recall_apply_fact` wrote
  its receipt after committing the fact, so a forget or a tenant erase in between missed it, and the
  receipt kept ids that hash the erased value. It now stores the receipt only while those ids are
  still held and, on PostgreSQL, no erasure is running; otherwise the caller gets its answer and can
  send the same `request_id` again. A refusal the fact ledger did not record (`REQUEST_ID_REUSED`,
  `REQUEST_ID_RESERVED`) keeps no receipt either: a retry is judged again.
* `recall provenance erase --yes` deletes the tenant's replay receipts also when there is no fact
  value left to erase, and in a lite file that holds receipts and no fact table. Before, it reported
  success and left them. On PostgreSQL every tenant erase now appends its row to
  `recall_fact_redactions`. The preview no longer prints `receipts_deleted: 0`, which it never counted.

* `recall_forget` and `recall_withdraw` that give up waiting for the tenant's fact applications or
  another erasure now answer `erasure_lock_busy` and release the idempotency key, so the same call
  can be sent again. They answered a bare tool error and kept the key, although nothing was deleted.
* `recall provenance erase --yes` on PostgreSQL waits for running fact applications, as a forget
  does. A fact applied during the erase could keep its value.
* A command that PostgreSQL stops at a lock or statement time limit says so and suggests a retry,
  where it told the user to check the database configuration.
* The help of `recall provenance rebuild` says that a rebuild can correct wrong answers, when an
  older build filed a row wrongly.

* `RECALL_EVAL_CLOCK` is now listed in `docs/ENVIRONMENT.md`, `.env.example` and the runtime
  environment schema. It was read at server startup but documented only in `docs/API.md`.

* `recall_evidence` keeps the cosine and confidence of a trusted ranked hit that the related
  expansion, or a query-aware neighbour read, also returns. Such a hit used to be marked as related,
  so its scores were reported as `None`. An item the expansion alone added still reports `None`, and
  so does a ranked hit the trust gate demoted that a neighbour read admits. With
  `RECALL_QUERY_AWARE_EVIDENCE` on, the neighbour reads of one evidence bundle also share one store
  snapshot instead of opening one per anchor.

* An exact dense search no longer fails outright when one chunk in scope carries an all-digit
  `segment` of 20 or more digits (for example from document frontmatter). Its tie-break cast that
  value to `bigint`, which raised "out of range" for the whole query; it now ranks the segment as
  a number, through the same cast the chunk ordinal tie-break uses.

* On PostgreSQL, a fact application or a stated facts reconcile that arrives during a long
  `recall provenance rebuild` waits up to 300 seconds for it. It was refused as
  `LEDGER_UNAVAILABLE` when the ledger's statement timeout ran out, and still can be when the
  rebuild outlasts that wait. During the wait it does not hold the lock a forget needs. An
  application that waits for a rebuild or a forget is no longer refused because PostgreSQL closed
  its idle evidence card connection.

* A fact dated at the edge of the calendar with a time zone offset, such as a `valid_until` of
  `9999-12-31T23:59:59-05:00`, no longer stops a lite store from rebuilding its current facts. Such
  a fact also rolled back the erasure of unrelated forgotten values. A read at an instant outside
  the years 1 to 9999 in UTC now replays the ledger, where a lite store raised an error and
  PostgreSQL could leave out facts that have no end date. On PostgreSQL,
  `recall provenance rebuild --check --verify` now reports a row an older build stored with such a
  bound, where it ended in a database error, and a rebuild replaces it.

* A value superseded by a memo that was forgotten and then withdrawn is listed as current again,
  whatever order the ledger holds the two events in. When the withdrawal sorted before the assertion
  it names (a clock that stepped back, or two writers whose clocks differ), a rebuild of the
  materialized tables, which erasing a forgotten value also runs, could file it under no key and
  keep the older value hidden, while a replay of the ledger listed it.
  Tables written by an older build keep their rows: once every writer runs this version, run
  `recall provenance rebuild` once per tenant, as the upgrade notes describe.

* The error for events missing from the fact ledger gives their number. It listed their ids, and an
  id from before an erasure is a hash of the erased value.
* `ControlPlane` refuses a `statement_timeout_ms` below 1. PostgreSQL reads 0 as no timeout.

* On PostgreSQL, forgetting or withdrawing a memo that no fact rests on, and a `generation gc` that
  retracts nothing, now read the tenant's fact history once instead of twice in that step. They hold
  the lock every fact application waits for, so on a long history the second read delayed those too.

* A SQLite evidence card, or an event queued in a `SQLiteMaterializationOutbox`, can no longer be
  rewritten by an `INSERT OR REPLACE`: the statement is skipped and the stored row stays. A file of an
  older release gains this with the next card stored or event queued.
* Forgetting a memo on a lite store whose outbox holds many events no longer decodes each of them
  while it keeps other writers out: checking 20,000 queued events took about a third of the time.
  An event queued with a key the ledger's event does not have is dropped, where that key and its value
  used to stay. `recall provenance erase --yes` reports the events it dropped as `deliveries_dropped`.
* `recall provenance current --sqlite-path` refuses a path that does not exist, or a file without a
  fact ledger. It used to create the file, or the tables, and list no fact.
* An outbox claim or a recovery pass with `limit=True` is refused, where it read as 1, and
  `InMemoryFactLedger` refuses a card of another tenant or generation, as the SQL ledgers do.
* Closing a `SQLiteEvidenceCardStore` from another thread waits for the write in progress, which
  used to fail. A write of the current-facts tables of a SQLite file whose last step fails is rolled
  back, where it kept the file locked for other writers. A PostgreSQL fact connection whose settings
  fail is closed at once.

* Two fact applications or refusals sent at once under one request id are now answered as if one had
  followed the other. On PostgreSQL both could miss the other's event, and the second failed with
  `LEDGER_UNAVAILABLE`, which invites a retry, instead of `REQUEST_ID_REUSED` or the recorded event.
  Nothing wrong was stored.

* `RECALL_STATEMENT_TIMEOUT_MS` now also limits the fact ledger, the evidence cards and the
  observations the server opens on PostgreSQL. They always used 15 seconds, so a larger limit did not
  help a slow fact call and a smaller one did not bound it.

* Current fact listings exclude evidence from retired assertion episodes and hide reasserted facts
  when their current episode has no served evidence.

* Current facts list a fact that two memos state independently whichever of the two is served. The
  fact was dropped when only the memo that stated it last was served. A listing that replays the
  ledger no longer cites a memo whose statement was withdrawn.

* `recall.declared_keys` now trusts a fact listing only when its `served_state` is `ok`. A caller that
  passed a listing with a missing or an unknown state got a `current` receipt or a memo to supersede,
  as if the listing had been checked. The MCP write path always sets one of the known states, so its
  answers do not change.

* Facts and evidence cards refuse a mapping key that JSON stores under another spelling (`True`,
  `False`, `None` and non finite numbers) and two keys that become the same string, such as `1` and
  `"1"`. Such a fact could be accepted under an id its stored form does not reproduce, after which
  reads of the tenant's ledger failed, and colliding keys gave different values one fact id.
  Claims read from JSON have string keys and are not affected. `recall_observe_fact` now answers
  `recorded: false` for a probe whose parsed value cannot be stored: a non finite number or invalid
  Unicode raised an error before, and a value with two keys of one canonical spelling was stored
  with one of the two left out.

* The PostgreSQL materialization outbox now refuses an event id that another tenant's queued event
  holds, as the SQLite one did and the guide says, and one that a concurrent writer of the same
  tenant has just used for a different event. It reported the event as queued and dropped it, so it
  was never delivered. `enqueue` raises the same `ValueError` as for a changed event under a stored
  id, without naming the other tenant, and a fact application whose event cannot be queued is
  refused with `LEDGER_UNAVAILABLE` and asserts nothing. The ledger's own event ids hash the tenant
  and the application, so this concerns ids given by a caller.

* Fact deliveries that keep failing no longer block newer ones. Every `MaterializationRecovery` pass
  claimed the oldest undelivered events, so once as many events as the pass limit failed for good,
  nothing queued after them was ever delivered. All three materialization outboxes now claim the
  least attempted events first, and the oldest first among equals.

* A finished fact delivery stays finished. The in memory and PostgreSQL materialization outboxes kept
  the lease token after a delivery was marked, so the same worker could turn `applied` back into
  `failed` and the event was delivered again. Marking a delivery now ends its lease, as it already did
  on SQLite, and a second mark with that token is refused as a lost lease.

* `MaterializationRecovery.reconcile` works on a database whose time zone is not UTC. The outboxes
  compared the text of an event's `created_at`, so an event read back in another zone was refused as
  a "materialization event collision". They now store the instant in UTC and compare instants, so
  events queued before this release match too.

* A fact probe refuses, as a probe error, output that JSON parsing cannot read (an integer of more
  than 4,300 digits, very deep nesting), and a value or a registry entry that holds a NUL character,
  which PostgreSQL cannot store. A pointer token such as `²` names nothing; it raised an error.
* A probe registry refuses a `ttl_seconds` above 1,000 years. Such a probe was accepted and then
  failed on every measurement.

* Forget now matches erased memo names and absolute sources against whole JSON string values in replay
  receipts. A source used only as a metadata key or within a longer string leaves its receipt in place.

* On PostgreSQL, when a value is erased while `recall provenance rebuild --reconcile` is starting to
  file events that name it, the reconcile reads those events again once it holds its locks. It could
  store a reason that named the erased value's old fact id, and leave the tenant's reads replaying
  the ledger until a rebuild. The transactions that write the fact ledger and its
  current facts now use READ COMMITTED whatever the server's default isolation is.

* Forgetting a memo, and generation garbage collection, now treat a value that another value has
  replaced as replaced. A memo that had only repeated the value before it was replaced no longer
  keeps a later statement of it listed by `recall provenance current` once that statement's memo is
  forgotten, unless that statement is on the same evidence card as the one the memo repeated.
  A replaced value is retracted too once every memo it was accepted from is forgotten or collected, so
  withdrawing the memo that replaced it no longer lists it again in `recall provenance current`. The
  number of retracted facts both report (`facts_retracted` for a forget) now counts only the facts
  that left the ledger's listing for every date, not a value that had already been replaced. A memo
  that states a replaced value and returns after `recall generation gc` removed it no longer makes that
  value current again beside its replacement; withdrawing the replacement with `recall withdraw` or
  `recall_withdraw` lists the value again at once, and when recording it failed or was interrupted,
  running the same withdrawal again records it (a `recall_withdraw` sent again with the same
  `idempotency_key` returns its stored receipt instead: a new key, or the next stated reconcile,
  records it).

* `PostgresCurrentFacts`, `PostgresFactRedactor` and `PostgresObservationStore` refuse a
  `statement_timeout_ms` below 1, as the fact ledger does. PostgreSQL reads 0 as no timeout.

* Withdrawing a memo now gives back what its fact replaced in two cases where it did not. When two
  memos stated one fact and each was withdrawn in a call of its own, the value the fact had
  replaced stayed retired, although one call for both gave it back. When a memo stated a value
  again after another value had replaced it, the older replaced memo counted as still stating the
  value, so the withdrawal changed nothing. One case remains: when the memo withdrawn first is the
  only one that recorded the replacement and another memo still states the fact, the replaced value
  can stay retired. Naming every memo that states the fact in one call undoes the replacement, as
  does withdrawing the first again after the others. `facts_withdrawn` counts the facts taken back
  that no remaining memo lists for any date.

* A PostgreSQL fact writer waits up to 300 seconds for the writer ahead of it. The statement timeout used
  to end that wait. So a forget that met a rebuild of the current facts longer than 60 seconds deleted the
  memo, kept its fact values and reported `facts_redacted: -1`; a forget's retraction, an application or an
  outbox enqueue gave up after 15 seconds. `RECALL_STATEMENT_TIMEOUT_MS` still limits each statement's own
  work.

* `recall index <file>` on a memo you forgot clears its forgotten mark only once the file is
  indexed. An index that failed (an unreadable file, an embedder error) used to clear it anyway,
  so the next refresh of the folder brought the forgotten memo back.

* Preserve the best-ranked secondary result and its lineage when multiple federation legs return the same chunk.

* A file lock call that cannot work at all (for example EBADF, ENOLCK or EOPNOTSUPP) now raises its real error instead of being reported as a busy lock after a 30 second wait; only the platform contention errors still mean the lock is held elsewhere.

* A contended file-lock wait stops retrying when its deadline expires. A zero wait still makes one
  immediate attempt.

* A process waiting for a contended lite writer mutex, the `recall fix` supersession lock or the view erase lock now backs off from 2 ms to at most 50 ms between attempts, instead of polling every 2 ms (about 15,000 lock calls in a 30 s wait); it still gives up at the same deadline.

* Stores that read a fixed PostgreSQL generation recheck its state at the start of a new read.

* Forget now deletes matching replay receipts when the erased source has no facts or evidence cards to rewrite.

* A frontmatter `title:` written as a YAML block scalar (`title: >` or `title: |`) is now read
  from its indented lines, with its quotes kept as written, and an empty `title:` falls back to
  the first H1 and then the file name. The block indicator (a lone `>` or `|`) or an empty
  string used to become the title.

* The frontmatter title regression test now checks the heading fallback on long indented lines.

* In auto mode, attempt to bind calibration to a validated generation even when drift is stable.

* Generation validation now runs drift checks only after the new generation can be scored. The CLI checks that the scoring embedder matches the recorded build pipeline.

* `recall forget` and `recall withdraw` on the generation route now find a memo by the
  root-relative name that a search hit and `recall provenance current` show. The preview matched
  the stored URI only, so it called such a name "not present", and `--yes` erased the memo and then
  printed that it was "NOT erased". The preview now asks the same resolution and source policy
  check as the erasure, so it also refuses a name two memos share, and a memo whose identity the
  policy cannot verify, instead of leaving `--yes` to refuse them.

* Generation erasure includes exact manifest sources when checking for ambiguous names.

* Generation cleanup now checks surviving memo evidence while source publication is blocked for the same tenant. A build that already restored a supporting memo keeps the fact current.

* Report malformed build and verification manifests as CLI errors for both local and S3 inputs.

* Generation promotion and rollback state the original tenant and generation when advising a retry for failed stated-facts recording.

* Generation build tells operators which tenant and generation to use when validating against the same database.

* Graph first query construction now decides which entity a query names by the entity resolver's
  rules, so a label two entities share no longer nominates both, and the query is normalized once
  rather than once per label of every entity.

* PostgreSQL graph requests pick up completed graph rebuilds without restarting the server.

* An in memory materialization outbox returns `None` for an event it does not hold,
  matching its typed contract and durable implementations.

* `RECALL_INDEX_ALLOW_CONCURRENT` now turns off the single-writer index lock only for 1, true, yes or on. Before this, any non-empty value turned it off, `0` and `false` included, so an operator who wrote `=0` to keep the guard on let two indexers run against one corpus.

* When a second indexer is refused, the message names the run actually holding the lock. It
  could name a backend in another database on the same server that held the same lock key, and
  on a machine with a non-ASCII hostname it lost the pid: PostgreSQL stores each non-ASCII byte
  of `application_name` as a four character `\xNN` escape and then clips it to 63, so the host
  filled the budget. The name is now built and clipped in the form the server stores.

* The warning and startup refusal for the built-in `recall:recall` credentials against a remote host no longer tell you to set the password via `RECALL_DSN`. The connection string being judged often comes from `RECALL_SERVING_DSN`, a migration or controller DSN, or `--existing-dsn`, so the message now points at the connection string itself.

* `recall provenance current`, which reads the fact ledger alone, no longer cites a forgotten memo
  as the source of a fact another memo still states, and no longer lists a fact whose memos are all
  forgotten when the erase of its value has not finished.

* Forgetting a source now also erases the learned sparse vectors of its adopted v0.8 chunks.
  `GenerationManager.forget(source, legacy_table=...)`, which `recall forget` uses on an install
  that serves generations, deleted the chunks from the legacy table but left their term weights in
  `recall_sparse_v1`. It affected only tables encoded for learned sparse search. The weights now go
  in the same transaction as the chunks, under every sparse profile, and the forget and a concurrent
  `upsert_sparse` on that table wait for each other. The forget runs in READ COMMITTED whatever the
  session's default isolation. Vectors left by an earlier forget are not removed by this change.

* Lesson rule evaluation preserves fractional timestamp ordering when deciding
  whether an observation contradicts a rule.

* Refuse new lesson claims whose scope or instance aliases disagree after trimming. Exact
  completed writes can still replay. Indexed observations with conflicting instance values
  can still contest rules through valid outcomes or values and provide no support or cases.

* Writing a lesson claim returns a refusal when its value would change or fail to encode as JSON.

* Lesson selection skips outdated search excerpts when a memo changes and can still use a current
  excerpt of the same memo.

* Lesson rule evaluation checks observations that followed the rule and failed
  or share its key.

* The lesson parser and memo writer refuse Python claims with non-string field names.

* Lesson selection skips corpus reads when a search has no trusted hits.

* Lesson selection enters the store snapshot once, so custom stores can provide a snapshot that
  only permits one active read context.

* Lesson selection reads claims and memo status in one store snapshot, so a generation promotion
  cannot pair a claim with the preceding generation's status.

* `recall.lessons` now tells apart two memos that hold the same relative path under two indexed
  folders. Such a path read as not current, so a live rule was reported `retired` and never served,
  and the second folder's claim was dropped. Each copy now keeps its own claim and state, and is
  named by its absolute source, as the current state projection names it; a path only one folder
  holds keeps its relative name.

* Use resolved memo identities for supersession advisories and warn about succession only when the parsed version increases.

* The Lite schema compaction refusal explains that optional vacuuming compacts the file as part of
  an intentional erasure. Lite erasure already zeroes freed bytes. If another reader blocks the
  closing checkpoint, the erasure receipt explains that the write-ahead log may retain bytes until a
  checkpoint can truncate it.

* A transaction time replay (`known_as_of`) of the current state projection on the lite edition
  now dates each record by its chunks' `first_indexed_at`, the instant the supersession edges are
  already dated by. Before, every lite chunk was read as undated, so a document indexed after
  `known_as_of` was reported `current` rather than `not_yet_known`, and a dependent of it stayed
  current under dependency enforcement. A store that cannot date its chunks now refuses a
  `known_as_of` projection instead of answering it as if every chunk were known; the trust gate
  turns that refusal into `DEPENDENCY_UNAVAILABLE`.

* Lite refresh now rebuilds memo vectors when the embedding fingerprint changes, even when the files are unchanged. Strict search refuses a runtime embedder that differs from the profile recorded with the Lite calibration. A legacy store records the new identity on its next refresh.

* An empty embedder option no longer authorizes a model switch during Lite index or refresh.

* Print the receipt for a committed Lite forget or withdraw when optional upkeep is interrupted.

* Lite metadata commands refuse SQLite files without a valid store identity and core corpus schema before opening the store.

* Lite redaction streams standalone evidence cards and sorts only rewrite candidates, so forgetting
  one memo no longer holds the tenant's complete card payloads in memory.

* PostgreSQL setup now identifies a Lite migration DSN before starting the wizard or opening either
  database.

* The supersession reader now refuses malformed stored claims instead of treating them as empty,
  so a damaged record cannot make a retired memo appear current again.

* Reuse the refusal for an oversized scoped graph while the corpus is unchanged, and apply the
  active MCP server's graph precision settings.
* Skip source inventory reads for use reports that name no memories, and give accurate advice when
  search or evidence abstains after an answerability veto.

* Report active federation prefix and rescue counts for the delivered hits.
* Return cached federation embedders promptly during a cold build of another profile.

* Keep late federation work from overriding the primary deadline decision.
* Count trusted graph additions in the final query construction response.
* Report the actual corpus generation in Lite reasoning graph projections.
* Keep undefined graph cosine scores from displacing finite evidence.
* Reuse the matching retrieval vector when scoring query construction graph candidates.
* Return a structured refusal when the fact probe registry has invalid field types or encoding.
* Skip graph candidate metadata reads when no evidence slot can be filled.
* Make MCP fact workers use the server settings and validate the PostgreSQL controller target.
* Keep trusted graph additions bound to the seed retrieval's calibration.
* Return a stable MCP error when a registered probe cannot be measured.
* Reserve fact probe cooldowns before capture so concurrent requests and failed measurements
  respect the same one-minute interval.

* Preserve abstention in shadow federation and report lineage only for delivered hits. Count failed graph retrieval attempts, honor the validated graph settings, and apply graph candidate exclusions and tail replacement within the evidence budget. Reuse candidate metadata during graph expansion. Reject OIDC issuer URLs without a host or with a query or fragment during configuration. Count graph candidate rejections separately from relation refusals and reuse normalized metadata mappings. Apply source visibility to reference and graph diagnostic responses, withhold scoped reference write advice, and verify that evidence cards still match served chunks before persisting them.

* Apply stored source authorization before building MCP reasoning graph projections and deterministic proposals.

* Deduplicate memo candidates in first-reference order without repeatedly scanning the candidates already found.

* On POSIX, RE-call waits for the memo reservation directory to sync before publishing a memo with a
  request ID. A failed sync leaves the request ready to retry.

* Keep one-line memo scopes followed by a front matter comment. Reject multiline scopes whole
  even when a continuation follows a comment or a closing bracket sits at the left margin.
  The next Lite refresh, file index, or generation build reprocesses memos that declare a scope
  so existing indexes pick up the corrected metadata.

* On a lite store, a memo whose `recall_graph` metadata holds an escaped lone surrogate (`"\ud800"`) no
  longer fails every search and evidence call that returns it. Such a fact is skipped like any other
  malformed fact, and a link that holds one leaves only that memo without an evidence card. PostgreSQL
  refuses such a memo when it is indexed.

* Migration DSN help reflects which schema commands and PostgreSQL setup use the migration connection.

* Near-miss coverage documentation now distinguishes corpus-derived in-vocabulary probes from
  unknown-entity probes based on answerable calibration queries with synthetic codes.

* Treat undefined dense similarity scores as missing when determining whether a search has a relevant candidate.

* **A fact claimed again after the observation that refuted it expired is current again.** The claim
  was accepted as a `DUPLICATE` and the fact stayed under `refuted`, because it was judged by the time
  of its first assertion. A fact is now judged by its latest assertion whose memo is still served, in
  `recall_current_facts` and in the check that decides whether a new value needs a supersession link.
  Judging many facts against many observations of one key is also faster.

* **A probe whose `context` holds a TOML date-time is answered.** `recall_observe_fact` recorded the
  observation and then raised an error instead of answering, and `recall observe` failed too. The
  date-time is now read as its ISO 8601 text. The fact key and the probe's digest do not change.

* **An observation on PostgreSQL keeps its numbers as they were measured.** jsonb rewrites a float of
  `1e16` or more as an integer and drops the sign of `-0.0`. An observation with such a number in its
  context refuted nothing, and one with it inside a list or object refuted a fact stating the
  measured value. The original text is now stored beside such data, as the fact ledger does. An
  observation stored before this release keeps the altered number: run its probe again.

* **A fact with a long number is no longer refuted by the float measured for it.** A `json_pointer`
  probe reads a JSON number with a fraction or an exponent as a float, which drops digits past about
  the seventeenth, so a fact stating `0.123456789012345678901` was refused and listed as refuted by
  an output with that same number. A number, or a text that reads as one, now also equals the float
  it rounds to. A number other than zero never equals `0.0`. A JSON number with neither a
  fraction nor an exponent is read exactly, as before.

* **Listing current facts no longer slows with facts times observations.** Each listed fact was
  compared with every live observation of the tenant, so 200 facts beside 200 observations took
  about three seconds. A fact is now compared only with the observations of its own key. What is
  listed, and in which order, is unchanged.

* **The lite store refuses a misshapen observation, as PostgreSQL does.** Its table accepted an
  `observed` row with no `observed_at`, and such a row made `recall_current_facts` fail without
  saying which row was at fault. No probe or signed observation writes one. The lite table now has
  PostgreSQL's check, and a row an older file already holds is refused by an error that names it.

* `recall_observe_fact` answers `recorded: false` with the reason when `signed` holds a character that
  is not ASCII, such as an ellipsis left by a shortened copy. The call used to raise an error instead.

* **An observation of a text value reads back as that text on PostgreSQL.** The stored value was
  parsed as JSON a second time when it was read. One observed text such as `active` or `2.4.1` made
  `recall_current_facts` and `recall observations list` and `remove` fail for the whole tenant, and
  `3.10` read back as the number 3.1. Stored observations were correct and need no repair.

* The OpenAI extraction client now rejects non-finite timeouts, so `inf` and `nan` cannot disable
  the request bound.

* Order enterprise dual writes, replay, erasure, and cutover with a shared tenant lock. Refuse ambiguous replay from older ledgers, enforce replay store tenant binding, and scrub legacy source identifiers consistently.

* A source policy's `email` redaction scans a long run of address characters once. A 20 KB run such
  as `a.a.a.` with no address in it took over two seconds, four times as long for each doubling.
  What the rule redacts is unchanged, so stored text does not need a new index run.

* A source policy's `phone` redaction no longer erases dates and datetimes such as `2026-12-12`, `2026-12-12T10:00` or `1850-03-14` (any year from 1000 to 2999) from stored text, a phone beside a date stops before it, and an international number is redacted with its leading `+`. A dash-joined group whose year is outside that range, such as `0201-12-12`, is still read as a phone.

* A store opened with `pool_size` against a database without RE-call's schema now raises
  `SchemaTooOld` telling the operator to run `recall schema apply`, instead of a generic pool
  timeout after the pool silently retried the failing connection setup.

* Batch PostgreSQL evidence-card registrations to reduce database round trips while preserving
  duplicate identity checks.

* A command probe now holds its 10 second limit when the command leaves another process holding
  its output: the command and what it started are killed when the probe ends. Its output is read
  only up to the 64 KB cap, so a command that writes without end no longer fills the server's
  memory before it is refused.

* A `file` probe that cannot be read within 10 seconds, as on a mount that stopped answering, is
  refused instead of holding its request. It reads a regular file only: a directory, a FIFO or a
  device is refused.

* A probe no longer records a wrong value from output in a common Windows encoding. A leading byte
  order mark is dropped, where `exact` and `regex` used to keep it in the value and `json_pointer`
  refused the file. Output that holds a NUL, as UTF-16 and UTF-32 text does, is refused unless the
  probe's new optional `encoding` setting says how to read it: `utf-8` (the default), `utf-16-le` or
  `nul-separated`. `number` used to read 5 from 5432, and 1 from `10℃`. An unknown `encoding` refuses
  the registry.

* `recall forget` and `recall provenance erase` no longer tell a PostgreSQL operator to VACUUM the
  fact tables, which only marks the space of the erased values reusable. Their help and their
  `--vacuum` refusals now say that the dead row versions stay in the table files until the tables
  are rewritten, which `recall schema compact` does on PostgreSQL 19 or later (on older servers the
  operator rewrites them), as `docs/PRODUCTION.md` states.

* Keep legacy PostgreSQL record lookups consistent during concurrent writes and avoid repeated
  comparisons when listing current facts with equal values.

* Resolve folder-qualified supersession targets in corpus repairs and preserve other namesake edges when one qualified edge is withdrawn in the dashboard.

* `recall_query_construction_challenge` keeps to the caller's `source`. With `source` set and
  `graph_expansion` `one_hop`, the graph hop ran over the whole store, so trusted neighbours from
  other files came back in a source scoped answer.
* An expanded retrieval judged under a different trust state than the initial one is no longer
  merged into it. The merged answer reports the initial retrieval's trust state, so evidence from a
  degraded retrieval was served as trusted. `recall_query_construction_challenge` and the
  service's `graph_first_retrieval` now drop such a candidate, counted under
  `provider_failures`; `recall_reasoning_query` expansions share the same check.
* `recall_query_construction_challenge` and the service's `graph_first_retrieval` read one
  generation for the whole call. A promotion between the first read and a retrieval surfaced as a
  generic tool error, or silently dropped every expanded retrieval.
* `recall_query_construction_challenge` reports the same graph diagnostic keys on every round:
  a round with no new trusted seed omitted the three `relation_*` counts.
* `recall_reasoning_proposals` and `recall reasoning proposals --include-extracted` say that
  `include_extracted` always refuses. They described the refusal as happening only when nothing was
  recorded, and the error told the caller to run `recall extract run`, which cannot change it.

* Relative date extraction now skips ranges that fall outside Python's supported calendar, while keeping any valid absolute dates in the query.

* A query such as "what failed in 2024 3 runs" is now read as the year 2024. A date written with
  a space between year and month (`2024 3`) was taken for March 2024, which hid the year from entity
  and date resolution. Dates separated by `-`, `/` or `.` read as before.

* Query entity resolution parses each dated graph label once per loaded graph instead of once per
  search whose query holds a date, and the parser and the label prefilter read one list of date
  forms, so a form added to one can no longer silently stop dated labels resolving. Which entities a
  query resolves to is unchanged.

* `recall query-review` now selects review rows by the event names and the review version the
  decision ledger writes, read from the ledger itself. Before, the command kept its own copy of
  both, so renaming an event or bumping the version would have hidden every new review row from
  `sample` and made `record` refuse it as ineligible.

* Query review mode now screens a query in time proportional to its length. Before, a long run
  such as `a.a.a.` made the credential, URL and email patterns rescan the rest of the run from
  each character, so one 32,768 character query, the longest `query-review import` accepts, could
  take about ten seconds. The faster scan withholds and redacts the same text.

* Query review mode now withholds a query holding a credential the source policy's `secret`
  rule recognizes: a prefixed name such as `DB_PASSWORD=...`, `AWS_SECRET_ACCESS_KEY=...` or
  `client_secret: ...`, `PGPASSWORD=...`, a JSON password field, an authorization header with a
  known scheme or a token shaped credential, a URL query credential and URL userinfo. Before, the
  ledger kept its own credential pattern, which missed a name with a prefix, so such a query was
  recorded as complete and `query-review sample --include-query` printed it.

* The `coreb-code` reranker (`QwenYesNoReranker`) now cuts a long document to fit its
  `max_length`, never the prompt template. It truncated the whole prompt on the right, so for a
  long document the closing assistant turn was cut and the yes or no score was read from inside
  the document.

* Readiness discards an older database probe result after a newer probe completes or the runtime restarts.

* `recall_reasoning_audit` reads its projection, its proposals and its query from one generation.
  A promotion during the audit could report one generation's id beside another's trust state.
* `recall_reasoning_query`, `recall_query_construction_challenge` and the service's
  `graph_first_retrieval` refuse an invalid argument before they read the store; pinning one
  generation for the call had moved that read ahead of the argument checks.
* `recall_apply_fact` reads each cited card's chunk once, not twice, each time it checks the card,
  and resolves all its cited cards over one database connection instead of one connection per card.
* A reasoning query on a store bound through its generation binding reports that generation on
  its primary retrieval, rather than `legacy`.
* With the benchmark pin on, the atomic rescue shadow no longer deep copies the result of a query
  it does not sample, so `atomic_rescue_shadow_ms` no longer counts that copy.
* The `round_index` error of `recall_query_construction_challenge` states the range from the
  configured round limit instead of a fixed "0 or 1".

* The red proof ledger check refuses a row that names a parametrized test without its parameter id. `scripts/check` refuses one marked with `parametrize`, and `check --collect` refuses any test that collects only as parametrized nodes and lists the node ids to choose from. Such a row passed both checks before and was marked inconclusive only after the ledger run in CI, because the JUnit report holds only the parametrized names.

* A stored fact or evidence card now counts as erased only when its `redacted` is the JSON boolean
  true, on PostgreSQL and in a lite file. PostgreSQL took any `redacted` key for it, so an erase could
  refuse or skip a value holding `redacted: false`, and a lite file's triggers took `1` for `true`. No
  version of RE-call writes such a value; one put there by hand or by another tool is now erased.

* Forgetting a fact that superseded another only inside a bounded validity window no longer hides
  the older fact at every instant. The erased fact's marker now keeps its `valid_from` and
  `valid_until`, so the older fact stays hidden inside that window and current outside it, as
  before the forget. A forget keeps the window only on the marker of an erased successor whose
  window the projections read, because that window bounds what it hides, and on those of its
  DUPLICATEs, one of which takes its place if it is withdrawn later: not on a successor already
  withdrawn when it is erased, a refusal or a fact that supersedes nothing. `recall provenance
  erase` keeps none, and it removes the window an earlier forget kept. A fact erased by an earlier
  version kept no window. The window cannot be recovered, and the fact still hides what it
  superseded at every instant.

* `recall_related` now reports the trust state of its answer, as `recall_search` does. Under a
  non-strict trust policy with no usable calibration it returned no items and a `rejected_count` of
  every candidate, which read as a gate that ran and rejected them all; the gate had not run. It now
  returns `trust_state: "degraded"` with the `failure_code` (for example `CALIBRATION_MISSING`) and
  counts no candidate it never judged as rejected. Items kept under a calibration that is not
  certified for the generation now carry `degraded` too. A strict server still refuses. The same
  two fields are on `recall.related.RelatedEvidenceResult`.

* `recall_related` with `relation="supersession"` no longer reads the text of every chunk in the
  tenant to find a document's lineage. It matches the lineage on rows read without text and fetches
  only the matching chunks, as `caused_by` already did. The items it returns are unchanged.

* The write time relay answers `unauthorized` to a token that is not ASCII, and reports the helper as
  unavailable when its proof is not ASCII. Both raised an error inside the comparison.

* Hermes and OpenCode refuse scoped memo writes when the server does not support `scope`,
  so an older server cannot silently discard the limit.

* Refuse control characters and line separators anywhere in a `recall_remember` scope, including
  the surrounding whitespace, so a malformed scope cannot be saved as a shorter or unscoped memo.

* A repeat PostgreSQL tenant erase can keep the current-facts projection after verifying it
  against the ledger. It still repairs stale projection rows and clears remaining receipts.

* Re-indexing a changed file of a declared project from a different root (another machine, or a
  moved checkout) no longer resets its chunks' first write to now. The old rows are matched by
  their root-relative file and ordinal, so supersession dates and as-of replays keep the date the
  memory was first indexed. The lite store follows the same rule.

* Replay setup now selects distinct pending generation ids directly, so its memory use does not grow with the number of outbox events.

* The CrossEncoder, Voyage, Qwen and late-interaction reranker implementations now live in focused modules. Existing imports from `recall.rerank` remain available.

* Preserve the rollback target when an operator repeats a confirmed cutover to the active restored cluster.

* Restore validation now fails its row level security check when a restored tenant table carries any extra permissive policy, whatever role it names. It used to ignore a policy granted only to a role the checking session was not a member of, so a restored database could pass validation that the serving gate refuses.

* Keep restore smoke readiness polling within the configured budget and reject readiness
  responses that arrive after the deadline.

* Require the expected tenant policy on restored tables and validate the applicable policy set before a restore drill reports database readiness.

* Restore validation accepts the representative chunk when its vector ties for the nearest match, so duplicate embeddings no longer fail an otherwise healthy drill.

* `RECALL_RETRIEVAL_PLANS_JSON` now stops the server at startup when `version` is `true` or
  `1.0`, or when a route without a rescue tenant sets `rescue_limit` to `false`. Each compared
  equal to the integer it stood in for, so the configuration was accepted against what
  [the environment reference](docs/ENVIRONMENT.md) says.

* Query review mode now redacts a home path written as `~/...` or `~\...` and a path under
  `/root/`. Before, a query such as `open ~/notes/plan.md` was captured unchanged with status
  `complete`, though review mode promises to redact home paths.

* Review mode of the decision ledger no longer reads the date and hour of `what changed on
  2026-12-12 10:30` as a phone number. That query is now recorded whole with status `complete`, so it
  reaches the review queue; before, its date and hour were redacted and the queue left it out.
  `1985-03-12-1234` is still redacted, as one longer number. `+45 2012-12-12` is now kept, although
  it can be a phone number. Other digit runs, such as a dotted date with its hour, can still be
  redacted, as before.

* Review mode of the decision ledger now applies the source policy's `email` and `phone` rules and
  the hosted upload screen's token rules beside its own patterns, and hides what any of them reads.
  A 16 digit card number, plain or separated by blanks or dashes, is redacted whole, and a Google
  API key, a Stripe secret key or an npm token on its own is withheld. Nothing review mode hid
  before is kept now.

* Registering rewrite commands no longer changes the helpers used by the rewrite handlers.

* The serving schema check (`check_schema`, `recall schema status`, `recall schema apply`) now refuses a table whose tenant isolation policy is restrictive, or that carries any other permissive policy, whatever roles it is granted to. PostgreSQL combines permissive policies with OR, so such a table no longer isolated tenants (or returned no rows) while the check reported it compatible; refusing it whatever its roles keeps `recall schema status`, run as the migration role, from reporting compatible a table the serving role's check refuses.

* docs/ENVIRONMENT.md now says that RECALL_SCHEMA_LOCK_TIMEOUT_MS bounds the lock wait of `recall schema apply` (recall.schema.apply_migrations, which the setup, quickstart and headless wizards and the ensure_schema and migrate_schema store wrappers also run) and of `recall schema compact`. It does not apply to the enterprise control plane's migrations (`recall-enterprise migrate`). A timeout is not retried: the command fails and the operator re-runs it. The old text said a store open retried the DDL, but no store open runs DDL any more.

* The serving schema check now refuses a database whose `recall_chunks_v1` has lost its primary key or its one chunk per position unique index (or has one left invalid). Before, it reported compatible and the chunk writers stored duplicate chunks without error.

* The serving schema check now refuses a database where a trigger that protects a permanent record
  is missing, disabled or fires only on a replica: the fact ledger, evidence cards, deletion from
  the fact materialization outbox, published calibrations and calibration query sets. Before, such
  a database reported compatible although those records could be rewritten or deleted.

* The serving schema check now refuses a database where `recall_sparse_v1` is missing, has lost its tenant isolation policy, or has `NO FORCE ROW LEVEL SECURITY`. Before, such a database still reported compatible, even though the serving role can read and write that table.

* The serving schema check now refuses a database whose fact materialization outbox has lost the
  trigger that keeps event snapshots immutable, or has it disabled. It also refuses that trigger,
  and the other fact and supersession triggers it checks, when they fire only on a replica. Before,
  such a database reported compatible although a role with UPDATE could rewrite a snapshot.

* The folder prior now moves a full-affinity hit the whole `weight * (pool - 1)` places its
  documentation promises. For some pool sizes the float sum fell one rounding step short of a tie,
  so the hit climbed one place fewer. Scores are unchanged, and the prior stays off by default.

* Keep process-wide telemetry on the local statistics path while tenant-routed statistics report the authorized store's size and freshness.

* The optional folder prior now computes and caches centroids within each request's scope, so excluded folders cannot influence the order of scoped hits.

* `recall_search` and `recall_evidence` no longer serve related items from another generation
  than their ranked hits. The related expansion reads in its own snapshot, so a generation
  promoted between the two reads used to put items from the next generation beside hits from the
  previous one. The related items are now dropped and `related_diagnostics` reports
  `related_generation_mismatch`, as the query-aware neighbours of `recall_evidence` already did.

* Skip provenance-card construction for search citations and the answerability judge.
  The evidence tool continues to build and return those cards.

* `recall calibration served-gap` no longer records its labelled calibration searches as query
  review captures on a tenant listed in `RECALL_QUERY_REVIEW_TENANTS`. It already turned the
  decision ledger off, but review mode applies even when the ledger is off, so the diagnostic's
  queries were captured as if a user had asked them.

* The serving schema check now refuses a migration whose ledger checksum differs from the package's even when that migration is recorded as failed or running, reporting the same checksum mismatch as `recall schema status` and `recall schema apply` instead of telling the operator to run apply.

* Clarify that setup warns and skips schema preparation when the database is unreachable.

* The MCP server no longer fails after a quiet period on a PostgreSQL whose
  `idle_session_timeout` is set. The server closed the pooled connections while they were idle, and
  the next search or read was handed a dead one and raised. The shared pool now turns that timeout
  off on its own connections, which adds no round trip to a search.

* `SharedPool.stats()` no longer raises `AttributeError` when `close()` runs on another thread while the stats are being read; it reads the pool once and reports the telemetry of the pool it saw.

* Deterministic extraction and reasoning proposals now share the direct supersession cue
  vocabulary, including the accepted `supercedes` spelling.

* `recall index <file> --project P` now refuses a single file. Its stored name was the bare
  basename, and within a declared project that name is the file's identity, so indexing
  `/b/notes.md` deleted every row of `/a/notes.md` (or of the project's own `notes.md`), or was
  skipped as already indexed when the contents matched. Index the folder that holds the file,
  with `--glob` to narrow it, or omit `--project`.

* A learned sparse upsert no longer writes term weights for a chunk id that an erasure has removed.
  An encoder that read chunks before an erasure used to write their weights after it, and nothing
  removed them. `upsert_sparse` now writes a vector only while its chunk exists, and returns the
  number of vectors written. `PgVectorStore.upsert_sparse` and the `PgVectorStore` operations that remove chunks
  (`delete_tenant_data`, `delete_sources`, `delete_sources_across` and `replace_sources`) wait for
  each other through one advisory lock per table and tenant. All of them run in a READ COMMITTED
  transaction whatever the session's default isolation, so that each sees what the other committed
  while it waited.
* `backfill_learned_sparse` commits each batch on its own. On a direct connection it used to write
  inside the transaction of its chunk scan, where the new lock would have made an erasure wait for
  the whole backfill. A failed backfill now keeps the batches written before the failure, and a
  chunk erased during the backfill is not encoded if its batch has not been read yet.

* A learned sparse vector is written only while its chunk still holds the text it was encoded from.
  A chunk id is a hash of path and ordinal, so a file edited, or erased, and indexed again puts new
  text under an old id. Weights encoded from the old text used to be written there, by a running
  encoder or by `scripts/load_sparse.py` from an artifact saved earlier, which left terms of
  replaced or erased text in the index and ranked the new chunk by them.

* Preserve the original SQLite card write error when a failed transaction has already rolled back,
  so callers receive the cause of the failed write.

* `SQLiteFactLedger`, `SQLiteMaterializationOutbox` and `SQLiteEvidenceCardStore` now wait 30 seconds for
  another writer of their file, as the lite store does, before they fail with `database is locked`. They
  waited 5, so a long index or erase of the same file made a fact write fail. The lease of a claim from
  `SQLiteMaterializationOutbox`, one made by `ProvenanceController` included, now starts when the claim
  gets the file, not before its wait, unless the caller passes its own time.

* An interrupted write to a SQLite fact ledger, materialization outbox or evidence card store is
  undone. Ctrl+C inside the transaction left it open: a ledger served events its file did not hold, the
  next write on that handle failed, and every other connection was locked out until it closed. Any
  exception now rolls back.

* `SQLiteFactLedger.current` and `events` no longer show one thread an event that another thread has not
  committed yet. If that write then failed, the reader had been given a fact the ledger never held. A
  read now waits for a write in progress on the same ledger, which can itself wait up to SQLite's
  busy timeout (30 seconds) for another connection.

* Avoid reloading the full SQLite fact ledger on every local write while still refreshing after
  another connection commits new events.

* A `SQLiteFactLedger` that shares its file with a `SQLiteMaterializationOutbox` or another table no
  longer decodes the tenant's whole fact history on every write. Each delivery the outbox recorded
  made the next write do so, and the cost grew with the history. After its first write, a ledger
  now decodes it again only after another connection added events of its tenant, or after any redaction
  in the file.

* A SQLite fact ledger handle no longer refuses a correction because another handle wrote the fact it
  replaces. `SQLiteFactLedger` computed what a claim supersedes from the events it had loaded, so a
  memo that linked the old one was refused with `CONTRADICTION_WITHOUT_SUPERSESSION`, recorded for
  that request id. The new `SQLiteFactLedger.conflict_history` reads the file as it is now.

* Refuse to enqueue a different event snapshot under an event ID already stored in the SQLite
  materialization outbox.

* The SQLite materialization outbox delivers events in time order. `SQLiteMaterializationOutbox` sorted
  the stored text of `created_at`, so an event written at 14:00+02:00 was delivered after one written
  at 13:00+00:00, an hour later. It now compares the instants, for rows already queued too.

* Two processes can now share one SQLite materialization outbox. `SQLiteMaterializationOutbox` kept
  its own copy of the queue in memory, so a process that had opened the file before another one
  queued or claimed an event got an error when it marked the delivery, and could reset the recorded
  attempts. The table is now the only state.

* Normalize MCP stale report task text before writing it so the local queue and audit ledger
  store the same task.

* Calculate index age from elapsed time for aware timestamps across clock changes.

* Preserve saved search evidence cards when their sources were only pruned by the indexer.

* `PgVectorStore` and the enterprise control plane now refuse a tenant that is only whitespace, as `for_tenant` and the shared pool already did. Such a tenant used to be accepted and scoped every read and write to an id no caller could address.

* Successor expansion keeps the caller's scope. A `trusted_search` scoped to a folder or a facet,
  with `successor_expansion` enabled, fetched a superseded hit's successor by its source alone, so
  a successor outside the named folder or facet entered the pool and could be served as an `ok`
  hit. The successor is now searched inside the same folder, facet and prefix scope; a successor
  outside it is not fetched. Searches under a source security policy were not affected, since they
  never run the expansion.
* The served query embedder keeps its fingerprint. The timing wrapper the MCP server puts around
  the query embedder did not pass on the loaded model's observed artifact, so a profile-less
  embedder that names one (a local or pinned `st:` model) fingerprinted differently through the
  wrapper. With atomic rescue active, the rescue lineage check then failed: every search was
  refused under the default `refuse` policy, or ran without rescue under `skip`.

* When `recall index` upgrades a PostgreSQL store from versions 0.15.0 to 0.18.0, it reads
  unchanged memos again if the old parser dropped one of their `supersedes` references. That
  includes `[a/notes.md, b/notes.md]` and `[a/notes.markdown.md, b/notes.markdown]`. The repaired
  references take effect as soon as the index is updated. A store already updated with the
  earlier basename check may read some unaffected memos again once as their fingerprints
  return to normal. Lite refresh already reindexes every memo on its first run after upgrade.

* Lite refresh now ranks new memo subjects in bounded batches instead of rescanning the full embedding matrix for each memo.

* Restrict supersession repair discovery and writes to files admitted by the selected corpus root.

* Ignore supersession cues in fenced examples and serialize concurrent corpus repairs through graph validation and publication.

* On PostgreSQL, the function that applies `recall provenance erase --yes` now checks that the erase
  covers the whole tenant. It refuses one that leaves a fact value, an evidence card, or a validity
  window kept on an erased fact, or that does not delete the replay receipts. Before, it took the
  caller's word. When it refuses, nothing is erased: run the erase again.

* Correct the tenant erase documentation to say that `recall provenance erase --yes` deletes all
  tenant receipts even when there are no ledger or card rewrites. The preview leaves the receipt
  count at zero because it skips receipt reads.

* Every search on the PostgreSQL store reads the tenant's newest `indexed_at` to judge staleness,
  and in a table several tenants share that read walked other tenants' rows or every row of the
  tenant. Migration 0038 adds a `(tenant_id, indexed_at DESC)` index to the default `chunks`
  table so the read is one index probe; other legacy tables do not get it. Apply it with
  `recall schema apply` before serving the new version.

* `touch_files` now advances the tenant's supersession revision in the same transaction whenever it
  rewrites a row's dates. Other processes validate their cached supersession graph on the
  newest `indexed_at`, the row count and that revision; a touch that clamped one row's future first
  write while another row's future `indexed_at` stayed the maximum changed none of them, so those
  processes kept serving the unrepaired date. The touch and the upsert now share one revision
  statement.

* A vision re-rank that the call-rate ceiling would refuse now keeps the incoming order before it
  reads any original. Before, every eligible image in the pool was read, verified and re-encoded
  first, and that cost was paid for a search that then made no call.

* `recall withdraw --help` and the `recall_withdraw` tool description state the rule for facts: each
  statement accepted on the withdrawn evidence alone is withdrawn, and a fact another memo still
  states stays current and can keep retiring the value it replaced. `recall_observe_fact` now says
  that only an unexpired observation refuses a claim.

### Security

* The `secret` redaction rule reads `Authorization: Bearer: <credential>` and
  `Authorization: Bearer:<credential>` (a registered scheme written with a colon) as that scheme,
  so the credential is redacted whatever it looks like, a glued parameter list such as
  `Digest:username="alice", response="..."` included. Before, a credential that was not token
  shaped, such as a plain word, was stored as written.
* The failure signatures the Claude Code knowledge hook stores read an authorization header with
  the `secret` rule's own grammar. The hook kept a scheme list of its own that knew only `Bearer`
  and `Basic`, so a `Token`, `ApiKey` or `Digest` credential, or one after a scheme written with a
  colon, kept its value in the signature.

* The configuration report (`recall_mcp.config_report`, also shown by the dashboard) and the failure
  signatures the Claude Code knowledge hook stores now hide a credential value that starts with `;`
  (`password=;x`, `?token=;x`, `--access-token=;x`) or follows an empty assignment
  (`token=secret=;x`), and the hook also one that starts with `,`. They read where such a value
  starts from the source policy's `secret` rule instead of each ending it at the delimiter. An
  empty field before the next one (`password=;dbname=recall`) stays readable.
* The install report shows a variable whose name ends in `_PASSWD` as set, never by value.

* orjson is no longer in the uv lock or the audited dependency set. It came in only through langsmith
  (with the `langchain` and `voyage` extras), which works without it, and every orjson release up to
  3.13.0 carries PYSEC-2026-4403, PYSEC-2026-4405 and PYSEC-2026-4406. A new `pip install` of either
  extra does not pull it, because langsmith 0.16.11 and later depend on `meteorjson` instead. An
  environment with langsmith 0.16.10 or earlier still holds it: upgrade langsmith, then uninstall
  orjson if nothing else needs it.

* A forget that erases something now clears every delivery error of the tenant in
  `recall_fact_materialization_outbox`, on PostgreSQL and SQLite. It cleared only the errors of the
  events it rewrote, so an error recorded for one event that quoted another event's value kept that
  value. The events stay queued, and their next failure is recorded again. On SQLite, as on PostgreSQL,
  a delivery that fails after an erase made while it ran leaves a fixed note instead of its error. No
  migration is needed; restart the delivery workers, because one of an earlier version overwrites the note.

* Erasing facts (`recall provenance erase`, `recall_forget`, `recall_withdraw`) now also erases a
  value held by a `superseded` event. `recall provenance apply --sqlite-path` used to write the new
  value into that event as well, and an erase reported success while the event kept it in plain
  text. New events hold no value, as on the other ledgers. In a lite store, a value an
  earlier erase left behind goes with the next erase of facts in that store. Run
  `recall provenance erase --yes` again only for a tenant you already erased as a whole: it
  irreversibly erases every fact value of the tenant. No command erases a standalone
  `--sqlite-path` file that is not a lite store: to remove a value from one, delete the file yourself.

* On PostgreSQL, erasing facts (`recall_forget`, `recall_withdraw`, `recall provenance erase`) now also
  clears the error text of a failed delivery in `recall_fact_materialization_outbox`. That text may
  quote the fact value, and an erase reported success while it stayed. An error an earlier erase
  left is cleared by the tenant's next forget that erases something, or by
  `recall provenance erase --yes`, which also erases every fact value of the tenant for good. To remove
  it at once and keep the facts, set `last_error` to NULL in the tenant's outbox rows. Run
  `SELECT set_config('recall.tenant_id', '<tenant>', false);` in the same session first:
  the table forces row level security, so without the tenant setting the UPDATE matches no rows and
  reports nothing.

* Managed Lite and PostgreSQL provenance apply now enforce the configured source policy for the
  CLI caller, so evidence from an unreadable source cannot authorize a fact write.

* `recall schema grants` and `recall.schema.serving_grants` refuse a `--table` that names a relation
  RE-call manages itself, in any letter case. Before, `--table recall_schema_migrations` printed a
  grant of `INSERT`, `UPDATE` and `DELETE` on the migration ledger to the serving role, and the
  read-only control-plane tables and the fact ledger could be opened the same way. `recall schema`
  `status`, `plan`, `apply` and `compact`, and the serving schema check, refuse the same names. If
  you applied such grants, see [the role split](docs/MIGRATIONS.md#role-split) for the revoke.

* **An observation now judges a fact that declares itself `set` or `event`.** On a key an observation
  measures, a claim could declare its own `cardinality` and escape the check, so a value the live
  measurement contradicts was applied and listed as current. The key's predicate now decides: such a
  claim is refused `CONTRADICTS_OBSERVATION`, and one already recorded is listed under `refuted`.

* `recall_observe_fact` answers `local probe key cannot be used` when the server's copy of the
  local probe key is missing, unreadable or under 32 bytes. The answer used to name the key file's
  path on the server.

* **A measured text no longer fits a different text that reads as the same number.** A fact that
  said version `3.1` was served as current beside a measurement of `3.10`, as was `0042` beside `42`
  and `1e5` beside `100000`, and a new claim of the old value was accepted. Two texts now fit only
  when they are the same text: the stale fact is listed under `refuted` and the claim is refused
  `CONTRADICTS_OBSERVATION`. A number still fits its text, such as `5432` and `"5432"`.

* A delivery pass (`MaterializationRecovery`) no longer sends an evidence card that was erased after the
  pass claimed its event. When two memos support a fact and one is forgotten, the event stays and only
  that memo's card is erased, but the pass still delivered the copy it had claimed, with every fact that
  memo stated. Each event is now read from the outbox again just before it is delivered, and one whose
  lease the pass no longer holds is skipped. The event being delivered at the moment of the erase may
  still arrive as it was. **An outbox of your own must add `leased_event(event_id, lease_token)`**,
  which returns the event as stored now, or None when that token holds no lease on it, and must give
  each claimed event a `lease_token`; `MaterializationRecovery` refuses one that does not: see [the
  guide](docs/PROVENANCE_CONTROLLER.md).

* On PostgreSQL, a queued event that still held evidence from before an earlier erase no longer makes
  a later forget of that event, or the erase of the whole tenant, fail with `recall materialization
  event snapshot is immutable`. The erase now brings the queued event up to date. Migration 0042 also
  removes the erased values such events still held, so that no later delivery sends them.

* A release that widens a source policy redaction rule now re-indexes the files the policy governs, in
  `recall index`, a generation build and a lite refresh, so text stored under the older rule is
  redacted again. The redaction rules version was folded only into a digest no reuse check read, so
  every path skipped or reused such a file unchanged and its chunks kept whatever credential or
  phone number the older rule missed. Upgrading re-indexes every file under a source policy once;
  served chunks stay readable until then.

* A source policy's `secret` redaction now hides the credential of an `Authorization` header of any scheme (`Basic`, `Digest`, `Negotiate` and others, not only `Bearer`), quoted or not, and the userinfo of a URI (`postgresql://app:password@db/x`, `https://token@host`). Both used to reach the stored chunk text. Prose after an `Authorization:` label, and the JSON or CSV fields after a URI, stay readable. The policy now carries a redaction rules version, which every reuse check compares (see the entry on the rules version re-indexing), so the next index run re-redacts files indexed under the old rules; served chunks stay readable until then.

* A source policy's `secret` redaction now hides three credential assignments it used to store as
  written: `passwd=...` (`DB_PASSWD` and other prefixed names included), a value that starts with
  `,` or `;` (`password=,x`, `token=;x`), and a value that is itself an empty assignment
  (`token=secret=`). An empty field before the next one (`Password=;Server=db`), a comment after an
  empty setting, and the paths `/etc/passwd:` and `/usr/bin/passwd:` stay readable. Query review
  mode now relies on this rule alone, without a pattern of its own for these shapes. The redaction
  rules version is now 3, so the next index run re-indexes every file under a source policy once and
  redacts again what it stored; served chunks keep their old text until then.

* On PostgreSQL, `recall_fact_materialization_outbox` now refuses an event read before facts were erased
  (`recall_forget`, `recall_withdraw`, `recall provenance erase`) with a `ValueError`. Such an event, for
  example one passed to `MaterializationRecovery.reconcile`, put the erased value back in the outbox and
  it was delivered. Read `ledger.events` again and repeat the call.

* On PostgreSQL, a delivery that fails after an erase no longer writes the erased text back. When two
  memos support a fact and one is forgotten while the event is being delivered, the materializer still
  holds that memo's evidence card, and an error quoting it was recorded in `last_error` of
  `recall_fact_materialization_outbox` after the erase had cleared that column. The erase now leaves a
  fixed note there for an event a worker has claimed, and a failed delivery keeps the note in place of
  its error. The next attempt records its own error as usual. No migration is needed; restart the
  delivery workers, because one of an earlier version overwrites the note. An error recorded this way
  before stays until the tenant's next erase: to remove it, stop the delivery workers and set
  `last_error` to NULL in the tenant's rows, in a session with `recall.tenant_id` set.

* The `number` parser of a probe refuses a number of more than 4300 digits before the decimal
  point; digits after the point are not limited by this. Output as short as
  `1e200000` used to be written out as an integer, which held the server for seconds and four times
  longer for every doubling of the exponent.

* A probe's `regex` or `number` pattern is matched in a child process that is killed after
  5 seconds, the start of the process included, and the observation is then refused with nothing
  recorded. Before, the pattern ran inside the server, where one that backtracks held the
  interpreter lock and stopped the whole server for as long as it ran. Each such observation now
  costs the start of that process, about 0.1 s. A server that dies while a pattern matches no
  longer leaves the match running, and on Windows a command probe's processes now die with the
  server too.

* When the probe registry is malformed, `recall_observe_fact` says only that. Its answer named the
  bad entry, which can be another tenant's. The server's log now names it, and `recall observe`
  still prints it on the owner's workstation.

* The directory `recall observe` or the server is started in no longer chooses what a probe
  measures. A file probe must name an absolute `path`: a registry that holds a relative one is now
  refused as a whole, as for any malformed entry. A command probe runs in the root directory of its
  executable's path, so a command that relied on the working directory must name absolute paths in
  its arguments, for example `git -C /srv/app rev-parse HEAD`.

* Serialize tokenizer cache loads so concurrent calls cannot restore the offline guard out of order.

* `recall_related` under a source policy now refuses a seed outside the caller's scope exactly as it refuses
  a seed that does not exist (`seed chunk not found`). It raised a distinct `PermissionError`
  before, and since chunk ids are digests of a path and an index, a restricted caller could test
  whether a guessed source outside its scope exists.

* Semantic lint now refuses before scanning, applying edits, or initializing an embedder when a source policy is configured. The command cannot apply a source policy to all its embedding inputs.

* A fact ledger in a SQLite file, a lite store's included, now refuses an event that carries an evidence
  card of another tenant or generation, as PostgreSQL already did. Code that called the ledger directly
  could store such an event, and an append-only ledger cannot correct it afterwards. A memo
  whose stored event already holds such a card can still be forgotten.

* A fact ledger in a SQLite file, a lite store's included, now refuses an `INSERT OR REPLACE` that would
  overwrite a stored event, and a lite store does the same for its fact observations and its redaction
  records. Their triggers refused every `DELETE`, but SQLite fires no delete trigger for
  a row that `REPLACE` removes, so such a statement rewrote the history without an error. The one
  exception is a row at `rowid` -1, which only a file edited outside RE-call can hold. A file made
  before this release gains each table's trigger when RE-call next adds a row to that table, and accepts
  such a statement until then.

* On a lite store, erasing facts (`recall_forget`, `recall_withdraw`, `recall provenance erase`) now
  also drops the queued deliveries of the erased events from a `SQLiteMaterializationOutbox` kept in
  the store's own file, and that outbox refuses an event read before the erase. It kept the fact
  values and the evidence text, and the next delivery sent them, after an erase reported success.
  Call `MaterializationRecovery.reconcile(ledger.events)` to queue the redacted events. On a store
  erased by 0.18.0 or earlier, repeat any earlier forget to drop what it left queued. Do not run the
  tenant erase only for this, because it erases every fact value of the tenant for good. Once a
  redaction of the tenant was recorded, or on a tenant erase, a queued event that belongs to a ledger in another
  file is dropped too. An outbox in a file of its own is not reached. A delivery pass that meets an
  event erased since it began now skips it, on PostgreSQL too, where it used to stop: see [the
  guide](docs/PROVENANCE_CONTROLLER.md#forgetting-erases-fact-values).

* `recall provenance erase --yes` now also erases the observations that measured a value it erases, on
  PostgreSQL and on a lite store. Before, such a value stayed readable in `recall_fact_observations`,
  which no command could rewrite. The observation's value and the hash of the probe's output are
  removed, and the report and its preview count them as `observations_redacted`. An erased observation
  keeps refusing every claim of its key that holds at the instant it was observed, the true value
  included, until it expires or `recall observations remove` takes it back, so a value it had refuted
  does not return. `recall forget` and `recall_withdraw` leave observations alone. A value that an
  earlier erase, a forget or a withdrawal already took out of the ledger can stay in an observation,
  and repeating the erase does not remove it: see the upgrade notes.

## [0.18.0] (2026-12-06)

RE-call 0.18.0 adds image memory, carries 0.17.1's validity instants, and repairs supersession.
Images are remembered in an isolated tenant behind `RECALL_MULTIMODAL_ENABLED=1`, built into a
generation, and searched beside text once that tenant's calibration is certified. A validity
date may carry its time and offset, read as Validity Frontmatter 2.0 spells it. Write-time
supersession proposals are on by default for local Lite stores, a person decides each one, and
the review checks both memo versions it shows. Search also reports less certain answers
(`answer_check`) and exits 4 on an abstention and 5 on a refusal; read the upgrade notes first.

### Upgrade notes

* 0.18.0 carries the validity change of [0.17.1](#0171-2026-12-05): `valid_from` and
  `valid_until` accept a date-time with its offset, read as Validity Frontmatter 2.0 section 5.4
  spells them. Here it ships with semantic graph schema 6, where 0.17.1 used 4, so a graph built
  by 0.17.0 or 0.17.1 asks for a rebuild: PostgreSQL keeps serving it and asks for
  `recall graph rebuild` with a generation id, and Lite rebuilds it on refresh when graph upkeep
  runs.
* BREAKING: a setup that pins `RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v1` is refused
  at startup. Change the pin to `voyage-multimodal-3.5-v2`, the new default, and rebuild a
  multimodal generation built under `-v1`.
* BREAKING: `recall search` exits 4 when it abstains, where it exited 0, and 5 when the trust gate
  refuses, where it exited 1 as every other error does. A script that read exit 0 as an answer, or
  exit 1 as a refusal, must read 4 and 5.
* BREAKING: the callable hooks of `recall_mcp.retrieval.search_memory` and `evidence_memory` are
  removed. Pass `retrieve` to replace the built-in retriever.
* Write-time supersession proposals are on by default for local Lite stores without a source
  policy. `RECALL_SUPERSESSION_PROPOSALS=off` turns off generating them.

### Added

* `recall generation build` now builds the JPEG, PNG and WebP objects of the `re-call-multimodal`
  tenant's manifest as image memories, so that tenant can have a generation to validate, certify
  and promote for federated image search. Each image is admitted as `recall image add`
  admits one, its original is kept once under its digest in the object root, and its row is
  embedded from the image alone. A source forgotten before the build is skipped before it is read.
  The build refuses images that require source redaction or belong to another tenant. It requires
  `RECALL_MULTIMODAL_ENABLED=1`, a local object root, and an embedder that supports images.
  `recall manifest inventory` lists images only under an explicit glob such as
  `--glob '**/*.png'`, since its default scan skips them. `recall image add` on the generation
  route now names this path in its refusal.

* `recall image add` remembers image files in the isolated `re-call-multimodal` tenant, behind
  `RECALL_MULTIMODAL_ENABLED=1`. Each original is kept once under its SHA256 digest below the
  `file://` object root, and one row holds its reference and the text supplied with it, never its
  bytes; its vector is the multimodal embedding of image and text together. Unreadable images are
  refused before anything is written, and a lite store refuses the command. Each file has a 30 MiB
  limit and each batch has a 120 MiB limit. Image ingest also refuses when a source policy is
  configured. The default multimodal
  profile is now `voyage-multimodal-3.5-v2`, because images are fitted to Voyage's limits before
  they are sent. `-v1` stays registered, but the tenant accepts only the default profile, so a
  setup that pins `RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v1` is refused at startup
  until the pin is changed to `-v2`, and a multimodal generation built under `-v1` must be rebuilt.

* `recall_search` now reaches the isolated `re-call-multimodal` tenant whenever it holds an image,
  without the question having to mention one: on an authenticated server whose caller may
  federate into that tenant, and once its calibration is certified, the tenant joins as a second
  leg fused by reciprocal rank (k = 60), and its hits are served under
  `RECALL_FEDERATION_MODE=active`. A served image hit carries `image`, the reference to its
  original, beside its text, within the 30 MiB response budget. `recall_search` also accepts an
  `image` (a base64 data URL) to search with: the tenants that hold images embed it with the
  query text, and a search with an image that reaches none of them is refused rather than
  answered from the text alone.

* Search and evidence responses carry `answer_check`. An answer is `unconfirmed` when its
  in-vocabulary near-miss coverage is provisional or unavailable and no judge said `stated`.
  A new user's certified store answered "what is the Kafka consumer group lag alert threshold?"
  with an `ok` hit from the wrong
  memo, and nothing said that answer was less sure than any other. The MCP `advice` now says so, and
  `recall search` prints `UNCONFIRMED` and each `ok` hit as `ok?`. Verdicts and citable hits are
  unchanged.

* MCP search, MCP evidence and the CLI search listing log which candidates were observed, what
  the response returned and why items or originals stayed back. Set `RECALL_LOG_FORMAT=json`
  to read the delivery payload. It uses chunk ID and query hashes, scores, reasons and content
  digests. `EvidenceBundle.excluded` names the hits the builder excluded and the step responsible.

* Write-time supersession proposals are on by default for local Lite stores without a source
  policy. A refresh suggests an older memo with the same single-valued fact key or a matching
  subject among the eight closest eligible older memos. Automatic queue rows keep excerpt
  fingerprints, with review evidence recovered from current memos. A person reviews and accepts or
  rejects the claim through `recall_decide_supersession`, the dashboard, or `recall lite review`.
  An MCP decision applies to the versions shown in the dialog. `RECALL_SUPERSESSION_PROPOSALS=off`
  disables automatic proposal generation and notices in MCP responses and the prompt hook.
  Existing proposals remain available for review in the terminal and dashboard.

* An optional repair-rule shadow observer finds explicit rules in trusted candidates
  before evidence packing and records source offsets for one configured tenant.

* `RECALL_ANSWERABILITY_JUDGE_MODE=gate`, off by default, lets the answerability judge withhold an
  answer as well as admit one. It admits as `admit` does, and it also judges top hits the calibrated
  threshold passed: when the judge says they do not state the answer, each of them gets the new
  verdict `not_stated`, and a result left with no `ok` hit abstains. A judge fault (`failed`,
  `unparsed`) withholds nothing. On one code tenant the stock gate answered 86 of 118 questions about
  the codebase whose answer it does not hold; the judge said not stated on 79 of them, and on 13 of
  105 gold questions answered with a gold hit, where two blind auditors found the answer unstated in
  all 13. It needs `RECALL_ANSWERABILITY_JUDGE=1` and sends the top hits to OpenRouter on every
  trusted retrieval with an `ok` or `low_confidence` top hit.
* With the answerability judge on, a `not_stated` verdict on evidence the calibrated threshold
  passed is logged at INFO on the `recall.answerability` logger: the generation, a SHA-256 of the
  query, and each judged hit's chunk id, confidence and verdict, never the query or chunk text.
  These are the searches where retrieval is confident and the judge disagrees. Nothing else
  changes.

* `python scripts/check` checks the feature map, documentation, escape comments and red proof
  ledger. It also checks the import graph when `grimp` is installed, rewrites the generated maps
  for the checks it runs, and reports what to fix.
  `scripts/new <kind> <id>` starts a feature from its kind's starting example: it prints the example
  and the full recipe, and writes the stub map entry, `verify` file and index line, which
  `scripts/check` refuses until every placeholder is filled. Scaffolding preserves valid TOML
  formatting and refuses conflicting output paths before writing. The `verify` files moved from
  `.claude/skills/verify-recall/references/features/` to `docs/verify/`: Claude Code asks before
  every agent edit under `.claude/`, so an agent could not fill the stubs there and ended with
  `scripts/check` red. `AGENTS.md` opens with these two commands, and no agent-facing document
  tells an agent to run the checkers one by one, the red proof ledger's script included.
* `GLOSSARY.md` names the project's concepts (tenant, generation, verdict, abstain, refusal and
  the rest) and the one word to use for each, and `docs/adr/` records the first two decisions
  with the options they rejected: strict trust by default, and the pipeline fingerprint as an
  index's identity. Agents and contributors read the same vocabulary, and a rejected option is
  not proposed again without a new record.

* `RECALL_ANSWERABILITY_JUDGE_MODE=admit`, off by default, lets the answerability judge admit what
  the calibrated threshold alone refused. When a retrieval's top hits include a `low_confidence`
  one, they go to the judge, and a `stated` verdict turns each such hit `ok`, so search, evidence
  and the reasoning query answer from it instead of abstaining. Other refusals stand, untrusted
  results are never judged, and the default `annotate` mode is unchanged. On one code tenant the
  threshold refused 66 queries whose answer was in the top 5; the judge admitted 51 of them while
  admitting 0 of 103 off-topic and 2 of 32 in-codebase unanswerable queries. It needs
  `RECALL_ANSWERABILITY_JUDGE=1` and sends the top hits to OpenRouter on each such retrieval.

* Normal MCP search and evidence can opt into Voyage admission for one approved public tenant.
  Selection respects an 8,000-token reader message cap and keeps the original citation order.

* The hosted Textual variant uses Voyage `rerank-3-lite` to choose which attributed turns fit an
  8,000-token evidence budget. It presents selected turns in retrieval order and falls back to
  the same packing rule in original rank order if the provider is unavailable.

* Add opt-in redacted query capture and a tenant-scoped CLI for human answerability review.

### Changed

* The PyPI summary and keywords now name Claude Code, Codex, OpenCode, MCP and local SQLite,
  and the README opens with a one-sentence definition and a "Use it for" list, so searches
  for persistent agent memory can find the package.

* `recall search` exits 4 when it abstains and 5 when the trust gate refuses. The refusal diagnostic
  starts with the failure code on stderr. Answers exit 0. Scripts can distinguish a refusal or
  abstention from an answer or a fault.

* **Repository:** the AML benchmark service left the repository: `recall_aml`, its scripts, tests,
  service unit and the experiment records that only it cites now live in the maintainer's private
  research archive. Nothing shipped changes, since the wheel and the sdist have not carried it
  since 0.15.0. The Cycle 2 method description and the Full 2 disclosure stay public.

* The live benchmark runners read the SSH alias from `RECALL_BENCHMARK_SSH_HOST` and the served
  memory folder from `RECALL_BENCHMARK_INDEX_ROOT`. Runners with `--index-root` let the flag
  override the environment. The runners refuse a path that Git Bash rewrote into a Windows one.
  The atomic fact embedding scripts expect their host variable to be `embedding-host`.

* The atomic rescue builds and erases through one module, `recall.rescue_build`, on both stores.
  A lite store and a PostgreSQL generation ran the same build steps in two copies, and a fix to
  one had to be repeated in the other; each store now supplies only what differs (where its
  artifacts live, which lock guards them, and whether a build a forget overtook is reported or
  raised). A forget reaches the rescue through `atomic_rescue_roots` and `erase_atomic_rescue` on
  either store instead of checking its type, and each store reports a failed erasure as before.
  The PostgreSQL commands, the wizard and the host builder read the rescue's settings from
  `recall.rescue_build` too, and two import contracts (`lint-imports`) keep the PostgreSQL side
  from importing the lite store.
  A build rechecks under its final publication lock whether another build published the same
  artifact. PostgreSQL also rechecks the published calibration before accepting that artifact or
  writing a new one.

* `recall calibration list`, `show` and `export`, and `recall_calibration_status`, reach either
  store through one interface (`recall.calibration_admin`) instead of each caller checking which
  store it holds. Their output on both stores is unchanged. Carry-forward on both stores now builds
  its provenance record and checks its stored labelled questions with one shared function each,
  so a key or a check added to one store can no longer be missed by the other; each store keeps its
  own drift rule and its own refusal messages. The adapter factory type accepts both store types.
  The adapter docs describe the SQLite schema initialization that can occur when inspecting an
  existing Lite store.

* `recall_search` and `recall_evidence` call the same retrieval pipeline. Each request runs it with
  the tool's settings for routing, related expansion, compact packing and response-time judging.
  Their response schemas are unchanged. Python callers can pass `retrieve` to
  `recall_mcp.retrieval.search_memory` or `evidence_memory` to replace the built-in retriever.
  The previous callable hooks were removed.

* `recall/generation_lifecycle.py` centralizes generation states, input state guards and the
  retention rules for garbage collection and atomic rescue pruning. The SQL writes apply the
  transitions described in `docs/GENERATIONS.md`, which now includes rollback and abandon.
  `GenerationState` is importable from `recall/generation_lifecycle`, `recall` and `recall.lineage`.
  The lifecycle tests compare declared destinations with the SQL in each original method body,
  including during mutation testing.

* Atomic rescue pruning updates its deletion set in place when applying collected and protected
  generation IDs.

* Promotion owns its atomic rescue precondition. Under an active rescue with
  `RECALL_ATOMIC_RESCUE_WHEN_MISSING=refuse`, a certified `GenerationManager.promote` or `rollback`
  refuses a generation whose artifact is missing, checked inside the promotion transaction, so
  code that promotes directly can no longer make a generation serve that refuses every unscoped
  search. `recall generation promote` and `rollback`, the wizard and an MCP upload now make one
  call, `recall.generation_promotion`, which builds the compiled graph and the artifact before the
  transaction. A development-mode promotion now builds the artifact only for a generation with a
  certified calibration: from the CLI, one without is promoted instead of refused, and a
  development upload of one with a certified calibration now builds it. The transaction verifies
  the manifest's binding without loading vectors. Direct provisional rollback and certified
  corpora of at most five chunks retain their existing recovery and serving behavior. The wizard
  uses the same missing artifact policy for promotion and server registration. Certified transitions
  reuse their calibration resolution, and development preparation skips the rescue calibration lookup
  when the tenant's rescue is off.

### Fixed

* Atomic rescue now serializes erasures of the same view store across processes on Lite and
  PostgreSQL, including when a forget overtakes a build. The lock follows the database's resolved
  path so alternate paths share it. A reader that holds a SQLite snapshot can still block the
  truncating checkpoint, and cleanup reports that failure. SQLite URI names retain the
  connection's configured interpretation.

* The auditor-brief hook applies CCA's memory holdout to the run that launched the auditor. Codex
  starts every auditor in the main checkout, so the hook read the open CCA run in every worktree
  and let them vote: a run abandoned before L1 withheld briefs from other runs, and a holdout run
  that overlapped a brief run made the vote ambiguous, which fails open, so the holdout run's
  auditors were briefed. A run whose `check-dispatch` receipt names the launching Codex thread
  (SubagentStart's `session_id`; cca-audit records it as `session`) now decides alone. The open
  runs still vote when no receipt names the thread: Claude runs, and a cca-audit that records no
  session.

* `recall_search` returns the caption alone for unavailable local image originals. The delivery
  record uses `media_missing` when the file is absent or inaccessible, and `media_denied` when
  it resolves outside the configured object root. Search checks file metadata before returning
  an original reference.

* `recall_search` no longer waits without limit on the existence check of an image original. The
  checks of one response share a one second deadline, and an original whose check does not
  finish in time goes out as its caption, recorded `media_unchecked`. A stalled probe also
  leaves the server free to exit.

* `recall_search` now records `media_missing` when an image original's local path cannot be
  resolved.

* Generation builds report the embedding stage when preparing to send an image to its provider.

* Keep image search within the caller's authorized source scope and honor federation limits.
  With the default federation policy, an unavailable optional image leg leaves ordinary text
  search usable. Queries that supply an image receive a refusal if that image cannot affect
  the response. Invalid stored references leave the image caption available.

* A Lite calibration fit that a forget or withdraw overtook is no longer published over the fit
  that covers the memory left, and cannot bring back test questions the erasure deleted. The
  upkeep after an erasure refits nothing when the store is bound to another embedder or embedding
  profile, and checks that binding again before it publishes the rescue artifact. A failure that
  stops the upkeep from starting is reported beside the erasure instead of hiding its result.
* A keyed MCP `recall_forget` or `recall_withdraw` whose result is too large to replay stores a
  bounded reconciliation receipt for ordinary memos too, not only for assistant memos.
* A failed background refit or erasure upkeep logs only the exception's type, since a provider
  error may quote memory text.

* `recall forget` and `recall withdraw` on a lite store, and the MCP `recall_forget` and
  `recall_withdraw`, refit the calibration after the erasure, as index and refresh do. A forget
  deletes the calibration test questions built from the memo, so the calibration cannot be carried
  forward, and the next strict search refused with `CALIBRATION_STALE` until a person ran
  `recall lite refresh`, even after forgetting one memo of 32. The CLI refits before it returns and
  the server in the background; strict search still refuses when the memory left is too small to
  certify. With the atomic rescue on, the erasure also builds the rescue artifact again.

* Lite rescue builds count legacy artifact folders after releasing the publication lock.
  PostgreSQL rescue builds reuse one pinned store for lineage and the initial chunk scan, then
  close it before embedding views.

* CLI search and MCP search and evidence skip building delivery records when INFO logging is off.
* SQLite snapshot verification includes rejected hits and the reason for each in
  `EvidenceBundle.excluded`.

* `recall lite --help` opens without loading the search stack.

* `recall search --sqlite-snapshot` exits 4 when verification removes every citable note.
  MCP search reports `answer_check: not_applicable` when the response cites no passages, and uses
  a coverage report only when the served candidates share it.

* Explain which original image reference `recall_search` can return and what an empty `image` field means for a hit's text.

* Lite supersession review preserves graph excerpts that contain Unicode line separators.
  It selects only the needed candidate sources and avoids proposal lookups when MCP review
  is unavailable. The prompt hook omits Lite review hints for a configured non-Lite store.

* Dashboard approval and rejection check both memo versions shown on the review page.
  If either memo changed, reopen the claim before deciding.

* Lite supersession review follows the effective source and store settings across refresh,
  retrieval and review. Approval checks both reviewed memo versions, and automatic proposal
  diagnostics keep counts without retaining the excerpts. A legacy queue remains scheduled for
  migration while its volume is unavailable. Automatic refresh picks it up when the queue returns.
  Preparing a decision and closing its queue entry
  leave the Lite writer lane available to refresh and erasure.

* Live benchmarks preserve index paths with spaces. Query construction refuses to resume a
  checkpoint from a different SSH destination or a checkpoint without a destination binding.

* `recall forget` and `recall withdraw` on the legacy route (a Lite store, or the PostgreSQL v0.8
  table) find a memo by the name a search hit shows, its root-relative file, in the dry run as well
  as with `--yes`. The dry run matched a name against the stored absolute source only, so
  `recall forget logging.md` previewed `would forget 0 source(s)` and called the name a typo, while
  `--yes` erased the memo and printed the same false `not found`. Both now ask the resolution the
  erasure itself uses, and only a name that matches nothing is reported as not found. A name two
  memos share is refused by the dry run too, naming both sources; with `--yes` it ended in a
  traceback. The preview verifies source identity under the same policy as erasure. Receipts count
  each source once when given both spellings.
* `recall withdraw --yes` re-run after a withdrawal whose fact cleanup failed now finishes that
  cleanup. The re-run finds no rows under the name, and the CLI passed a withdrawal only the names
  it could still resolve, so it reported the name as not found and left the facts current and their
  values and receipts in place. It now passes every authorized name to the erasure, as
  `recall forget` already did (issue 1616). An erasure also records the names it was given as
  aliases of the sources they resolved to, so a re-run by such a name recovers that erasure's
  chunks and other names exactly: a card naming the memo by its stored source is reached, a chunk
  id served again keeps its fact, and an earlier forget of a namesake pruned since is not revived.

* `write_sql_prompt` and `validate_sql_reply` (and the `recall_sql_plan` MCP tool) return
  `snapshot_changed` for a write committed to the SQLite snapshot since `plan_sql_prompt` even when
  the database and its `-wal` file keep their size and modification time. The snapshot fingerprint
  was built from those two values alone, so a row that fit in an existing page went unseen on a
  filesystem whose timestamps did not move within one tick. It now also reads the database
  header's file change counter, which every rollback journal commit increments, and the bytes of
  the `-wal` file, which every WAL commit changes. A WAL commit that is checkpointed into the
  database, with the `-wal` file emptied, entirely between two phases still shows only in size
  and modification time.

* Lite forget and withdrawal retain the text keys for rescue roots that become available during
  deletion, report roots they cannot reach, and keep cleaning usable roots when another root
  fails. Lite builds take their store and publication locks in the same order as erasure and
  remove an overtaken artifact even when view cleanup fails. Reusing an artifact after
  recalibration releases the builder's reference to its old file mapping so it can be removed
  on Windows.

* The Python retrieval helpers honor an explicit `retrieve` callable even if it evaluates to
  false. Evidence requests reject an invalid query-aware setting before starting retrieval.

* Garbage collection and atomic rescue pruning rank retirements by absolute time across daylight
  saving time changes.

* On Lite stores, `recall index` prints calibration and stated-facts results before building the
  atomic rescue artifact, so those results are visible if the build is interrupted. An unchanged
  refresh resolves the rescue root once, and forced refreshes skip the preflight state read.

* The hosted AML service collects late Add decoder errors without sending request details to
  Python 3.14's event loop logger. Cancelling a request outside budgeted Add preflight also
  cancels queued decoder work.

* The hosted AML service keeps an Add's flight slot until its decoded body is let go. An Add whose
  response budget ran out while its body was still being decoded or fingerprinted in a worker
  thread was answered pending and gave its slot back at once, though the thread still held the
  decoded body. A queued Add could then decode another, so more bodies were alive than the flight
  cap allows. The slot now comes back when that thread ends. The 44 MiB limit applies to received
  request bytes.

* The general knowledge hook's hourly state cleanup runs once per hour on Windows too. Its
  throttle compared `time.time()` with the stamp file's mtime, which with Python 3.12 on Windows
  can run ahead of `time.time()`, so a claim made just after a cleanup could run the cleanup
  again. The stamp now stores the time of the last cleanup, and the throttle compares against it.

* The red proof runner uses repository-relative test IDs for standalone pytest projects such as
  Hermes.

* The semantic graph reads headings only from Markdown files (`.md`, `.markdown`, `.mdx`). It
  read every line starting with `#` as a heading, so each top-level `# comment` in a Python file
  became a `concept` entity, inflating the entity and mention counts of a code tenant and seeding
  graph expansion with noise. The graph schema version moves from 3 to 4: an existing graph keeps
  serving and logs that it wants a rebuild; run `recall graph rebuild` per generation to drop the
  comment entities.

* Query-aware `recall_evidence` skips ordinal neighbour lookups when the remaining neighbour
  allowance cannot fit an evidence item, avoiding extra store reads.

* With `RECALL_QUERY_AWARE_EVIDENCE=on`, MCP startup loads the `o200k_base` tokenizer from
  tiktoken's cache only. On a cold cache tiktoken downloaded it with no timeout, so a proxy that
  accepted the connection and never answered blocked startup without bound. A cold cache now
  refuses startup at once with an error naming `TIKTOKEN_CACHE_DIR`; prewarm that directory as
  `docs/PRODUCTION.md` describes.

* `RECALL_ROUTING_MODE`, `RECALL_SOURCE_CONDITIONING_MODE` and `RECALL_ATOMIC_RESCUE_WHEN_MISSING`
  each have one parser, which MCP startup validation and every reader call, so a value is read the
  same way by the server, the library, the CLI and the setup wizard. Before, each reader parsed the
  value itself, and they disagreed:
  - When the CLI publishes a calibration and the rescue rebuild fails, the warning includes the
    rebuild error and retry command. If `RECALL_ATOMIC_RESCUE_WHEN_MISSING` is invalid, the warning
    also includes the configuration error.
  - A library caller with a bad `RECALL_ROUTING_MODE` got "routing mode must be shadow or active";
    it now gets the server's "RECALL_ROUTING_MODE must be shadow or active". Startup now
    case-folds the value as the search path always did.
  - The setup wizard refuses a bad `RECALL_ATOMIC_RESCUE_WHEN_MISSING` with the server's message,
    which no longer quotes the value.
  - For a bad `RECALL_SOURCE_CONDITIONING_MODE` or `RECALL_ATOMIC_RESCUE_WHEN_MISSING`, the
    dashboard's configuration report (`python -m recall_mcp.config_report`) names the refusal's
    type as `SourceConditioningArtifactError` or
    `AtomicRescueArtifactError` (both still `ValueError`s), the type the request path raised.

* Validity timestamps normalize their offset before applying the UTC clock limits. Supersession
  windows with no supported instant stay inactive, and a relation with one supported instant
  survives a graph rebuild. Lite proposals recognize the same memo dates as indexing. A retry
  can recover a legacy memo receipt when the request and published bytes still match.

* An ordered memo validity window with no supported UTC instant now raises a `RecallError`
  that also supports `ValueError` handling.

* The PostgreSQL fact ledger, its materialization outbox and the current-facts tables reuse one
  idle connection per store instead of opening a connection for every operation. Each closed
  connection held a client port for two minutes, so a burst of fact operations, such as the
  parallel test suite on Windows, could run out of ports (WinError 10048). A connection the
  server ended is replaced before reuse, and two operations at once never share one.

* The Hermes provider no longer refuses to start its RE-call server on a host booted less than a
  minute ago. Its restart cooldown read a provider that had never started as one started at
  monotonic time zero, which counts from boot, so a prefetch that asked for the first start got no
  memory. This was the cause of an intermittent failure of
  `test_the_first_prefetch_waits_for_a_starting_server` on fresh CI runners.

### Security

* The lock moves `filelock` from 4.2.4 to 4.3.3, the fix for 30 advisories published
  against 4.2.4. filelock is a transitive dependency, so nothing else changes.

### Evaluation and limits

* The README's Agent Memory Leaderboard Cycle 2 placings (4th, closed-source Multimodal; joint 5th,
  open-source Coding) now cite a committed copy of the leaderboard's public data instead of a
  pending marker, so the claim gate checks them against the official ranks.

* The README's two statements of Claude Code's memory index limit now give both halves of it, the
  first 200 lines or 25KB, whichever comes first, and cite a committed copy of that limit from the
  Claude Code memory documentation, read 2026-12-04, instead of a pending marker.

## [0.17.1] (2026-12-05)

RE-call 0.17.1 is 0.17.0 with one change: a validity date may carry its time and offset, so a
decision recorded after local midnight in a zone ahead of UTC supersedes its predecessor at
once rather than up to 14 hours later. Every bare date keeps its meaning.

### Added

* `valid_from` and `valid_until` accept a date-time with its offset, such as
  `2026-12-05T00:30:00+01:00`, as well as a date. A date-time means exactly that instant; a date
  keeps its meaning, a UTC calendar day. A writer that holds an instant, such as an issue's creation
  time, had to cut it to a calendar day, and a day cut in a zone ahead of UTC is read as starting
  up to 14 hours later: a decision recorded just after local midnight did not supersede its
  predecessor until midnight UTC. A date-time without an offset is refused, as a malformed date
  is (`recall lint`, the indexer, and `invalid_metadata` at search), because reading it in UTC
  would guess the author's zone. The front matter, the reasoning graph's relations and the graph
  expansion now read these values with one function, so a relation time without an offset, which
  they used to read as UTC, is refused too. `recall_remember` takes the same values, and the
  prompt hook shows a date-time `valid_from` as the reader's calendar day. The reasoning graph's
  schema version advances with this change, so a graph built before it keeps serving and asks
  for `recall graph rebuild`. Both forms are read as Validity Frontmatter 2.0 (not yet
  published) section 5.4 spells them: a date may be unpadded (`2026-2-1`), basic (`20261205`) or
  an ISO week date (`2026-W49-6`); a time may be basic, drop its seconds or minutes, end the day
  as `24:00`, and carry a fraction after a full stop or a comma; the offset is `Z`, `z` or a sign
  with hours, minutes and seconds (`+01`, `+0100`, `+01:00:30`). Every value that names no real
  day or instant is refused, and a fraction finer than a microsecond rounds so the window never
  widens: a start up, an end down.

## [0.17.0] (2026-11-29)

RE-call 0.17.0 brings language models into RE-call in several places. Each is off by default and
calls only a model and key you configure. The largest is the compiled graph: an evidence graph
that a model builds from your sources, which may promote at most two linked chunks into ranks 9
and 10 of a search and widen the reasoning query's graph expansion. It carries no quality claim;
measure it with `shadow` on your own corpus first. The supersession arbiter can now judge only
same-day pairs; native Jira links can be ordered by Voyage `rerank-3`; an answerability judge can
report whether the cited passages state what was asked; and two helpers (SQLite query planning
and repair check selection) check what your own model proposes. Provider keys no longer follow
HTTP redirects. The release also supports PostgreSQL 19 and serves the assistant
memo surface on PostgreSQL.

### Added

* `RECALL_ARBITER_SAME_DAY=1` makes the supersession arbiter judge only memo pairs whose file
  names start with the same date. The arbiter (`recall rewrite plan` with
  `RECALL_SUPERSESSION_ARBITER=1`) is a hosted model judge, `openai/gpt-6.1-sol` on OpenRouter by
  default, and spends credit on `RECALL_ARBITER_API_KEY`; this switch drops pairs before any call,
  so it also cuts that spend. The other pairs are counted in the run summary and never sent to the
  model. It is off by default, because it drops every replacement written on a different day; see
  [TRUTH_EXTRACTION_DESIGN.md](docs/TRUTH_EXTRACTION_DESIGN.md).
* The compiled graph, opt-in and off by default: a model you configure
  (`RECALL_COMPILED_GRAPH_MODEL`, for example `openai/gpt-6-luna-pro`) compiles each source into
  typed records that keep only text copied verbatim from the excerpts they cite, and the server
  links them to the chunks those excerpts overlap. With `RECALL_COMPILED_GRAPH_MODE=active` an
  unscoped search may move at most two linked chunks into ranks 9 and 10; ranks 1 to 8 and every
  score never change, and `shadow` only reports. In `active` mode `recall_reasoning_query` also
  admits the entities a record copied as mentions on the chunks that hold them, onto entities the
  authored graph already has; expansion still walks authored relations only, and a chunk reached
  only this way carries `graph_link: llm_compiled`. It is built on every Lite write and before
  every PostgreSQL promotion, or with `recall graph compile`, within a required USD cap per build,
  and stops on a credit refusal without writing anything. With the mode `off` nothing is built and
  no model is called. Forget removes every artifact quoting a forgotten source, and the remnant of
  an earlier erase that stopped part way. It calls an OpenAI-compatible endpoint
  (`RECALL_COMPILED_GRAPH_BASE_URL`, default OpenRouter) with `RECALL_COMPILED_GRAPH_API_KEY`;
  there is no default model and no default price. Every build sends source text and spends credit
  on that key, in `shadow` as well as `active`, and so does every Lite write while the mode is on.
  `recall graph compile --dry-run` prints the worst-case spend and sends nothing. It carries no
  quality claim. See [COMPILED_GRAPH.md](docs/COMPILED_GRAPH.md).
* `RECALL_COMPILED_GRAPH_RESERVE_EXTRA_INPUT_TOKENS` (default 0) and
  `RECALL_COMPILED_GRAPH_RESERVE_OUTPUT_TOKENS` (default and minimum 2,400) state how many tokens a
  compile model bills beyond the request. Some models, such as `openai/gpt-6-luna-pro` through
  OpenRouter, bill more than the request carries, and without these a build stops after its first
  calls. A reply above the stated figures still stops the build, and the dry run prices calls with
  the same figures.
* `recall records --repo owner/name --select-fix request.json` selects one proved fix from a
  shortlist the caller supplies, for a bug-fix agent. It checks the exact pre-fix revision, the
  reported symptoms and the observed regression diagnostic, and never serves a record with an
  active supersession, even when its successor is outside the request or withheld by the source
  policy; otherwise it abstains and says why (`superseded_fix`, `no_relevant_candidates`). Standard
  input (`-`) is read as UTF-8, with or without a BOM, on every platform. Ordinary retrieval is
  unchanged; see [API.md](docs/API.md#verified-fix-selection).
* `recall repair-checks` (`prompt`, `resolve`, `feedback`) lets a caller choose, after a failed
  repair, one diagnostic and one preservation check from a fixed menu, optionally guided by a
  citable earlier repair. RE-call validates the choice against each check's role and packages only
  the selected checks and their observed outcomes for the retry. The caller supplies the model and
  runs the checks; RE-call calls no model and spends no credit; see
  [API.md](docs/API.md#repair-check-selection).
* For contributors, the agent skill `.claude/skills/verify-recall` proves a change by driving
  RE-call the way a user does. Its `control_recall.py` runs this checkout's `recall` CLI and MCP
  server over stdio on a throwaway Lite store under the system temp folder, and saves each
  command's arguments, output and exit code as evidence. Its feature files say how to prove
  indexing, search, supersession, Lite refresh, forget, the MCP server and doctor, and the
  `verify-recall walk` workflow runs every recipe nightly on master with the offline `hashing`
  embedder. It calls no model and no paid API, and it ships in neither the wheel nor the sdist.
* For contributors, a red proof is now a row in `tests/red_proofs.toml`: one find and replace
  inside one Python symbol, and the test nodes it must make fail. The required `red-proofs` CI job
  re-runs every row whose symbol, row or tests a pull request touches, and counts it only when
  each node fails in an assertion, never through an import, collection, fixture or timeout
  failure; a nightly job runs every row. `python scripts/red_proof_ledger.py check` validates the
  ledger. See [CONTRIBUTING.md](CONTRIBUTING.md).
* For contributors and agents, a documentation contract. `AGENTS.md` now states where things
  live, the three kinds of document (live, record, evidence) and the standard a change must meet,
  and `CLAUDE.md` imports it. `scripts/check_docs.py`, a new required CI job, fails a live document
  with a broken relative link or a backticked repository path that does not exist, a record
  without its "This is a record" banner, and a live document whose count of dashes used as
  punctuation differs from `scripts/doc_check_baseline.json`. The pull request template no longer
  points the suite at the shared `docker compose` database, which the suite would drop tables in.
  `docs/DOCUMENT_BUNDLE_DESIGN.md` was a diverged second copy of an archived record; its
  correction now lives in `docs/archive/DOCUMENT_BUNDLE_DESIGN.md`, the only copy.
* Opt-in exact Jira issue routing: with `RECALL_JIRA_EXACT_ID_BASE_URL` (and, for a generation
  built from Jira exports, `RECALL_JIRA_EXACT_ID_SOURCE_PREFIX`), a query naming one unambiguous
  Jira key, with a source policy and caller context, first searches that issue's source on the
  same pinned generation, with the same authorization and trust checks, and falls back to ordinary
  retrieval when that finds no current, trusted hit. An explicit source filter takes precedence;
  see [API.md](docs/API.md).
* Opt-in native Jira link following (`RECALL_JIRA_LINK_FOLLOW=on`, which requires
  `RECALL_JIRA_NATIVE_LINKS_FILE`, an export of the issue links bound to the served generation).
  When `recall_search` or `recall_evidence` returns Jira issues among its top hits, it also
  returns up to four issues they link to as related evidence, ordered by Voyage `rerank-3` with the
  top linking issue's title as context. Each linked issue is authorized, and egress must be
  allowed, before its text is loaded or sent to Voyage. The primary hits and their order are
  unchanged; a query that names an issue key skips the expansion, and when Voyage fails or
  `VOYAGE_API_KEY` is unset the call returns without links. Each expansion spends Voyage credit on
  `VOYAGE_API_KEY`.
* `recall.sqlite_planning.generate_sql_from_evidence` drafts one read-only SQLite query from
  trusted evidence in two calls to a model callback the caller supplies. The first call plans
  fields, joins and filters; RE-call checks the plan against the snapshot, and the second call
  writes SQL, which is compiled under a read-only authorizer on the same transaction. The caller
  runs the query. It is opt-in and calls no model of its own; see
  [API.md](docs/API.md#snapshot-checked-sql-planning).
* Both caller-model helpers are also MCP tools in which the calling agent is the model, each off
  by default and needing `recall:read`. `recall_sql_plan` (`plan`, `write`, `validate`) is
  registered only when `RECALL_SQLITE_SNAPSHOT_ROOT` names an existing directory, and reads only
  snapshot files inside `<root>/<tenant>/`; it keeps no state between calls, so `write` repeats
  the retrieval and refuses `evidence_changed` when the evidence moved since `plan`, and `write`
  and `validate` refuse `snapshot_changed` when the database file changed. The server never runs
  the SQL. `recall_repair_checks` (`prompt`, `resolve`, `feedback`) is registered only with
  `RECALL_MCP_REPAIR_CHECKS` on and returns the same JSON as `recall repair-checks`. Neither calls
  a model or spends credit; the `caller-model` tool preset names both. See
  [API.md](docs/API.md).
* Each indexed chunk records `indexed_via`, the write channel its source first entered the index
  through: `cli_index` (`recall index`), `recall_index`, `recall_ingest`, `recall_remember` or
  `folder_refresh` (a lite folder refresh, the SessionEnd hook, setup). A re-index through another
  channel keeps the first, and front matter cannot set it. `recall_search` returns it on every hit,
  and the lite dashboard shows it beside each "Superseded by" link, so a person can see that a
  `supersedes:` declaration arrived through an agent's upload. It changes no verdict. Sources
  indexed before this release carry none until they change and are indexed again; generation
  builds carry none.
* `recall schema compact` rewrites the legacy table, `recall_chunks_v1` and the fact tables
  `recall forget` rewrites with `REPACK (CONCURRENTLY)`, so erased rows leave the table files while
  reads and writes continue. It needs PostgreSQL 19 and the migration DSN, holds the migration
  lock, and refuses on older servers, where the only rewrite, `VACUUM FULL`, blocks each table. Run
  it nightly after generation gc; see [GENERATIONS.md](docs/GENERATIONS.md#retention-and-erasure).
* PostgreSQL 19 is supported. CI runs schema migrations and the upgrade from 0.14.0 on 16 to 19,
  and the complete suite on 19 as well as 18. The Docker default stays on 18. 19's English stemmer
  changed, so after moving a database to 19 the stored `tsvector` values can miss queries for words
  whose stem changed. Building and promoting a new generation on the new server refreshes them;
  the legacy `chunks` table, and a generation refreshed in place, use the statements in
  [DEPENDENCIES.md](docs/DEPENDENCIES.md).
* `recall_remember(settle=true)` on the assistant surface writes the `supersedes` that rule
  `deterministic.stated_key_successor` would propose for the new memo into the memo itself, so a
  later value of a declared key replaces the earlier one without a second write or a review. It
  needs the operator's `RECALL_ASSISTANT_SETTLE_SUCCESSORS=1` as well (off by default; a call
  without it is refused). It settles only when the writer gave a structured `fact` and named no
  `supersedes` of its own, the caller has the read scope, no source security policy is configured,
  the current facts were served in full, the new memo is dated, RE-call's predicate table (not the
  fact's own declaration) calls the predicate single-valued, the one earlier memo it would
  supersede is the only memo holding the key, and that memo is an assistant memo file with no
  successor yet. Otherwise the memo is written without the edge and the answer's `settle` names the
  reason ([API](docs/API.md) lists them); a retry of the same `request_id` answers what its first
  call did. Settled edges are listed in the memo folder's authorship ledger under `settled`.
* `recall search --sqlite-snapshot FILE` checks the retrieved field notes against the SQLite file
  the analytics query will use, in one read-only transaction, before printing the evidence bundle
  and prompt. A note headed `table.column` is kept when the table and column exist. A
  `Format: YYYY-MM-DD` or `Format: YYMMDD` declaration is checked against every non-null value of
  the column; when the values use the other format, the declaration is removed from the prompt
  text. Notes for missing fields, other date notations and unresolvable claims are left out, and
  `snapshot_rule_checks` gives each note's status. The bundle abstains when no note remains. It
  cannot be combined with `--locale`. The library form is
  `recall.sqlite_rules.verify_sqlite_rules`; see
  [API.md](docs/API.md#snapshot-checked-sqlite-rules).
* `EvidenceItem.snapshot_format` carries the date format the snapshot check observed, as its own
  field of the evidence payload rather than in the note text, so a note cannot pass its own words
  off as a verified observation. The key appears only on checked items, so every other prompt is
  unchanged. `recall.evidence.render_snapshot_evidence_prompt` renders a checked bundle with a
  system message that tells the model what the field means and that it takes precedence over a
  format stated in the text; `recall search --sqlite-snapshot` uses it.

* `recall generation hold <id> --reason ...` keeps one generation from every `generation gc`,
  whatever its age or rank, until `recall generation release <id>`. Before, gc kept only the
  active and previous generations and the newest `--retain-previous` retired ones, so a
  generation an experiment had pinned was collected once it aged out, and the only way to keep it
  was to stop gc for the whole tenant. The hold is recorded in the audit trail, so it needs no
  migration; `generation list` marks a held generation and `gc` names what it kept.
* An opt-in answerability judge (`RECALL_ANSWERABILITY_JUDGE=1`, off by default) reports in
  `query_support` whether the passages a `recall_search`, `recall_evidence` or `recall search`
  response cites state what the query asks: `stated` or `not_stated`, or `failed` or `unparsed`
  when it gave no verdict. It only annotates: verdicts, abstention and what is citable never
  change, and callers still establish support for each claim. It calls
  `deepseek/deepseek-v4-pro-0813` on OpenRouter with `OPENROUTER_API_KEY`, and every judged
  search sends the query and the full text and source of each cited passage there and spends
  credit on that key, in up to three calls when a reply fails to parse. A search with no citable
  evidence, including `recall_search` with `RECALL_SEARCH_EVIDENCE` off, is not judged. A search
  waits at most 60 s for a verdict; at most 4 judge calls run at once per process, and
  `RECALL_ANSWERABILITY_JUDGE_MAX_CALLS_PER_MIN` (default 30) caps paid calls per minute. The
  server refuses to start with the judge on and no key; the server `recall setup` registers does
  not read `.env`, so set the judge variables in its environment. See
  [API.md](docs/API.md) and [SECURITY_MODEL.md](docs/SECURITY_MODEL.md).

### Changed

* For Lite stores, `recall lite refresh`, `recall setup`, `recall index` and `recall_index` share
  calibration, stated-facts reconciliation and atomic rescue upkeep through `recall.lite.upkeep`.
  Refresh also checks and rebuilds the semantic graph as needed. CLI indexing and refresh can ask
  upkeep to save the embedder spec. Setup saves its embedder spec after its refresh succeeds.
* `query_support` gains `method` and `model` and the statuses `stated`, `not_stated`, `failed`
  and `unparsed`. With the answerability judge off it is `not_checked` with `method` and `model`
  null, as before. A judged verdict is kept only on the exact passages it judged: a result or
  bundle rebuilt with other evidence, or with none, reports `not_checked`.
* On a lite store, a memo you forget or withdraw stays forgotten while its file is still in the
  memo folder. `recall lite refresh` (and the MCP server's refresh, and `recall index <folder>`)
  used to index it again on the next run; now they leave it out and report it as `forgotten`.
  Index the file by name (`recall index <file>`) to bring it back. A file deleted from the folder
  is pruned and re-added on return as before. PostgreSQL stores are unchanged.
* A generation now records how its PostgreSQL server stems a fixed probe of words, and a server
  that stems them differently (as PostgreSQL 19 does for some English words) gets
  `LINEAGE_MISMATCH` for that generation until it is rebuilt there. `recall doctor` reports the
  same check. Generations built before this record nothing and serve as before.
* RE-call's predicate table lists more set-valued predicates: `citizenship`, `nationality`,
  `educated_at`, `author`, `genre`, `founder`, `notable_work`, `award`, `hobby`, `sibling`,
  `friend`, `allergy` (with their plurals and close spellings), and 18 Wikidata property ids whose
  values one subject commonly holds at once, lower-cased (`p27` country of citizenship, `p50`
  author, `p106` occupation, `p40` child and others; the list is in
  `DEFAULT_PREDICATE_CARDINALITY`). A second value of one of these now stands beside the first
  instead of being refused or contested, and `recall_remember(settle=true)` never settles it.
  Because current facts are projected when read, two such values already in a ledger stop being
  reported as contested; a supersession already recorded stays as recorded.
* The assistant memo surface (`RECALL_ASSISTANT_MEMOS`) is served on PostgreSQL as well as Lite.
  PostgreSQL indexes nothing at write time, so `recall_remember` writes the memo and answers
  `index_state: "pending"`; the next corpus build indexes it, and `settle=true` reads what the
  served generation holds, so a second value of the same key inside one build interval is not
  settled. `recall_forget_memo` and `recall_withdraw` by memo id erase the memo by its file under
  `RECALL_INDEX_ROOT` and delete the file so the next build leaves it out. `RECALL_INDEX_ROOT` must
  be the folder the manifest is built from, and `RECALL_STATED_FACT_SOURCES` must name the memo
  folder.
* The `code` chunker (version 4) records `text_spans` on every chunk: where each run of the file
  the chunk holds starts and ends, and where it sits in the chunk text. The compiled graph reads
  them, so a code tenant built by a generation build, MCP ingest on the generation route included,
  now compiles; code indexed by `recall index`, or by MCP ingest on the legacy route, still records
  no offsets and is skipped. The chunk text is unchanged, but the version is part of the pipeline
  fingerprint, so the next build of a code tenant re-chunks every source and embeds whatever the
  embedding cache does not already hold. Every code chunk id changes with the fingerprint, and a
  calibration cannot be carried forward across a pipeline change, so the rebuilt generation must
  be calibrated afresh before it is promoted.

### Fixed

* The MCP handshake reports the installed RE-call version in `serverInfo.version`.
* A generation build that reuses an unchanged source derives its `tsvector` on the server running
  the build instead of copying the earlier generation's. A copy carried an old server's stemming
  through every rebuild after a PostgreSQL major upgrade, while the generation recorded the new
  server's stemmer, so the stemmer check passed on stale lexemes.
* A finished generation build refreshes the planner statistics of the four graph tables it wrote
  (`recall_graph_entities_v1`, `_mentions_v1`, `_relations_v1`, `_relation_evidence_v1`), as it
  already did for `recall_chunks_v1`. Without them the planner estimated one entity for a new
  generation, and the dashboard's corpus graph could run past its statement timeout and answer
  503.
* `recall wizard` with `data_root` warns before writing the stack when RE-call runs from a source,
  folder or editable install. The generated Dockerfile installs the last released version from
  PyPI, which may be older than the running code and the database it has migrated.
* The compiled graph skips a source none of whose chunks carries usable character offsets
  (every indexing path, a Lite write, `recall index` and a PostgreSQL generation build, records
  `text_start` and `text_end` for Markdown only, and a code file has offsets only as the
  `text_spans` a generation build's `code` chunker records from version 4), and
  the build summary and `recall graph compile --dry-run` now say how many were skipped and
  why. They were skipped without a word, so a code tenant's dry run read `0 source(s) to
  compile`.

### Security

* A provider key no longer follows an HTTP redirect. urllib's default opener resent a POST that
  answered 301, 302 or 303 as a GET to the host the `Location` named, with the
  `Authorization: Bearer` header. The OpenRouter and OpenAI-compatible answer client now refuses
  redirects, and the setup wizard's model catalogue and the restore smoke check keep the key on the
  first hop only.
* With a source policy configured, the compiled graph sends a source to its hosted model only when
  the source's rule lists the new `compile` purpose, the operator context passes the rule's
  principal, clearance and egress checks, and every stored chunk carries the current policy
  digest. The build ignored the policy before, so a source the current policy refuses could
  still be sent. The artifact is now bound to the policy digest and that context, and withheld
  sources are counted in the build summary and the dry run.
* A multimodal media path whose single URL decode differs from its fully decoded form is refused.
  Containment was judged on the fully decoded path while an S3 client decodes once, so
  `me%2564ia/a.png` passed as `media/a.png` and was fetched from outside the media root. A key
  whose literal name holds `%` followed by two hex digits can no longer be referenced; ordinary
  encodings such as `%20` stay accepted.

## [0.16.1] (2026-11-23)

### Upgrade notes

* A previous RE-call binary can refuse a retry that uses a new Lite erasure receipt until the
  receipt expires. Use the same version when retrying the operation. (#1480)
* New wizard images use the host's FastEmbed, ONNX Runtime, and tokenizers versions when those
  packages are installed. Existing image recipes keep their runtime when a tenant is added.
  Desktop startup and pinned restart report known lineage mismatches in the default docs session.
  (#1478, #1481)

### Fixed

* Bind Codex SessionEnd cleanup to the hook deadline. Setup writes project credentials only
  when Git confirms that the project configuration is ignored. Uninstall removes registrations
  it still owns and reports any it could not remove. (#1477, #1479)
* Preserve the wizard's tenant, trust mode, and embedding profile when the desktop app restarts
  a local MCP server. Lite refresh refuses an explicit tenant if it cannot verify the match.
  (#1477)
* Make keyed Lite assistant erasure safe to retry, including concurrent requests. Retries
  preserve the original operation scope. (#1479)
* Fix recovery and configuration handling in the Hermes provider and OpenCode plugin,
  including Hermes write approval and pending memo removal. (#1472, #1474, #1475, #1477, #1479)

* Keep Hermes writers and removal journals bound to their original profiles, keep OpenCode store
  selection stable across memo aliases, and preserve the result of a completed installation if
  staging cleanup fails. (#1480)
* Correct desktop calibration and gateway cleanup, generated Compose recipe publication,
  wizard environment handling, and Lite dashboard reads. Expand the Windows installer build
  triggers and exercise the repaired setup and desktop paths in CI. (#1478, #1481)

### Added

* Bring the Hermes provider and OpenCode plugin into the main repository. A separate skills-only
  setup plugin is available for the Claude Code directory. (#1468, #1471, #1473)

### Changed

* The auditor brief hook scopes a launch whose prompt has text by the files that prompt names only.
  It no longer adds the files changed on the session's own branch, which often are not the code
  under audit. A prompt that names no file in the repository gets no brief, and the hook log says
  why. An empty prompt (CCA's own reader, the Codex bridge) is still scoped by the changed files.

## [0.16.0] (2026-11-20)

RE-call 0.16.0 turns the atomic rescue on at first install, for Lite and the PostgreSQL wizard, and
makes `recall setup --lite` and `recall wizard` wire Codex and give Claude Code its hooks and skills,
as plain `recall setup` already did. Codex's `SessionEnd` hook now fits within the 3 s Codex allows
it. Most of the remaining changes are fixes for settings and flags that were accepted and then never
applied: setup answers, CLI flags, desktop controls and the paid-call ceilings either reach what they
name now or are refused, naming the flag. It also carries the fixes of the pre-release audits of
Lite, the atomic rescue, setup and the desktop app. Several flags that used to be ignored now
refuse, so read the upgrade notes before upgrading a script or a serving host.

### Upgrade notes

* **RE-call now needs Python 3.11.5 or newer** (it accepted any 3.11 before). Every `soupsieve`
  release that fixes CVE-2026-126190, CVE-2026-126191 and CVE-2026-126193 requires 3.11.5, so the
  lock kept the vulnerable 2.10 for Python 3.11.0 to 3.11.4. Upgrade the interpreter of an install
  on one of those versions before upgrading RE-call.
* **The lock moves `onnxruntime` from 1.31.0 to 1.31.1.** Every FastEmbed profile records the
  installed `onnxruntime` version, so an install from the lock (`uv sync --frozen`, the Windows
  installer) turns each generation that recorded a FastEmbed profile into `LINEAGE_MISMATCH` until
  it is rebuilt. Pin `onnxruntime==1.31.0` or rebuild before switching traffic. Hosted (Voyage,
  OpenAI) and sentence-transformers profiles are unaffected.
* **Answer calls are capped at 30 per minute per process again, by default.** A process that makes
  more answer or proof calls than that (a benchmark or batch run, say) now gets abstentions naming
  `AnswerRateLimited`. Raise `RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN`, or set it to `off`.
  The ceiling is a sliding window: no 60 second span admits more than the number set (rounded
  down; under 1 per minute, one call per 60/N seconds), with no burst on top.
* **Reasoning expansion calls are capped at 30 per minute per process, by default.** A process
  that makes more paid expansion calls than that keeps the initial retrieval for the rest and
  names `ExpansionRateLimited` as the provider failure. Raise
  `RECALL_REASONING_EXPANSION_MAX_CALLS_PER_MIN`, or set it to `off`. The server `recall setup`
  registers does not read `.env`, so for that server set it in the registration's environment or
  in the environment the client starts it from. Benchmark runs of `benchmarks/enterprise_rag.py`'s
  `cheap` and `closed_loop` arms are bounded too: rows past the ceiling record the fallback reason
  `ExpansionRateLimited`, so set it to `off` for a measured run.
* **Flags that were accepted and then ignored now refuse, so a script passing one exits non-zero.**
  `recall generation build --chunker code --overlap N`; `recall provenance apply --source-root`
  without `--sqlite-path`; the global `--table` other than `chunks` or `--tenant` other than
  `default` on `recall calibrate` and `recall lint --semantic`; `--version-id` on `recall manifest
  verify` and `--manifest-version-id` on `recall generation build` for a local manifest; `recall
  backup create --receipt-key` without `--receipt-bucket`; and on `recall lite refresh`, `--table`
  other than `chunks` and a `--tenant` that differs from the tenant the store records. `recall
  manifest verify` now compares `--sha256` and `--size` with a local manifest file, so a pin that
  does not describe the file fails where it used to print `verified`; the pins are the
  `file_sha256=` and `size=` values the command prints, not its `sha256=` digest. Also refused: on
  `recall setup` without `--lite`, the global `--embedder`, `--tenant` other than `default`,
  `--memory`, `--store` and `--no-register`; on `recall setup --lite`, `--tenant` or `--table` other
  than their defaults, and a typed `sqlite:///` DSN; the global `--table` other than `chunks` on
  `recall forget`, `withdraw`, `search`, `scopes`, `reasoning` and `records` under
  `RECALL_INDEX_MODE=generation`, and on `recall generation`, `recall graph` and
  `recall calibration` on PostgreSQL. Each is listed under Fixed.
* **`recall setup --lite` and `recall wizard` now write client configuration they did not write
  before:** Claude Code hooks and skills (unless the RE-call plugin, installed for this project and
  enabled, already supplies them) and, when Codex is detected, the project's `.codex/config.toml`
  (each server's environment, the DSN and a hosted profile's key included), Codex's hooks file and
  `recall-hook.json`, and skills under `~/.agents/skills`. Both clients' `recall-hook.json` also
  hold the server's settings, a hosted key included, in `server_env`. Inside a git work tree
  `.codex/config.toml*` is added to the project's `.gitignore`, and the file is not written at all
  when git tracks it or cannot say whether it does (git missing, or the repository refused). It is
  written owner-only (0600) on Linux and macOS and is refused when `.codex` or the file leads
  outside the project through a link. The first rewrite of an existing file keeps its earlier
  content in `.codex/config.toml.recall-backup`. `recall setup --lite --no-register` writes none of
  them, and `recall uninstall` removes none of them; delete them by hand.
* **A Codex install keeps its old 15 s `SessionEnd` timeout until `recall setup` runs again**
  (#1454). Codex clamps it to 3 s either way and logs a clamping warning when it loads the hooks;
  upgrading the package alone does not rewrite `~/.codex/hooks.json`.
* **The Codex server `recall setup` registers now runs `RECALL_TRUST_MODE=development`**, the trust
  mode of its Claude Code registration, from the `server_env` block of `recall-hook.json`, which
  the Codex launcher applies over the shell's value. Answers from the uncalibrated corpus setup
  builds are therefore served `degraded` there instead of refused.
* **The desktop app's `RuntimeManager.apply_update` and `RuntimeProfile.pinned_version` are gone**,
  replaced by `DockerRuntime.restart_with_pinned_images()`; code that constructs a profile with
  `pinned_version=` now fails with `TypeError`. A `runtime.json` that names it still loads.

### Added

- **`recall setup --lite` and `recall wizard` now wire Codex, and give Claude Code its hooks and
  skills.** Codex gets the same MCP servers in the project's `.codex/config.toml` (loaded for a
  trusted project), RE-call's hooks and the five skills. Claude Code gets the hooks and skills
  beside the servers it already got. When the RE-call plugin is installed for this project,
  enabled, and its `recall-hooks` command is on PATH, only the hook config its hooks read is
  written. Both hook configs carry the server's own settings as `server_env`: the Codex launcher
  starts its server with them, and the session-end index embeds with them. On Lite, write-time
  search stays off, prompt-time search reads the `--memory` folder, and the session-start note
  counts the store's chunks. A hook config that serves another project, a hosted one, or one that
  cannot be read is left alone and reported; a local one that names no project is bound to this
  one. A prompt-time or write-time switch turned off in this project's hook config stays off on a
  rerun. A later run keeps the Codex servers an earlier run registered in `.codex/config.toml`, as
  Claude Code's local scope does, and removes and reports anything else between RE-call's markers;
  the Codex plugin counts as installed only once `CODEX_HOME/config.toml` enables it. A skill of the same name that RE-call did not install is left
  alone and reported; RE-call's own copies now carry an `.installed-by-recall` marker, which
  `recall setup` writes too. The wizard counts an install whose Claude Code registration was
  refused as complete when Codex got the servers, and its report names the client that was
  skipped.
- The atomic rescue is on at first install. `recall setup --lite` and the PostgreSQL wizard register
  it `active`, with its artifacts beside the Lite store or under `<project_root>/.recall/atomic`,
  and build the first artifact before they finish, which on Lite takes most of the install (the
  first build embeds about ten views per 120 word chunk). Without the `atomic` dependencies it stays
  off with a note; beside the desktop app's Docker services the wizard registers it with
  `RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip` (see below). The code default of
  `RECALL_ATOMIC_RESCUE_MODE` is still `off`, so an existing deployment changes only when it sets it.
  On a Lite store with the rescue active, every write that keeps a calibration in force builds the
  artifact the trust gate serves, and a search can move one parent chunk to dense rank six before
  fusion as on PostgreSQL. Fusion can move it into the final top five. A search the rescue applies
  to refuses while its artifact is missing, as between a
  write and its build or after `recall forget` until the next refresh. A Lite
  `recall_calibration_run` whose artifact build fails still reports the fit it stored, with an
  `atomic` field naming the failure's type. See
  [docs/LITE.md](docs/LITE.md#atomic-rescue) and [docs/GENERATIONS.md](docs/GENERATIONS.md#atomic-rescue).
- On PostgreSQL under an active rescue, `recall generation promote` and `rollback` and a certified
  MCP upload build the generation's artifact first and refuse when they cannot, and every calibration
  publish rebuilds it, reporting a failed rebuild with the command that retries it. New
  `recall generation rescue [generation]` builds one by hand, whatever the mode. A forget erases the
  forgotten text's views and every artifact naming it; gc removes the artifacts of what it collects.
  A forget also removes an artifact whose `views.json` cannot be read, which can never serve. Each
  build records its root in the audit trail, so a forget run where
  RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is not set still erases under it, and names a recorded root
  it cannot reach. A build overtaken by a newer calibration's publish refuses rather than
  replacing that calibration's artifact with its own. A forget also removes a stage that an abandoned
  build left behind when it names a forgotten source; a running build's stage is left alone and
  reported as incomplete cleanup.
- The rescue applies only to a search with no folder, source or other scope and no source policy;
  a certified Lite store or generation of five or fewer chunks serves ordinary trusted results
  without an artifact. `recall setup --lite` refuses a relative `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT`
  before it writes anything, and the wizard refuses one too. Each Lite store keeps its
  artifacts in a `store-<digest>` folder of its own under the root, so several stores can share
  one root and its `micro-views.sqlite`. A rescue build embeds a batch's views in one call when the
  embedder has no group method (fastembed among them), instead of one call per chunk.
- On PostgreSQL, a rescue build that loses a race to another build of the same generation keeps
  the winner's artifact; `recall generation rollback` refuses (`not rolled back: ...`) when a
  promote moved its target while the target's artifact was built; a forget that lands while a
  build assembles or writes makes the build erase the views it stored and refuse; and an active
  rescue with no `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT` refuses the promotion.
- New `RECALL_ATOMIC_RESCUE_WHEN_MISSING`, `refuse` (the default) or `skip`. Under `skip` an active
  rescue whose artifact is missing, built for another calibration, or damaged answers as with the
  rescue off and says why in the new `atomic_rescue_skipped` field of `recall_search` and
  `recall_evidence`; configuration errors still refuse. A PostgreSQL MCP server with `active` and
  `skip` then builds the missing artifact in the background: it checks at most every 30 s after a
  search, one process builds at a time under a lock file, a failed build is retried after 60 s
  doubling to 600 s for every server of the tenant, and afterwards it removes the artifacts of older
  retired, failed and collected generations. The wizard registers `skip` on the host servers
  beside the desktop app's Docker services, whose uploads and recalibrations run in containers that
  cannot reach the artifact root; only the memory tenant stays off there, and every other install
  keeps `refuse`. A PostgreSQL build now writes `<root>/<generation_id>.<calibration_id>/`, and
  artifacts under the earlier `<root>/<generation_id>/` key keep serving without a rebuild.
- New `RECALL_ATOMIC_RESCUE_MODE_BY_TENANT=tenant:mode,...` sets the rescue mode of the tenants it
  names on a server that serves several; every other tenant keeps `RECALL_ATOMIC_RESCUE_MODE`. The
  server, `recall search` and the rescue builders resolve it the same way. A malformed or repeated
  entry, or an `active` entry without `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT`, refuses at startup, and
  a tenant the server does not serve is named in a startup warning. `recall setup --lite` and the
  wizard ignore it in the shell, since they do not register it.
- The `fastembed` and `desktop` extras install `numpy` and `threadpoolctl`, which the rescue needs.
- `recall_remember`'s `supersedes` accepts another assistant's memo of the same index root by the
  id search names it by (`agent-b/note-0001`), so agents with memo folders of their own can retire
  each other's memos. Its folder's ledger decides authorship; `recall_forget_memo` is unchanged.
- Lite keeps the semantic graph in its store file, built from what memos state (links,
  `supersedes`, `depends_on`, `recall_graph` front matter, headings) with no model. A refresh builds
  it, every corpus write clears it in the same transaction, and `recall graph status` and
  `recall graph rebuild` now work on a lite store. The dashboard draws the store's corpus graph and
  opens each file's page from it. Search does not read the graph.
- `recall graph status` reports the graph build marker and its recorded counts. On PostgreSQL,
  source removal can invalidate graph members while retaining this marker until a rebuild.
- An authenticated HTTP MCP server writes one line per authorization decision on the
  `recall.mcp.access` logger: the outcome (`allowed` at INFO, `denied` at WARNING), the principal,
  tenant, scope and tool, and the caller's session and client. The session is the `threadId` a tool
  call carries in `_meta`, else the `X-Recall-Session` header; the client is the `X-Recall-Client`
  header. Both are claims by whoever holds the token: they attribute a call and never authorize
  one, and a value outside `[A-Za-z0-9._:@-]` or longer than 128 characters is logged as
  `invalid`. A call the rate limiter refuses after authorization is logged `allowed`, and stdio
  writes nothing. See [docs/AUTH.md](docs/AUTH.md).

### Changed

- `recall setup` no longer writes settings that nothing reads, and no longer offers a calibration
  that search never uses. It still asks "Is data security necessary for this installation?" and
  still hides the cloud choices for that run, but it no longer saves `RECALL_SECURITY_REQUIRED`,
  which nothing read afterwards, and its closing summary says the answer applied to that run only
  (#1396). It no longer writes `RECALL_SPARSE=fts`, the built-in behaviour, which nothing read
  (#1398). It no longer asks to "calibrate the threshold now": the `calibration.json` it fitted
  was never loaded by search, which serves only a calibration published against a generation, so
  setup now points at `recall wizard` instead (#1395). `recall calibrate` still writes that file
  as a measurement. A rerun of setup drops `RECALL_SECURITY_REQUIRED`, `RECALL_SPARSE` and
  `RECALL_CALIBRATION` from the managed block in `.env`; a calibration file kept at a custom path
  needs `RECALL_CALIBRATION` set again by hand, outside that block.
- `recall.setup.HardwareProbe` no longer has `cuda_available`, `recall.wizard.probe.SystemProbe`
  no longer has `cuda_vram_bytes`, and the wizard preflight no longer probes VRAM: their only
  readers were the SPLADE choices, whose removal is under Fixed. `run_setup_wizard` no longer
  takes `tenant`, which the CLI already refused and the function applied to only part of the
  install. Setup's bge reranker choice now says it costs about 6.3 times the ms marco reranker
  per search, measured no better.
- A server `recall setup` registers with a local reranker (Claude Code or Codex) now runs one
  search at a time: setup also writes `RECALL_SEARCH_CONCURRENCY=1` there. The reranker runs
  on the legacy profile, which has no latency budget and admitted four searches at once, each a
  cross-encoder predict on every core, in every server a client opens. Re-run `recall setup` to
  update an existing registration; set the variable in the registration to choose otherwise.
- When the shell `recall setup` runs in exports `RECALL_RETRIEVAL_PROFILE` and a reranker is chosen,
  setup now runs the server's own startup check and says what that profile will do to the
  server it registers. A profile the server would refuse with that reranker (`fast`; `quality`
  without its pinned artifact; `code` without coreb-code consent; an unknown name) gets a
  warning, since a client shows a refused server only as one with no tools. A `quality` or
  `hosted-quality` server that starts gets a note that it runs one search at a time under its
  latency budget. Setup sees only its own shell; the client's environment is what decides.
- The desktop's `update_enabled` in `runtime.json` is read as a boolean: the string `"false"`
  (or `0`, `no`, `off`) now turns the release checks off, where `bool("false")` left them on, and
  any other value that is not a boolean turns them off too; the rest of the profile is kept.
- Two documented settings that nothing applied are no longer offered (#1406, #1409).
  `RECALL_REASONING_MODEL` is gone from `.env.example` and the environment reference; with
  `RECALL_REASONING_EXPANSION` on and no `RECALL_REASONING_EXPANSION_MODEL`, a config that still
  sets it now refuses with a message saying it is no longer read, rather than only saying a model
  is missing. It is not used as a fallback, because older setup files wrote it for another
  reasoning arm. `RECALL_MULTIMODAL_MAX_MEDIA_BYTES`, `RECALL_MULTIMODAL_MAX_RESPONSE_BYTES` and
  `RECALL_MULTIMODAL_MAX_ITEMS` are no longer read or validated, so an out of range value no longer
  refuses startup; the 30 MiB module bounds still apply, and `MultimodalTenantConfig` loses its
  three `max_*` fields.
- With the supersession arbiter on (`RECALL_SUPERSESSION_ARBITER=1`), `recall rewrite` and the
  dashboard review page find their candidate memo pairs 9 to 24 times faster, with identical
  results: on synthetic corpora of 500, 1,000 and 2,000 memos, 7 s, 31 s and 133 s became 0.8 s,
  2.3 s and 5.5 s. The search still grows roughly with the square of the corpus.
- The dashboard is restyled to match the project homepage, with the RE-call logo and locally served
  Geist fonts. The 3D graph has readable labels, keyboard and pointer camera controls, and hollow
  rings for superseded memos. It leaves modified browser shortcuts and page scrolling over an
  empty graph to the browser, keeps the magnification across a resize and the point under a
  pinch, and its accessible instructions name the touch gestures and the search shortcut. On a
  Lite store, a graph requested after a forget no longer shows the forgotten source, where a cached
  response could show it for up to five minutes.
- The Claude plugin has a directory listing icon, documentation and support links in its
  manifest, and a Privacy section in `plugin/README.md` naming everything it can send and where.
- The README is a short landing page; its detail moved to
  [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) and [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).
  The GitHub Pages site is retired, and the package's homepage and documentation links, the MCP
  Registry entry and the plugin manifests point at the repository instead.
- [docs/CODEX_RECALL_INTEGRATION.md](docs/CODEX_RECALL_INTEGRATION.md) says what to do when a
  manually configured server's tools are missing because Codex timed out its startup
  (`startup_timeout_sec`, and `mcp_optional_startup_grace_ms`).
- A scoped dense search on a Lite store is faster. It filtered every chunk in Python on every
  query, and with a source policy configured every search is scoped. The filter's result is now
  kept, for up to 16 scopes, until the next write, and its prefix patterns are built once. Measured
  at 13,304 chunks, the policy filter on the first search after a write went from about 140 ms to
  about 30 ms, and later searches with a kept scope skip it.

### Fixed

- On a PostgreSQL store, Codex's `SessionEnd` hook now fits within the 3 s Codex allows it
  (#1454). Codex clamps a `SessionEnd` timeout to at most 3 s whatever the hook config asks for, so
  the 15 s RE-call wrote was never in force, and the hook re-indexed the memo folder in process: up
  to 10.0 s for an unchanged folder of 1,000 memos, 37.8 s for a first index. The hook now closes
  this session's MCP transports, stops the write-time relay, and starts a detached
  `python -m recall_hooks index-memory`. That process compares a stat walk of the memo folder (the
  hook config's `memory_root` when it is set, else `memory/`) with the walk recorded after the last
  successful index, indexes only when they differ or the tenant has lost its rows, and refreshes the
  cached count; one indexes at a time, at most one more waits, and each stops after 30 minutes.
  Claude Code's `SessionEnd` and `PreCompact` start the same detached index. On Windows, MCP
  cleanup reads the process table through the Win32 API instead of PowerShell (1.2 to 2.4 s
  before, 0.06 to 0.27 s now, measured 2026-11-20). The generated Codex `SessionEnd` timeout is
  3 s. Measured at 1,000 unchanged memos with no MCP transport to close, the hook took 0.48 to
  0.51 s; each transport it closes adds one `taskkill` of at most 1.5 s, and the relay stop is
  bounded per step, not in total. In hosted mode the upload still runs inside the hook. The walks
  are kept in `recall-memory-index.json` beside the hook config.
- The session-end memo index on a local PostgreSQL install read `<project>/memory` even when the
  hook config named another `memory_root`, the folder prompt-time search and the hosted sync
  already read, so memos kept there were never indexed. It now indexes `memory_root` when it is set
  (an absolute path; a relative one indexes nothing and only refreshes the count), and embeds with
  the settings in the hook config's `server_env`, so a corpus built under an embedding profile is
  not indexed with another model.
- A rerun of `recall setup`, or of any installer that writes the hook config, dropped the `k`,
  `min_chars` and `store` settings of its `prompt_time` block. They are now kept, and only
  `enabled` is rewritten.
- Plain `recall setup` scaffolded `memory/` but wrote no `memory_root` into the hook config, so
  prompt-time search read the client's own project memory folder instead (#1426). When the
  scaffold is accepted, setup now writes that folder for Claude Code and Codex.
- The write-time hook ("Search memory on every write") searched only the active generation, but
  plain `recall setup` indexes memos into the legacy table, so on a setup-only install it never
  found anything (#1425). With no active generation for the tenant, the hook now searches the
  legacy table its config names, under that table's tenant isolation; a missing table counts as
  no hits. Installs with an active generation are unchanged and still pay one round trip.
- The Codex MCP server that `recall setup` wires ran under the strict trust default and refused
  the uncalibrated corpus setup had just built, which the Claude Code server serves under
  `development` (#1427). Both registrations now take the same trust mode. Re-run `recall setup`
  to update an existing Codex install.
- Three integrity and receipt flags were accepted and then checked against nothing (#1436, #1437,
  #1439). `recall manifest verify` read `--sha256` and `--size` only for an `s3://` manifest, so a
  local manifest printed `verified` whatever pins it was given; it now compares both with the file,
  as `recall generation build` already did. `--version-id` there, and `--manifest-version-id` on
  `recall generation build`, are refused for a local manifest, which has no object version.
  `recall backup create --receipt-key` without `--receipt-bucket` took the snapshot and wrote no
  receipt; it is now refused before the snapshot starts. `recall manifest create` and `verify`
  printed only the manifest's canonical digest as `sha256=`, which is not the file's SHA-256 the
  local pin compares, so pinning the printed value was always refused with a message saying the
  manifest had changed. They now also print `file_sha256=` and `size=`, the values to pin, and the
  refusal says which value the pin is.
- The write-time hook asked whether the tenant had an active generation before the tenant setting
  that row-level security reads existed on its connection, so under a serving role that is
  neither superuser nor `BYPASSRLS` it always saw none and searched the legacy table, rows the
  generation route never serves. The tenant now rides on the hook's connection options, for the
  relay and the cold path alike, at no extra round trip.
- `recall setup` offered the OpenAI-compatible cloud embedder when only `OPENAI_API_KEY` was
  entered, and that embedder then refused to start for want of `OPENROUTER_API_KEY` (#1397). The
  `openai` and `openai:<model>` spellings now use `OPENAI_API_KEY` against `api.openai.com` when it
  is the only one of the two keys set; with `OPENROUTER_API_KEY` set, in the explicit
  environment or the process's own, they go to OpenRouter, as before, so setup's indexing and the
  server it registers pick the same endpoint. Bare `openai` there means OpenAI's `text-embedding-3-small`.
- `recall setup` saved its reranking and reasoning-arm answers, and the API keys a cloud embedder
  needs, only to `./.env`, which the MCP server it registers never reads (#1393, #1394). The
  server therefore never reranked, never had the reasoning arm, and started a Voyage or
  OpenAI-compatible embedder without its key unless the shell happened to export it. Setup now
  also writes those values into the server's registration in the Claude Code configuration and,
  when it wires Codex, into a `server_env` block of Codex's `recall-hook.json`, which the Codex
  launcher applies. The keys you enter are therefore stored in those files too, beside the DSN.
  The "bge reranker" choice now writes its pinned revision, without which the server refuses it.
  Re-run `recall setup` to update an existing registration. A declined reasoning arm is written
  there as `RECALL_REASONING_EXPANSION=0`, so a value the client inherits from its shell cannot
  turn it on.
- `RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN`, documented as the only bound on paid answer calls,
  was read by nothing from 0.13.0 on, so answer and proof calls had no ceiling at all (#1405). It is
  enforced again: one budget per process, shared by every answer and proof provider and by both
  backends, debited before the request is sent. `off` removes it; `0`, a negative or a non-number
  is refused naming the variable. A refused call reports no tokens and no cost, rather than the
  previous call's. Its refusal names the ceiling as set (0.5, not the 1 it
  rounds to), and a proof provider reports a bad value under this variable's name rather than a
  `RECALL_REASONING_PROOF_` one that does not exist.
- Paid reasoning expansion calls had no per minute ceiling, and since the registration change
  above they run in the server `recall setup` registers. `RECALL_REASONING_EXPANSION_MAX_CALLS_PER_MIN`
  (default 30, `off` to remove it) now bounds them the same way, with its own budget: no 60
  second span admits more, a refused call is not sent and reports no usage, and `0`, a
  negative or a non-number is refused naming the variable. `.env.example` no longer calls the
  answer ceiling the only bound on spend.
- Under `RECALL_INDEX_MODE=generation` the global `--table` flag was silently dropped: every
  generation is kept in `recall_chunks_v1`, so `recall --table scratch forget --yes` erased from
  the real store, and `withdraw`, `search`, `scopes`, `reasoning` and `records` acted on it too.
  Those six commands now refuse a table other than `chunks` on the generation route before
  opening anything, as the MCP server already refused `RECALL_TABLE`. The legacy route honours
  `--table` as before.
- On PostgreSQL, `recall generation`, `recall graph` and `recall calibration` never read `--table`
  on either route, so `recall --table scratch generation rollback` (or `gc`, `graph rebuild`,
  `calibration import`) changed the tenant's real generations and calibrations (#1421). They now
  refuse a table other than `chunks` before opening anything; use another `--tenant` to keep an
  experiment apart. A Lite store already refused another table.
- Three flags that were accepted and then ignored are now refused, naming the flag, before
  anything is read or built: `recall generation build --overlap` with `--chunker code`, which
  splits on `--max-chars` alone (#1438; the default overlap is not refused, so a code build without
  `--overlap` runs as before); `recall provenance apply --source-root` without `--sqlite-path`, the
  only path that reads it (#1440); and the global `--table` other than `chunks` or `--tenant` other
  than `default` on `recall calibrate` and `recall lint --semantic`, which embed into a throwaway
  table of their own (#1441).
- `recall setup` refuses the flags it accepted and then ignored, naming each one, instead of
  running without them. Without `--lite` it refuses the global `--embedder` (the interview chooses
  the embedder), `--tenant` other than `default`, and the Lite-only `--memory`, `--store` and
  `--no-register`. A tenant was only half applied: the scaffolded memory and the Codex wiring used
  it, while the seed, the Claude Code server and its hooks used `default`, so the registered server
  could not see that memory. `recall setup --lite` refuses `--tenant` and `--table` other than their
  defaults, since a Lite store has one tenant and one table, and a typed `sqlite:///` DSN in
  `--serving-dsn` (`--dsn`), since it builds the store `--store` names; use `--store` for another
  file. A PostgreSQL DSN it does not use is still accepted.
  `--embedder` with `--lite` and `--table` without it are applied as before.
- `recall lite refresh` never read the global `--table` or `--tenant` (#1428), so
  `recall --table scratch lite refresh` refreshed, and could prune, the real store, and `--tenant`
  changed nothing. It now refuses a table other than `chunks` before opening the store, with
  `--check` as well, as `recall setup --lite` does; use `--store` for another file.
- `recall lite refresh` opened every store under the `default` tenant, so a Lite store recording
  another tenant (which `recall --tenant team --dsn sqlite:///… index` creates) stopped with a
  tenant mismatch and could not be refreshed at all (#1448). It now opens the store under the
  tenant the file records and names it in its report (`tenant       team (recorded in the store)`,
  and a `tenant` field with `--json`), `--check` included. A typed `--tenant` must match the
  recorded tenant, `--tenant default` included; a mismatch is refused before the store is opened,
  naming both values.
- A memo whose `recall_graph` held a `NaN` or `Infinity` failed the whole Lite refresh with
  "malformed JSON" on SQLite before 3.42 (Debian 12 ships 3.40, Ubuntu 22.04 3.37), and the same
  memo failed indexing on PostgreSQL, whose `jsonb` refuses those values too. Such a value is now
  stored as a marker: the fact holding it is counted malformed, as before, and the memo's other
  facts are kept. A `recall_record` holding one is refused as not JSON.
- Run as root, as in a container without a `USER`, the dashboard decoded a Lite store's whole
  corpus again on every request, because SQLite changes the WAL file's owner each time it opens
  it and the cache read that as a write. Warm views are reused again.
- The graphical Windows installer registered its MCP server as `recall-install.exe -m
  recall_mcp.server`. A frozen executable cannot run `-m`, so the installer's argument parser
  refused it and the client listed a server that never started. The installer now registers
  `recall-install.exe --mcp-stdio`, which serves MCP over stdio, and its `--selftest` starts that
  server from a scratch client configuration and calls `recall_stats`.
- On PostgreSQL, `recall generation gc` retracted the facts of what it collected without the
  erasure lock that forget and withdraw hold, so a fact applied between its two reads could be
  retracted without its key's lock. It now holds that lock exclusively while it retracts; a lock
  timeout leaves the retraction to the next gc.
- On an authenticated server, a forget or withdraw that could not reach an atomic rescue root
  named its host path in the answer to the calling client. It now says how many roots, and the
  server log names them; a local (stdio) server and the CLI still name them.
- A forget whose atomic rescue view store could not be erased (a reader blocking its checkpoint)
  skipped removing the rescue artifacts that hold the same vectors, and on Lite every root after
  it. It now removes them and reports the view store's failure.
- A PostgreSQL forget took, and left, a lock file under the rescue root for every generation the
  tenant ever built. It now skips a generation with nothing there.
- A failed `recall generation build` whose embedding cache could not erase the failed source's
  entries reported the cache error instead of the failure that stopped the build.
- `recall calibration auto --json` printed the atomic rescue line after its JSON on stdout; it now
  goes to stderr.
- `recall generation rollback` on a tenant with no previous generation now refuses at once. Before,
  it rolled back with no check of its target, so a promote landing meanwhile could be undone.
- `recall generation promote` or `rollback` under an active rescue whose embedder could not be built
  exited with only the embedder's error; it now says the generation was not promoted and why.
- The project `.env` the wizard writes now lists every tenant's rescue mode, `off` included, so a
  `RECALL_ATOMIC_RESCUE_MODE` exported in the shell no longer reaches a tenant its server keeps off.
- A server of several tenants with `RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip` builds no missing
  artifact; it now says so at startup.
- Under `skip`, a damaged rescue artifact was read and hashed in full on every search; a failed
  verification is now remembered for a minute while its files are unchanged.
- The dashboard on a Lite store read every vector twice to draw a graph the store had not kept, and
  assembled View 1 and the import edges again on every request for an unchanged file.
- With the system's reduced motion setting on, the dashboard's graph was never laid out: every memo
  stayed on its starting sphere. It is now laid out at once, then shown still.
- The frozen Windows installer now says, when it finishes, that the servers it registered run from
  its folder, which must stay where it is.
- A Lite forget erased the atomic rescue only under the root its own process named, or the
  default beside the store, so `recall forget` from a shell without
  `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT` left the view vectors and artifacts under the root the MCP
  server built in, and reported a clean forget. A Lite build now records its root in the store,
  and forget erases under every recorded root and names any it cannot reach.
- Editing a Lite memo left its old text's vectors in the embedding cache and the rescue's
  `micro-views.sqlite`, where a later forget of the memo could no longer find them. A write that
  replaces a memo's text now erases the replaced text's vectors from both.
- `recall_forget_memo` answered `deleted: 1` and dropped the forget's message, so an embedding
  cache or atomic rescue erasure that did not complete went unreported. Its answer now carries
  `warning` with that message.
- A Lite store with the atomic rescue on whose calibration had not certified made the MCP server
  start a full refresh every `RECALL_LITE_REFRESH_INTERVAL`, which a search waited on, for an
  artifact that cannot be built without a certified calibration. It now asks for that refresh
  only when the memory changed since the last one.
- A wizard re-run with `--data-root` from the project directory took the
  `RECALL_ATOMIC_RESCUE_WHEN_MISSING=refuse` an earlier run wrote to the project `.env` for a
  shell choice, and registered the host servers with refuse where the desktop stack needs skip.
- The PostgreSQL rescue builder accepted a relative `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT`, which
  the search gate refuses, and would have built under the server's working directory.
- Beside the assistant surface, `recall_withdraw` told the assistant to pass the `source` field of
  search hits, which the compact search does not show; it now says to name a memo by its memo_id
  or file.
- A standalone SQLite fact ledger (`recall provenance --sqlite-path`) reloaded its events in the
  order of their time text, so an event written with a UTC offset other than zero could be
  listed before an earlier one. It now orders them by time. Current facts were not affected.
- On PostgreSQL, a `RECALL_STATED_FACT_SOURCES` absolute path that runs through a symlink is
  matched on the path it resolves to, so memos stored under the link's own path stated no facts
  and nothing said why. That prefix now logs a warning naming both paths. What it admits is
  unchanged.
- A Lite forget could report success on a file made before 0.15.0 while the file still held, in
  its free pages, text that earlier deletes had freed, such as an edited memo's old chunks: 0.15.0
  turned `secure_delete` on for every connection, which zeroes later frees but not those. The first
  forget or withdraw on a file made before this release now runs VACUUM once, which needs about the
  file's size again in free disk, and records a `free_pages_zeroed` marker; new files carry the
  marker and skip it. If that VACUUM cannot run, the forget still succeeds and says so, and the
  next erasure tries the VACUUM again.
- A Lite store whose calibration never certified ran a full calibration fit inline on every write
  that changed it, and kept every fit as a row. It is now refitted only once it has grown or shrunk
  by a quarter of the chunks its last fit measured. Where a write already refitted a certified
  store in the background (`recall_index` and the server's memo folder refresh), an uncertified
  store's refit now runs there too; the assistant's `remember` and `delete` still refit inline, and
  only when the store has changed that much. Until then the calibration reports `stale` rather than
  `uncertified`, and strict search refuses as before. `recall_calibration_run` still fits on demand,
  and `recall_calibration_status` and `recall doctor` name it rather than indexing during that wait.
  A fit from before this release, which recorded no chunk count, is refitted at its next change.
- A correction through `recall_remember` wrote its target as a bare file name, which matched every
  memo folder's memo of that id under the index root: with two agent folders numbering from
  `note-0001`, the corrected memo and the other folder's memo both read `ambiguous_supersession`.
  It now writes the target's path under the index root. Memos written before keep the bare form.
- `recall forget` and `recall withdraw`, on Lite and PostgreSQL and through the MCP `recall_forget`
  and `recall_withdraw` tools, left the forgotten text's vectors in the content-addressed embedding
  cache, which is on by default, until least recently used eviction. They now erase them under every
  embedder identity, with SQLite `secure_delete` and a truncating checkpoint, and report a cache
  that could not be erased, including one whose closing checkpoint another reader blocked. Entries
  written by 0.15.0 and earlier record no digest of their text and are not found until a cache hit on
  the same text records one; while any remain a forget warns, and deleting the cache file once
  clears them.
- `recall forget` and `recall withdraw` on a Lite store with the atomic rescue left the
  forgotten memo's view vectors in `micro-views.sqlite` and in the rescue artifacts under
  `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT`, which also name its source. They now erase its views with
  SQLite `secure_delete` and a truncating checkpoint, remove every artifact built before it, and
  report an erasure that failed.
- On PostgreSQL, a forget that waited on a generation build of the same source now also erases from
  the embedding cache the text that build committed meanwhile, and a build whose source write fails
  erases the vectors it had just cached.
- A forget of a memo that another assistant folder corrected (through `recall_forget_memo`,
  `recall forget`, the MCP `recall_forget` or a refresh that prunes the deleted file) left the
  memo's revision hash in the correcting folder's request journal. It now drops it and marks the
  correction `target_forgotten`, so a retry of that correction replays without reading the erased
  memo. A retry of a correction journalled by 0.15.0 replays instead of reading `request_mismatch`,
  and a correction whose target name would resolve ambiguously is refused as `ambiguous_target`.
- `recall_report_use` and `recall_report_stale` refused the names `recall_search` had just shown:
  the memo's file under the index root on a plain server, where the store keeps an absolute path
  (Lite and the legacy table) or a `file://` URI (a generation), and the `memo_id` on the assistant
  surface (`RECALL_ASSISTANT_MEMOS`). Both now accept those names, resolved within the served
  generation, and on a stdio server with no source policy a stale report reaches the review queue
  and the audit ledger under one name. Under a source policy a memo the caller may not read is
  refused exactly as a missing one, and a bare file name is still matched only among the memos the
  caller may read. A name and the sources it reads resolve against one served generation, so a
  promotion between the two cannot split a report, and a qualified name is matched among the rows
  the caller may read, so a row outside the source policy no longer makes it fail. A report whose
  write never started releases the call's idempotency reservation, so a retry runs; one whose
  append has an unknown outcome keeps it for reconciliation.
- On a Lite server with the assistant surface, `recall_withdraw` answered `sources_not_found` for
  a memo named by its id, the name search shows, and for a memo named by its file it erased the
  rows but kept the file, so the next refresh indexed the memo again. It now takes a memo of that
  folder by its id (with or without `.md`) or its file, and withdraws it as `recall_forget_memo`
  forgets one: the memo's journal entries, then its rows, then its file, then a refresh. Every
  other name is withdrawn as before. `recall_forget` does the same: it erased a memo's rows and
  kept its file, so the next refresh indexed the memo again (within one check while the atomic
  rescue is on), and by id it matched nothing. A memo of that folder is now forgotten with its
  file; every other name is forgotten as before, and keeps its file.
- `recall provenance current` now applies `RECALL_SOURCE_POLICY_FILE` as `recall_current_facts`
  does: a memo the caller may not read whole is not named, and a fact left with no readable memo
  is not listed.
- `RECALL_STATED_FACT_SOURCES` is in the settings schema, so `python -m recall_mcp.config_report`
  and the dashboard's Configuration page report it.
- A Lite calibration fit sampled its generated questions in chunk id order, which hashes each
  file's path, so the same memos in another folder fitted another threshold (0.628 to 0.660 over
  seven copies of one corpus, measured 2026-11-11). The questions are now drawn from the chunk
  texts sorted by content. Fits already stored are unchanged; only new fits differ.
- `recall_related`'s `source` and `ordinal` windows on PostgreSQL ranked and truncated rows
  differently from the resolver: the `source` window returned the lowest ordinals rather than the
  nearest to the seed, the `ordinal` window admitted a string `"1"`, skipped a negative ordinal and
  failed on one past 2**31, and rows a source policy denied used up the window. The stores now rank
  as the resolver does, and under a policy the window widens until it holds `max_items` readable
  chunks or the relation is exhausted. The lexical leg's tie order reads `ord` the same way, no
  longer fails a search on an ordinal past 2**63, and breaks a final tie by chunk id in code point
  order (`COLLATE "C"`, which matches Python only on a UTF-8 database).
- In a clone with no `origin` remote, the auditor brief hook logged a git `CalledProcessError` on
  every dispatch. It now stops with `no origin remote, so no prior records can apply` and leaves the
  prompt unchanged.
- The Claude plugin marketplace entry named the license as Apache-2.0; it now says AGPL-3.0-only,
  as the plugin manifest and the package do.
- On a Lite server with the assistant surface, every `remember` and `delete` walked the memo folder
  twice before indexing, once for an unchanged check that a memo write always skips. They now walk
  it once, which saves about 1.4 s per write on a folder of 3,000 memos.
- `recall provenance erase --yes` on a Lite store said nothing when another reader kept its closing
  checkpoint from truncating the write-ahead log, or when its one-time VACUUM could not run, so
  erased bytes could stay on disk while the answer read as complete. Its JSON now carries a
  `warning` naming what is left and the command that finishes it, as `recall forget` already did.
- `recall setup` no longer asks for a sparse retrieval backend. Its SPLADE option wrote
  `RECALL_SPARSE=splade`, which no indexing or search path reads, so every search still ran
  PostgreSQL full text. Setup no longer writes a sparse setting at all (#1398, above); SPLADE
  remains a library option through `HybridRetriever(sparse_backend=...)`. A scripted run of setup has one
  answer fewer.
- The desktop app's configuration page no longer shows a SPLADE checkbox, for the same reason:
  ticking it saved `"splade": true` to `pipeline.json`, which only the page itself reads back. A
  `pipeline.json` that still holds the key is read without error and the key is dropped on the
  next save. The page's other choices were not applied to indexing or search either, and the page
  is now gone (next entry).
- The desktop app no longer offers controls that changed nothing:
  - The CONFIG page ([#1392](https://github.com/GiulioDER/RE-call/issues/1392)). Its embedder,
    reranker, judge, reasoning, model and calibration arm choices were saved to `pipeline.json`,
    which only the page read back; the servers the app starts receive the database and the tenant
    only. The app no longer reads or writes `pipeline.json`, and an existing one is left in place
    unread. The calibration page no longer marks every corpus "RECALIBRATION SUGGESTED" after an
    edit on that page.
  - "Provider API keys" on the Settings page
    ([#1399](https://github.com/GiulioDER/RE-call/issues/1399)): the keys were held in memory and
    passed to nothing.
  - "Language" on the Settings page ([#1400](https://github.com/GiulioDER/RE-call/issues/1400)):
    the interface is English only, and the choice only changed a status line.
  - "Cancel" on the Calibration page ([#1401](https://github.com/GiulioDER/RE-call/issues/1401)):
    it refused while a calibration ran, the only time there was one to cancel, and otherwise
    cleared the table selection.
  - `update_channel` in `runtime.json` ([#1408](https://github.com/GiulioDER/RE-call/issues/1408)):
    the update check always reads the latest GitHub release. A file that still names a channel
    loads, and the key is dropped on the next save.
- `update_enabled: false` in the desktop app's `runtime.json` now stops the app's own release checks,
  at start and every 6 hours ([#1407](https://github.com/GiulioDER/RE-call/issues/1407)); it was
  read and never used. "Check for updates" on the Settings page still checks when pressed.
- Desktop settings that did not reach what they named:
  - Save under `recall-desktop --profile X` now writes X
    ([#1433](https://github.com/GiulioDER/RE-call/issues/1433)); it wrote the default
    `runtime.json`, which that launch never reads.
  - In local database mode the desktop's servers now get the embedder
    ([#1429](https://github.com/GiulioDER/RE-call/issues/1429)), from a new Embedder field on the
    Settings page, saved as `embedder` in `runtime.json`; they got the DSN and the tenant only, so
    they used the server default (`fastembed`) whatever the database was built with. A completed
    install into an existing database now writes that profile (database, project, embedder), as a
    managed install already did for Docker. It changes those four settings only: an existing
    profile keeps `update_enabled`, `token_key`, `shared_profile` and its endpoint or compose file.
  - "Test connection" now checks that an existing index matches the named embedder
    ([#1430](https://github.com/GiulioDER/RE-call/issues/1430)), and Save runs the same check. Its
    label no longer claims a check of permission to create tables, which the page never ran.
  - "Apply update" is now "Restart stack (pinned images)", shown only for the managed Docker
    stack ([#1431](https://github.com/GiulioDER/RE-call/issues/1431)). It said "Applying RE-call
    `<version>`" and restarted the stack on the images its compose file already pinned. A newer
    release now names the GitHub releases page, where its installer is. The restart no longer
    runs `docker compose pull` first, which fetched a newer build of the wizard stack's moving
    `pgvector/pgvector:pg18` tag and recreated the database on it; `up` still pulls a missing
    image.
  - "Pinned RE-call version" is gone ([#1432](https://github.com/GiulioDER/RE-call/issues/1432)):
    nothing wrote `pinned_version` and nothing pinned to it. A file that still names it loads, and
    the key is dropped on the next save.
  - The Runtime list offers a remote server only when the profile has an endpoint, and managed
    Docker only when it has a compose file
    ([#1434](https://github.com/GiulioDER/RE-call/issues/1434)); the page has neither field, so
    choosing one without it could not be saved.
  - "+ Add project" in local database mode now says that indexing writes the project to this
    database ([#1435](https://github.com/GiulioDER/RE-call/issues/1435)); it said the scope had to
    exist on a remote server.
- Documentation that disagreed with the code: the plugin README said there is no embedded mode
  (Lite is one); the tool routing map counted 26 tools while routing 29, now pinned by test;
  `docs/PRODUCTION.md` said four auth scopes and six failure codes (six and seven), and it and
  `docs/GENERATIONS.md` said strict refusal at read time had not landed (it has, under the default
  strict policy). Lite is installed from the PyPI wheel rather than from source, and the Agent SDK
  example installs `recall-rag[agent,fastembed]`.

### Security

- The lock file moves `soupsieve` to 4.1 for CVE-2026-126192 and CVE-2026-126190, and
  `opentelemetry-api`, which the MCP SDK uses, to 1.45.2 for CVE-2026-126360. Only `uv.lock`
  changes, so a pip install resolves these itself. The lock no longer carries soupsieve 2.10 for
  Python 3.11.0 to 3.11.4, because the package now requires 3.11.5 (see Upgrade notes).
- The Windows installer is built only from hashed packages (the locked dependencies, a hashed
  PyInstaller pin, and the checkout installed with no index access), and the job that signs it
  checks out and installs nothing. The desktop Dockerfile pins its Python base image, and both
  compose files the pgvector image, by digest.
- On Linux and macOS, a new `.recall/` directory is created readable only by its owner (mode
  0700), also when the atomic rescue's default root `.recall/atomic` is the first thing written
  there, as it can be on a PostgreSQL install. Before, at the usual umask 022, the Lite store in it
  (every memo's text, vectors and facts), its SQLite sidecars and the review ledgers could be read
  by any local account. A `.recall/` that already exists keeps its mode: on a shared host, run
  `chmod 700 .recall`. A store placed outside `.recall/` follows the umask as before. Windows is
  unchanged: the folder inherits its parent's permissions.
- A lite refresh that fails on an exception no longer shows that exception's message to MCP
  clients. `recall_stats` and the warning on `recall_search` name only its type (for example
  `RuntimeError`, or `atomic rescue: RuntimeError`), because a provider's error can carry a request
  URL with a key in it or the input it rejected, and what an agent is told reaches its model
  provider. The state file, `recall lite refresh --check` and `recall doctor` keep the full text on
  the store's host. A state file written before this release is served unchanged until the next
  refresh. A Lite forget or withdraw whose atomic rescue erasure fails likewise names only the
  error's type; the log keeps its text.

## [0.15.0] (2026-11-08)

RE-call 0.15.0 adds Lite, a local store in one SQLite file that needs no Docker and no database
server, and ships it in the PyPI wheel for the first time. It also adds the local memory dashboard,
audit records looked up by exact key, stated facts in the fact ledger and the `recall withdraw`
erasure counterpart, and it carries the fixes of pre-release audits of Lite, the MCP server and its
authentication, the fact ledger, provenance, the dashboard, the hooks and the first-run code. The
code audits run during this release recorded at least 1,224 bugs in the shipped packages whose fixes
are in it (99 rated P1, the highest severity, 794 P2 and 331 P3), and 215 of the pull requests
merged since 0.14.0 are fixes. The project license is now the AGPL-3.0 with a commercial license
beside it (see Changed). Several changes are breaking; read the upgrade notes before upgrading a
serving host.

### Upgrade notes

Each item is described in full under its own heading below. `docs/PRODUCTION.md` has the same
list as an ordered upgrade procedure.

* **Migrations 0026 to 0035** (fact ledger retraction, value erasure, the materialized current
  facts, withdrawal, the supersession revision table and its index) need `recall schema apply
  --with-migrations` with the migration role, then `recall schema grants --controller`. On a ledger
  that already holds events, run `recall provenance rebuild` after 0030. A database already at 0033
  applies 0029 last. PostgreSQL's pgvector must be 0.8.0 or later.
* **Local fastembed models move out of the temp directory.** A model no profile pins is now
  downloaded once more, into `%LOCALAPPDATA%\recall\fastembed` on Windows or
  `~/.cache/recall/fastembed` elsewhere (`$XDG_CACHE_HOME` is honoured). An offline machine should
  set `FASTEMBED_CACHE_PATH` to its existing cache, which still takes precedence.
* **A store with a source policy needs a rebuild (#1278).** Rows carry a new source identity stamp,
  and rows written under the old one are no longer served. Reindex a legacy store, or build a
  replacement generation (certified and promoted, on a certified deployment), before directing
  traffic to the updated server, and keep the binary and the generation together when switching
  or rolling back. Review staged-upload rows for copies made across tenants before the upload fix;
  rebuilding an affected tenant from its authorized sources removes them. `docs/PRODUCTION.md`,
  "Source policy upgrade", has the procedure.
* **Run `recall schema apply` before starting a server.** A non-enterprise multi-tenant server and
  `recall quickstart --existing-dsn` no longer migrate a table on first use.
* **Packaging:** `recall_aml`, the `hosted` extra and `recall-hosted` are gone from the wheel and
  the sdist, and so are the `bench` and `finetune` extras; dependency floors moved past published
  advisories (for example `fastembed>=0.9.1` and `pillow>=13`), so an environment holding an older
  version must upgrade it; numpy is a core dependency; the QNLI entailment judge and its `entail`
  extra are removed, and a configuration that still sets `RECALL_ENTAILMENT` to a true value
  refuses.
* **Corpora re-embed or re-index once.** Every FastEmbed profile fingerprint changes once, an `st:`
  model loaded from a local directory or a pinned revision fingerprints its weights, the structured
  document version and the code chunker version move, and document extraction moves to v3. Upgrading
  `voyageai`, `fastembed`, `onnxruntime`, `tokenizers` or `sentence-transformers` on a serving host
  turns every generation that recorded a profile into `LINEAGE_MISMATCH` until it is rebuilt, so pin
  those libraries or rebuild before switching traffic (#909).
* **Rebuild semantic graphs once.** The graph builder's output changed (date handling, file
  identity, supersedes of compiled records, duplicate diagnostics), and its schema version moves
  from 2 to 3. Existing graphs keep serving under the version they were built with; run `recall
  graph rebuild --generation <id>` for each live generation to pick up the fixes. A generation left
  in `validating` by older code is rebuilt by `recall generation validate` rather than failed. The
  change is one way: code before 0.15.0 refuses a graph built at version 3, and 0.15.0 refuses one
  built by a newer version. Upgrade the serving checkout and the CLI that builds and validates
  generations together, and after a rollback run `recall graph rebuild` with the older code for each
  live generation.
* **Atomic rescue artifacts built by 0.14.0 are refused**: their `manifest.json` lacks
  `embedding_fingerprint`. Rebuild them.
* **Configuration that refuses now:** a source policy file with an unknown or misspelled key, an
  enterprise control plane without `RECALL_SOURCE_POLICY_FILE`, `RECALL_OIDC_JWKS_REFRESH_SECONDS`
  above 3600, an unknown `RECALL_DEPENDENCY_INVALIDATION` value, a `RECALL_GRAPH_*` control outside
  its vocabulary (a blank value still means the default), and a `RECALL_MULTIMODAL_ENABLED` that is
  not a recognised boolean, all at startup. Source policies whose redactions are not sorted get new
  digests, so rows filtered on the old digest return nothing until a re-index.
* **Calibration:** a labelled set that repeats a query, or labels one both ways, is refused; a v2
  `recall calibration import` needs `--labels` and a matching `--embedder`; some v2 bundles fitted
  before #1106 re-derive a different threshold and must be recalibrated.
* **Behaviour that changes answers or scripts:** strict PostgreSQL searches refuse a term absent
  from the generation (`unknown_term`, on by default); `recall_reasoning_query` answers with the
  `dated` profile by default; a forget by a name that matches several sources refuses and lists
  them; an explicit glob index skips `.git`, `.venv`, `venv`, `node_modules`, `site-packages` and
  `__pycache__`; an `as_of` without an offset is read as UTC; a stdio server refuses a `tenant`
  argument naming another tenant; a dependency projection read that raises is
  `DEPENDENCY_UNAVAILABLE`; and every tool that writes a `supersedes:` edge is gated.
* **Redis idempotency:** the request fingerprint is bound to the authenticated principal, so a key
  in flight across the upgrade needs a new key.

### Added

* **RE-call runs with no Docker and no database server: a Lite store keeps one project's memory in
  one SQLite file.** `recall setup --lite` indexes a memo folder (`--memory`, default
  `RECALL_INDEX_ROOT`, else the current directory) into `.recall/memory.db` (`--store` to change
  it), calibrates it and registers the MCP server for the project at Claude Code's local scope
  (`--no-register` leaves the client config alone). Any `RECALL_DSN=sqlite:///<path>` serves `recall
  index`, `recall search`, the stdio MCP server, `recall doctor`, which opens the file read-only and
  reports a missing file, the corpus size and width, a tenant mismatch and the calibration state,
  and `recall dashboard`, which without `--db-dsn-file` reads a `sqlite:///` DSN from
  `RECALL_SERVING_DSN` or `RECALL_DSN` (never a PostgreSQL one) and refuses `--tunnel`. Trust
  verdicts, supersession and strict trust work as on PostgreSQL: the store calibrates itself from a
  query set generated offline from its own corpus, searching with another embedder is
  `LINEAGE_MISMATCH`, and a write carries the calibration forward by re-verifying the fitted
  threshold against stored evidence, refitting in the background once the corpus has moved by more
  than a quarter or the check fails. The keyword leg reproduces PostgreSQL's `ts_rank`. A lite
  strict search also refuses, with the new verdict `unknown_term`, a question naming an entity-like
  token the store never contained (`RECALL_UNKNOWN_TERM_GATE=0` disables it), and each fit reports
  synthetic near-miss coverage. Writes to one file queue in two lanes, `write` and `refit`
  (`RECALL_LITE_WRITE_WAIT`, 300 s; `RECALL_LITE_REFIT_WAIT`, 120 s), and a busy MCP tool names the
  holder. `recall_current_facts`, `recall_apply_fact`, `recall provenance current` and `apply`,
  `recall forget`, `recall scopes` and `recall calibration list`, `show` and `export` are served,
  with operation receipts for every keyed mutation; `recall_calibration_publish` is not, because a
  certified lite calibration is in force when it is saved. A command a lite store cannot serve
  (`generation`, `graph`, `reasoning`, `idempotency`, `schema status`, `plan` and `apply`,
  `calibrate`, `demo`, `code`, `lint --semantic`, plain `setup`, `quickstart --existing-dsn
  sqlite:///...`) exits naming itself, and a non-default `--table` is refused rather than ignored.
  The plugin's DSN field is now "Database DSN" and accepts a `sqlite:///` address. See
  `docs/LITE.md`. A relative `sqlite:///` path is refused by the server, `recall doctor` and the
  dashboard; `recall setup --lite` indexes through the refresh, so the source policy and stated
  facts apply and `recall lite refresh --check` reports the store current; it refuses to register
  without the MCP SDK, and with neither `--memory` nor `RECALL_INDEX_ROOT` it refuses the home
  folder or a filesystem root. Search and `recall_current_state` name the lite generation. A forget,
  or an index that drops a source, deletes the calibration evidence quoting it, so strict search
  refuses until the next refit. SQLite `secure_delete` is on for every connection. `recall
  --embedder X lite refresh` uses X, and `recall lite refresh` follows a `sqlite:///` DSN without
  `--store`. A Lite store keeps the embedder it was built with: `recall lite refresh` refuses a
  shell `RECALL_EMBEDDER` that differs from the store's recorded embedder unless `--force` is given,
  a typed `--embedder` proceeds with a warning, re-embeds the memo folders and records the new
  embedder, and `recall index` on a `sqlite:///` store uses the recorded embedder instead of the
  default. A calibration fitted for another model, or with no usable recorded width, reads as stale
  in both strict search and `recall doctor`.

* **The lite store keeps itself current with its memo folder.** The MCP server refreshes a
  `recall setup --lite` store when it starts and, before a search, when the folder changed (at most
  every `RECALL_LITE_REFRESH_INTERVAL` seconds, thirty by default, waiting up to
  `RECALL_LITE_REFRESH_WAIT`, three): it indexes what changed under the store's write lane and
  refits the calibration. Like `recall_index`, it applies the source policy and refuses a folder
  over `RECALL_INDEX_MAX_FILES` or `RECALL_INDEX_MAX_BYTES`. While refreshing fails, search answers
  carry a `refresh_warning` and `recall doctor` reports it. `recall lite refresh [--check]` does the
  same by hand; `RECALL_LITE_AUTO_REFRESH=0` turns the automatic refresh off. On a lite server,
  `recall_index` now files every memo under its path relative to `RECALL_INDEX_ROOT`, as the refresh
  does, so `recall_forget` takes that name whichever indexed the memo first.

* **A local memory dashboard, `recall dashboard`.** It serves a page on 127.0.0.1 only for the memo
  folder named by `--root` (default `RECALL_INDEX_ROOT`): a review queue of claims that one memo
  replaces another (agent reports and cached arbiter judgements), where accepting writes
  `supersedes:` into the newer memo as `recall rewrite apply` does and rejecting records the claim;
  a reader for each memo (`/read`); a 3D memory graph; a person-only editor for `supersedes`,
  validity dates and status, with a ledger and undo; activity, memory health and a memo search. With
  `--db-dsn-file` (or `RECALL_DASHBOARD_DSN_FILE`), and optionally `--tunnel HOST` with
  `--tunnel-ports`, it reads the corpus database in read-only sessions: tenants, generations and
  calibration, searches recorded by the decision ledger (`RECALL_DECISION_LEDGER=1`), a Control page
  per memory, one file's page (`/corpus/source`) and a graph of any corpus (`/graph?corpus=TENANT`)
  with supersessions, authored links, Python imports and files sharing an uncommon name. A
  Configuration page shows the settings in force on this machine, in each registered RE-call MCP
  server and, with `--config-host` (and `--config-command`), on a remote host; every report comes
  from `python -m recall_mcp.config_report --json` run where the values live, so secrets are
  withheld before they leave it. `RECALL_DSN` and `RECALL_REASONING_API_KEY` are now flagged secret
  in the settings schema. The page calls no model; a second dashboard on a port already in use
  refuses to start. Every edit saves recovery bytes first and an interrupted one is reconciled; an
  accept writes only over the bytes the reviewer saw and can be undone; the editor refuses files
  that are not memos. The form secret is independent of the session cookie, so another application's
  cookie on 127.0.0.1 no longer locks you out. With no tenant chosen the corpus pages read `default`
  (pass `--reports-tenant memory` for another), they list the tenants you own, and
  `RECALL_DASHBOARD_TENANTS` pins a labelled set. The dashboard is not read-only: accepting a review
  or saving an edit writes the memo file.

* **Agents can report what memory did, through two new MCP tools.** `recall_report_stale` reports,
  with a verbatim quote from each, that one memory replaces another; the claim is queued for a
  person (`recall dashboard`, `recall rewrite`) and lands in the `.recall` sidecar or as a
  `stale_report` row in `recall_audit_events` that keeps a fingerprint of each quote, never the
  text. `recall_report_use` records, after a task, whether memory `helped`, made `no_difference` or
  `misled`, the memories used and any found wrong, as one `use_report` row; every memory named must
  exist in the served generation. Both need `recall:write` and change no memo, verdict or ranking.
  Both join the default tool list, and the re-call skill asks for one report after a task that
  searched memory. Both take an optional `idempotency_key`, and on an authenticated server a stale
  report is recorded only in the caller's own audit ledger.

* **Memos can carry an audit record, looked up by exact key.** A one-line JSON `recall_record` front
  matter key (schema `recall/schemas/recall_record.v1.json`: `bug`, `false_positive`, `lesson` and
  retraction records) is validated at index time and stored exactly as authored; an invalid one is
  dropped with a warning naming the file, and the memo is still indexed. The MCP tool
  `recall_records` and the CLI `recall records` (`--anchors FILE` with `--repo`, `--id`, `--all`,
  `--kind`, `--json`) return records by anchor (`exact`, `symbol_changed`, `file_only`) or by id
  with no embedder, superseded and expired records marked rather than hidden; more than 200 anchors
  or 500 matches is refused. `recall_related` gains the `caused_by` relation. Served on a lite
  store. The chunk metadata rule version moves, so the next generation build re-derives every source
  rather than reusing its chunks. `recall records` applies the source policy, every entry carries
  `expired`, a call with neither anchors nor ids is refused, and a memo with two `recall_record`
  lines is refused. A record holding text that cannot be stored is dropped with a warning and the
  memo is indexed without it. A record whose memo a `supersedes:` reference names among several
  files reports `superseded_by: "<ambiguous>"`, as the trust gate refuses it, and a record memo with
  no body is skipped.

* A `recall_record` of kind `bug` may carry `defect_class`, one of the fixed classes cca-audit's
  `audit-fix.md` lists ("Defect classes"), or null, and `defect_class_reason`. Both are optional,
  so every existing record stays valid; an unlisted class is refused like any other invalid
  record (the memo is indexed, or loaded, without it).

* **Facts a memo states in its `recall_graph` front matter reach the fact ledger when the memo is
  indexed.** On a lite store this happens at refresh, `recall_index` and `recall index`, by default
  for the folders the refresh follows. On PostgreSQL it is opt in: `RECALL_STATED_FACT_SOURCES`
  names the places that may state facts (a URI, an absolute path, or a path under
  `RECALL_INDEX_ROOT`), and facts are recorded at promote, rollback and a legacy index, or by the
  new `recall generation stated-facts [GEN]` for a corpus promoted earlier; set the variable in both
  the promoting and the serving process, since the rule is applied again at read time. An edited,
  superseded or removed memo, or a narrower rule, hides its facts until the change is undone, a memo
  whose content cannot be checked hides its fact, and an upload never states one.
  `recall_current_facts` gains `sources`, the memos behind each fact, and `contested`, values two
  memos state with no supersession between them, listed there and not under `facts`. A PostgreSQL
  append the controller role refuses is reported as -1 with a warning naming
  `RECALL_FACT_WRITE_DSN`. A forgotten or pruned memo that superseded another keeps that memo's
  stated facts retired, as the document layer and applied facts already do; `recall withdraw` still
  gives them back. A desktop upload's promote records stated facts through the controller DSN the
  MCP server resolved.

* **The agent that writes a memo can settle supersession as it writes.** A writer, such as an LLM
  agent calling `recall_remember`, declares the fact's key in the memo it writes instead of leaving
  keys to be extracted from prose later. `recall_current_facts` takes `subject` (and `predicate`)
  and answers with that subject's facts, matched ignoring case and spacing, plus `similar_subjects`,
  so a writer can look a subject up and repeat an existing key exactly. A `recall_remember` receipt
  for a memo stating a `fact` gains `fact_key`: the key, its state, the values in force and the
  supersession left to settle, so the writer sees which earlier memo its fact should supersede and
  can declare it. The new deterministic rule `deterministic.stated_key_successor`
  (`recall.declared_keys.successor_pairs`) proposes, for review only, that of the memos stating one
  single-valued key each supersedes the one of the latest earlier `valid_from`, whatever the value;
  it never writes an edge.

* **An opt-in assistant memory surface for a lite server.** `RECALL_ASSISTANT_MEMOS=<folder>`
  (inside `RECALL_INDEX_ROOT`) adds `recall_remember`, which writes and indexes one fact as one memo
  (with `valid_from`, `valid_until`, `supersedes` and an optional structured `fact`) and returns
  `{memo_id}`, and `recall_forget_memo`, which forgets one memo of the folder and deletes its file;
  `recall_search`, `recall_evidence`, `recall_current_facts` and `recall_apply_fact` then answer in
  a compact view that names each hit by its memo id. `RECALL_MCP_TOOLS=assistant` serves exactly
  those six tools. `RECALL_EVAL_CLOCK=<file>` makes a lite server read "now" from a file holding one
  ISO 8601 time with an offset, re-read on every call. With neither variable set nothing changes.
  `recall_remember` refuses empty text and reports the key of a memo not yet or no longer in force
  as `not_in_force`; the memo ledger is written as version 2 when it carries the request journal,
  and a newer version is refused.

* Add optional memo correction receipts, revision preconditions and persistent request identities;
  refuse a missing or already superseded correction target, legacy calls included (a replay of a
  request whose memo is already in place keeps its original reply); calls without the new parameters
  keep the `{memo_id}` reply. `recall_remember` takes `request_id`, `expected_revision` and
  `include_receipt`, and search hits carry the indexed revision a correction must name (see
  `docs/MEMO_CORRECTIONS.md`).

* **Multimodal memories live in their own opt in tenant.** `RECALL_MULTIMODAL_ENABLED=1` turns on
  the isolated `re-call-multimodal` tenant with the registered profile `voyage-multimodal-3.5-v1`
  (`RECALL_EMBEDDER=voyage-multimodal`, needs `VOYAGE_API_KEY`). `recall.multimodal.build_media_ref`
  admits an image as bounded metadata (SHA256 digest, media type, size, and an `s3://` or `file://`
  reference inside `RECALL_MULTIMODAL_OBJECT_ROOT`); media bytes never enter vector rows or
  metadata, and a reference outside the root, including one that escapes it by traversal, is
  refused. Limits: `RECALL_MULTIMODAL_MAX_MEDIA_BYTES`, `RECALL_MULTIMODAL_MAX_RESPONSE_BYTES`,
  `RECALL_MULTIMODAL_MAX_ITEMS`; the tenant and profile are fixed by `RECALL_MULTIMODAL_TENANT` and
  `RECALL_MULTIMODAL_EMBED_PROFILE`. The tenant needs its own generation and calibration and is
  never mixed into the text tenants. See `docs/MULTIMODAL.md`. The object root check refuses a
  backslash or NUL in the decoded path and a path that still changes after decoding, so `..%5C` and
  a repeatedly encoded `..` cannot escape it; an enabled multimodal tenant refuses at startup an
  object root no admission can use. The multimodal client honours `RECALL_VOYAGE_TIMEOUT_SECONDS`,
  the install hint names `voyageai>=0.3` and Pillow (and the embedder warns at construction when
  Pillow is missing), a text query works on a client that only embeds text, and fitting a very long
  thin image no longer takes one step per pixel. A leading `//` (raw or `%2F` encoded) is refused so
  a file URI cannot name a UNC host, an empty or `.` segment inside the root's own prefix is
  refused, and the projection re-checks `object_uri` under the object root. Pillow opens only the
  declared format, and an image type outside JPEG, PNG and WebP is never opened. A bad root is named
  as the fault, a `RECALL_MULTIMODAL_MAX_*` refusal names the variable, its value and its range, and
  `RECALL_MULTIMODAL_ENABLED` is read strictly everywhere, so a typo refuses instead of meaning off.
  `RECALL_VOYAGE_PARALLEL_REQUESTS` also applies to the multimodal embedder, which sends no further
  request after one fails. A `voyageai` without `multimodal_embed` is refused at construction, every
  vector must have the width the construction probe measured, and an empty image query is refused
  locally. `fit_voyage_input` and `estimate_voyage_tokens` are deprecated.

* **A search can be routed to a configured tenant by a versioned plan.**
  `RECALL_RETRIEVAL_PLANS_JSON` holds routes, each naming an allowed tenant set, a primary tenant
  and at most one rescue tenant, matched deterministically on scope, modality, source prefix or
  query terms. MCP `recall_search` and `recall_evidence` take optional `scope`, `modality` and
  `route_id`, and answer with `retrieval_plan`. Unset, search stays single tenant. Invalid
  configuration, an unknown route, a tenant outside the allowlist, a retired generation or a
  mismatched embedding profile refuses. A plan that selects any tenant other than the caller's own
  needs the new OAuth scope `recall:federate`.

* **Bounded federation across specialist tenants, off by default.** `recall.federation.federate`
  (exported from `recall`) runs a route plan's legs independently and merges them by rank
  (reciprocal rank fusion, never by comparing cosines across profiles), keeping a protected primary
  prefix and a bounded rescue tail. `RECALL_FEDERATION_MODE` is `off` (default), `shadow` (runs the
  plan without changing what is served) or `active`; bounds are `RECALL_FEDERATION_MAX_LEGS`,
  `RECALL_FEDERATION_MAX_CONCURRENCY`, `RECALL_FEDERATION_CANDIDATE_K`,
  `RECALL_FEDERATION_RESULT_K`, `RECALL_FEDERATION_PRIMARY_PREFIX`,
  `RECALL_FEDERATION_RESCUE_SLOTS`, `RECALL_FEDERATION_RRF_K` and `RECALL_FEDERATION_INVALID_LEG`
  (`omit` or `fail_closed`). `recall_evidence` always runs single tenant. See
  `docs/FEDERATED_RETRIEVAL.md`. Legs share one process-wide pool of 16 workers, a refused primary
  keeps its error type, shadow mode falls back on a slow primary, and `recall:federate` widens a
  search only to the caller's routes and, with a subject binding, to its bound tenants.

* **Experimental evidence proof mode for `recall_reasoning_query`.** `mode="evidence_proof"` checks
  that every required slot of the question binds to an exact span of trusted evidence and returns a
  `proof_obligations` receipt (decision, reason code, evidence chunk ids, missing slots), never a
  generated answer. Off unless `RECALL_REASONING_PROOF_ENABLED=1`; it calls OpenRouter only, and
  `RECALL_REASONING_PROOF_MODEL` and a pinned `RECALL_REASONING_PROOF_REVISION` are required
  (`unpinned` is refused). Other settings: `RECALL_REASONING_PROOF_API_KEY`, `_BASE_URL`,
  `_TIMEOUT`, `_MAX_TOKENS`, `_CONTEXT_TOKENS`, `_REASONING_EFFORT`, `_COST_PER_1K_TOKENS`. The
  receipt carries `calibration_coverage`.

* Add the opt-in `dated-premise` answer profile for `recall_reasoning_query`
  (`RECALL_REASONING_ANSWER_PROFILE=dated-premise`): when a question assumes something the evidence
  shows is no longer current, the response has outcome `corrected` and a cited `premise_correction`
  instead of an answer built on the old state or an abstention. Whether a superseded memory matched
  the question is decided structurally and its successor's evidence is named to the reader
  (`diagnostics.premise_notice`). The default `dated` profile, its prompt and its three-key envelope
  are unchanged.

* `recall calibration near-miss` scores a held-out near-miss question set against a calibration and
  reports a certificate (`near_miss_certificate` in status); `recall calibration served-gap`
  compares the served top-k maximum with the exact maximum calibration sampled. Both report only.

* Search and evidence now report unchecked semantic query support separately from retrieval
  eligibility, and carry calibration-bound synthetic near-miss coverage when available. Missing
  measurements remain unmeasured and report failures are unavailable. Existing retrieval decisions,
  certification and citation eligibility are unchanged. The compact assistant surface and CLI
  expose the same distinction. No verifier or additional model call is enabled.

* **`recall generation build` shows its progress while it runs.** Before embedding it prints a
  plan on stderr (an upper bound on the objects it can reuse, and a `FULL RE-EMBED` line when the
  pipeline fingerprint moved and no retained generation shares it), then an update every 25
  objects or 30 seconds, a heartbeat naming the stage and object while one embedding call holds
  the build, and a final count. The summary line on stdout is unchanged. `GenerationManager.build`
  and `build_generation` take an optional `progress` sink (`recall.build_progress`).

* **A model arbiter proposes undeclared supersession edges for review.** With
  `RECALL_SUPERSESSION_ARBITER=1` and `RECALL_ARBITER_API_KEY`, `recall rewrite plan` finds
  candidate pairs (lexical neighbours, a file name trigger, direction from `modified:` or a dated
  file name) and asks a model for a probability backed by two verbatim quotes; a pair at
  `RECALL_ARBITER_THRESHOLD` (default 0.90) becomes a `requires_review` proposal that only `recall
  rewrite apply` with a named reviewer writes. It sends an excerpt of both memos to
  `RECALL_ARBITER_BASE_URL`; `RECALL_ARBITER_MODEL`, `RECALL_ARBITER_REVISION`,
  `RECALL_ARBITER_NEIGHBOURS` and `RECALL_ARBITER_MAX_PAIRS` tune it, and answers are cached at
  `RECALL_ARBITER_CACHE`, so apply and reject after a plan make no calls. Requires the `extract`
  extra. `recall rewrite plan` now marks a proposal BLOCKED, naming the existing value, when the
  memo already declares a different `supersedes:`, where it said DECLARED.

* **`recall_evidence` can answer from 20 passages of a paged document.** With
  `RECALL_PAGED_EVIDENCE=on` and no `k` from the client, it retrieves at the profile's new
  `paged_returned_k` (20 on the legacy, fast, quality and code profiles) and keeps 20 items when at
  least three of the first five hits come from PDF or PPTX documents, else the standard five. An
  explicit `k` is never widened, `max_items` still only narrows, and hosted-quality does not opt in.
  The choice is reported in `explanation.details.evidence_depth` and counted by
  `recall_evidence_depth_total`. Off by default; `recall_search` and the CLI are unchanged.

* **Voyage retrieval profiles that send `input_type`.** `voyage-4-retrieval-v1`,
  `voyage-4-large-retrieval-v1` and `voyage-code-3-retrieval-v1` embed queries as `query` and
  passages as `document`, as Voyage recommends. Select one with `RECALL_EMBEDDER=voyage` and
  `RECALL_EMBED_PROFILE=<id>`. The existing ids and the `voyage:<model>` spelling stay untyped, and
  a corpus is served under the id it was built with.

* `RECALL_EMBEDDER=st-prompted:<hf-id>` (#908) encodes a local sentence-transformers model with
  the query and document prompts it was published with, for the models pinned in
  `recall/embedding_prompts.py`, each at a fixed Hugging Face revision. It has its own name
  (`st-prompted:<hf-id>@<version>`) and profile, never the identity of `st:<hf-id>`.
  `voyageai/voyage-4-nano` runs repository code and needs `RECALL_ACCEPT_REMOTE_MODEL_CODE=1`.
  It refuses when a local path shadows the model id, and when the installed sentence-transformers
  would route the model's text through a chat template. Behaviour change: `python -m
  recall.eval.labelled --embedder` resolves any spelling other than `hashing`, `voyage`, `st:` and
  `fastembed` through `RECALL_EMBEDDER`'s resolver and raises on an unknown one. It used to
  measure `BAAI/bge-small-en-v1.5` for all of them and report the result under the name it was
  given, so an earlier labelled result for any other spelling measured bge-small.

* **Atomic rescue can place its winner after fusion.** `RECALL_ATOMIC_RESCUE_PLACEMENT=fused`
  inserts the rescued parent at final rank six after fusion and reranking, so the retriever's top
  five are untouched; `dense` (the default) keeps the 0.14.0 placement at dense rank six. Artifacts
  are now loaded memory mapped and read only, so serving processes on one host share one copy.
  `recall.atomizer.chunk_micro_views` (24 word windows, stride 12) and the content addressed view
  store `recall.atomic_view_store` let an artifact be rebuilt embedding only chunk texts it has not
  seen.

* **Voyage embedding requests can overlap.** `RECALL_VOYAGE_PARALLEL_REQUESTS` (1 to 16, default 1)
  lets one embed call keep that many independent Voyage requests in flight. The vectors and their
  order are the ones a sequential call returns.

* **New registered embedding profile `voyage-code-4-v1`** (`voyage-code-4`, 1,024 dimensions,
  sending Voyage's `query` and `document` input types).

* Add general knowledge hooks to `recall_hooks`: an operator-curated, prebuilt `index.json` of
  procedures and warnings is injected as context before a matching `Bash` or `PowerShell` command
  (`PreToolUse`, trigger keyed) and after a failed one (`PostToolUseFailure`, ranked against the
  error by lexical BM25). At most two entries per call, each once per session, one event log line
  per trigger or failure. Injection needs the operator's own index, and the repository ships no
  entries. A registered failure hook still logs diagnostics without an index unless disabled. It
  never denies a call, never raises, loads no embedder and makes no network call. The
  `general_knowledge` block of `recall-hook.json` switches it off (`enabled: false`); a
  `recall-hook.json` that cannot be read or parsed (or is not a JSON object), a block that is not an
  object, or an `enabled` that is not a boolean also disables it, and only a missing file means the
  enabled default. A reinstall keeps the block as it was, and over a file it cannot read it writes
  the block as off. `recall setup` and the plugin register `PowerShell` in the `PreToolUse` matcher
  and a `PostToolUseFailure` hook for `Bash` and `PowerShell`. Terminal colour codes (which
  PowerShell puts in its error text) are removed before a failure is signed or ranked. A failure
  signature names the program a command runs (past `cd`, `export`, `source` and the like, `timeout`,
  and `python -m`) and the line that says what failed (a traceback's exception line, else the last
  line with an error word), not the first line. It keeps no identifying data: an ssh host that is an
  address or a dotted name is `ssh:<host>`, and addresses, mailboxes, key fingerprints, credential
  values and long tokens become placeholders. An entry scoped `project:<folder>` must be rescoped to
  `project:<owner>/<name>` in a checkout with an origin remote.

* New Claude Code hook `python -m recall_hooks pre-agent` (`PreToolUse` on `Agent`): an auditor
  subagent's prompt gains the prior bugs and lessons CCA recorded at the code in scope, read from
  the local CCA memo directory with no network or embedding. Never false positives, never a
  permission decision, fails open within about a second. Settings: `RECALL_AUDITOR_TYPES`,
  `RECALL_AUDITOR_MEMOS`, `CCA_BUGS_DIR`, `RECALL_AUDITOR_BRIEF_BUDGET`; the command `python -m
  recall_hooks warm-auditor-brief` fills its memo cache. See `docs/AUDIT_MEMORY_DESIGN.md`, "Auditor
  brief hook". The hook never follows a symbolic link or junction inside the audited repository, so
  a link committed there cannot make the machine contact another host, and it gives no block inside
  a CCA run held out from memory. `recall setup` and the Claude Code plugin do not install it: add
  the `PreToolUse` entry with matcher `Agent` to your Claude Code settings by hand. The Codex plugin
  runs it from `SubagentStart`. The memo reader checks a file under a Windows directory junction for
  containment, holds a file symbolic link to the indexer's link rules, retries a memo a transient
  read error refused, and keeps one cache file per code version, so two installed versions no longer
  evict each other's cache.

* The auditor brief hook now labels and ranks a record anchored at a whole file (no symbol) as
  `file_only`, below records anchored at a real symbol, and within a level lists symbol anchors
  before symbol-less ones, then newest first. `recall_records` matching is unchanged.

* The auditor brief hook's default budget is now 3 s, up from 1 s. A CCA dispatch launches its
  auditors at once, and under that contention the hook's git calls timed out, so 0 of 9 auditors
  got the brief (measured 2026-10-27); at 3 s all 9 did. `RECALL_AUDITOR_BRIEF_BUDGET` still
  overrides it.

* **Codex installs get the hooks Claude Code installs get.** The Codex bundle
  and adapter now handle `PostToolUse` (a proven shell failure reaches the failure handler) and
  `SubagentStart` (the auditor brief, as advisory child context), and the Codex installer writes
  `project_root`, without which write-time retrieval and the SessionEnd and PreCompact index never
  ran on Codex. Both plugin bundles ship portable `session-open` and `session-close` skills, and
  startup guidance leaves calibration and freshness to the live MCP verdicts.

* `recall_search` says what an answer may cite (#906). Its result carries `evidence`: `decision`,
  `reason_code` and `citable`, the chunk ids of its own hits that `recall_evidence`'s rule admits,
  built from the same trusted result with no extra retrieval and no card registration. When
  something is citable the advice says to answer only from those hits; a result the trust gate
  could not certify adds the same DEGRADED qualification `recall_evidence` gives. `recall_evidence`
  remains the tool for card warrants, the rendered answer prompt and passages beyond the search's
  hits. `RECALL_SEARCH_EVIDENCE=off` (also `0`, `false`, `no`) sets `evidence` and the later
  `historical` field to null and drops their advice. A memo whose authored facts do not parse no
  longer fails the search or evidence call that returns it: a malformed fact is left off its
  evidence card, and a memo with no well-formed fact gets no card.

* **Current facts are materialized, so a read no longer replays the tenant's history.** Migration
  0030 adds `recall_fact_current` (one row per effective interval of each applied assertion: its own
  window less the windows of the successors that hide it), `recall_fact_current_events` and
  `recall_fact_current_state`, on PostgreSQL and in a lite file alike; migration 0031 builds the
  ledger's `(tenant_id, created_at, event_id)` index CONCURRENTLY for the replay. `current()`, the
  fact projection `recall_current_facts` serves and the conflict check of `recall_apply_fact` read
  them whenever they reflect every event of the tenant, and replay the ledger otherwise, so the
  answer is the same either way; the conflict check reads one conflict key instead of the tenant.
  Each append materializes what it wrote in its own transaction, and a failure there leaves the
  tables behind without failing the append. `recall provenance rebuild` rebuilds them from the
  ledger (`--reconcile` files only what they lack, `--check` reports, and `--check --verify`
  recomputes every row from the ledger and compares, exiting 1 on a difference, so an edited table
  is found even when the counts agree), on PostgreSQL and on a `sqlite:///` store. The tables hold
  ids and hashes, never a fact value. Grants: `recall schema grants --controller` now includes them,
  and `--strict` serving grants read them only; re-run both after migrating. Migration 0030 creates
  the tables empty: on a database whose ledger already holds events, run `recall provenance rebuild`
  once per tenant after migrating, or every read keeps replaying (`docs/MIGRATIONS.md`).

### Changed

* **`recall setup` offers DeepSeek V4.1 Flash first for the reasoning arm on OpenRouter.** Pressing
  Enter at the model menu now writes `RECALL_REASONING_EXPANSION_MODEL=deepseek/deepseek-v4.1-flash`
  instead of `openai/gpt-4o-mini`, which is no longer listed. The OpenAI direct menu is unchanged,
  since api.openai.com serves no DeepSeek model, and an existing `.env` keeps the model it names.

* **A forget decides per evidence card on a lite store and the legacy table (#1233).** A fact
  whose every card cites a chunk the forget erased is retracted, and its value erased, even when
  another root still serves a memo under the same root-relative name; a value another card still
  supports stays. The erased chunk ids are recorded before deletion, so running a failed forget
  again completes it. A generation store keeps the name rule, since its chunks are read one
  generation at a time.

* **The project license changed to the AGPL-3.0, with a commercial license beside it.** Releases
  from this one on are open source under the GNU Affero General Public License v3.0, which permits
  commercial use on its conditions; closed source products and proprietary hosted services can
  take a separate commercial license instead (see `COMMERCIAL_LICENSE.md`). Outside contributions
  are accepted under a Contributor License Agreement (`CLA.md`), so contributed code can be offered
  under both. Release 0.14.0 remains under the PolyForm Noncommercial License 1.0.0 and, by the
  grant in `LICENSE_GRANT_AGPL.md`, is also available under the AGPL-3.0, as is every other version
  published under PolyForm. Earlier releases keep the MIT or Apache 2.0 terms they were published
  under.

* **BREAKING for atomic rescue: an artifact must name the embedder it was built with.**
  `manifest.json` now carries `embedding_fingerprint`, and serving refuses an artifact that lacks
  it or was built with another embedder ("atomic rescue manifest lacks embedding_fingerprint").
  Rebuild artifacts made by 0.14.0. Builds now write into a staging directory first, and refuse
  views whose parent identities disagree with their chunk ids.

* **BREAKING: upgrading an embedding library on a serving host refuses its profiled generations
  (#909).** Serving and calibration now compare a generation's recorded embedding profile and its
  fingerprint with the runtime embedder, not only the model name and dimension. The fingerprint
  includes the version of the client library the profile names (`voyageai`, `openai`, `fastembed` or
  `sentence-transformers`, plus `transformers` for `st-prompted:` models), for fastembed also the
  installed `onnxruntime` and `tokenizers` versions and its ONNX providers, and for a hosted profile
  its backend, base URL and output dimensions. Changing any of these on a serving host turns every
  generation that recorded a profile into `LINEAGE_MISMATCH`: refused in strict mode, served
  degraded and uncalibrated in development mode. Calibrating that generation is refused too. Pin the
  library on serving hosts, or build and calibrate a new generation under the new version before
  switching traffic. Generations that recorded no profile are unaffected; legacy fastembed
  generations record a fallback profile and are covered.

* **BREAKING: every tool that writes a `supersedes:` edge is gated, so none demotes a current memo
  by mistake.** `recall lint --fix`, the deterministic extraction engine behind `recall rewrite
  plan`, and the deterministic proposal rule behind `recall reasoning proposals` and the MCP
  `recall_rewrite_plan` tool no longer propose an edge from a cue the sentence does not assert
  ("this never supersedes X", "nothing replaces X", "if the canary fails, this would be replaced by
  Y", "if the canary fails; this is replaced by Y"); a cue more than 2,000 characters into an
  unbroken line is refused rather than judged on part of it. The extraction engine's revision is now
  `truth-extraction-rules-v2`, so cached extractions are recomputed. The `lint --fix` dry run shows
  each edge with an id and the sentence it came from, and `--apply` now takes the ids to write,
  directly after it (`recall lint <path> --fix --apply <id>,<id>`). A bare `--apply`, which wrote
  every proposal, and `--apply` without `--fix`, which was ignored, now exit 2 and write nothing.
  The direct-reference rule takes a document named right before the cue as the superseder ("new.md
  replaces old.md" in meeting notes), proposes it as `requires_review` with that document among its
  evidence ids, proposes nothing when another document is named elsewhere in the sentence, and skips
  a stem two files share. `lint --fix --apply`, `rewrite apply` and the dashboard's edit, undo and
  review actions refuse an edge that would close a supersession cycle in the whole corpus, before
  the write. A negation is not hidden by an aside right before the cue or its `be`, `being` or
  `been` ("this has not (as of today) been superseded by Y", "it is not, however, superseded by Y"),
  and the direct-reference rule judges a condition that falls past the 4,000 characters it reads
  cues from. `--apply` takes ids copied with the brackets the dry run prints, and refuses a repeated
  `--apply` and an id two proposals share. `lint --fix --apply` skips a memo saved while its edge
  was being checked rather than overwrite the save, and `recall.fix.apply_proposal` raises
  `recall.fix.SupersessionCycle`, a subclass of `UnreadableMemo`, for a cycle. The dashboard judges
  a memo named in another case, on a filesystem that ignores case, as the file it opens. `recall
  lint`, `recall lint --fix` and the dashboard's triage read at most 2,000 characters behind each
  cue to find its sentence when a sentence end lies within them, instead of the whole memo before
  it, with the same results as before.

* **BREAKING: schema migrations refuse pgvector older than 0.8.0.** Filtered queries set
  `hnsw.iterative_scan`, a pgvector 0.8 setting, while the docs stated a 0.7 floor. `recall schema
  apply` now refuses on an older extension and `recall doctor` fails it. Upgrade the extension to
  0.8.0 or later before migrating.

* **BREAKING: a non-enterprise multi-tenant server no longer migrates a tenant's table on
  its first request.** It checks the schema, as single-store startup does, and a pending migration
  refuses with `SchemaTooOld` naming `recall schema apply`. Under a least-privilege serving role
  the old path failed with a permission error; under a privileged one it altered the live database
  mid-request. Run `recall schema apply` with the migration role before starting the server.

* **BREAKING: the enterprise control plane refuses to start without
  `RECALL_SOURCE_POLICY_FILE` again**, as `docs/SECURITY_MODEL.md` says; a merge had dropped the
  refusal. Redis idempotency also changes: a replayed key spends one rate-limit token, and the
  request fingerprint is bound to the authenticated principal, so a key in flight across the
  upgrade needs a new key. A Redis-backed index byte debit, which was refused on every call
  ("attached to a different loop"), now works.

* **BREAKING: calibration refuses a query set that scores one query twice.** Copies that
  differed only in `relevant_ids` counted one cosine several times toward the certification
  floor; `calibrate` now refuses them, and a query labelled both answerable and unanswerable.
  Deduplicate the labelled set before calibrating. Also: a malformed bundle is a named refusal
  instead of a raw `OSError`, `UnicodeDecodeError` or `TypeError`; bundle numbers are type-checked
  so one that verified on import no longer fails every later read; a carry-forward chain exactly
  at the documented bound is allowed; `publish` locks the generation row against a concurrent
  forget; and `list`, `show`, `publish`, `export` and `import` on an unmigrated database report
  `SchemaTooOld`.

* Upgrade note for calibration import (#1095): `recall calibration import` now authenticates a
  v2 bundle, which its unkeyed checksums never did. It needs your own labelled query set
  (`--labels FILE`, the set the bundle was fitted on; its digest must equal the bundle's) and the
  embedder that wrote the generation's vectors (`--embedder`). Those queries are scored again on
  the named generation, one embedding call each, so a hosted embedder needs its credentials at
  import time. The bundle is refused if any recorded score differs from the fresh one by more
  than 0.01, if its certification does not hold on the fresh scores, or if your labels repeat a
  query. A carried bundle is judged at an error bound no looser than the default 10%, so a carry
  made with a looser `--max-error` still serves where it was made but no longer imports. A v2
  import without `--labels` or a matching `--embedder` is refused. In the library,
  `CalibrationRepository.import_bundle(path)` needs `labels=` and `embedder` (or `make_embedder=`)
  for a v2 bundle. Legacy files need neither and still import unbound. The lite fit now also
  refuses a labelled set that repeats a query.

* Upgrade note for calibration fitting (#1106): when rounding the midpoint down to the 0.001 grid
  would land on or below the unanswerable ceiling (a clean gap under about 0.002), the fitted
  threshold now sits strictly above the ceiling and at or below the answerable floor. It used to
  round down onto or below the ceiling, which confirmed the unanswerable samples sitting there.
  A v2 bundle fitted before this change on such scores re-derives a different threshold, so
  `recall calibration import` refuses it ("threshold disagrees"); recalibrate instead.

* **BREAKING: `RECALL_OIDC_JWKS_REFRESH_SECONDS` above 3600 refuses, naming the
  variable.** Every `as_of` tool argument without an offset is read as UTC, as
  `recall_reasoning_query` already did. Set a refresh of at most one hour, and pass `as_of` with an
  offset if it means local time.

* **BREAKING: an explicit glob index skips vendored folders.** `recall index` with a glob
  now prunes `.git`, `.venv`, `venv`, `node_modules`, `site-packages` and `__pycache__`, as the
  default walk does, so files inside them are no longer indexed. `recall check`, `fix`, `lint` and
  `rewrite` still walk them.

* **BREAKING: `recall quickstart --existing-dsn` no longer migrates an older install's
  `chunks` table.** Run `recall schema apply` on it first; the stack quickstart provisions itself
  still migrates. `recall demo` refuses `--table chunks`, and `recall demo` and `recall code`
  refuse while a source policy is configured.

* Upgrade note (#1149): `recall forget` and `recall_forget` refuse a name that matches more than
  one stored source, and list the exact names to pass. A tenant built as
  `docs/FIRST_CALIBRATION.md` describes stores each memo under its `recall index` path and its
  generation `file://` URI, so the short name (`notes.md`) is refused there; a script that forgets
  by it now exits 1. The forget help says so.

* **A single-tenant (stdio) server refuses a `tenant` argument that names another
  tenant**, as the authenticated path does; it used to ignore it and act on its own tenant.
  `RetrievalOverloaded` now reaches the client as a structured tool error with `reason` and
  `retry_after_seconds`, and an OIDC issuer whose `iss` ends in `/` is accepted with or without
  the slash.

* API correction for the trust failure codes: with `RECALL_DEPENDENCY_INVALIDATION=enforce`, a
  dependency projection read that raises is now `DEPENDENCY_UNAVAILABLE`, refused under every
  policy, instead of `DEPENDENCY_GRAPH_NOT_READY`. A generation with no projection is still
  `DEPENDENCY_GRAPH_NOT_READY`. Automation that retried on the second code for an outage should
  retry on the first.

* **PostgreSQL generations now refuse by name, as Lite does, a strict search naming an entity-like
  term absent from the generation's vocabulary** (`unknown_term`). This changes verdicts: it is on
  by default and `RECALL_UNKNOWN_TERM_GATE=0` disables it. Each `calibrate()` fit also measures
  synthetic near-miss coverage, stored as an audit event and reported on search results as
  `calibration_coverage`, and in `recall_calibration_status` as a new `near_miss_coverage` key and
  a coverage line appended to `message`; it never gates. Measuring it embeds up to about twice as
  many probe questions as the fit has answerable ones, which a hosted embedder bills.

* **`recall_reasoning_query` answers with dates by default.** The new `dated` answer profile
  gives the reader the question's date (`as_of`, else now), each evidence item's date
  (`valid_from`, else the chunk's first write) and a fixed set of reading instructions after the
  unchanged safety prompt. On 120 LongMemEval-S questions accuracy rose by 0.108 (95% CI 0.033 to
  0.183), and on LoCoMo by 0.185 (0.150 to 0.221). `RECALL_REASONING_ANSWER_PROFILE=plain`
  restores the previous prompt; an unknown value stops the MCP server and the CLI naming the
  variable. The profile is recorded in the response diagnostics.

* **numpy is a core dependency** (`numpy>=1.26`). A Lite store keeps its vectors in one numpy
  matrix, and pgvector 0.5.0 no longer installs numpy, so a core-only install failed on its first
  lite write.

* Every FastEmbed embedding profile now records the installed `onnxruntime` and `tokenizers`
  versions in its `dependencies` (`onnxruntime-gpu` and the other builds are named in the value), on
  the registered and the unregistered construction path alike. Before this an upgrade of either with
  fastembed unchanged, such as onnxruntime 1.30.0 to 1.31.0, left the profile fingerprint
  byte-identical, so the embedding cache, the index skip guard and the v1 calibration binding reused
  vectors computed by the old runtime or tokenizer. Every FastEmbed fingerprint changes once: the
  embedding cache re-embeds once, and existing FastEmbed index fingerprints and v1 calibration
  bindings need rebinding. Hosted and sentence-transformers profiles are unchanged.

* **Three identities move once.** An `st:<model>` embedder built from a local
  directory or a pinned revision now fingerprints the weights it loaded, so its fingerprint
  changes once. Hugging Face artifact digests use a versioned framing for new builds (the
  enterprise artifact digest is unchanged). Document extraction keeps complete, bounded text and
  its identity moves to v3, so earlier extraction results are recomputed.

* **Numbers with thousands separators match as numbers.** `1,500` is read as 1500, not
  1.500, and `1,234,567` as one number, on the indexed and the query side alike; any other comma
  stays decimal (`0,500` is 0.5). The structured document version moves to
  `table-row-groups-v2`, so the next `recall index` re-extracts every file and a new generation
  re-chunks (its pipeline fingerprint changes). Until a corpus is re-indexed, grouped figures in
  its tables get no exact-match boost.

* **Generation builds chunk Python files by symbol and anchor each chunk to it.** The `code` chunker
  is now `recall.index.CodeChunker`: a `.py` file splits on its functions, classes and methods, and
  each chunk carries `metadata["code_anchor"]` (`repo`, `file`, `symbol`, `code_sha`); a file that
  does not parse, and every other file, is chunked as before. The chunker version moves to 2, which
  changes the pipeline fingerprint, so a code tenant re-chunks on its next build. Text tenants are
  unaffected.

* **Voyage calls no longer import torch.** Embedding, contextualized embedding and reranking talk
  to Voyage through RE-call's own HTTP client (`recall._voyage_http`), which reproduces the
  SDK's requests and responses; `import voyageai` pulled in `transformers` and `torch` wherever
  they were installed. Measured on a host with torch: 46 s to 1.3 s and 559 MB to 52 MB to a
  constructed embedder. The `voyage` extra now declares `requests>=2.31`; `voyageai` stays
  installed because its version is part of every Voyage profile's identity. The multimodal
  embedder still uses the SDK.

* **A trusted search on the generation store makes fewer round trips.** Six statements per search
  instead of nine (one `set_config` for HNSW tuning, a cached generation binding and newest
  `indexed_at` per generation and corpus fingerprint); median 26.7 ms to 21.0 ms on one measured
  tenant. One `trusted_search` embeds each distinct query text once across its expansion
  re-searches; `recall_evidence` writes evidence cards on the store's own connection instead of
  opening a new one per call; a supersession `recall_related` reads no corpus when the seed has no
  edges; the atomic rescue parent costs zero or one query
  (`GenerationStore.scored_chunk_for_query`). The in memory evidence card store that
  `recall_evidence` filled for the server's life is gone.

* **Generation-scoped dense search is exact by design.** `GenerationStore.query_dense` now scans
  the active generation exactly instead of walking the shared HNSW index, unless
  `RECALL_GENERATION_DENSE_SEARCH=hnsw`. On a copy of a production table (753k rows across many
  tenants and retained generations), the filtered HNSW walk returned 0.875 of one tenant's true
  top 20 at the default tuning and 0.918 at the maximum `ef_search`, while the exact scan took 50
  to 276 ms. Production was already served the exact plan, but only through a cached generic
  plan; a planner statistic could have switched it to HNSW silently. Results now equal the exact
  scan's by construction. `RECALL_HNSW_EF_SEARCH_FILTERED` and
  `RECALL_HNSW_ITERATIVE_SCAN_FILTERED` now affect generation-scoped search only with
  `RECALL_GENERATION_DENSE_SEARCH=hnsw`. That value ignores case and surrounding spaces, and empty
  means `exact`; anything else refuses MCP server startup, naming the variable.
  `scripts/check_hnsw_recall.py` measures the `hnsw` path whatever the variable says.

* **`recall_apply_fact` no longer reads every fact current in the tenant.** On a ledger with a
  key-scoped read (lite and PostgreSQL), the controller decided on the claim's conflict key but
  first read and discarded the tenant's whole `current()`, which decoded every current fact. The key
  read is now the read a write fails closed on, so a ledger that cannot answer it still refuses with
  `ledger_unavailable` and appends nothing, and an apply no longer grows with the number of facts
  current. A ledger without a key-scoped read is still read through `current()` first.

* **A generation build refreshes planner statistics.** `GenerationManager.build` ends with a best
  effort `ANALYZE` of `recall_chunks_v1 (tenant_id, generation_id)`, so validation, calibration and
  serving plan against the new generation's real row count (estimated 1 row before, 5,026 of 5,176
  after, in the measurement); it adds about 267 ms to a build and never fails one.

* **The `re-call` skill focuses on applying evidence.** The skill shipped with the Claude Code and
  Codex plugins follows a two call discovery and source scoped evidence path, and carries a
  `references/tool-routing.md` map of every tool; `recall setup` now installs the whole skill
  directory, not only `SKILL.md`.

* **The sdist holds only what a build needs.** It is now built from an allowlist: the shipped
  packages, the plugin trees, the README, the changelog and the licence files. From 0.11.0 to
  0.14.0 it packed every tracked file, research traces included (91 MB against a 3.5 MB wheel). A
  wheel built from the new sdist is byte identical to one built from the tree. The sdist no longer
  contains `tests/` or `docs/`.

* **Prompt time memory hits carry the dates each memo states about itself.** The `UserPromptSubmit`
  hook starts each hit with a stamp such as `[written 2026-09-24; modified 2026-09-24; corrected 3x,
  last 2026-09-25]`, or `[undated]`, and the block states today's date. Dates come only from the
  file name, the frontmatter `valid_from` and `modified`, and dated correction markers; dates in the
  body and file modification times are never used.

* **The prompt-time hook no longer re-reads the whole memo store on every prompt.** Each
  memo's parsed result is cached by file name, modification time and size, so only changed memos
  are read again. (The PR measured 1.2 to 2.8 s per prompt before on about 1,350 memos.)

* **`recall lint` warns `closure-marker-unlinked` only when the marker's sentence names a memo.** A
  "replaces" or "supersedes" now needs a memo reference (`[[link]]`, `](name.md)` or a bare
  `name.md`) in the same sentence, and a marker inside a reference is skipped. A memo that only says
  "deprecated", or describes its successor without naming it, is no longer warned about.
  `CLOSURE_MARKERS` and `recall check` are unchanged.

* **Importing one `recall` module no longer imports the whole package.** `recall/__init__.py`
  resolves its re-exports on first access (PEP 562), so importing a module such as `recall.errors`
  no longer loads about fifty modules, psycopg and pgvector (about 1.2 s). `__all__`, `__version__`
  and `recall.<submodule>` access are unchanged.

* **`recall_search` advice lets a superseded or expired hit answer a question about the past.** When
  a `superseded` or `expired` hit scores at or above the calibrated threshold, the advice ends with
  a note: for a question about an earlier time, answer from that hit, cite its `chunk_id` and say it
  no longer holds. The superseded advice now says to rely on the current version for the present
  state.

* **The `recall_search` description and its citation advice no longer name `recall_evidence`.** A
  tool named there was called by small models on nearly every search, abstentions included; what
  `recall_evidence` adds is stated in its own description.

* **`recall provenance current` lists what `recall_current_facts` lists.** Its JSON gains `sources`
  and `served_state` (`unchecked`, since the CLI reads the ledger without a store), cites the card
  of every memo that restated a fact, and moves a fact that conflicts with another, with no
  supersession between their memos, from `facts` to `contested`.

* **Forgetting a memo keeps retired what it superseded, in the document graph as in the fact ledger;
  the new `recall withdraw` / `recall_withdraw` gives it back** . A delete used to remove a memo's
  `supersedes:` claim with its chunks, so the memo it replaced was served as current again (a
  privacy forget of "moved to Rome" brought Paris back, and forgetting the middle of a chain left
  two current versions), while the fact ledger already kept it retired. Every delete now writes a
  supersession record (names and dates, no text) to the audit ledger in the same transaction:
  `recall_forget`, `recall forget`, the lite memo tools, `GenerationManager.forget` on a generation
  tenant, the indexer's prune of a file gone from disk, and a source a promoted generation leaves
  out all keep the memo's claims standing as a ghost while no memo by its name is indexed. Withdraw
  voids them and splices the chain; in the ledger it appends a `withdrawn` event (migrations 0032
  and 0033) that also undoes the supersession the fact made. **Deploying needs
  `--with-migrations`.**

* The deterministic proposal rules behind `recall reasoning proposals` and `recall_rewrite_plan`
  pair memos by different keys. A `status:` or `verdict:` line names a state, not a decision
  subject, so two unrelated memos that both say "Status: done" are no longer paired, and a memo
  whose only such line is a status now takes its file name (without folder or version) as its
  subject, which the repeated-subject and contradictory-windows rules group by (so `flag_v1.md`
  "Status: enabled" and `flag_v2.md` "Status: disabled" are now compared). A version is `v` and
  digits after a separator, so `ipv4.md` and `ipv6.md` are not two versions of one memo. The
  repeated-subject rule proposes only when both memos are dated and the later one starts strictly
  later. Temporal ordering now groups by the file name without its version, in its folder, so it
  pairs a file's versions whose decision lines are worded apart, and it no longer proposes again
  an edge the repeated-subject rule proposes. The Session 3 control artifact drops its two
  `temporal_ordering` proposals (referrals 4 to 2), and every other proposal id is unchanged.

* **The deterministic proposal rules read a folder as the scope of a name.** A version series is
  one folder's files (`a/plan_v1.md` and `b/plan_v2.md` are no longer two versions of one plan),
  and a decision subject, or the file name a memo with no decision line falls back to, is shared
  only inside one folder, so two folders' status-only `decisions.md`, or two teams'
  `decision: retention`, are neither superseded nor contradicted by each other. Within a folder
  the rules pair more in two places: `plan_V2.md` is a version, as `plan_v2.md` is, and two
  memos with the same start now both get a later third as successor instead of one of them.
  Two memos that share only a file name are proposed by temporal ordering (0.64) rather than as a
  repeated decision subject (0.72). When the version and date rules emit exact opposite pairs,
  the version proposal is `requires_review` and both proposals say the two disagree; a
  disagreement across a longer chain is not detected. Version-only filenames such as
  `a/V1.md` and `b/V2.md` also retain their folder scope despite their empty versionless base.
  The rules' revision is now `session3-v3`, which changes every deterministic proposal
  id; the Session 3 control artifact keeps its six proposals and its scores under new ids.

* **A successor hides what it supersedes only while the successor itself is valid.** A memo
  `supersedes:` another from next month leaves it current until then, an expired time-bounded
  successor gives its predecessor back, and a correction for 2020 to 2022 leaves today's memo alone;
  a successor whose window cannot be read still applies at every instant. The same rule holds in the
  fact ledger, where a successor now hides the ASSERTIONS recorded before it, so a value asserted
  again after its successor (Paris, Rome, Paris) is current again, and in memo-level retirement of
  stated facts, which also follows the chain search follows. Search, `recall_current_state`, graph
  expansion, related evidence, the reasoning graph and planner, the semantic graph and the
  dashboard's corpus page now resolve `supersedes:` with one rule
  (`recall.supersession.ReferenceIndex`): a reference naming a folder by its root-relative path, any
  reference by its stem, case-insensitive and NFC, a self-claim dropped, and two roots holding one
  path kept apart. A bare name is never matched by path, so several files sharing its stem stay
  ambiguous. Semantic lint folds references the same way but matches by stem alone; `recall lint`
  and the dashboard's graph and triage pages keep their own matcher. A low-scoring successor whose
  dependency is invalidated is no longer promoted to `ok`. In dependency invalidation each root's
  copy of a path is its own document, and a `depends_on` reference resolves to the dependent's own
  root's copy first, else to the one copy outside an upload staging root; several such copies, or
  only an upload's, leave it unresolved, which invalidates the dependent. A second value of a
  set-valued predicate such as `email` is no contradiction, while a fact declaring a cardinality its
  rival does not share still conflicts; facts are NFC-normalised when built; an authored link can
  supersede an expired or future value it overlaps; and a value asserted again that names a
  successor of its earlier assertion is recorded, not dropped as a DUPLICATE. New API:
  `SupersessionGraph` with each store's `supersession_graph()`,
  `recall.supersession.store_supersession_graph` and `stored_supersession_graph`,
  `AtomicFact.cardinality` and `recall.provenance_controller.predicate_cardinality`.

* **The supersession arbiter checks direction with the model.** A pair that passes the gate gets a
  second question, which note holds the more current version, and is proposed only when the model's
  answer, backed by a verbatim quote, matches the metadata's newer note. Direction from `modified:`
  stamps put living memos backwards: on one memory store, 9 of 99 directed pairs. The check stopped
  8 of those 9 and dropped 1 of the 90 correct pairs, for one extra call per proposal.
  `RECALL_ARBITER_DIRECTION_CHECK=0` turns it off. Cached answers from earlier runs stay valid.

* **`supersedes:` holds several references.** One memo may replace two: write `supersedes: [a.md,
  b.md]`, a block sequence (`supersedes:` then `- a.md` lines), or the key repeated, as Validity
  Frontmatter 1.0 section 5 allows. Every reader sees every reference: the store's supersession
  scan, the reasoning graph, current state, `lint`, `rewrite verify`, `lint --fix`, `rewrite apply`
  and the supersession arbiter. Before this, a block sequence read as "supersedes nothing", a
  repeated key kept only its last line, and a memo that already declared one edge refused a second.
  A memo that declares one reference keeps the plain string it always had, so existing chunk
  metadata does not change.

* **A `supersedes:` reference resolves the same way in every layer.** Search resolves a reference
  that names a folder by its path, and a bare name only when no other memo shares it; `recall
  rewrite`, `recall lint`, `recall lint --fix`, the dashboard editor and its review queue now use
  the same rule (`recall.supersession.resolve_reference`). So `supersedes: a/notes.md` is no longer
  an error beside `b/notes.md`, `ambiguous-supersedes-target` is reported only when search finds the
  reference ambiguous, `recall rewrite` lists the candidates when it refuses a shared bare name, and
  `plan_rewrite` refuses a value that names more than one memo before it is stored. The cycle check
  keys a memo by its path where another memo shares its name, so a memo superseding its namesake in
  another folder is no longer refused as superseding itself, and a chain through two same-named
  memos is no longer reported as a cycle. A flat corpus keys and names every memo as before. The
  review queue keys a claim the same way, so claims about `a/notes.md` and `b/notes.md` are two
  items and rejecting one no longer hides the other; a rejection recorded under the old file name
  key still applies.

* **An agent can ask which memo a `supersedes:` reference names before it writes it.** The new MCP
  tool `recall_resolve_reference` answers by search's own rule on the served index: `resolved` with
  the exact value to write, `ambiguous` with the candidates, `dangling` or `self`. The
  `recall_index` receipt lists stored references that name more than one memo; it is advisory and
  runs after the index has committed. Under a source policy only readable memos are named or
  counted, so neither reveals that an unreadable memo exists. The re-call skill routes the tool.

* `RECALL_TRUST_MODE=development` under `RECALL_ENV=production` now logs a warning naming both
  variables when the policy is resolved (at MCP server startup, and on a `recall` search); the
  relaxed gate is still honoured. An unknown `RECALL_DEPENDENCY_INVALIDATION` value is now refused
  when the MCP server or a `recall` command starts, instead of on the first search.

* **A stdio server ignores a leftover `RECALL_AUTH_TOKENS_FILE`**, with a warning, instead
  of refusing to start under `RECALL_ENV=production`; HTTP still refuses it in production. The
  DNS rebinding allowlist is the lowercased host of `RECALL_AUTH_RESOURCE_URL`, with or without
  its default port, and the new `RECALL_ALLOWED_HOSTS` adds `host[:port]` names for an in-cluster
  service or a proxy that rewrites `Host`; a malformed entry refuses at startup.

* **The installers check their prerequisites before writing anything.** `recall wizard`
  and the desktop installer first check for the Microsoft Store Python, Docker, Docker Compose v2
  (at least 2.3.3), virtualization and RAM, with no network call; an unreadable answer does not
  block, and an install onto an existing database skips the Docker checks. A set
  `RECALL_EMBED_PROFILE` now reaches every registered server block. `recall setup --lite` with
  neither `--memory` nor `RECALL_INDEX_ROOT` refuses the home folder or a filesystem root.

* **Reasoning queries see more of the graph and stay in their source.** The temporal graph
  budget is 12 nodes instead of 8 (the 8 trusted seeds used to fill it), and it is also the
  planner's evidence cap for temporal queries. A source-scoped reasoning query no longer admits
  graph neighbours from other sources. The desktop compose stack keeps the paid answer provider
  opt in (`RECALL_REASONING_ANSWER_ENABLED`, default 0).

* **`recall setup` withholds the two heaviest local models on machines under 8 GB of RAM.** The
  bge-large embedder (~1.2 GB) and the bge reranker (~1.1 GB) stay in their menus but cannot be
  picked when total memory is under 8 GB, or when it cannot be read, and the note says which. The
  ms marco reranker and bge-base stay selectable. Picking a withheld embedder asks again rather
  than falling back to `hashing`. An 8 GB machine counts as 8 GB although its OS reports a little
  less (`RAM_REPORTING_SLACK_BYTES`, 1 GiB). This brings back `COMFORTABLE_RAM_BYTES` in
  `recall.wizard.probe`, removed below as unused, now read by `heavy_local_models_are_feasible`;
  `HardwareProbe` gains `total_ram_bytes`. The 4 GB floor, where the install is refused, is
  unchanged.

### Removed

* **The `bench` and `finetune` extras are gone.** `bench` installed `mem0ai==2.0.13`, `pyarrow` and
  the OpenAI SDK for the repository's own benchmark harnesses, which the wheel does not ship, so
  nothing installed from PyPI used them. `pip install "recall-rag[bench]"` now installs no extra
  packages, with a warning from pip. A benchmark run installs those packages itself;
  `docs/DEPENDENCIES.md` gives the command. The `finetune` extra is gone for the same reason: it
  served only one of the repository's benchmark studies, which now installs the `rerank` extra.

* **BREAKING: the benchmark service package `recall_aml` is no longer distributed.** The wheel
  and the sdist no longer carry `recall_aml`, the `hosted` extra or the `recall-hosted` console
  script, which served one benchmark deployment and are not needed to use RE-call. No shipped
  module imports it, and its source stays in the repository. `pip install "recall-rag[hosted]"` now
  only warns that the extra does not exist. The `voyage` extra now declares Pillow, which
  `recall.multimodal` uses and which only `hosted` declared; Voyage already installed it.

* **The QNLI entailment judge is gone (breaking).** It was an optional, off by default stage that
  demoted hits a `cross-encoder/qnli-distilroberta-base` model judged as not answering the query.
  Measured as an evidence admission stage on a coding retrieval screen of 2026-09-19 it cut present
  complete coverage from 0.92 to 0.42 and MRR from 0.50 to 0.36, and raised Search p95 from 0.5 s to
  37 s, and no deployment ran it by default. Removed with it: `recall.entailment`, the `recall
  search --entail` flag, the setup wizard's judge question, the desktop app's "Local entailment
  judge" option, the `entail` extra, the `RECALL_ENTAILMENT`, `RECALL_ENTAILMENT_MODEL` and
  `RECALL_ENTAILMENT_REVISION` variables, the `not_entailed` verdict, the `entailment` key in
  per-stage timings, the `entailment=` parameter of `trusted_search` and of the LangChain and
  LlamaIndex retrievers, and the `recall.eval` LoCoMo entailment sweep. **A configuration that still
  sets `RECALL_ENTAILMENT` to anything but a false value now refuses**, naming the variable, at
  `recall search`, `recall demo`, `recall code`, `recall quickstart` and MCP server startup, and
  `recall setup` and `recall wizard` refuse to rewrite a `.env` that still holds it, because
  silently dropping a stricter filter would widen what that deployment is served. A value that is
  neither true nor false refuses too, as it did before. To upgrade, delete the `RECALL_ENTAILMENT`
  line from your `.env` or environment, or set it to `0`; `RECALL_ENTAILMENT_MODEL` and
  `RECALL_ENTAILMENT_REVISION` are ignored and can be deleted. A false value (`0`, the value `recall
  setup` used to write) or an unset variable is accepted. `pip install "recall-rag[entail]"` now
  only warns that the extra does not exist and installs nothing extra; install `[rerank]` if you
  need `sentence-transformers`. Committed result artifacts that measured the judge are kept
  unchanged.

* **pypdf is no longer installed by the `documents` extra.** It was never imported: PDF text has
  always come from pdfplumber, which does not depend on it. It stayed only because a capability
  check confirmed it was present, and 6.16.1 carried eight denial-of-service advisories
  (CVE-2026-102993 to CVE-2026-102999 and CVE-2026-103000). The capability check and the optional
  import contract drop their pypdf row (both already checked pdfplumber), and the generated
  Dockerfile's post-install import now asserts `pdfplumber` instead of `pypdf`, so a missing
  `documents` extra still fails the image build. Nothing extracted changes.

* **Unused definitions that nothing in the tree referenced:** `PerformanceTrace.set_if_absent`
  (`recall.observability`), `RuntimeSecretState` (`recall.ops.secrets`), the `BaseState` type alias
  (`recall.dependency_invalidation`), and the `COMFORTABLE_RAM_BYTES` constant
  (`recall.wizard.probe`). The constant was documented as withholding heavier install options
  below 8 GB of RAM, but no code ever read it; only the 4 GB `MIN_RAM_BYTES` floor is enforced.

### Fixed

* **A memo pruned from disk no longer loses its facts when another memo is forgotten (#1244).** A
  forget counted every memo the store no longer served as gone, so forgetting one memo retracted for
  good a fact that a memo deleted from disk also stated, and restoring that file did not bring it
  back. The indexer's prune now leaves an audit record of the chunk ids it removed
  (`prune_source_chunks`, ids only), and a forget keeps a card whose chunk was last pruned as
  evidence: the fact is hidden while the memo is away and current again when it returns. A forget
  that names the pruned memo still forgets it. Memos pruned before this release have no record and
  still count as forgotten. A bare root-relative name forgets a pruned memo only when it names that
  memo and no other. A forget deletes only the receipts that name an erased memo as a whole value,
  by name or by absolute source, so forgetting `x.md` no longer deletes a receipt that names
  `notes/x.md`, and a card erased by its chunk while another root still serves its name keeps the
  namesake's receipts. The prune takes the fact ledger's erasure lock with the indexer's own
  environment. `recall forget --help` and the `recall_forget` description say that a memo pruned
  from disk counts as surviving.

* **Applying a fact on a generation store no longer refuses every evidence card.**
  `GenerationStore.generation_id` returned `"legacy"`, so `recall_apply_fact` built its controller
  for a generation that does not exist and refused each card as `GENERATION_MISMATCH`. It now names
  the generation the store reads (pinned, fixed, else active), and MCP search reads it inside the
  search's own snapshot, so `index_generation` always names the generation the hits came from.
  `recall_current_facts` reports `generation_id: null` before any generation is promoted. Nine
  inherited methods that address the legacy chunk table (`migrate_schema`, `delete_tenant_data`,
  `delete_sources_across`, `upsert_sparse` and others) now refuse by name on a generation store
  instead of failing in SQL, and `recall-enterprise readiness` builds its embedder as the server
  does.

* **`recall_apply_fact` reads one generation for the whole call**, so a promotion that
  lands mid-call no longer refuses a valid card as `GENERATION_MISMATCH` or records a fact under a
  generation other than the one its content was checked in.

* **Forgetting a memo retracts the facts it was the only evidence for.** `recall_forget`, `recall
  forget` and the lite memo tools append a `retracted` event (`SOURCE_FORGOTTEN`) for each fact
  every one of whose evidence cards names a forgotten memo, so it leaves `recall_current_facts`; a
  fact with a surviving memo stays, and a superseded fact never becomes current again.
  `ForgetResult.facts_retracted` counts them, and is -1 with a warning when the retraction failed
  (running the forget again completes it). The value stays in the append-only ledger and in the
  evidence cards, as the `recall forget` help and the `recall_forget` description now say. Migration
  0026 admits the event; a lite ledger is rebuilt in place on first use. **Deploying needs
  `--with-migrations`.**

* **A fact whose memos are no longer served is not current.** A memo pruned from disk or left out of
  a promoted generation hides its facts from `recall_current_facts` and from the conflict check of
  `recall_apply_fact`, and they return with the memo after a `generation rollback` or a restored
  file. Nothing is written to the fact ledger.

* **`recall generation gc` retracts for good the facts no remaining generation can bring back.**
  When gc deletes the last generation holding every memo behind a fact, it appends `retracted`
  events coded `SOURCE_REMOVED` and `recall generation gc` prints how many; a failed retraction
  never fails the gc, and the next gc completes it. Migrations 0027 and 0028. **Deploying needs
  `--with-migrations`.**

* **`recall generation gc` no longer retracts a fact that a remaining generation
  still serves**, which happened when a manifest named the memo by a different relative path. An
  indexed file replaced by a directory is now pruned, so its old rows stop being searchable.

* **Withdrawing a fact's first memo no longer gives back what a forgotten second memo retired.**
  A fact stated by two memos is one application recorded APPLIED and one recorded DUPLICATE, and
  projections listed only the APPLIED one. Forgetting the second memo and then withdrawing the
  first made the value the fact superseded current again, where the other order kept it retired.
  When the application a DUPLICATE repeats is withdrawn, the DUPLICATE now stands in for it, with
  its supersession and at its point in the ledger, so it hides exactly what the withdrawn one hid
  (`recall.provenance_controller.applications`), on PostgreSQL, lite and in memory, and in the
  current-facts tables. A retraction needs no stand-in: it takes every application of the fact.

* **A request id names one application.** A request id already used for another fact, or for the
  same fact on other cards, was answered allowed `DUPLICATE` with the earlier event and recorded
  nothing; it is now refused `REQUEST_ID_REUSED` and not recorded, while the same request sent again
  is still an idempotent `DUPLICATE`. A request id of a form the ledger mints for its own events
  (`<id>:supersession`, `retraction:<event id>`, `stated:<hash>`) is refused `REQUEST_ID_RESERVED`:
  PostgreSQL, SQLite and lite answered it `DUPLICATE`, and the in-memory ledger appended a second
  row under it. Neither code is ever written to the ledger, so no migration is needed.

* **A memo that states a fact through a DUPLICATE is one of its sources.** A new value whose memo
  links it now supersedes the fact, where it was refused `CONTRADICTION_WITHOUT_SUPERSESSION`, and
  `recall_current_facts` cites in `evidence_card_ids` the live cards of every application of a
  fact, as `sources` already did, so a first memo the store no longer serves is no longer cited.

* **An empty validity window is invalid metadata.** A memo whose `valid_from` is after its
  `valid_until` is verdicted `invalid_metadata`, as Validity Frontmatter 1.0 requires (test vector
  4), where search reported `expired` or `not_yet_valid`. `recall index`, generation builds and the
  lite refresh refuse it as they refuse a malformed date, `recall lint` reports it as
  `invalid-date`, and the lite memo writer, `recall rewrite apply` and the dashboard refuse to write
  one. A one-day window (both keys the same date) stays valid all day.

* **A fact applied under several requests is listed once.** Applying a fact that is already in
  force records a DUPLICATE event, and `recall_current_facts`, `recall provenance current` and the
  controller's conflict check listed that event beside the original, so the fact appeared once per
  request. Worse, a replacement that linked the original's evidence was then refused with
  `CONTRADICTION_WITHOUT_SUPERSESSION`, because the one fact counted as two conflicts. The current
  and candidate projections now skip DUPLICATE events on every ledger (PostgreSQL, SQLite and in
  memory); the events stay in the ledger.

* **A generation rebuild no longer re-dates the passages it rewrites (#835).** A generation-backed
  store served `indexed_at`, the build that wrote or copied a row, as every hit's
  `first_indexed_at`, and dated supersession edges the same way, so `known_as_of` replay and the
  dated answer profile treated the last rebuild as every passage's first write. Every hit path and
  supersession edge now reads the stored `first_indexed_at`. A build that rewrites a source, because
  its bytes changed or the pipeline fingerprint moved, now gives each chunk the earliest
  `first_indexed_at` any active, ready or retired generation holds for the same source and chunk
  ordinal; an ordinal none of them holds is dated at the build. Rows an earlier rebuild already
  stamped with its build time are not repaired: a later build corrects one only while a generation
  written before that rebuild is still retained (by default `gc` keeps the two most recent retired
  generations and any younger than seven days), and after that it carries the build time forward. No
  backfill ships with this change. A source whose bytes are unchanged but which a changed chunker
  splits into more chunks gives its new ordinals the earliest `first_indexed_at` held for those
  bytes.

* `recall forget` (and `recall_forget`) on a generation tenant without the enterprise
  control-plane tables no longer logs an ERROR and warns that the erased text "may be restored".
  `recall schema apply` does not create the migration outbox, so there is nothing pending to
  scrub; the scrub now reports 0 there.

* `recall doctor` on the generation route (`RECALL_ENV=production`, or
  `RECALL_INDEX_MODE=generation`) judges a tenant with no legacy rows by its active generation,
  and reports that generation's calibration status from the database, the one the server serves
  by, instead of `calibration.json`. It used to FAIL "holds NO chunks" on such a tenant while it
  served trusted answers. The legacy route is unchanged.

* `recall calibration auto` after a forget now names the calibration the forget superseded and
  the labelled refit (`recall calibration calibrate --generation ... --publish`), instead of
  reporting that no certified calibration was ever published.

* Calibration fitting (#1106) now refuses a sample that is not a finite number. A NaN top cosine,
  which a zero-norm query vector produces, used to move the fitted threshold silently.

* **A non-finite calibration value cannot certify an answer.** The trust gate treats
  a non-finite threshold as low confidence (a NaN threshold verdicted any finite score `ok`);
  `Calibration` refuses a non-finite threshold or a non-positive scale, and maps a non-finite
  cosine to 0.0. Calibration JSON with an enormous sample count degrades to unknown instead of
  raising `OverflowError`.

* **`recall calibration served-gap` refuses inputs that invert it.** A negative or NaN
  `--tolerance` is refused, and the report is withheld when a promotion lands mid-run.

* **`recall setup` no longer drops an existing table it could not see into.** It counted
  the rows of an existing relation, and dropped it when the count was zero, although rows hidden by
  forced row-level security, or committed after the count, were still there; recreating a relation
  also lost its explicit serving grants. Setup now refuses an existing relation of another
  dimension before any destructive step and names a matching embedder or a fresh target.

* **`recall setup` and `recall wizard` keep what
  they did not write, across reruns and failures.** A rerun or a failed start no longer removes
  other projects, replaces an existing serving route, or drops service environments and image
  recipes. `recall wizard` no longer rebuilds the `# recall setup` block of `.env` from
  `RECALL_DSN` and `RECALL_EMBEDDER` alone, which deleted the provider keys and the other managed
  settings. A resumed run checks that a recorded promoted generation still exists. Uninstall
  removes only this install's registrations and only a `Dockerfile` it wrote, and keeps the
  `recall setup --lite` server. Setup no longer imports project-local hook modules, ingests
  another project's memory, or ignores the selected database and table; refuses dotenv values
  holding a line separator; refuses a missing embedder or `mcp` extra before provisioning; keeps
  the pre-RE-call `~/.claude.json` backup once and never replaces it; reclaims unfinished
  generations after a failure and prints recovery commands that work; and `recall index` and
  `recall lite refresh` print their refusals instead of a traceback.

* **`recall doctor` and server registration agree with the setup they check.**
  `recall doctor` handles a malformed client config and equivalent project paths, and reports the
  relation PostgreSQL actually resolves. MCP registration pins the selected table, `chunks`
  included, setup forwards a custom table, and registering without the `mcp` extra is reported as
  an install failure naming the extra. The calibrated server block pins
  `RECALL_INDEX_MODE=generation` and sets `RECALL_INDEX_ROOT` to the memory folder.

* **An empty `RECALL_SERVING_DSN` falls through to `RECALL_DSN` in the CLI**, as it does in the MCP
  server; the wizard writes it empty into every server block. `recall wizard` refuses a global
  `--embedder`, `--serving-dsn` (`--dsn`) or `--migration-dsn` it would ignore. On PostgreSQL,
  forget and withdraw look up only the named sources instead of listing every source of the tenant.
  The desktop configuration page's SPLADE check probes only the hardware and CUDA memory it reads,
  not Docker, WSL and `systeminfo`. The `recall index --glob` help no longer offers `**/*.py` for
  code chunking, which never applied there; it names `recall generation build --chunker code`. Setup
  matches an existing Claude Code project entry only when its last folder name matches the
  project's, so a differently named junction or symbolic link to the project is no longer found.

* **MCP servers registered by `recall setup` start under a client that passes only the registered
  environment.** On Windows such a launch lost the user site-packages (`No module named
  'recall_mcp'`) and the socket stack (`WinError 10106`). Each registered entry now carries
  whichever of `APPDATA`, `LOCALAPPDATA`, `SystemRoot`, `TEMP`, `TMP`, `USERPROFILE`, `HOMEDRIVE`,
  `HOMEPATH` and `HOME` are set, plus `PYTHONSAFEPATH=1`, and never `PATH`.

* **Everything the MCP server builds reads its settings
  snapshot.** The dual-write shadow embedder, an env-less `index_memory`, the lifespan and indexing
  routes, Voyage reranking and the Agent SDK's paged evidence used the process environment, so a
  key resolved from Secrets Manager (`VOYAGE_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`)
  could be missing or different there.

* **A refused write gives back its idempotency reservation.** An erasure refused
  before its first write (no sources, a policy or tenant refusal, an ambiguous name) and a
  `recall_apply_fact` that raises (a busy lock, for example) release their reservation, so a retry
  is not told the change "may have committed". Startup refusals after the schema check close the
  limiter, store and registry. A token in its last clock-skew window is no longer validated and
  then refused.

* **On PostgreSQL a forget waits for at most one chunk of a stated-facts reconcile.** The reconcile
  holds the erasure lock per 100 statements, re-checking which memos are still served, where a
  forget waited for a whole first activation and gave up after 300 s. The lock's session sets its
  own lock and statement timeouts. Each hold also ends once it has run 30 s, after the statement in
  hand, so a large replay ledger no longer holds the lock past a forget's wait.

* **A forget reads chunk ids, not chunk texts, while it holds the erasure lock (#1273).** Finding
  which chunks it erases, and which forgotten sources are still served, took one full-text read per
  source per store; it is now one ids-only read per store. Checking afterwards which cited chunks
  are gone took one text read per chunk and is now one read per store. The forget decides exactly
  as before.

* **A local fastembed model no longer breaks when Windows cleans the temp directory.**
  fastembed's default cache is `<temp>/fastembed_cache`. Windows cleanup can empty it while
  leaving the download metadata, and every later load then failed with `NO_SUCHFILE` instead of
  downloading again. The embedder, the late-interaction reranker and the desktop self-test now use
  the platform cache directory; `FASTEMBED_CACHE_PATH` still wins.

* **Memory sync to a server running on Windows no longer re-uploads every memo (#1274).** Such a
  server records each source as a native `C:\...\memo.md` path, and the hook's sync matched
  sources on `/` only. So no memo was ever recognised as already stored, and a sync that also
  removes vanished memos would have named every server source for deletion. A source with no `/`
  is now read with `\` as its separator.

* **Supersession cache freshness and latest-state reads no longer scan a tenant's whole
  removal history.** Migration 0034 adds a per-tenant revision table and 0035 an index on the
  audit ledger, built CONCURRENTLY. **Deploying needs `--with-migrations`.**

* **One memo whose root is spelled two ways is one memo.** A row spelling its root in NFD
  or as a `file://` URI no longer makes supersession resolution report the memo as collided
  copies.

* **A hand-edited `file://` manifest entry in uppercase hex no longer changes the corpus
  fingerprint**; the version id is stored as its lowercase digest.

* **Erasure retires every cache keyed on the generation.** After `GenerationManager.forget` the
  supersession closure, graph readiness, calibration verdict, reasoning projection and semantic
  graph kept serving the erased source until restart; they are now keyed on the generation and its
  corpus fingerprint.

* **Deleting a generation's semantic graph retires its readiness marker**, which kept reporting
  the deleted graph as ready with its old counts. `recall_current_state` refuses an oversized
  projection before building it and no longer reads chunk text.

* **The reranker is loaded once per process again.** Since 0.14.0 every search, evidence and
  reasoning call re-verified and reloaded it, and dropped the routed profile.

* **`recall_related` and `recall_query_construction_challenge` report a trust refusal** as a
  tool error, as `recall_search` does, instead of a bare "Error executing tool".

* **An MCP write refused for a missing `idempotency_key` says so.** Under a limiter that requires
  idempotency (the Redis rate limit backend) the refusal is now `IdempotencyKeyRequired`, a tool
  error the client receives in full, where MCP reduced it to "Error executing tool".

* **`explain=true` again returns the memory audit.** `recall_search` and `recall_evidence` put
  the count only audit under `explanation.details.memory_audit`, which a server rewrite had left
  without a caller. Its `context` carries the same four keys on both tools.

* **The answer prompt names JSON, so OpenAI models can answer.** Every answer client that sends
  `response_format: json_object` was refused with HTTP 400 by OpenAI and Azure, because no
  message contained the word "json". The prompt digest label moves to `recall-answer-provider-v2`.

* **`recall_related` applies supersession in every relatedness mode** and matches the
  complete source identity before its SQL limit, so a stale or unrelated document no longer enters
  its results. Graph components load from one PostgreSQL snapshot during a concurrent erasure.

* **Reasoning queries no longer fail on concurrency, budgets or a stray `0000`.** Concurrent
  requests no longer raise `KeyError` in the shared graph validation cache; a standalone `0000`
  token (for example an entity label `v0000`) no longer fails every graph-first query on a tenant;
  the planner enforces its wall-time budget after its last step; and trusted chunks without file
  metadata match the graph's source fallback. A source scoped graph-first query filters neighbours
  by source before the candidate budget, a graph refused for a stale readiness marker re-reads it so
  a rebuild takes effect without a restart, graph expansion stays bound to the seed retrieval it
  expanded, and a graph failure before the trust gate reaches `GRAPH_PROVIDER_ERROR` with the seed
  kept. An unpadded date no longer moves `valid_from` or `effective_at` to the end of its day, and
  `valid_until` runs to the end of its day only for a bare date. The strict response decoder keeps
  each item's authority and verdict, raises `EvidenceValidationError` for a malformed `trust_state`
  or date, and refuses a citation that names no item of the trusted evidence. An authored file
  entity no longer replaces the document's own file identity. A graph step that fails after
  expansion, in the calibration read, the margin read or context assembly, also keeps the seeds.

* **A rescued parent is scored as a chunk.** Atomic rescue passed the 24 word view's cosine to the
  trust layer, whose threshold was fitted on chunk cosines, so a rescue could jump the top five or
  turn an abstention into an answer. The parent is now scored with its own cosine, and a parent the
  generation cannot score is refused. View products run under a two thread BLAS limit
  (`threadpoolctl>=3.1` joins the `atomic` extra), which cut p95 from 202 ms to 55 ms under a CPU
  quota. The window rank gate also refuses a rescue whose gate score is not a finite number, where a
  NaN margin admitted it. Dense placement leaves a selection already in the top five unchanged. A
  cold artifact load runs outside the cache lock, once per path, and `threadpoolctl` is checked at
  load rather than on every search. The artifact writer fsyncs its members and directories, loads
  the staged artifact before publishing it, and gives the published directory the umask's mode
  without ever setting the process umask; an unreadable `.npz` member is refused. The expectation
  cache is keyed on the receipt's hash, so a receipt rewritten in place is read again.

* **Tied keyword scores rank the same wherever a corpus was indexed.** The keyword leg broke
  `ts_rank` ties by chunk id, which hashes the absolute path (and, on a generation store, the
  pipeline fingerprint), so the same corpus indexed from another directory could keep different tied
  rows under the limit and fuse to a different ranking. Ties now order by the root-relative file,
  then the chunk's position, on the legacy and the generation store. Rankings with tied keyword
  scores can change once.

* **Atomic rescue stays out of scoped searches.** Document, structural and successor expansion
  re-searches re-ran the selection per source, could insert another source's parent, and raised
  `AtomicRescueSelectionError` for a source with fewer than five dense hits.

* **A long-lived server keeps at most two atomic rescue artifacts loaded**, where it kept
  every one it had loaded as generations changed.

* **An MCP server's first search no longer peaks at about 820 MB.** Loading the atomic rescue
  matrix validated it with whole-matrix `np.isfinite` and `np.linalg.norm`, the norm building a
  temporary as large as the matrix, in every serving process. The checks now run over 16 MiB row
  blocks, in the same order and with the same errors. Measured on the memory corpus with
  identical search results: first-search peak 820 MB to 509 MB; the resident set after the first
  search was about 13 MB higher (494 to 507 MB).

* **Voyage requests time out.** The Voyage embedder, multimodal embedder and reranker had no
  timeout, so a hung socket blocked a query indefinitely; they now use
  `RECALL_VOYAGE_TIMEOUT_SECONDS` (default 60).

* **Voyage requests stay within the provider's limits.** `voyage-context-4` parts and requests are
  bounded to 90% of the 32,000 token window, counted with Voyage's tokenizer (downloaded from
  Hugging Face on first use, else a byte bound), so a token dense PDF no longer aborts a
  generation build. A text batch refused with HTTP 400 is halved and retried instead of failing
  every attempt. `VoyageMultimodalEmbedder` packs requests under 1,000 inputs and the token cap,
  fits images to 16M pixels and 20 MB, and logs `voyage_multimodal_input_over_context`. No stored
  vector changes.

* **fastembed keeps its batch bound.** A `TypeError` raised while embedding was caught by the
  guard for `batch_size=`, and the whole list was re-embedded at 256 silently. Whether the encoder
  takes the argument is now read from its signature; an encoder that does not still embeds, with a
  warning that `RECALL_FASTEMBED_BATCH` is ignored. Indexing also no longer grows quadratically in
  the number of files, a rebuild no longer extracts an unchanged PDF before deciding to reuse it,
  and a source's chunks go in one batched insert.

* **Two processes opening a new embedding cache at once no longer crash.** Both could find the
  `used_at` column missing and add it, and the second failed at startup with `duplicate column name:
  used_at`. The cache now checks, takes the write lock and checks again.

* **`RECALL_EMBED_CACHE_MAX_MB` holds across processes.** The bytes written since the last sweep
  are kept in the cache file, so short lived instances add to one total; a cache already over its
  cap is swept on its next write.

* **The MCP `recall_index` tool now uses the shared embedding cache.** It was the one indexing entry
  point that passed no cache, so every call re-embedded unchanged text. The Agent SDK's
  `recall_index` goes through the same path and is fixed with it. `RECALL_EMBED_CACHE` moves or
  disables the cache as before.

* **The embedding cache and schema checks are sturdier.** A failed cache write rolls back
  instead of holding its transaction open, a fresh hit takes no write lock, eviction walks the
  `used_at` index, and a missing home directory disables the cache instead of failing the run. The
  Voyage width probe retries a transient error. `recall schema status` runs the same drift checks
  as serving startup and reports two migration files sharing a number. A bad `RECALL_EMBED_THREADS`
  is reported and a padded `RECALL_ENV` is read as the serving route reads it.

* **Explicit context groups keep their documents together.** Indexing preserves complete
  groups and puts vectors back in source order for the active and shadow encoders, and an erased
  member no longer lets its siblings reuse vectors computed with its text.

* **Indexing keeps what was asked for.** Unversioned machine annotations are
  excluded from authored evidence and contaminated cached chunks are rebuilt once; indented JSON
  is accepted beside JSONL; single-file indexing and reused generation chunks keep the requested
  provenance; custom statuses match whole values; and a failed LibreOffice profile allocation
  returns its pool slot.

* **Document extraction memory stays bounded.** PDF pages are closed as soon as they are read (a
  198 page filing that peaked at 1.50 GB now stays near 157 MB for 468 pages), and XLS sheets are
  parsed and released one at a time. Extracted text is unchanged.

* **A NUL byte in an extracted document no longer aborts an index run.** Block text and string
  metadata are cleaned before chunking in `recall index` and generation builds, and the source and
  count are logged.

* **Configuration and input errors are refused by name.** `recall lint`
  reports an empty `valid_from` or `valid_until` (a date on the next indented line) as
  `invalid-date` instead of passing a memo that never expires; `hashing-128` and `hashing:384`
  are refused instead of building 64 dimensions; `RECALL_LOG_LEVEL` and `RECALL_LOG_FORMAT` are
  stripped; a database without the `vector` type raises `SchemaTooOld` naming `recall schema
  apply`; unreadable or invalid UTF-8 corpus input exits 2; serving refuses a schema without an
  upsert key; and `recall doctor` names the real cause of a migration checksum mismatch.

* **`python -m recall.eval.labelled` honours `RECALL_EMBED_PROFILE`** for fastembed
  and Voyage, instead of constructing the default model, and refuses an incompatible backend.

* **A local folder cannot stand in for a pinned model.** A directory shadowing the
  reviewed Hub id of the pinned SFR embedder, the CoREB reranker or the built-in reranker is
  refused before any loader runs. Empty legacy code-profile settings and whitespace-only reranker
  flags read as unset.

* **A pooled connection is checked before the caller's work runs**, so an indeterminate
  commit is never replayed over a newer write.

* **Writers that name one table by two spellings contend for one lock.** Accepted
  PostgreSQL table aliases share a writer lock, primary corpus operations are bound to the session
  that owns it, and a lost lock fails closed.

* **The git pre-commit hook checks what will be committed**: index blobs, unusual file
  names and renamed or type-changed Markdown destinations. Supersession parsing ignores
  punctuation inside a reference.

* **MCP transport cleanup never closes servers it cannot prove are its own.**
  It stops at a configuration whose inferred ownership is ambiguous, does not treat pid 1 as an
  owner, stops at an unreadable `.mcp.json`, and SessionEnd with reason `clear` or `resume` keeps
  the live client's servers. On Windows the process listing gets 8 s instead of 2 s, which it
  needed, so cleanup runs.

* **Hook configuration and credentials fail soft.** `load_config` accepts a
  UTF-8 BOM and never raises on undecodable bytes; a credentials or token cache file that is not
  UTF-8 reads as corrupt; a `connect_timeout` below 1 s becomes 2 s instead of psycopg's default;
  memo names printed into SessionStart context are quoted and cut to 80 characters; and a
  non-numeric cached `chunks` no longer raises.

* **The write-time relay binds to the configuration it was approved with**, nested
  `MultiEdit` drafts are read at the hook boundary, Windows liveness checks no longer signal a
  console, and the Agent SDK example is a complete async script.

* **A manifest build parses the bytes whose checksum passed**, and a hosted embedder
  revision pin is refused. The Agent SDK's indexing uses its own instance environment.

* **Desktop ingestion stays inside what you picked.** Folder ingestion no
  longer follows file links out of the folder, collides on equal file names or exceeds the upload
  limits, and runs off the GUI thread; two upload names that differ only in case are refused
  instead of overwriting one on Windows; a padded upload at the byte limit is accepted; a failed
  staged-file deletion returns an incomplete-cleanup receipt; and desktop scans skip resolved
  private configuration files.

* **`fit_voyage_image(strict=True)` no longer decodes an image over Pillow's pixel limit.** Pillow
  refuses an image declaring more than twice `PIL.Image.MAX_IMAGE_PIXELS` but only warns below that,
  so a small compressed file declaring about 150M pixels was decoded in full before being scaled to
  Voyage's limit. `fit_voyage_image(strict=True)` now raises
  `DecompressionBombError` for anything over `MAX_IMAGE_PIXELS` (89,478,485 by default) before
  decoding. The default mode, used by the core tenant, still fits it.

* **The desktop update check looks for the installer the release pipeline publishes,
  `recall-install-<tag>-windows-x64.zip`.** It looked for a `.exe`, which no release carries, so
  it could not succeed. No release since v0.9.8 carries an installer, because the Windows build
  is refused unless it is signed, and until one does the check says the latest release has no
  Windows installer.

* **The restore drill checks what it restored.** Its application smoke now fails unless the
  search answer names the restored tenant and generation, where any HTTP 200 passed.

* **The OIDC client closes a redirect it refuses**, and the desktop updater refuses an installer
  URL that is not https or an asset name that is not a plain file name, before downloading.

* **ATM-Bench Recall@10 is 90.0995, not 92.8924.** The figure published in `docs/ATM_BENCH.md`,
  `docs/EVIDENCE.md`, the site and the board submission is Hit@10, the share of questions with at
  least one gold item in the top 10, because `benchmarks/atm_bench.py::metrics_for` stores that
  indicator under the key `Recall@10`. The board's Recall@10 is the mean fraction of gold items
  found; the benchmark's own evaluator gives 90.0995 on the same frozen run
  (`results/atm/atm_recall_rescore_20261004.json`). QS is unchanged. The board's maintainer found
  it.

### Security

* **Thirteen findings from a repository security scan are fixed (#1278).**
  * Indexing cannot copy another tenant's staged upload: a direct path, or a walk up from a
    nested one, used to reach a foreign staged file. Indexing also applies the source policy of
    the operator's root to nested targets.
  * Source policy is applied the same way across indexing, retrieval, reports and erasure. Each
    MCP mutation is checked under its own purpose, and a report cannot name a source the policy
    denies.
  * Related-evidence and exact record lookups no longer return rows stamped under an older
    policy. A search response lists only the tenants the caller may see. A current-state answer
    no longer reveals, by its identifier, whether a denied source is present. Semantic graph
    expansion applies source authorization before it admits a neighbour.
  * The dashboard's bootstrap no longer gives a bearer session that works on another port.
  * Office documents are size-checked after decompression and before parsing.
  * The hook relay answers a healthy client while another connection stalls before
    authenticating.
  * The desktop MCP gateway refuses to send a bearer token to a remote endpoint over plain HTTP.
  * The CI security review cannot emit runner commands from model output.

  Deploying it needs the rebuild described under Upgrade notes.

* **Dependency floors no longer admit versions with published advisories, where a fixed release
  exists on the supported line.** Core `pydantic>=2.4`; `mcp` extra `PyJWT[crypto]>=2.15.0`,
  `anyio>=4.14.2`, `httpx2>=2.12` and `starlette>=1.3.1`; `voyage` extra `requests>=2.33` and
  `pillow>=13`; `documents` extra `pdfplumber>=0.11.9`; `langchain` extra `langchain-core>=0.3.85`;
  `agent` extra `claude-agent-sdk>=0.2.121`; `sparse` and `rerank` extras `transformers>=5.10` and
  `torch>=2.13`, and `rerank` also `sentence-transformers>=5.6`. The `desktop` extra installs
  `PySide6-Essentials` instead of the `PySide6` metapackage, which also pulled in Qt add-on modules
  the app never imports. The `openai` and `extract` extras now require `openai>=1.58`, the first
  release that accepts the `reasoning_effort` argument RE-call passes, and the `desktop` extra
  declares the `onnxruntime` and `tokenizers` its self-test imports. The `fastembed` and `desktop`
  extras require `fastembed>=0.9.1`, the first release that allows Pillow 13, and declare
  `pillow>=13`. An environment holding an older version of one of these must upgrade it to install
  0.15.0. The `mcp`, `dev` and `desktop` extras now accept any `mcp` 2.2.x patch release (`~=2.2.0`)
  instead of exactly 2.2.0, so an upstream security patch can be installed without waiting for a
  RE-call release. `COMMERCIAL_LICENSE.md` now states that third-party components keep their own
  licenses under a commercial license, including the LGPL-3.0 terms of psycopg and PySide6.

* **On Windows, no RE-call command runs an executable from the
  current directory.** Every console script (`recall`, `recall-mcp`, the desktop entry points and
  the hook launcher) sets `NoDefaultCurrentDirectoryInExePath` before doing anything else, and the
  setup wizard, `recall uninstall` and the hardware probes set it for their own `docker`, `wsl`,
  `systeminfo` and `nvidia-smi` launches. Before this, a `git.exe` or `docker.exe` committed to a
  cloned repository ran in place of the real one when `recall index .`, the wizard or a hook ran
  there. Production `python -m` launches, including the `UserPromptSubmit` hook, now use `-P`, so
  a project-local package cannot shadow RE-call's own modules.

* **A link or path outside a memo folder is refused before it is opened.** On
  Windows, resolving a UNC target (`[[//host/share/x]]`, `[x](\\host\share\x.md)`, or a dashboard
  `/read?path=` value) contacted the share and sent the user's credentials before any containment
  check ran. The dashboard, and four other sites that resolved first, now refuse an anchored,
  drive-relative or foreign UNC name before any filesystem call and decide on the resolved target
  (`recall.confinement`). The dashboard memo reader also no longer follows a symbolic link out of
  its corpus.

* **A symbolic link in a corpus is judged by its target.** A link with a harmless name
  (`notes.md -> .env`, or a link into a folder the source policy denies) had its target indexed and
  made searchable. The scan and the source policy now judge the target, and under a policy a link
  is indexed only when the same rule governs both paths; a link that crosses rules fails the run,
  as a denied file does. `recall index` also warns, naming the file, when an indexed file has more
  than one hard link (#1123).

* **BREAKING: a source policy file with an unknown or misspelled key refuses to
  load.** A misspelled `classification` used to load as `internal`, and a misspelled
  `allow_egress` dropped the egress requirement. Any extra key, such as `$schema` or `comment`, now
  refuses at startup, as does a misspelled redaction name and a rule that omits `principals`,
  `purposes` or `redactions`. Policy digests now follow the order of the redactions, since
  overlapping patterns give different text: a policy whose redactions are not already sorted gets
  new `digest` and `content_digest` values, and rows filtered on the old digest return nothing
  until a re-index or a generation rebuild. To upgrade, remove any key the policy schema does not
  list.

* **MCP callers get the source policy clearance and egress the server grants them.**
  Clearance and egress were read from token claims no verifier sets, so every MCP caller was
  judged `internal` without egress and could not reach a `confidential` or `restricted` source, or
  a rule with `allow_egress` (it failed closed). A static token file entry may now carry
  `"clearance"` (`public`, `internal`, `confidential` or `restricted`) and `"egress_allowed"` (a
  JSON boolean), and `RECALL_OIDC_SUBJECT_CLEARANCE` (for example
  `alice@corp:confidential,svc-etl:internal+egress`) grants them by verified `sub`. Any other value
  refuses to load.

* **The published-default credential guard reads the connection libpq will
  actually make.** A libpq keyword DSN, a URI query override, the libpq environment defaults and
  `hostaddr` could carry the published default password past the guard before migrations ran.
  `recall quickstart` now applies the secure DSN policy to a database you supply, and a bare
  PostgreSQL `recall setup` after a rejected `.env` needs an explicit target.

* **Secret redaction catches more credential shapes.** Names with a credential
  word that is not their last part (`AWS_SECRET_ACCESS_KEY`), quoted header and assignment values,
  spaced separators, quoted JSON fields, letter-only IPv6 addresses and quoted mailboxes are now
  masked, in logs and error text and in the hooks' failure signatures and event log.

* **Fact and erasure checks no longer leak what a caller may not read.** A lite
  forget or withdraw checks a JSON `metadata.file` that is a number, boolean, list or object
  against the source policy, as retrieval reads it. A reused request id whose recorded event cites
  a memo the caller may not read now answers `CARD_NOT_FOUND` and records nothing, where it
  returned the event (whose id let a caller test which fact was applied), and `apply_fact_memory`
  for another tenant under a source policy raises `PermissionError` before reading.

* **Graph expansion no longer reports neighbours the source policy denies.** Under a source security
  policy, `candidate_fetched_count`, `candidate_payload_bytes`, `db_result_bytes`, a
  `security_policy` rejection and the gate reason counted policy-denied neighbours, which told a
  caller that unreadable memos existed.

* **The enterprise control plane holds the tenant outbox lock through an erasure**,
  so a replay can no longer restore deleted text, and a stale JWKS key is not reused past the
  stale window while another refresh holds the lock.

* **Setup keeps credentials and memory state out of git and away from other users.** A `.recall`
  directory RE-call creates gets a `.gitignore` of `*`, so `git add .` in a memo repository no
  longer stages the store, and `.dockerignore` excludes `.recall` at any depth. Inside a git work
  tree `recall setup` adds `.env` to `.gitignore`; the managed `.env`, the wizard state file and
  client config copies holding credentials are written owner-only (`0600`) through an atomic writer;
  a symbolic link backup target is refused. The backup `recall setup` takes of `~/.claude.json` is
  created owner-only under a name that is never reused, so a second edit in the same second keeps a
  backup of its own and an existing backup is never overwritten. `recall quickstart` points at
  `recall wizard` for a real threshold, and `recall calibrate` prints the published calibration
  guide's URL, which a wheel install can open.

* **Forget and withdraw check the source policy against every name the erased rows are authorized
  by.** `recall_forget`, `recall_withdraw`, `recall forget` and `recall withdraw` checked the names
  they were given and then erased every row those names resolved to, so a caller allowed to erase a
  memo by its absolute path could erase rows the policy denied under their root-relative `file`.
  Every store now reports each row's names, one denied name refuses the whole call before anything
  is deleted, and nothing changes when no source policy is configured.

* **`recall forget` erases the fact values a forgotten memo supplied** (migration 0029). It used
  to retract them, which hid them, while the value stayed in the append-only fact ledger, in every
  evidence card citing the memo and in replay receipts, and the ids hashing it let a low-entropy
  value be recovered by enumeration. Those are now rewritten in place under fresh random ids
  (`facts_redacted` in the result), the triggers still refusing any other change; a lite store
  also zeroes the freed bytes, and `--vacuum` compacts the file. `recall provenance erase` does the
  same for a whole tenant. `recall withdraw` erases them the same way, and a `withdrawn` event
  follows the assertion it names to its new id, as a retraction does. The materialized current
  facts (0030) are rebuilt in the same transaction, since their ids hash the erased values. A
  database already at 0033 applies 0029 last. Apply it with `--with-migrations` and re-run
  `recall schema grants --controller`. PostgreSQL's dead row versions, WAL, replicas and backups
  stay the operator's to manage.

* **`recall_forget_memo` also erases the request journal's hashes of the memo.** The assistant's
  request journal (`.recall-authors.json`) kept a forgotten memo's request identity, an unsalted
  SHA-256 over its bytes, and a correction kept one over the corrected memo's revision, so a
  guessable template turned either into an enumeration oracle for a short value. A forgotten memo's
  requests now keep only their memo id, state and time, and any retry of one is refused as
  forgotten; a correction of it keeps a hash of its own content, so a lost reply is still replayed.
  A memo published but never indexed (a crash after publication with no refresh since) is now
  forgotten instead of refused, so its retry can no longer store it. The journal's hashes of a memo
  go however it leaves the index: the generic forget (`recall forget`, `recall_forget`) erases them
  too, and so does the next index that prunes a memo deleted by hand. `recall_forget_memo` also
  refuses when rows hold the memo's bytes under its file name from another path, not only under its
  stored name. Since 2026-10-27 a forget erases the journal only of memos its own store held: the
  ones it deletes, and names it recorded deleting earlier (a `forget_memo_journal` audit event
  written before the rows go), so a re-run still completes a failed erasure while a forget in
  another store can no longer name this folder's memo.

* **The hosted memory sync cannot leak or silently drop memos.** It sends a bearer token only to
  an https endpoint or to loopback http, parsing the URL so that a user part cannot pose as
  loopback; it screens the exact bytes it uploads; it skips and names files the server would
  refuse; it budgets batches on wire bytes; and SessionStart reports a blocked sync. The screen
  also catches AWS STS, npm and PyPI tokens.

* **A late write time relay child cannot take over a newer relay.** It receives a digest of the
  token it was spawned for, never the token itself, and exits when the state holds another.

* **`mcp` is pinned at 2.2.0, up from 2.1.0** (GHSA-84m7-p3x7-pcfv, CVE-2026-59951). In 2.1.0 a
  stateful Streamable HTTP server never reclaimed session state, so a client able to reach the
  endpoint could grow its memory without bound. RE-call's HTTP server runs stateless by default
  and is exposed only when `RECALL_MCP_STATELESS=0` is set; the stdio servers are not affected.

* **`opentelemetry-api` is locked at 1.45.1, up from 1.44.0** (CVE-2026-114603). It reaches RE-call
  only through `mcp`; the dependency audit refuses 1.44.0 since the advisory was published.

* **`pyjwt` is locked at 2.15.1, up from 2.13.0** (CVE-2026-102274), and **`urllib3` at 2.8.0, up
  from 2.7.0** (CVE-2026-97687, CVE-2026-97688, CVE-2026-97689). Only `uv.lock` changes.

* **`aiohttp` is locked at 3.14.5, up from 3.14.3** (CVE-2026-111063, CVE-2026-111064,
  GHSA-2g87-pp6c-29x5); `yarl` moves to 1.25.1 with it.

* **`certifi` is locked at 2026.10.19, up from 2026.6.17** (GHSA-6q48-6c7w-9gw2).

* **`filelock` is locked at 4.2.4, up from 3.31.1, and `setuptools` at 84.2.1, up from 83.0.0**
  (CVE-2026-112940, CVE-2026-112913, CVE-2026-112907; GHSA-xmj3-9gf7-h52w). Both reach RE-call only
  transitively.

* **Pillow 12.3.0 and earlier carry open advisories, so the extras that install Pillow now require
  13.0.0 or later.** The advisories published against Pillow 12.3.0 from 2026-10-20 are fixed in
  13.0.0. fastembed 0.9.0 and earlier require `pillow<13`, so the `fastembed` and `desktop` extras
  now require `fastembed>=0.9.1` with `pillow>=13`, and the `voyage` extra requires `pillow>=13`. In
  an existing environment run `python -m pip install --upgrade fastembed pillow`.

## [0.14.0] (2026-09-17)

### Added

* **Voyage Context 4 as a registered embedding profile.** Contextualized document groups, provider
  request bounds, group membership fingerprints, and generation identity are explicit and documented
  for staged production use.

* **Typed semantic graph relations.** Authored `depends_on` and `supersedes` metadata can be
  projected into the generation graph when targets resolve exactly. Missing, ambiguous, and
  malformed declarations become diagnostics rather than trusted relations.

* **Agent continuity surfaces.** The repository now includes an agent facing continuity guide and
  an optional isolated guestbook service with a non root runtime contract.

* **Generation-bound atomic fact rescue.** An optional active retrieval mode inserts one exact
  atomic-view winner at dense rank six before ordinary fusion and trust evaluation. Artifacts are
  immutable and bound to generation, calibration, pipeline, corpus, embedding profile, and
  dimension. The mode is off by default, bypasses scoped and security-policy requests, and fails
  closed when an active artifact is missing, malformed, stale, or cannot load its selected parent.

### Changed

* **Public reasoning graph expansion now defaults to bounded `auto` mode.** Every nonempty query
  uses the bounded one hop path unless `graph_expansion=off` is selected. The MCP path takes a
  hybrid pool of 20, expands from the top 8 provisional direct hits, protects that direct prefix,
  and caps the final context at 10 items before ordinary trust evaluation. This changes the prior
  opt in default for public reasoning surfaces; ordinary search remains unchanged.

* **Graph retrieval is temporal, category aware, and more bounded.** An `as_of` value filters
  temporal edges before ranking, budgets vary by query category, candidate ordering combines
  calibrated relevance with bounded relation features, and graph metadata and query vectors are
  reused where generation identity permits.

* **Production generation input validation is more flexible.** Production builds may use a local
  manifest only when an allowlist, SHA256 digest, and byte size are supplied. Versioned S3 manifests
  remain the preferred immutable input.

* **MCP ownership boundaries are explicit.** Reasoning, retrieval, indexing, lifecycle, graph,
  provenance, and response operations are separated into service seams. Session cleanup identifies
  and closes only transports owned by that session.

* **Hosted retrieval and provider identity are explicit.** Embedding profile identity, grouping
  policy, graph schema compatibility, and answer provider selection participate in the serving
  contract instead of being inferred from a profile name.

* **Dependency floors were refreshed.** The release includes the current supported versions of the
  signing action, uv setup, cache action, Redis client, Hypothesis, sentence-transformers,
  ONNX Runtime, and Starlette.

* **The project license changed for this and future releases.** The PolyForm Noncommercial License
  1.0.0 permits personal, educational, and noncommercial research use; commercial production,
  hosted service, and redistribution use require a separate written license. Releases previously
  published under Apache 2.0 remain under Apache 2.0.

### Fixed

* Invalid source files no longer abort a complete indexing run, calibration is invalidated after
  privacy erasure, and temporal graph fingerprints remain stable across supported datetime forms.

### Evaluation and limits

* **Generation-bound atomic fact rescue was validated on the production-shaped path.** A frozen
  96-query live replay gained 6 exact-at-5 results with no losses, while the gold-source leg gained
  7 with no losses. Atomic latency was p95 12.7005 ms and p99 36.9026 ms, with zero trust
  regressions, zero unexplained trust changes, zero errors, and exact parity for 12 of 12
  source-scoped and 12 of 12 security-policy-scoped requests. Rollback and restore-active
  rehearsals passed through fresh inherited-mode MCP processes. The active mode remains optional,
  generation-bound, and fail closed when its artifact contract is not satisfied.

## [0.13.0] (2026-09-09)

### Added

* **A deterministic provenance controller for structured facts.** Trusted retrieval can now produce
  immutable evidence cards containing source identity, source digest, validity, tenant and
  generation lineage, calibration state, rank, authored links, and structured support. The
  controller re-resolves those cards, rechecks the current source bytes and active generation, and
  accepts a fact only when a certified card supports the exact canonical claim. It records stable
  decisions for duplicates, stale or changed sources, lineage mismatches, unsupported claims,
  contradictions, fresh-search recovery, and storage failures.

  The controller is backed by an append-only, tenant-scoped fact ledger and a current-facts
  projection. Authorized events retain evidence-card snapshots, so generation cleanup cannot erase
  the provenance of an applied fact. An optional materialization outbox adds bounded, lease-based
  delivery and recovery without giving the recovery worker authority to assert facts. PostgreSQL
  and SQLite adapters are available, while the MCP service uses PostgreSQL.

* **A bounded query-construction challenge for difficult retrievals.** The original model may
  restate the memory need and propose a small number of query variants, but model output remains
  proposal data. Deterministic validation limits query size, novelty, parent evidence, candidate
  count, and refinement rounds before another trusted retrieval call. The challenge does not
  promote model text or graph metadata to evidence.

* **A production AWS reference topology and operations layer.** Terraform now describes a
  multi-AZ ECS service behind an ALB, Aurora PostgreSQL with pgvector and RDS Proxy, Valkey or
  Redis rate limiting, KMS encryption, Secrets Manager integration, versioned S3 backup receipts,
  CloudWatch monitoring, and a scheduled isolated restore drill. The optional `aws` extra supplies
  the runtime integrations without adding cloud dependencies to local installations.

* **An application-level restore smoke path.** The restore drill now starts the real application
  against the restored PostgreSQL database, selects the generation route, reaches `/readyz`, and
  completes an authenticated `recall_search`. A subprocess integration test exercises that
  contract with a real PostgreSQL service.

* **Backup, restore, and secret rotation workflows.** The CLI can inspect continuous backup and
  point-in-time recovery state, create and verify encrypted snapshots, restore a new isolated
  cluster with explicit confirmation, and verify the version identifiers reported by running ECS
  tasks. Runtime secret values are resolved once during bootstrap and are never written to logs,
  receipts, task tags, or Terraform configuration. Rotation helpers deploy replacements, verify
  every task, and require a separate confirmation before revoking the previous secret version.

* **Centralized rate limiting and durable mutation idempotency.** Redis or Valkey can enforce
  tenant budgets across the fleet, with a bounded local fallback for read-only work and fail-closed
  behavior for writes, forget, and administrative operations when the shared limiter is unavailable.
  Authenticated HTTP mutations now persist a response receipt in PostgreSQL before caching it in
  Redis. A retry replays the original response after a cache loss, or returns
  `reconciliation_required` without repeating the side effect when neither store has the result.
  The new `recall idempotency reconcile` command lets an operator persist a verified result without
  executing the mutation again.

* **Explicit health and readiness routes.** HTTP serving exposes `livez`, `readyz`, and `startupz`.
  Readiness checks the database, schema, row-level security, active generation, calibration, and
  control plane through a deterministic bounded tenant sample. The endpoint reports limiter state
  without exposing tenant inventory, and read-only Redis fallback does not make a healthy database
  unready.

* **Deny-by-default source security policy.** Operators can authorize sources by prefix, principal,
  purpose, classification, clearance, and egress permission, with optional email, phone, and secret
  redaction. Policy identity is bound into indexing metadata and scope decisions, so policy changes
  cannot silently reuse vectors created under a different source boundary.

* **Operator diagnostics and release quality gates.** `recall doctor` now diagnoses the installed
  interpreter, executable, optional capabilities, Docker, database, pgvector, schema, configured
  tenant, calibration, and agent registration without changing state. The repository also ships a
  standalone quickstart, generated architecture documentation, optional-import profile checks,
  dependency and dead-code checks, broad-exception intent checks, Terraform validation, and
  security scanning in CI.

### Changed

* **Indexing and serving now share one resolved runtime route.** `RECALL_INDEX_MODE` makes the
  legacy or generation route explicit. Production and enterprise deployments require the
  generation route, while development retains the legacy compatibility default when no mode is
  specified. This prevents reads and writes from silently selecting different storage models.

* **MCP serving uses canonical response and settings models.** Runtime configuration is validated
  once into an immutable settings snapshot, optional AWS secrets are resolved at bootstrap, and
  shared retrieval, generation, authorization, and error models are used across the MCP and agent
  surfaces. CLI command registration and API documentation are generated from the same command
  ownership boundaries, reducing drift in help and introspection.

* **Production limits are explicit and observable.** Retrieval profiles keep process-level
  concurrency and queue bounds, expose stage timings and overload reasons, and publish a measured
  performance baseline with a supplementary quality SLO policy. Active query routing remains
  shadow-only until the paired quality, security, latency, and availability gates are satisfied.

* **BREAKING: MCP mutation contracts now require request identity on HTTP.** Writes, forget
  operations, and
  administrative mutations require an idempotency key. `recall_apply_fact` exposes the same
  contract as `request_id`, and key reuse with different operations or arguments is rejected as an
  idempotency conflict.

* **BREAKING: the optional dependency boundary is safer.** The LlamaIndex extra no longer installs the host
  framework, so applications using that adapter must install `llama-index-core` explicitly. Direct
  dependencies for the MCP, desktop, benchmark, and analysis surfaces are declared where those
  modules import them, and the vulnerable framework dependency is no longer part of the project
  installation or audit set.

* **AWS edge protection and alerting are explicit.** The public ALB can use a regional WAF with
  optional source allowlist and blocklist CIDRs, per-IP `/mcp` rate limiting, AWS managed rules,
  abuse alarms, an SNS destination, and ALB and WAF CloudWatch alarms.

* **Dependency verification is stricter.** The locked `httpx2` dependency is updated to 2.12.0,
  while CI verifies exported dependency hashes and runs the documented audit policy.

### Removed

* **BREAKING: the experimental `recall_graph_first_retrieval` MCP tool was retired.** The preregistered
  graph-first probe did not rescue the frozen retrieval misses, so graph output remains available
  only through the bounded, opt-in Evidence Graph expansion attached to reasoning.

### Fixed

* **Structured fact writes no longer accept unsupported or absent evidence.** Evidence cards
  without authoritative structured support are excluded from authorization, absent-case writes are
  refused, and contradictory facts require an authored supersession link. Fresh-search recovery
  uses a canonical query and still passes through the same trust and lineage checks.

* **Lost Redis mutation responses no longer cause a second side effect.** Durable receipt lookup,
  operation and request fingerprint binding, explicit reconciliation, and reservation cleanup now
  cover cache-write failures, preflight failures, duplicate requests, and conflicting key reuse.

* **Restore validation now binds to the restored database.** The drill validates the writer endpoint,
  schema and extensions, roles and grants, forced row-level security, tenant policies, active
  generation, calibration, representative tenant-scoped search, indexes, and deterministic
  checksums. Checksum work is bounded by default and can be expanded to a full check explicitly.
  Temporary restore clusters and instances are isolated, narrowly authorized, and cleaned up only
  through explicit confirmations. The application-level smoke path also verifies the serving
  contract before the restored environment is considered healthy.

* **Impossible rate-limit costs are rejected before backend work.** Local and Redis limiters now
  return the same permanent refusal for a request whose cost can never fit the configured bucket,
  avoiding pointless retry loops and keeping the refusal semantics consistent across backends.

* **Optional capabilities fail with actionable diagnostics.** Missing packages, native loader
  failures, and missing executables are classified separately, and optional imports remain safe in
  lean installations. The executable CLI now exposes the documented doctor and operational
  commands, while MCP service extraction and generated architecture checks catch boundary drift.

### Security

* **Multi-tenant authenticated HTTP refuses ineffective row-level security.** Single-tenant and
  stdio deployments retain a startup warning, but a multi-tenant HTTP server will not start under a
  superuser or `BYPASSRLS` role.

* **Source indexing applies the same confinement and policy checks to individual files as to
  directory walks.** This closes the path that could otherwise index a credential file from the
  server working directory. Source policy remains deny-by-default, and cloud embedding remains an
  explicit operator choice.

* **Fact and materialization appends use the generated least-privilege controller boundary.** The
  serving role is read-only for the ledger, cards, and outbox, while protected database functions
  enforce tenant context for controller writes. Production task roles separate serving from restore
  infrastructure permissions.

* **Serving ECS tasks no longer receive restore permissions or RDS master secret access.** Restore
  instance creation and cleanup stay confined to the isolated restore infrastructure role.

### Evaluation and limits

* The safety-core mutation harness killed all 21 registered mutations across trust, MCP server,
  generation, and provenance-controller guards after the focused regression tests were added. This
  measures the strength of the selected tests; it is not a proof that every unregistered behavior
  is safe.

* The performance baseline and quality SLO are committed diagnostic artifacts from a local,
  production-shaped workload. They document current cost and load boundaries, but do not certify
  active routing or substitute for a certified reference host.

* The AWS stack and restore drill are reference implementation and validation paths. Terraform
  validation and live staging restore, cutover, rollback, and secret-rotation drills remain
  required before production approval.

### Upgrade notes

* Apply migrations `0018` through `0024` before enabling the provenance ledger, evidence cards,
  materialization outbox, protected controller append, or durable idempotency receipts. Generate
  and apply serving grants as part of the same deployment gate.

* Production and enterprise installations must use the generation route and separate serving,
  migration, and, when fact writes are enabled, controller database credentials. Configure
  `RECALL_FACT_WRITE_DSN` for the isolated controller role.

* **BREAKING:** HTTP clients must provide idempotency keys for mutating operations. Operators should retain the
  receipt cleanup job described in the API documentation and use reconciliation only after checking
  the original side effect in its owning system.

* Install the optional AWS dependencies with `recall-rag[aws]` for the reference deployment. Users
  of the LlamaIndex adapter must install `llama-index-core` separately because the compatibility
  extra no longer installs it implicitly.

* Configure the restore validation database contract and WAF inputs described in the AWS operations
  documentation before using the reference deployment for staging or production drills.

## [0.12.0] (2026-09-02)

### Added

* **A `UserPromptSubmit` hook that searches project memory with the user's own words, before the
  turn starts.** The existing write-time hook fires on `Write`, `Edit` and `Bash`, which is after
  the plan has been drafted, so it cannot reach the failure this one targets: re-opening a decision
  the project already settled, or re-running a measurement that already has a committed result.
  `UserPromptSubmit` is the only event that carries a query and still precedes every proposal in
  the turn.

  It reads the project's memo **files** directly, with BM25 over their titles, `description`
  frontmatter and bodies. No database, no network and no embedder, so it works where the corpus is
  a remote host the workstation cannot reach. It names at most three memos with their one-line
  summaries and paths rather than pasting them, and injects nothing when nothing matches at least
  two of the prompt's content words.

  Registered by `recall setup` and by the Claude plugin in the same change, and controlled by
  `prompt_time.enabled` in `~/.claude/recall-hook.json`; like `write_time`, the entry is installed
  whichever way the flag is set, so switching it off survives `recall hooks upgrade`.

  ⚠️ **Its benefit is unmeasured.** There is no pre-registration and no A/B behind it, and the
  write-time hook's numbers are not evidence for it: different event, different query shape,
  different mechanism. What is measured is its cost, against a 329-memo store: 754 ms to read and
  rank everything and 320 ms for a prompt too short to rank, against a 305 ms bare-interpreter
  floor, so roughly 430 ms of marginal cost once per turn. It is also **not** a substitute for the
  write-time hook on hazards: a goal-shaped query reaches a governing hazard memo far less often
  than the draft text does.

### Fixed

* **A hook no longer fails when `python -m recall_hooks` resolves out of an unrelated checkout.**
  `-m` prepends the current directory to `sys.path`, so a session whose working directory is a
  checkout of this repository runs that checkout's copy of the package, on whatever branch it
  happens to be. A branch predating one of the per-event modules raised `ImportError` out of the
  hook on every prompt or every tool call. The per-event imports are now guarded and degrade to
  the behaviour the package had before the feature existed, which is silence. Invoking with `-P`
  and an explicit `PYTHONPATH` is the deterministic fix where which copy runs actually matters.

### Added

* **Graph RAG serving is now integrated and explicitly bounded.** The deterministic Evidence Graph
  V1 remains separate from the authored supersession reasoning graph. `graph_expansion=one_hop`
  traverses the semantic graph only, starts from trusted retrieval, follows permitted directional
  relations, re-evaluates every candidate through the ordinary trust layer, and adds only trusted
  evidence. Graph metadata and model proposals never become evidence by themselves.

* **Graph expansion now performs admission checks before projecting the graph.** Readiness,
  generation binding, trusted seed availability, and the selective gate are reported as whole
  expansion refusals. Candidate rejection counters describe only candidates that were actually
  discovered.

* **The graph contract is documented precisely.** The reasoning graph and semantic graph now have
  separate schemas, relation vocabularies, consumers, and diagnostics. Automatic extraction creates
  `references` edges from links and wikilinks. Other semantic relations require explicit
  `recall_graph` declarations, while `supersedes` remains enforced upstream by trust.

* **The opt in reasoning answer path is reachable.** The Python reasoning API, CLI, and MCP tool
  can receive an answer provider while the model free audit path remains model free. The release
  adds an OpenAI compatible `/chat/completions` provider, preserves the local Ollama adapter,
  bounds paid answer calls, and routes from ordinary retrieval only when reasoning is actionable
  and an answer backend is configured.

* **Content addressed embedding reuse is enabled across indexing entry points.** The shared cache
  is bounded by `RECALL_EMBED_CACHE_MAX_MB`, defaults to 512 MB, uses packed float32 vectors, has
  LRU eviction, deduplicates repeated inputs, and falls back to re-embedding when cache storage
  fails.

* **Claude Code hooks can synchronize project memory to a hosted corpus.** Hosted credentials use
  the OS keychain where available and a protected file fallback where needed. Login, logout,
  refresh, access token caching, MCP transport, failure classification, retry policy, pending sync
  notices, and session end synchronization are included.

* **Hosted synchronization can plan before uploading.** `recall_inventory` exposes source names and
  raw content digests for a tenant. The hosted planner compares those digests with local files and
  uploads only changed or unknown files. Truncated inventories are refused and deletion is opt in.

* **A `UserPromptSubmit` memory hook is available through setup and the Claude plugin.** It uses
  local memo files and bounded BM25 ranking before a turn starts, remains fail open, and has no
  database, network, or embedder dependency.

* **Codex is now a first class RE-call integration.** `recall setup` detects Codex and installs a
  packaged Codex plugin, MCP server, shared hook configuration, and the same durable memo contract
  used by Claude Code. Lifecycle hooks cover startup, resume, clear, compact, prompt time, write
  time, pre compact refresh, and session end refresh. The adapter delegates prompt and write
  handling to the shared implementation, keeping thresholds, project discovery, and fail open
  behavior aligned across both clients. This is the merged [PR #583](https://github.com/GiulioDER/RE-call/pull/583).

* **Hosted uploads preserve relative paths and converge on re-ingest.** Path traversal, absolute
  paths, Windows device names, invalid components, and length hazards are refused. Repeated uploads
  of the same source no longer duplicate the active corpus, and changed sources can supersede old
  content.

### Changed

* **Reasoning and retrieval descriptions now expose the actual decision boundary.** Retrieval does
  not silently escalate into model execution. It emits a library authored `NEXT:` recommendation
  only for non gap trust blocks or superseded matches, and only when the configured tool surface
  can answer.

* **Open indexing is safer on constrained hosts.** The default outer embedding batch is 64 chunks,
  allocation failures identify `RECALL_INDEX_BATCH_CHUNKS` as the corrective setting, and HTTP
  transports default to stateless MCP mode with `RECALL_MCP_STATELESS` available when session state
  is required.

* **Serving verification is now read only.** The session serving scripts verify the server that a
  session will actually launch, report tenant and generation boundaries, avoid deployment state
  changes, and clean up timed out child processes.

* **Write time hook lifecycle and project binding are explicit.** The relay is integrated per
  session, setup passes the selected project root consistently, and the machine wide hook
  configuration reports when a later project installation moves that binding.

* **Dependency maintenance was refreshed.** The release line updates the Claude Agent SDK,
  Pydantic, LangChain Core, OpenAI, and python dotenv pins, caps pypdf at the supported major, and
  holds the corresponding Dependabot ranges against the tested compatibility window.

### Fixed

* **Graph expansion no longer projects a graph that the admission gate will discard.** Readiness
  retains precedence, and graph refusal counters are no longer reported as candidate rejection
  counts.

* **The reasoning answer port is no longer dead code.** Configured CLI and MCP reasoning queries can
  invoke the selected answer provider, while audit commands cannot spend a model call. Provider
  failures remain structured reasoning outcomes.

* **MCP trust refusals now reach clients as structured tool errors.** The refusal code, calibration
  state, tenant, and generation remain visible instead of being flattened into an empty result or
  an opaque server failure.

* **Indexing now reports the actual allocation remedy.** The previous outer batch default could let
  the embedder request a large padded allocation and fail part way through a run. The failure now
  names the batch setting and leaves the existing batch intact.

* **Unresolved supersession references now become ambiguous state.** Tests exercise both producer
  driven and direct consumer paths, so the guard is no longer reachable only in theory.

* **Prompt hooks no longer run an unrelated checkout by accident.** The installed module path is
  deterministic, missing optional event modules degrade to silence, and the deployed hook copy is
  checked for drift.

* **Hosted credential caches are account bound.** Switching between configured accounts no longer
  risks sending one account's access token with another project's memory. Login and logout have
  distinct user facing behavior from silent hook events.

* **The credential screen is fail closed for new hosted uploads without disclosing matched text.**
  Scanner failures are reported as a broken screen rather than as a false positive.

### Evaluation and limits

* The graph work is a serving and trust boundary improvement, not a new retrieval quality claim.
  The graph first experiment remains closed after rescuing zero of 15 frozen misses, and the answer
  provider has no quality evaluation beyond one correct live call. Graph marginal contribution and
  reasoning routing take up remain unmeasured.

* The refrozen scope probe remains an evaluation artifact, not a promoted feature. Both folder and
  facet arms rescued zero of 15 frozen misses. Facet scoping retained 23 of 31 controls, while
  baseline retained 19 of 31. Those results do not justify automatic scope selection or a change
  to the default retrieval path.

* Hosted credential screening measured zero findings on the author's corpus. Positive controls
  caught planted fixtures, but there is no labelled external corpus, so the release does not claim
  complete secret detection.

## [0.11.0] (2026-08-29)

### Added

* **A deterministic semantic graph over the corpus, and a reasoning graph above it.** Entities,
  mentions and relations are projected from chunk metadata and explicit authored declarations, with
  every relation pointing back at the chunks that evidence it (migration `0016`). The projection is
  deliberately conservative: it never changes a retrieval verdict, never promotes graph text to
  evidence, and separates `authored` relations from `candidate` ones so an inference cannot be
  mistaken for a claim somebody made. Deterministic precision was tuned against a labelled set
  rather than asserted.

  ⚠️ **The one thing the graph is measured NOT to do is rescue a retrieval miss.** The
  pre-registered graph-first probe replayed 46 frozen sessions through entity, relation and hybrid
  seeding and rescued **0 of 15** misses in every mode, against a bar of 5. That route is closed
  and recorded as closed in `docs/preregistrations/2026-08-28-graph-first-retrieval.md`; the graph
  ships for what it does describe, not as a retrieval improvement.

* **Authored authority tiers and exact dependency invalidation** (migration `0017`).
  `recall_graph.authority` declares how a memory was established (`policy`,
  `user_confirmed_decision`, `tool_observation`, `model_inference`), and `recall_graph.depends_on`
  names the sources a memory rests on. When a prerequisite expires or is superseded, dependents are
  projected as `dependency_invalidated` with the invalidation chain that reached them.

  `dependency_invalidated` relabels only a `current` record. Every other state already carries a
  more specific reason not to trust the document, and `ambiguous` and `invalid` in particular are
  fail-closed verdicts; overwriting them would replace an admission of ignorance with a confident
  explanation the reader would act on. The diagnostic and the chain are recorded either way.

* **`recall calibration auto`: re-establish a certified calibration on a rebuilt corpus without a
  person choosing when.** A corpus that grows daily invalidates a carry-forward binding routinely,
  and the previous answer was for somebody to notice. `auto` re-verifies the published threshold
  against the new generation and, when carry-forward refuses, refits on the stored certified query
  set with certification still gating the result. The query sets live in
  `recall_calibration_query_sets` rather than in a file beside the script, so a refit is
  reproducible from the database alone. Observed on the memory tenant: carry-forward refused at
  10.7% false confirm against a 10.0% bound, the refit ran, and certification passed.

* **A metadata-derivation version, so a parser change can actually reach an existing corpus.**
  Chunk reuse is keyed on tenant, URI, `sha256` and pipeline fingerprint, none of which moves when
  the code that DERIVES metadata from a document changes. Every chunk now carries
  `metadata_rule_version` and reuse requires it, so bumping that constant re-derives every source
  exactly once and later generations reuse the repaired result.

  This is a general form of a hazard `_BODY_RULE_VERSION` had already documented for one case. The
  cost of not generalising it was measured: recognising the `type:` facet reached **27 of 10,155
  chunks (0.3%)** after a `--force` rebuild, while 1,319 of 1,342 files declared one. `--force`
  builds a new *generation*; reuse is decided per *source*.

* **What a memo can now declare in frontmatter, in one place.** The parser is still deliberately
  not a YAML parser, and still keeps only what it recognises, but what it recognises has grown:

  | key | means | read by |
  |---|---|---|
  | `valid_from`, `valid_until`, `supersedes` | when this is true, and what replaced it | the trust layer |
  | `type` | the retrieval FACET: what kind of document this is | `recall.scope` |
  | `recall_graph.authority` | how the claim was established | dependency invalidation |
  | `recall_graph.depends_on` | the sources it rests on | dependency invalidation |

  ⚠️ Only the first row makes a truth claim. A facet says what a document IS and never whether it
  should be believed; nothing in the trust layer reads it. That separation is what keeps "three
  keys carry validity" true as the parser grows, and two design docs that had drifted from it were
  corrected.

* **The skills and the write-time hook now reach users down every install path.** Three of the
  four were wrong, each silently:

  | path | before | now |
  |---|---|---|
  | PyPI | no skills at all — `plugin/` is not a package | the wheel force-includes them |
  | `recall setup` | installed exactly one, named by a constant | installs every skill it discovers |
  | Claude plugin | no `PreToolUse` hook, unlike `recall setup` | all four hook events |
  | MCP registry | 3 environment variables declared | the two whose absence fails silently, plus `RECALL_MCP_TOOLS` |

  The installer's `SKILL_NAME` constant is the interesting one: adding a second skill installed
  neither it nor any future one, and nothing reported that. Discovery replaces enumeration, and
  the destination name comes from the skill's own directory rather than a constant, which is what
  stopped every skill from overwriting the first.

  `RECALL_EMBEDDER` is the omission that mattered most in the registry manifest. Several models
  emit 1024 dimensions, so pointing the server at the wrong one does not raise — it returns a
  confidently ranked list that means nothing.

* **A second published skill, `keep-memory-current`.** `check-memory-before-acting` covers the
  read side; this covers the write side, which is the half that decays first. It states the two
  moments that decide whether a memory store is worth anything — what you load when you start and
  what you write back before you stop — and the rules that make a memo findable later: one fact
  per memo with the cost that bought it, an index line is a pointer rather than the memo, delete
  what turns out to be wrong because a stale memory suppresses the retry that would correct it,
  re-index or the memo is invisible, and **verify with a search, never with a row count**.

  It ships the three failure modes rather than only the advice: a rename can fork a path-keyed
  store silently, a flat index stops working past roughly fifty entries, and any stated memo count
  will drift under concurrent sessions, so assert coverage instead of the number.

* **Section heading contextualization: a chunk is embedded with the headings it sits under.**
  A passage that says "it refuses when the lock is held" is unretrievable on its own, because the
  subject is three headings up. `recall.context` builds a deterministic contextual representation
  used **for embedding only** — the stored text and everything a caller reads are unchanged — with
  bounded title, section, neighbour and source segments so context cannot crowd out the passage. A
  1024-dimension profile ships alongside it, and the context mode and version are stamped on every
  chunk so a corpus can say which policy built it.

* **Preregistered evidence routing and state features**, with the LOCOMO routing population frozen
  so the arms are comparable across runs. Routing stays shadow or opt-in until promotion gates
  pass; nothing about the served path changes by default.

* **Folder and facet scoping: a second retrieval dimension over the vectors already stored.**
  `recall search --folder python --facet reference`, the same two arguments on the `recall_search`
  and `recall_evidence` MCP tools, and `Scope(folder=..., facet=...)` in the library. `recall
  scopes` lists what a corpus can be filtered by, with the count of documents declaring no value
  reported separately, because a scope that does not exist and a corpus with no answer both return
  nothing and only the listing tells them apart.

  🔁 **Corrected before release: BOTH dimensions need a rebuild, and the first claim here was
  wrong.** This entry originally said the folder dimension needed no re-index, on the grounds that
  the indexer already recorded a root-relative path. That is true of the `Indexer` path and was
  false of the generation build, which stored a bare basename, so the folder dimension was empty
  wherever it mattered until the fix listed under Fixed below. The facet is read from frontmatter
  at index time and lands on the next build for the same reason. Recognising that key also un-discards something every
  memo already declared: measured on the agent memory corpus, **1,312 of 1,335 files (98.3%) carry
  one**, across eight authored values.

  ⚠️ **A scope is a HARD filter and fails in the direction that hides things.** A chunk outside it
  is absent rather than ranked low, so an over-narrow scope is indistinguishable from a corpus with
  no answer. That is why the accompanying folder-affinity PRIOR reorders and prunes nothing, and
  why it ships **off** (`ScopePrior(weight=0.0)`): routing loses answers unrecoverably, and pruning
  the candidate pool would move the score distribution underneath a certified threshold fitted on
  an unfiltered one. The prior never writes `ScoredChunk.score` for the same reason. Whether it
  helps at all is unmeasured and pre-registered in
  `docs/preregistrations/2026-08-28-folder-scope-and-prior.md`.

* **A `PreToolUse` hook that searches project memory with the text the agent is about to write,
  and injects what matches.** Installed by default by `recall setup`, which asks before enabling
  it. It exists because an agent that has to decide to search mostly does not: an explicit
  instruction to search before writing measured an adoption rate of **0.067**, where this reaches
  1.00 by construction. The query is the DRAFT TEXT rather than a goal description, because draft
  text surfaced the governing memo for 11 of 11 sessions that needed it against 1 of 14 for
  goal-shaped queries.

  ⚠️ **Its benefit is plausible and unproven, and the pre-registration says so.** Paired A/B on
  executed checker endpoints: 17 of 34 control tasks failed against 12 of 34 with the hook, which
  is **6 rescues, 1 regression, McNemar exact p = 0.125** on 34 of a registered 48 pairs. That is
  not significant, and the record committed in advance that nothing ships on a non-significant
  positive. It is a default by owner decision. Full record and its four amendments:
  `docs/preregistrations/2026-08-27-write-time-hook.md`.

  What IS measured and is not in doubt: token cost is **-1% aggregate**, because it fires a median
  of 3 times a session rather than the ten the design assumed; and it rescued **nothing** on the
  hardest task family, which failed 6 of 6 in both arms with its governing memo in the corpus and
  in front of the agent on every write.

  The real cost is latency, and it is per TOOL CALL: **0.14s** when the payload is too short to
  query, **~1.0s** against a reachable corpus, **2.9s** against an unreachable one. That last
  number is why the handler stands down for five minutes after a failed connection, which brings
  a dead corpus from 2.89s to 0.19s per call. Turn it off with `write_time.enabled: false` in
  `~/.claude/recall-hook.json`; the hook is silent and costs 0.19s when disabled or unconfigured.

  Three properties it cannot lose, each tested and mutation-tested: it never denies a tool call, it
  never raises, and it never loads an embedder.

* **`RECALL_MCP_TOOLS`: serve a subset of the server's tools, to stop paying for the ones nobody
  calls.** Every tool definition is re-sent on every turn whether or not it is invoked. Measured
  2026-08-27 on `claude-haiku-4.5`: about 153 input tokens per tool per turn, so the full surface
  costs 5,727 input tokens per turn where the new `search` preset costs 3,731. Across 112 measured
  agent sessions the agents called exactly one tool, `recall_search`, and never invoked the other
  seventeen, which at that rate is roughly 30,000 wasted input tokens per fifteen-turn session.
  Presets are `all`, `search` and `read`; explicit tool names compose with them. Unset serves every
  tool, so an existing deployment is unaffected, and an unrecognised name refuses to start rather
  than silently serving less than the operator configured. This narrows what is *offered* and is
  not an authorisation boundary: scopes remain the only thing that gates execution.

* **`recall_agent`: RE-call as in-process memory for Claude Agent SDK applications.**
  `RecallAgentMemory` wraps the same `recall_mcp.service` functions the MCP server calls as
  in-process SDK tools (`recall_search`, `recall_evidence`; writes behind an explicit
  `write_tools=True`), with the same tool names, the same model-facing descriptions (drift-tested
  against the server docstrings), and byte-identical result rendering via the promoted
  `recall_mcp.service.serving_json`. Trust semantics survive the wrapping: a `TrustRefusal` is
  rendered as its wire form with `advice`, never conflated with an empty result. Ships as the
  optional `agent` extra; the package imports without the SDK installed.
  See `docs/USING_WITH_AGENT_SDK.md`.

### Fixed

* **The HNSW index served two queries that were supposed to be exact.** Both were planner cost
  decisions that track table statistics rather than code, which is why they surfaced as CI flaking
  four tests on an identical commit and identical resolved wheels. Postgres rewrites
  `min(embedding <=> v)` into an ordered scan behind an InitPlan when that costs less, and pgvector
  answers it approximately, so `top_cosine` could report a best cosine that was merely a good one.
  An approximate answer to an exact question is the failure that does not announce itself: the
  number looks reasonable and calibration is fitted on it.

* **A tool call made three database round trips where one would do.** The statement timeout now
  rides on the connection's own options and the active-generation lookup folds into the search as a
  scalar subquery. ⛔ The generation binding is NOT relaxed by folding it in: `recall_chunks_v1`
  holds every generation ever built, retired ones included, and a subquery matching no row yields
  NULL, which matches nothing — exactly what the explicit early return did.

* **The Claude Code plugin could not be pointed at the table its corpus actually lives in.**
  `recall quickstart` indexes into `quickstart_chunks` so a sample corpus can never be retrieved
  beside real memory, while `recall setup` uses `chunks`, and the plugin hard-coded neither: it
  asked for a DSN and a tenant and then read whichever table the default named. Wrong table returns
  no hits and no error. `table` is now a plugin setting, asked rather than assumed.

* **The folder dimension was empty on the only build path that runs in production.**
  `metadata->>'file'` was the bare basename on the generation build path while the `Indexer` path
  stored a root-relative one, so every chunk looked as though it sat at the corpus root:
  `folder=recall` matched nothing and returned zero hits, which a caller cannot distinguish from a
  corpus with no answer. A manifest carries no root, so one is derived from the longest directory
  prefix its objects share. Found by running the pre-registered probe, whose oracle folder arm
  retained 0 of 31 controls; zero is not corpus drift.

  ⚠️ A hit's `source` is now `recall/memo.md` rather than `memo.md` on generation-backed tenants,
  and a `source=` filter must be given the relative path. That is the value `recall_search` has
  always documented as root-relative, so the field now matches its contract.

* **54 verified defects across graph, reasoning and calibration**, from a deep audit that ran nine
  auditors, adversarial verification and two differential reviews over the projection and
  calibration paths.

* **Security: four audit findings and three hardening changes.** A loopback-only database default,
  a narrowed CI token scope, a refusal when row-level security cannot be enforced, a non-root
  container image, a JWKS response ceiling, a bounded decompression limit, and live bandit rules in
  CI. The prompt-injection surface is now named in the docs so that searching for it lands
  somewhere.

* ⚠️ **Importing a calibration bundle now re-derives its threshold, so a bundle fitted under the
  RETIRED `best_threshold` rule is refused rather than imported.** The refusal names both numbers
  and the remedy is to recalibrate; it is the safe direction, but the first person to meet it will
  read it as corruption, so it is recorded here. The rule changed when the q95 ceiling stopped
  landing on the sample maximum at the certification minimum, which is the same fix that makes a
  20-sample calibration outlier-robust. Only `import_bundle` is affected: stored artifacts are
  read through `verify_checksum` and are untouched.

* **A forged calibration bundle could install any serving threshold.** `import_bundle` re-derived
  the certification verdict from the bundle's own scores, but `Calibration.certified` never reads
  the threshold, so trivially separable scores certified honestly while the threshold beside them
  was whatever the author wrote, and `publish` promotes any certified draft. A fitted artifact's
  threshold and scale are now re-derived from its scores too. A CARRIED artifact is still not
  authenticated by this check, because its threshold is inherited and its error bound is computed
  over scores the bundle supplies: that gap is stated in the function's docstring along with what
  would close it, rather than left to be assumed absent.

* **`--manifest-sha256` and `--manifest-size` were accepted and ignored on a local manifest.** They
  were read only to build the reference that fetches an `s3://` manifest; a `file://` build parsed
  the manifest and verified nothing. `bin/build_generation_voyage.sh` passes both on every run, so
  an operator watching those digests scroll past believed a check was happening. Silently
  discarding a checksum somebody supplied is worse than never accepting one, because it
  manufactures exactly the confidence it fails to earn. They are verified now, in every
  environment, whenever they are given.

* **A local corpus could not be built in production at all**, which left `RECALL_ENV=development`
  as the only route — and that variable also selects which table is read, so the workaround for
  this gate is half of what split indexing from serving. The other half was the hosted-embedder
  gate fixed alongside it.

  The `s3://` path provides three things: allowlisted objects, content-verified objects, and bytes
  pinned forever by object versioning. `LocalObjectReader` already delivered the first two — it
  refuses without `RECALL_LOCAL_ALLOWLIST`, resolves symlinks and `..` before the containment
  check, and hashes every object it reads. It cannot deliver the third, and its own docstring says
  so: a local file can be rewritten after its manifest is written, so this is detection, not
  prevention. Production now requires the two properties that are achievable, and refuses to
  pretend about the one that is not. A whitespace-only allowlist is refused with the unset case.

* **A hosted embedder could never back a production generation, so a hosted corpus could not accept
  an upload at all.** `require_production_identity` demanded an immutable revision or artifact
  digest, and a hosted provider has neither by definition: it serves weights it may replace behind
  a stable model name, which is exactly why `RegisteredProfile` refuses to let one pin a digest.
  The two rules together made the gate unpassable rather than strict, and the only way through was
  `RECALL_ENV=development` — which also redirects reads to the legacy `chunks` table, so the
  workaround for the gate split indexing and serving across two tables with nothing reporting it.

  `EmbedderIdentity` now carries `hosted`, and admissibility is a separate question from pinning.
  `verified` is unchanged and still false for a hosted endpoint, so every caller asking "are these
  bytes pinned?" keeps its answer and the lineage record still reads `verified: false`. Nothing is
  claimed that cannot be checked.

  Two details worth knowing rather than discovering. `hosted` is deliberately **absent from
  `to_dict`**, so no pipeline fingerprint moves and no existing corpus is stranded from its
  calibration history by the upgrade. And the exemption had to be made in **two** places: admitting
  hosted at the gate alone leaves `create` refusing one line lower on `allow_unverified`, which
  both callers pass as `not pipeline.verified` — permanently true for hosted. That version passes
  every unit test of the gate and changes nothing a user can observe; a mutation run is what
  caught it, along with a third case where the flag was wired but never set.

* **The Claude Code plugin could not reach the corpus `recall quickstart` builds, and said
  nothing.** The plugin collected a DSN, a tenant and a trust mode; the MCP server had no table
  knob at all, so it opened the default `chunks` while the quickstart had indexed into
  `quickstart_chunks`. Measured 2026-08-25 by driving the stdio server with exactly the plugin's
  three variables against a live quickstart database: `recall_search` returned
  `0 relevant memory hit(s)`, with no exception and nothing naming the table. A well-formed empty
  answer is indistinguishable from an empty corpus, so the documented first-run path read as "this
  product finds nothing". `RECALL_TABLE` now exists on the legacy single-tenant store, the plugin
  asks for it, and `recall quickstart` prints all four values in the shape the plugin asks for
  them. Under `RECALL_ENV=production` or authenticated tenant routing the variable is REFUSED at
  startup rather than ignored, because those stores read `recall_chunks_v1` and could not honour
  it. A value that is not a SQL identifier is refused at import.

* **`recall quickstart`'s Docker preflight cost 14 seconds at the median and 56 at the worst.**
  It ran `docker info`, which gathers the whole system inventory, so its cost scaled with what was
  on the machine. Against the 60 second timeout it carried, that bound was only 1.06x the worst case: a
  marginally busier daemon would have reported a perfectly healthy Docker as "installed but did not
  respond". Now `docker version`, measured at 0.48s median (29.1x) with the same verdict on a live
  and a dead daemon, under a 20 second timeout. Record:
  `docs/preregistrations/2026-08-25-docker-probe-latency.md`.

* **The README told you to apply the schema by hand at `--dim 384` before running `recall setup`.**
  `setup` migrates the database itself, at whichever width the embedder you pick needs, which is
  why choosing the embedder comes first. Verified against an empty database: every pending
  migration applied unprompted, `schema_status` compatible with nothing pending. The manual
  command is kept for the case it is actually for, a serving role that cannot create tables.


* **`recall doctor`.** Six independent failures in this product present as one of two symptoms
  ("no tools" or "no hits") and only one of the six names its own cause. This checks the
  interpreter, the package, the console scripts on `PATH` (which is what a plugin install with no
  `pip install` behind it fails on), the embedder backend, Docker, the database, pgvector, the
  schema, **whether the table and tenant you are configured for actually hold any chunks**, the
  calibration and the Claude Code registration. It names the populated corpus when the configured
  one is empty, prints the repair command for every problem, writes nothing, never constructs an
  embedder (that downloads a model), and exits non-zero only when something is blocked. `--json`
  for machines.

### Changed

* **`recall --help` now says which command to start with**, rather than only listing twenty. Four
  of them can each be read as "the install". `recall setup` and `recall wizard` each explain how
  they differ from the other, and ten install-path subcommands gained the `description` that
  `recall <cmd> --help` shows; eleven operate-an-existing-install commands still lack one and are
  held under a ratchet in `tests/test_cli_discoverability.py`.
* The README uses one invocation style throughout (`recall <cmd>`) instead of switching to
  `python -m recall.cli` halfway down, which is pinned by a test over its fenced code blocks.


## [0.10.0] (2026-08-23)

### Security

* **Right-to-erasure now reaches the learned-sparse sidecar.** `delete_sources`,
  `delete_sources_across`, `replace_sources` and `generations.forget` scrub
  `recall_sparse_v1` in the same transaction as the chunk delete (`DELETE ... RETURNING id`
  feeds the scrub, so the ids come from the delete itself). Before, a forgotten chunk's
  SPLADE term weights — partially reconstructable content over a 30,522-term vocabulary —
  survived every erasure path except `drop_table`. The `RECALL_ENV=production` refusal on
  the splade backend stays until an orphan sweep exists for corpora encoded before this
  fix, and that gate now also matches `Production` and ` production ` (the bare compare
  meant a capital letter silently disabled it).
* **Forgetting a source now also unlinks its staged upload file.** `recall_forget` erased
  the DB rows and left the original text under `RECALL_INDEX_ROOT/uploads/`, where the next
  index run would re-ingest it. Cleanup is best-effort after the committed delete, reported
  in the result (`staged_files_removed`, -1 on failure with a warning in the message), and
  hard-confined to the uploads tree: a source indexed from the user's own directory is
  never deleted.
* **BREAKING: `recall_calibration_publish` now requires the `recall:admin` scope.** Publication
  changes the serve/abstain decision for every query a tenant runs — the blast radius the admin
  scope was defined for, and until now no tool enforced it: any write token could publish. An
  HTTP deployment whose write token publishes calibrations must add `"recall:admin"` to that
  principal's `scopes` (static token file) or grant it in the IdP role (OIDC). Stdio and the
  desktop-local runtime are unaffected. `recall_calibration_run` stays on write: it produces a
  draft and changes nothing served. The requirement is advertised to clients in the tool's
  `_meta` (`recall/requiredScope`), and admin calls draw on their own `admin` call budget
  (`RECALL_RATE_ADMIN_PER_MIN`, default 10/min).
* **`recall_ingest` now debits the same per-tenant `index_bytes` quota as `recall_index`.**
  Before, only the 50 MiB per-request cap and the write call budget bounded uploads, so a loop
  under the per-request cap could ingest roughly 300× the intended hourly embedding spend
  unmetered. The debit lands after staging and before any embedding, so a refusal costs nothing;
  a refused or failed ingest also removes its staged files instead of leaving them inside the
  index root for a later index run to pick up.
* **`recall_tenants` no longer hands the full tenant inventory to every read token.** In a
  multi-tenant deployment tenant ids are often customer names. An authenticated principal now
  sees its own tenant; the full provisioned list requires `recall:admin`.
* **`recall_job_status` is tenant-scoped and the job ledger is bounded.** A foreign tenant
  probing a job id gets the same `unknown` shape as a nonexistent one, and completed jobs are
  evicted by count and age instead of accumulating for the life of the process.
* **Failed bearer-token authentication is throttled before any hashing or JWKS work.**
  A process-global failure budget (`RECALL_RATE_AUTH_FAILURES_PER_MIN`, default 60/min, `off`
  supported) closes the gate against a brute-force or forgery storm. Valid tokens never touch
  it, and an identity-provider outage deliberately does not debit it. Token-file entries
  provisioned by `token_sha256` digest are now named in the boot log, since their length can
  never be verified against the 32-character floor.
* **`host.docker.internal` no longer counts as a local host for the default-credentials guard.**
  From inside a container it reaches the container HOST, which can be a shared machine. The
  compose quickstart keeps working: the guard warns instead of refusing for exactly this host.
* **Duplicate file names in one `recall_ingest` upload are refused** instead of last-writer-wins,
  and an oversized entry is refused from its encoded length before being decoded into memory.

### Added

* **`recall.errors.RecallError` is the common base of every deliberate exception.** Sixty-five
  exception classes existed with no shared root, so a consumer could not write
  `except RecallError` and had to enumerate families or catch built-ins. Every family keeps its
  historical `RuntimeError`/`ValueError` base first, so existing handlers keep working, and a
  structural test walks both packages so a new family cannot silently opt out.

* **The ATM-Bench row was accepted onto the public leaderboard on 2026-08-23**, under `RAG`, and
  it leads both columns. Five documents and the run artifact said "open, not accepted"; they now
  say what happened, and the artifact keeps its `state_as_of_2026-08-22: open` key beside a new
  `state_as_of_2026-08-23: merged` rather than overwriting it.

  ⚠️ **Acceptance retires two of the three limits and not the third.** The judge transport was
  ruled admissible and the placement is real, but the QS column is still not answer-model-matched:
  the board lists this row as answering with DeepSeek V4 Pro beside baselines answering with
  `Qwen3-VL-8B-Instruct`. Recall@10 remains the like-for-like column, and every document that
  quotes QS still says so.

* **The ATM-Bench harness that produced the published run is now in this repository, byte for
  byte.** `benchmarks/atm_full_run.py` and `benchmarks/atm_bench.py` are copied from the run's own
  commit without a character changed, hashed in `results/atm/atm_harness_20260823.json`, and pinned
  by `tests/test_atm_runner_published.py`, which fails on a single changed byte. The leaderboard
  submission had pointed at a commit that was on no public branch, so the code behind a published
  number could not be read, let alone checked.

  Both files are exempt from `ruff` and `mypy` with the reasons stated beside the exemptions: a
  style fix would make the published harness a different program from the one that ran.

  ⚠️ **This publishes the harness, not the run.** `recall/` has moved since, the answer model is a
  moving alias, and the dataset stays outside this tree, so a re-execution reproduces the method
  rather than the last decimal. `docs/ATM_BENCH.md` section 6 states all three.

### Changed

* **The wheel no longer ships the one-off research drivers.** `recall/eval` keeps its
  load-bearing slice (the wizard's calibration engine, the documented `labelled` CLI, query
  generation, and the sample corpus and labels the README points the wizard at) and drops the
  session scripts, benchmark drivers and result fixtures that never worked from a wheel;
  `recall/wizard/llm.py` (a preregistered experiment arm imported by nothing but its test)
  stays repo-only until that experiment resolves. Working from a clone is unaffected.
* **Benchmark-harness tests carry a `benchharness` marker** (1,011 of 6,591), so a
  product-only run is `pytest -m 'not benchharness'`. CI behavior is unchanged.

* **`recall quickstart` goes from a fresh `pip install` to three answered queries in one command,
  database included.** It starts a throwaway pgvector container on a free port, applies the schema,
  indexes a corpus that ships inside the wheel, and runs three queries chosen to show the retrieval
  contract rather than to flatter it: one answerable, one whose nearest match is a claim that was
  later retracted, and one it refuses. `--remove` stops the stack and destroys its volume,
  `--existing-dsn` skips Docker for anyone already running PostgreSQL.

  It deliberately does NOT calibrate, register an MCP server, or build the `recall-wizard` image
  the full installer builds. Those are the slow steps, and each is printed as a named next command
  instead. Every result carries `DEGRADED:INDEX_NOT_READY`, which is explained in the output rather
  than suppressed: the corpus genuinely has no calibration, and hiding that in the demo would
  misrepresent the one property the project is about.

  ⚠️ **`recall demo` is not a substitute and cannot be.** It indexes the relative path `corpus`,
  which exists only in a git clone, so from a PyPI install it indexes nothing. `quickstart`
  resolves its corpus from the installed package.

### Fixed

* **`RetrievalDiagnostics` reports `max_dense_score`.** The published ATM harness records
  the best dense cosine per question, and that field had only ever existed on the run's own private
  branch: publishing the harness without it would have published a program that raises
  `AttributeError` on its first retrieval record. Additive, defaulted to `None`, and populated at
  both of the retriever's construction sites.

* **The unanswerable query in the demo corpus did not abstain.** `recall demo`'s "llamas on mars"
  scores a top cosine of **0.505** against the 0.50 development threshold on `recall/eval/corpus`,
  so it answers, out of `secrets_handling.md`. It was the obvious query to reuse for `quickstart`
  and reusing it would have captioned an answer as a refusal. Replaced by measurement with one that
  clears the threshold by 0.054, and `tests/test_quickstart.py` now asserts the margin rather than
  the boolean, so drift toward the edge is visible before it flips. A query's absence from the
  corpus does not imply abstention; only the cosine does.

## [0.9.8] (2026-08-22)

### Added

* **ATM-Bench full-split results are published, with their limits attached.**
  [`docs/ATM_BENCH.md`](docs/ATM_BENCH.md) records the 2026-08-21 run over the benchmark's 1,013
  personal-memory questions, scored by ATM-Bench's own evaluator: QS 68.4264 and Recall@10 92.8924,
  backed by the committed artifact `results/atm/atm_bench_full_20260821.json`. The retrieval figures
  were recomputed for publication from the run's own retrieval records and reproduce the submitted
  values exactly.

  `benchmarks/atm_answer_diagnosis.py` decomposes the answer-side loss with **zero provider
  calls**, by aggregating the official evaluator's own per-question judgements, and refuses to
  write its artifact unless the replay reproduces the published score. Its output,
  `results/atm/atm_answer_diagnosis_20260822.json`, backs section 5 of the document; the whole
  document is under the claim gate, so CI checks those digits against it.

  ⛔ **This is not announced as a leaderboard placement.** The submission is an open pull request
  rather than an accepted row, the QS column is not answer-model-matched to the published baselines,
  the judge ran over a disclosed non-official transport, and the run commit is not yet on a public
  branch. All four are stated in the document and recorded in the artifact.

* **`recall calibration drift` says whether the corpus under a live calibration has moved far
  enough to need refitting.** Until now the drift question could only be asked *after* a rebuild:
  `resolve` compares fingerprints and answers `STALE` on any mismatch, which is a yes/no about
  identity rather than a statement about magnitude, and `carry-forward` needs a new generation to
  already exist. Nothing could be asked the question an operator actually has between rebuilds.

  Two tiers, and which one produced the verdict is always in the output. The **screen** is a
  manifest comparison over `(uri, sha256)`: no embedding, no retrieval, not even a model load. The
  **probe** replays the calibration's own stored labelled query set and measures what the frozen
  threshold now costs, per class, by the same two conditions `carry-forward` enforces. ⛔ **The
  screen firing is never reported as a verdict**: where the probe cannot run the strongest verdict
  is `recalibrate_recommended`, and the report names the check that was not made, so a directory can
  never reach `recalibrate_required` however total its delta.

* **`RECALL_AUTO_CALIBRATE` and `recall calibration auto` re-establish a calibration without asking
  for labels.** After a generation build: `off` does nothing, `warn` (the default) reports, `auto`
  additionally carries the threshold forward, or refits it on the same stored labelled evidence
  when it has to move. **Neither path loosens certification**, so the automation is in what gets
  run and never in what gets accepted, and neither invents questions: a tenant with no published
  calibration reports `skipped`, because deciding what the labelled questions should be is not a
  decision to make unattended.

* **`recall calibration carry-forward`** and the `corpus_delta` / `threshold_error_rates`
  primitives, rescued from an unmerged branch and rebased onto master.

### Changed

* ⚠️ **There is deliberately no corpus delta at which recalibration is demanded outright, and this
  reverses the design this feature started with.** Measured over 57 snapshots of three real corpus
  histories (`docs/preregistrations/2026-08-21-calibration-drift-trigger.md`): the frozen threshold
  first crossed the 0.10 error bound at a delta of **0.945** and never below it, so a delta-only
  rule at 0.25 fires on **56 of 57** snapshots and is right about **5**, a precision of **0.09**.
  The labels also proved far more durable than that rule assumed: at delta 0.981 only **27.5%** of
  the answerable queries' original evidence still existed and the false-abstain rate was **0.025**.
  What moved was the false-*confirm* rate, tracking corpus **growth** rather than change as such.

  This does **not** license raising `--max-corpus-delta` on carry-forward, and it was left at 0.25.
  That bound governs whether a threshold may be *inherited*, and what the numbers establish is that
  a delta is a poor alarm, not that a large delta is safe.


- `recall uninstall` also removes the desktop app's handoff file from the user config directory
  (`%APPDATA%/RE-call/runtime.json`), which the previous release looked for in the wrong place.
- `--selftest` resolves the embedder only when a model cache already exists, and says which branch
  it took. It was downloading model weights on a cold cache.

### Fixed

- **A desktop upload no longer silently shrinks the corpus.** Carried-forward files that live
  outside the upload staging directory (which is every file a wizard install indexed) are kept and
  the build reader is widened to reach them. Only a file whose bytes are genuinely gone is dropped,
  and the count is now named in the upload's own message rather than passing unmentioned.
- **A failed `docker compose down` is reported.** With the docker daemon unreachable, `recall
  uninstall` recorded no failure, printed `Removed N item(s).`, and deleted the stack file naming
  the containers that were still running — which then made them unnameable by the tool that left
  them. The stack file and `wizard.json` are now kept whenever the teardown fails, so the uninstall
  can be retried.
- **An uninstall no longer overwrites the install-time backup of the MCP client config.** It writes
  its own under a name that is never reused, and copies the source file's mode rather than creating
  it at the umask default, since that file carries bearer tokens.
- **A volume the stack declared `external` is never removed.** A fallback that derived the
  historical volume name could reinstate exactly the volume that had just been excluded as not
  ours. The fallback now applies only to a legacy stack that declares no volumes at all.
- **A failure inside `build()` no longer strands a generation.** The desktop upload's cleanup path
  called only `abandon`, which refuses any state but `ready`, so failures before `validate()` left
  a full copy of the corpus that `gc` could not collect.
- **A blank or relative data folder is refused** rather than silently becoming the process's
  working directory, and the terminal interview reports it as a refusal instead of a traceback.
- **`corpus_version` may no longer begin with `desktop-`.** That prefix decides which generations
  the desktop upload path abandons; a wizard corpus carrying it would have been reclaimed.



* ⛔ **The graphical installer could not open its own window, and 0.9.7 shipped that way.**
  `install_main` called `run_window(InstallerWindow(...))`. Python evaluates an argument before the
  call, so the window was constructed before `run_window` had created the `QApplication` it needs.
  Qt answers a widget built with no application by printing `QWidget: Must construct a QApplication
  before a QWidget` and aborting the process on its fatal handler: one line of stderr, no window,
  no dialog, exit `0xC0000409`. Every copy of the 0.9.7 installer did this, on every machine.
  `run_app` had the identical call shape, so the main desktop window carried the same defect.

  `run_window` now takes a **factory** rather than a window, so the application is created first and
  the ordering cannot be decided at a call site. Passing an already-built widget raises a `TypeError`
  naming the mistake instead of killing the process.

* ⛔ **The self-test that exists to prove the bundle runs was green for that build, and now cannot
  be.** `--selftest` constructed its own `QApplication` and then its own window, in the correct
  order, which is not the order the entry point used. It rehearsed a launch sequence nothing ships.
  Every desktop test in the suite had the same shape, and not by carelessness: once any test in a
  pytest session creates a `QApplication` it cannot be unmade, so no in-process test can observe a
  process that has none. The self-test now builds its window through `application_and_window`, the
  same code the entry point orders its launch with, and `tests/test_desktop_launch_order.py` adds a
  check that starts the real entry point in a **fresh interpreter** and asserts on the exit code,
  which is the only thing here that reproduces a double-click.


## [0.9.7]

### Added

* **Production promotion works, gated on certification.** `generation promote` under
  `RECALL_ENV=production` used to refuse outright with "unavailable in production until
  certification gates land". Those gates have landed: promotion now succeeds for a generation whose
  published calibration certified and is still bound to this pipeline and corpus, and refuses every
  other status by name (MISSING, DRAFT, UNCERTIFIED, STALE each need a different action from
  whoever hit it). `--unsafe-development-promotion` is refused there rather than ignored, so the
  development escape hatch cannot be carried into production by habit.

* **A desktop upload into a production tenant can reach CERTIFIED.** The gate above had no
  reachable door on that path: nothing in `generation_ingest` produced a calibration, so every
  upload ended built-and-validated but never live, with the CLI as the only route to a live corpus.
  It now calibrates and publishes before promoting, using the same query-set generator the
  installer uses. Measured end to end against a production tenant: a ten-file corpus certifies and
  goes live; a one-file corpus reports "no certifiable query set could be generated from 1
  chunk(s)" and stays ready — the corpus's own reason, not the gate's generic one.

### Changed

* ⛔ **`generation rollback` never refuses on certification grounds, and this reverses a gate that
  shipped for one release.** Rollback is the incident path, and a gate that blocks recovery
  precisely when recovery is needed trades a visible degradation for an invisible workaround. Two
  ways the refusal bit, both certain rather than hypothetical: `forget()` rewrites the corpus
  fingerprint of every generation of a tenant, so one erasure request left no rollback target ever
  again; and every generation an existing install is serving was promoted under `development` and
  has no published calibration, so upgrading would have removed rollback from all of them.

  The invariant is kept by REPORTING instead of preventing. `generation_rolled_back` now records
  the target's resolved calibration status and an optional `provisional_reason`, so a recovery that
  downgrades a tenant from certified to provisional is visible. Reasoning:
  `docs/UNCALIBRATED_FIRST_RUN_DESIGN.md`.

* **The certification gate follows the SERVING environment, not the build one.** `GenerationManager`
  takes `serving_environment`, defaulting to `environment`. The wizard is why: it builds every
  corpus under `development`, because a production build demands a verifiable embedder identity a
  bundled model does not have, then serves those tenants with `RECALL_ENV=production`. Keyed on the
  build environment, the gate ran on no tenant an install creates.

* **One definition of a pipeline identity.** `generation_ingest` assembled its own, hardcoding
  `provider="fastembed"` for every embedder and spelling out a chunker identity with an empty
  configuration. A generation built by the wizard and one built by a desktop upload therefore
  carried different pipeline fingerprints for the same pipeline, which is what makes a published
  calibration resolve STALE. Chunk boundaries are unchanged; only the recorded identity moves.

* **The `fastembed` extra is bounded to `<1`.** `embedder_artifact_path` walks a private attribute
  chain to find a model's own snapshot directory, and does so defensively — a release that renames
  it returns `None` rather than raising, which makes the pipeline identity unverified, which makes
  production builds refuse. An install that silently stops accepting uploads, with nothing pointing
  at the dependency that moved. Verified reachable on fastembed 0.8.0.

### Fixed

* **The certification gate decided from a different transaction than the one it authorised.** It
  opened its own connection while `promote` held the tenant and generation rows `FOR UPDATE`, so a
  concurrent `forget()` could invalidate the calibration between the verdict and the commit, and the
  connection was acquired while holding a lock. Measured: it is **not** a deadlock, which is what it
  looks like — a plain `SELECT` does not wait on `FOR UPDATE` under MVCC. Now resolved on the
  caller's transaction; a competing fingerprint rewrite waits for the promotion rather than racing
  it.

* **The artifact digest cache vouched for bytes that had changed.** Keyed by path with no
  invalidation, the first answer stood for the life of the process, so a re-download or a swapped
  model file kept a provenance claim no bytes on disk supported. Now keyed by file count, total size
  and newest mtime alongside the digest. This detects staleness, not tampering: someone able to
  write into the model directory can also set mtimes.

* **A generated stack could serve one version while every file on disk claimed another.** Adding a
  project inherits the existing stack's image tag so the new corpus runs the same recall as its
  siblings, but the Dockerfile was regenerated at the running version. Measured on a 0.9.1 stack
  under a 0.9.6 wizard: tag `recall-wizard:0.9.1`, Dockerfile `recall-rag==0.9.6`. Compose reuses a
  tag rather than building it, so the container would have started 0.9.1 in silence. The Dockerfile
  now follows the tag.

* **A refused upload no longer loses the previous upload's files or leaks its corpus.** A new build
  seeded its manifest from the ACTIVE generation, and a refused promotion never advances that
  pointer, so each upload dropped every earlier un-promoted upload's files. Measured against a real
  database: upload #2 reported 1 file where it should have reported 3. Builds it supersedes are now
  abandoned so `gc` can reclaim them.

* **Six operator documents claimed production promotion was blocked.** Each was true when written
  and falsified by the gates landing, and each was the document somebody reads before deciding what
  a command will do: `PRODUCTION.md`, `MIGRATIONS.md`, `CALIBRATION.md`, `GENERATIONS.md`,
  `FIRST_CALIBRATION.md`, `ENVIRONMENT.md`.

## [0.9.6]

### Added

* **The `documents` extra is now published.** It has existed in `pyproject.toml` for some time but
  no release ever carried it, so `pip install "recall-rag[documents]"` installed nothing and said
  so only in a warning:

      WARNING: recall-rag 0.9.5 does not provide the extra 'documents'
      --- pip exit: 0 ---

  pip exits **zero** for an extra a release does not provide, so every install of it succeeded and
  silently omitted `pypdf`, `pdfplumber`, `python-docx`, `openpyxl`, `python-pptx`, `xlrd`,
  `beautifulsoup4` and `python-oxmsg`. Anyone who installed it got a recall that accepted `.pdf`,
  `.docx`, `.xlsx` and `.pptx` files and extracted nothing from them, which reads as recall being
  bad at documents rather than as a missing dependency.

  Found while giving the Windows wizard's generated Docker stack an image it could build: the
  Dockerfile pins the running version, and a post-install import check turned the silent omission
  into a build failure.

### Changed

* ⚠️ **BREAKING, and it costs one full re-index: the incremental skip guard now keys on the whole
  embedding identity rather than the profile id.** `index._index_fingerprint` hashed
  `embedding_profile_id(embedder)`, which is ONE field of an `EmbeddingProfile`, so any two
  embedders sharing an id were the same embedder as far as the skip guard was concerned. It now
  hashes `EmbeddingProfile.fingerprint()`, bringing it into line with `recall/cache.py`, which has
  always keyed on the whole profile and whose docstring gives the reason: "The ID alone is not an
  identity".

  The hole was reachable. A 384-dimension corpus and a 1024-dimension corpus produced **equal**
  index fingerprints for the same file, so swapping the model left every file skipped, every vector
  stale, and the run reporting success with a skipped count. Ten identity fields now reach the
  fingerprint that did not before: model name, artifact digest, dimension, both encoder modes,
  normalization, instruction version, chunker version, context version and dependencies.

  **What you have to do.** Every `index_fingerprint` already stored in chunk metadata is now
  stale, so the next `recall index` over an existing corpus re-reads, re-chunks and **re-embeds
  every file, once**. Measured: the default `FastEmbedEmbedder()` moves from `a93f4428…` to
  `1832d370…`. There is no cache to soften this on the shipped paths, because nothing in `recall`
  or `recall_mcp` passes an `EmbeddingCache` to the `Indexer`; only the benchmarks do. Budget the
  re-embed on a metered embedder accordingly, and prefer to run it deliberately rather than
  discovering it inside an unattended job. Nothing is lost if you do not: the corpus keeps serving
  its existing vectors until it is re-indexed, since `index_fingerprint` is only ever compared to
  itself.

  **New re-index triggers, deliberately.** `dependencies` carries the inference-library version and
  the ONNX execution providers, so a fastembed upgrade or a CPU-to-CUDA move now re-fingerprints
  the corpus. That is the trade `EmbeddingProfile.fingerprint` already makes for the cache, for the
  same stated reason: a runtime change is free to move the last bits of a vector, and neither a
  cache nor a skip guard can tell. The two agree now instead of disagreeing.

  **`ContextPolicy.max_tokens` is now covered too**, in the same change and for the same reason.
  It selects a different rung of `contextual_passages`' degradation ladder, so two policies
  differing only in it build different passages and used to hash equal. It had been carried as a
  known gap on one ground only, that closing it re-fingerprints every corpus, and that cost is
  being paid here regardless; deferring it again would have charged a second full re-embed later
  for a one-term change. No shipped path sets it (`context_policy_for_profile` leaves it unset),
  so this widens the identity without moving any shipped corpus further than the paragraph above
  already does.

  ⚠️ `ContextPolicy.tokenizer` is deliberately **not** covered, and that is a decision rather than
  an oversight. It changes the passage exactly as `max_tokens` does, but a callable has no identity
  stable across processes: `__qualname__` collides for closures and lambdas and `id()` differs
  every run. An unstable term is far worse than a missing one, because the fingerprint would differ
  from itself and re-embed the whole corpus on every single run, silently and permanently. Closing
  it needs a caller-supplied stable tokenizer identity. A test pins the current behaviour so the
  limit is recorded rather than assumed.

### Fixed

* **An embedder built without a registered profile claimed `bge-small-symmetric-v1` whatever model
  it actually was.** `FastEmbedEmbedder.__init__` minted that literal (or `bge-small-asymmetric-v1`)
  unconditionally on the no-identity path, so the id was a label rather than a claim. Measured
  2026-08-18: a `fastembed:BAAI/bge-large-en-v1.5` embedder reported `dim=1024` under
  `profile_id='bge-small-symmetric-v1'`, whose registry entry is 384-dimensional, and a production
  corpus of 8,716 chunks had stored that pairing in its chunk metadata. The fallback id is now
  derived from the model name, dimension and encoder modes
  (`unregistered__BAAI__bge-large-en-v1.5__1024__symmetric`) unless the embedder genuinely is the
  model the legacy literal names, at the width the registry declares for it. The `/` is replaced
  because a profile id is interpolated into a result filename by
  `recall.eval.promotion.run.ArmConfig.key`, the same reason `SparseProfile` already did this.

  The embedding cache was never affected: `EmbeddingProfile.fingerprint` already covers
  `model_name` and `dimension`, so the two models keyed apart despite sharing an id. What was
  affected is `recall.index._index_fingerprint`, which hashes the profile id alone with no
  dimension term of its own. A bge-small corpus and a bge-large corpus therefore produced the
  **same** fingerprint for the same file, so the incremental skip guard treated a model swap as a
  no-op and left stale vectors in place. Verified by execution before the fix: the 384-dimension
  and 1024-dimension fingerprints were equal.

  ⚠️ **Scope of the change, which is narrower than it looks.** The default `FastEmbedEmbedder()`
  is bge-small at 384 and keeps `bge-small-symmetric-v1`, so its index fingerprints are
  byte-identical to before (verified) and no default corpus needs re-indexing. Registered
  enterprise profiles never reach this path at all. Only a corpus indexed with an *unregistered*
  model changes id, and for those the change is the repair: the next `recall index` run sees a
  different fingerprint and re-embeds, replacing vectors whose recorded provenance was false.
  Search keeps working in the meantime, because the stored `embedding_profile` metadata is
  reported as a diagnostic and never compared at read time. One thing to re-do deliberately: a
  calibration file fitted for such a corpus was written under the wrong id and will stop
  resolving, which is correct (a bge-small-keyed threshold does not transfer to bge-large cosines)
  but shows up as "uncalibrated" until it is re-fitted.

* **`recall generation build` recorded an overlap the chunker never used, and correcting it moves
  the pipeline fingerprint.** The chunker clamps overlap to `max_chars // 4`; the generation's
  `ChunkerIdentity` recorded what was asked for. So the record described a pipeline that did not
  run, and it was reachable with default arguments: `--max-chars 200` with the default overlap of
  80 chunked at 50 and recorded 80. Two configurations producing byte-identical chunks therefore
  fingerprinted differently, and a calibration binds to that fingerprint.

  ⚠️ **This is a deliberate break on rebuild, in exactly one region.** The recorded value changes
  only when `overlap > max_chars // 4`, which at the default overlap means any `--max-chars` below
  320. The default 800/80 is unchanged. Generations already in a database are immutable and
  unaffected, but rebuilding such a corpus with identical flags now yields a different
  `pipeline_fingerprint`, which costs the cross-generation chunk reuse keyed on that column and
  the binding of any calibration measured against the old generation. Re-run
  `recall calibration calibrate --publish` against the new generation. The pre-upgrade record was
  false, so there is no version of this that is both correct and non-breaking. `recall index` is
  unaffected: it takes neither flag and builds no pipeline identity.

* **The MCP server now honours `RECALL_TRUST_MODE`.** `docs/USING_WITH_CLAUDE.md` has told users to
  set it since the document was written, and it did nothing: the variable appeared nowhere in
  `recall_mcp`, and `search_memory` and `evidence_memory` were both called without `policy=`, so the
  service applied its strict default. Following the documented first-run path therefore produced
  `INDEX_NOT_READY` on every `recall_search` against a freshly indexed corpus, with the one
  documented remedy inert. The CLI honoured the same variable throughout, which is what let the gap
  survive: the same setting worked in one entry point and was silently ignored in the other.
  Strict remains the default, a misspelling such as `developmnet` still stays strict, and a relaxed
  server now logs a warning at every start rather than degrading quietly.

### Added

* `recall extract run|show --status-vocabulary W,X,Y` lets a corpus that states status in its
  own words, not the shipped memo set, be measured without every such claim being refused at a
  batch rung. It does not widen what `recall rewrite` may write: the write path still extracts
  under the shipped vocabulary and `route_relation` still refuses anything outside it.
* Promoted deterministic answer slot selection to a supported optional evidence path. Public
  `AnswerSlot` and `EvidencePolicy` exports, plus the LangChain and LlamaIndex evidence adapters,
  can require multiple answer components and abstain with `answer_slot_gap` when one is absent.
  Existing retrieval ordering remains the default. Beam selection and reasoning remain opt in.

## [0.9.5] (2026-08-15)

### Added

* Added model backed truth extraction: `recall/truth_extraction/`, turning memo prose into
  structured, quoted claims behind a refusing validation ladder. Off unless
  `RECALL_TRUTH_EXTRACTION=1`, runs on the ingest path only, never the query path. The
  extraction engine is a port with two implementations, a deterministic rules reference and an
  OpenAI compatible model engine (`pip install "recall-rag[extract]"`); whatever an engine returns
  clears the same ladder, so a model gains no ability to skip a rung.
* Added `recall extract run|show`, which reads a corpus and writes nothing, and
  `recall rewrite plan|apply|reject|verify`, which declares reviewed claims in corpus
  frontmatter. `recall rewrite apply` is a dry run by default and requires `--reviewer` and
  `--note` as argparse requirements, so the named human gate fires before any code runs.
* Added the `recall_rewrite_plan` MCP tool, read only. There is deliberately no
  `recall_rewrite_apply`: the MCP client is the model, and a reviewer id it can type is a field
  rather than a person. `recall_reasoning_proposals` and `recall reasoning proposals` gain
  `include_extracted`, defaulting to off so existing behaviour is byte identical.
* Added `recall extract run --cache PATH`, a persistent SQLite extraction cache, so re-ingesting
  an unchanged memo does not re-pay the engine for it. Entries are keyed on engine identity,
  engine revision, prompt revision, the file, its body and the corpus names, so an answer
  produced under one engine is never served for another. A path that is not a usable cache is
  refused before any engine call, a corrupt row is a miss and is re-paid, and a failed write is
  counted and reported rather than discarding the files already extracted. `--cache` was briefly
  a boolean because an earlier version accepted a PATH and ignored it; the flag came back when
  the persistence did. See [docs/archive/EXTRACTION_CACHE_DESIGN.md](docs/archive/EXTRACTION_CACHE_DESIGN.md).

### Fixed

* Fixed `recall extract run` aborting a whole corpus on one filename that is not valid UTF-8.
  A POSIX name arrives as a lone surrogate through `Path.glob`'s surrogateescape, and it raised
  twice: once hashing the cache key, which is computed for every file whether or not a cache is
  in use, and again printing the report, because reconfiguring stdout's encoding resets its
  error handler to strict. The first discarded every file already extracted; the second threw
  away a completed extraction at the last step, exiting 1 with empty output. Such a name is now
  reported with its bad bytes escaped.

### Changed

* **BREAKING: `PROPOSAL_SCHEMA_VERSION` moved from 1 to 2**, which rewrites **every** `ip_`
  proposal id in existence, including the checked in `results/reasoning_session3_proposals.json`.
  Version 2 adds `declares_validity` and `declares_status` to `ProposedRelation`, because a
  document asserting something about ITSELF is not a relation between two documents and forcing
  it into `references` would put a false relation into an audit record. The bump is the point:
  an id minted under a vocabulary that could not express validity must not be mistaken for one
  minted under a vocabulary that can. Anyone holding stored `ip_` ids must re-derive them.

### Fixed

* MTRAG Task B and C generation no longer scores an answer that the token ceiling cut off.
  `benchmarks/mtrag/generation.py` sent `--max-tokens` (512 by default) and never read
  `finish_reason`, so a truncated completion was written to the submission and judged as if the
  system had produced it. It now raises `CompletionTruncated`, unretried because the same ceiling
  cuts every further attempt, and the existing per-task quarantine keeps the task out of the
  submission and in the failures log.

### Added

* `recall setup` gains an optional reasoning arm step, asked after the entailment judge question
  and before the CLAUDE.md scaffold question. Answering yes writes four new environment
  variables: `RECALL_REASONING`, `RECALL_REASONING_MODEL`, `RECALL_REASONING_BASE_URL`, and
  `RECALL_REASONING_API_KEY`. Answering no writes `RECALL_REASONING=0` and nothing else, so
  "switched off" and "never configured" stay distinguishable in `.env`. The shipped reasoning
  tools do not read these variables yet; this writes the settings for a port the reasoning arm
  will use once it is built. See
  [docs/archive/REASONING_MODEL_SELECTION_DESIGN.md](docs/archive/REASONING_MODEL_SELECTION_DESIGN.md).

### Fixed

* Corrected `recall setup`'s refusal message for an embedder whose vector width conflicts with a
  table that already holds data. It previously pointed at a remedy that failed identically to the
  original problem. It now stops and tells you to choose an embedder matching the existing
  schema, or point setup at a fresh table name or database.

## [0.9.4] (2026-08-12)

Released straight from 0.9.2. 0.9.3 is deliberately skipped and will never exist.

Most of this release came from walking the documented quickstart on a clean machine as a new
user would, which found five defects on the path every new user takes.

### Added

* `recall setup` offers bge-base (768 dims) and bge-large (1024 dims) beside bge-small, each
  gated on having room for its own weights rather than on the shared download floor.
* `recall setup` refuses an embedder whose vector width does not match the table it will write
  to, naming the schema command that fixes it. Previously the mismatch surfaced on the first
  write, after the model had downloaded and the corpus had been read.
* `recall setup` lists retrieval options this machine cannot run yet, marked `(not installed
  yet)`, and prints what to install when one is chosen. They were previously hidden, which made
  the feature look absent and left no way to ask for it.
* `recall setup` scaffolds a `CLAUDE.md` and a `memory/` directory for the project, and indexes
  that directory once it exists.
* Added provider execution metadata for reasoning diagnostics and benchmark artifacts, including
  provider id, model id, model revision when available, token counts, latency, and monetary cost
  when providers expose it.
* Added a reviewed inference proposal promotion workflow with separate promoted fact records.
* Added experimental reasoning release notes covering opt in use, provider neutrality, citation
  constraints, CLI and MCP migration notes, serialized fields, limitations, and evaluation posture.

### Changed

* PostgreSQL 18 compliance is now declared and tested: local Docker uses
  `pgvector/pgvector:pg18`, CI runs schema migrations on PostgreSQL 16, 17, and 18, and the main
  integration job runs on PostgreSQL 18.
* Ported the MCP server to MCP Python SDK 2.x and raised the `mcp` extra floor to `mcp>=2,<3`.
* Raised the development Ruff range to `ruff>=0.16,<0.17` while keeping the prior lint baseline
  explicit in `pyproject.toml`.
* The shipped calibration sample now holds twenty answerable and twenty unanswerable queries.
  It previously held fourteen and five, below the certification floor, so following the
  documented path produced an explicitly uncertified threshold.
* The quickstart no longer assumes a clone. The compose file is inline, so `pip install` alone is
  enough to follow it, and the sample corpus that ships beside `recall/eval/queries.json` is now
  pointed at rather than left for the reader to discover.

### Fixed

* The quickstart's schema command failed on every fresh database. It passed a custom `--table`,
  but global migrations must be applied through the default target first, so a new user following
  the README exactly got `SchemaTooOld` from inside the library.
* The terminal video renderer writes its GIF before attempting the MP4, so a missing optional
  dependency no longer discards an asset that never needed it, and reports which file it did not
  write and why.

## [0.9.2] (2026-08-10)

### Added

- Added official MCP Registry metadata in `server.json`.
- Added the PyPI ownership marker required by the MCP Registry.
- Added the `recall-mcp` console script for registry clients using `uvx`.

## [0.9.1] - 2026-08-10

### Fixed

- Rebuilt the package description from the current GitHub README so PyPI no longer shows the stale
  pre-cleanup product copy or the incorrect MIT license sentence from the old buyer table.

## [0.9.0] - 2026-08-09

### Added

- Multi-query fusion through `HybridRetriever.search_fused(query, history, k, source)`.
- Reachable evidence boundary through package exports, CLI `--evidence`, MCP `recall_evidence`,
  and LangChain and LlamaIndex adapter methods.
- Request-time retrieval budgets, overload refusals, stage timings, and profile-sized MCP worker
  pools.
- FastEmbed resolved-provider reporting and provider-aware profile fingerprints.

### Changed

- Fast and quality retrieval profiles now carry separate concurrency and queue budgets.
- The quality reranker is pinned by artifact digest and refuses mismatched local trees.
- FastEmbed profile fingerprints changed, so profile-bound calibrations should be re-fitted.

### Fixed

- Restored package entry points, README sections, dependency declarations, and release smoke
  coverage that had been dropped during a merge.
- Split duplicate benchmark helper modules so pytest no longer collects colliding test names.

Full release detail: [docs/archive/CHANGELOG_FULL.md](docs/archive/CHANGELOG_FULL.md).
