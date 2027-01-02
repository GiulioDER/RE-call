# Supported API

This page names the public integration surface. Anything outside these paths may support
benchmarks, migrations, or experiments, and can change more freely.

This reference follows `master`. For a published release, check the
[release changelog](../CHANGELOG.md) for its compatibility notes. See
[compatibility](COMPATIBILITY.md) and [upgrading](PRODUCTION.md#upgrading) for current deployment
requirements.

## Python

| Surface | Import | Purpose |
|---|---|---|
| Trust search | `recall.trust.trusted_search` | Return verdicts, confidence, provenance, and abstention state. |
| Reasoning | `recall.reasoning.reason` | Run explicit opt-in reasoning from trusted retrieval, bounded provider ports, graph projections, and citation validation. |
| Reasoning graph | `recall.reasoning_graph.build_reasoning_graph` | Derive immutable, generation-bound authored and semantic graph projections for reasoning and proposal inspection. |
| Embeddings | `recall.embeddings.resolve_embedder` | Construct supported embedding backends from configuration. |
| Multimodal provenance | `recall.multimodal.build_media_ref`, `project_media_evidence` | Validate bounded media references and authorize original object references in the isolated multimodal tenant. |
| Image memory | `recall.images.remember_images`, `ImageMemory` | Validate images, keep each original once under its digest in a `file://` object root, and write one row per image (reference and supplied text, no bytes) with its multimodal vector. |
| Delivery record | `recall.delivery.record_delivery`; `recall.evidence.Exclusion` | Log what one search answer retrieved, delivered (and how: `image`, `caption` or `text`) and left out, with a reason per tenant and hashed chunk ID ([MULTIMODAL.md](MULTIMODAL.md#the-delivery-record)); a bundle names every hit it left out and the step that did, as `Exclusion` items in `EvidenceBundle.excluded`. |
| Receipt evidence fields | `recall.receipt_fields.extract_receipt_fields` | Extract reconciled item names, amounts, and quantities from trusted receipt text. |
| Generation store | `recall.generation_store.GenerationStore` | Serve immutable, tenant-scoped generations. |
| pgvector store | `recall.store.PgVectorStore` | Local indexing and retrieval over PostgreSQL plus pgvector. |
| Related evidence | `recall.related.trusted_related` | Opt in, independently trusted source, ordinal, supersession, or `caused_by` related evidence, returning at most 50 items. Supersession evaluates the complete matching lineage before limiting returned items; source, ordinal, and `caused_by` relations also limit candidates. `caused_by` follows the regression edge between audit records in both directions. The result's `trust_state` and `failure_code` say when the trust gate could not certify it. |
| Audit records | `recall.records.lookup_records`, `admit_record` | Exact lookup of the `recall_record` objects memos carry (schema `recall/schemas/recall_record.v1.json`), by anchor, id or full dump, each returned exactly as authored with its anchor match; and the index-time admission that keeps a valid record and drops an invalid one with a warning naming the file. No embedding, calibration or abstention. |
| Source security | `recall.security_policy.SourceSecurityPolicy` | Enforce source path rules (principal, operation purpose, classification against clearance, egress, and redaction) at indexing and serving boundaries. It does not consult the tenant: tenant isolation is the database's, through PostgreSQL row level security ([SECURITY_MODEL.md](SECURITY_MODEL.md)). |
| Current state | `recall.current_state.project_current_state`, `project_dependency_state` | Pure, generation-bound authored state projection; `project_dependency_state` returns only its dependency projection: it builds each source's authored state, which that projection is built from, but no served record per source and no projection id. |
| Lessons for a task | `recall.lessons.task_lessons`, `rule_statuses`, `parse_claim` | Split a trusted search into rules, candidates and cases by each memo's `recall_graph.claim`: a rule is served as a rule only when `k` distinct episodes support it and no later observation contradicts it (a superseded observation does not support, and stops contradicting once its chain of corrections reaches a valid one that nothing supersedes at that time, where a correction since forgotten or pruned counts and a withdrawn one does not; an observation that is only expired or not yet valid still counts; an observation outside the rule's `scope` neither supports nor contradicts it: its `instance` gives, for a name the scope fixes, a value the scope does not allow, where names and values compare in any Unicode spelling (NFC) and `*` allows every value, and an instance that does not state such a name still counts); an observation only for a task that has at least one instance key with the same value; a task's `scope` and `instance` match in any Unicode spelling too; a memo with no valid claim in no block. Claim text and memo status are read within a single snapshot context when the store supports snapshots. A trusted hit is eligible only while its excerpt and indexed memo version still match the store. `k` must be a positive integer, excluding booleans, even when no hit has verdict `ok`. `max_rules` limits the rules and the candidates, each on its own, and `max_cases` the cases: each must be an integer of 0 or more, excluding booleans, even when no hit has verdict `ok`, and 0 gives an empty block. With valid arguments and no `ok` hits, lesson selection returns empty blocks without reading the store. Contradiction checks only consider observations that failed while following the rule or share its rule key; a shared rule key contests only when the rule and the observation both state a `value` and the values differ, and an explicit null is a stated value. A `rule_key` matches in any Unicode spelling (NFC). Two values agree, for support and for contradiction, when they are equal at every level of their lists and mappings: strings and mapping keys compare in NFC, a boolean equals only a boolean, and 1 equals 1.0; a mapping with two keys that share one NFC spelling agrees only with a mapping that has the same keys as written, and its values follow the same rule. Contradiction checks use the full precision of accepted fractional timestamps. Claim objects still expose the projected UTC datetime as `at`. `AssistantMemos.remember(claim=...)` writes a validated claim. New publication requires claims that can be stored faithfully as UTF-8 JSON. A matching Python `request_id` retry can recover a prior receipt when the original memo bytes are already on disk. `parse_claim` and `AssistantMemos.remember` refuse Python claims with non-string field names. For `scope` and `instance`, `parse_claim` trims keys and values, coalesces equal aliases, and rejects conflicting values for the same key, in one Unicode spelling or two. `MemoFolder.write` and `AssistantMemos.remember` refuse fresh publication of those conflicts and retain exact retries of previously published requests. Indexed lesson reads retain existing rule scope predicates. An otherwise valid indexed observation with conflicting instance values can still contest a rule through a later failed follow or shared rule key disagreement, and contributes neither support nor case matches. Different values under two Unicode spellings of one name withhold only the support: such an observation can still contest a rule and still match as a case. |
| Query routing | `recall.query_class.classify_query` and `route_query` | Versioned deterministic query classes and shadow routing decisions. |
| LangChain | `recall.integrations.langchain.RecallRetriever` | Use RE-call as a LangChain retriever. `from_store(..., security_policy=, access_context=)` applies a [source policy](GETTING_STARTED.md#source-policy-in-a-retriever); without them every source is searched, whatever `RECALL_SOURCE_POLICY_FILE` says. |
| LlamaIndex | `recall.integrations.llamaindex.RecallRetriever` | Use RE-call as a LlamaIndex retriever. `from_store(..., security_policy=, access_context=)` applies a [source policy](GETTING_STARTED.md#source-policy-in-a-retriever); without them every source is searched, whatever `RECALL_SOURCE_POLICY_FILE` says. |
| Claude Agent SDK | `recall_agent.RecallAgentMemory` | In-process SDK tools, SessionStart digest, and `ClaudeAgentOptions` assembly for Claude Agent SDK apps ([USING_WITH_AGENT_SDK.md](USING_WITH_AGENT_SDK.md)). |
| Serving JSON | `recall_mcp.service.serving_json` | The one renderer every serving surface (MCP server, Agent SDK tools) uses, so results are byte-identical across transports. |
| Errors | `recall.errors.RecallError` | Common base of every deliberate recall/recall_mcp exception. Each family also keeps its historical built-in base (`RuntimeError` or `ValueError`), so existing handlers keep working. |

Call `trusted_search` and handle `TrustRefusal` as a failed trust check carrying a failure code.
For a returned result, check the trust state and abstention flag. Use the eligible evidence and
read the passages before making a claim. A diagnostic result from development mode can carry
hits with degraded trust. See [search outcomes](#search-outcomes).

Offset-aware validity bounds on structured facts and evidence cards are ordered by the instants
they represent. Their payloads retain each supplied offset. If a custom Python timezone returns
no UTC offset for either bound, the bounds follow Python's native datetime comparison rules.

Persistent fact ledgers store tuples as JSON arrays and convert integer keys to strings before sorting keys.
Evidence card stores compare cards in that JSON form. Two keys in the same mapping that become
the same string, such as `1` and `"1"`, are refused. Use an ISO 8601 string for a date or time
inside a fact's `object` or `context`. Fact application requests and evidence card stores refuse
a nested Python `datetime` before writing. The top-level validity fields still accept Python datetimes.

Callers that need only an evidence bundle's selection and decision can pass `EvidencePolicy(include_cards=False)`
to `build_evidence_bundle`. The bundle still contains the selected items and
decision, with an empty `cards` tuple. The default includes provenance cards.

### Receipt evidence fields

`extract_receipt_fields(bundle, source=None)` is an explicit Python call. It handles a receipt in one
current, certified evidence item. The supported format contains item rows with a name
and a final printed integer amount, followed by a subtotal or total that reconciles with
those rows. Quantities are integers from 1 to 99 and require an explicit multiplication marker
or a consistent position across multiple rows. Recognized footer rows after the subtotal or total
contain a footer label and an integer amount. Grouped thousands separators denote integer grouping
in this format.

When the caller knows the receipt's canonical source, pass that exact `EvidenceItem.source`
value as `source`. Extraction then considers only items from the selected source. An
unresolved numeric column in an item name makes the receipt ineligible. So does a row before the
subtotal or total whose label contains a recognized tax, service, tip, delivery or fee word. The
vocabulary is finite: an unrecognized charge label that reconciles is counted as an item line.

The result gives each field's value, chunk ID, and character offsets into the original text.
Use `field.quote(item.text)` with the matching evidence item to obtain its exact source span.
The caller receives `None` if the bundle is degraded or abstained, the layout is ambiguous,
or the selected evidence contains zero or multiple reconciled receipts.

`sum_receipt_item_totals(bundle, source=source)` computes the whole receipt's item-line sum
in printed integer units and returns the operand fields. Use it when the caller explicitly
requests every item line and has verified that the canonical source is complete in one evidence
item. The result retains repeated lines as separate operands. An unresolved source, multiple
items from that source in the bundle, or an ineligible receipt returns `None`.

The opt-in MCP tool `recall_sum_receipt_items(query, source, scope)` requires
`scope="whole_receipt"` and the exact canonical source. Its read-scoped response
includes the value, operand spans and index generation when calculated. A source
with multiple indexed chunks gets `status="fallback"`. The evidence and source
completeness checks share a read snapshot. A fallback with current
trusted evidence includes its scoped reader prompt, so the caller can continue
without another retrieval. Trust failures use the server's standard refusal.

## Unknown-term vocabulary check

`trusted_search` checks entity-like query tokens when the store supports a global vocabulary
lookup. Lite supports it through FTS5, and a PostgreSQL generation store through the active
generation's full-text index (`tsv`, its own configuration); the legacy PostgreSQL route does not.
The heuristic selects tokens of at
least three characters containing a letter and a digit, all-capital names, or an inner capital.
Plain words are not checked, and neither are ordinals, decades and clock times (`5th`, `1990s`,
`10am`, `10a.m.`, `14h`, `14h30`, the UTC hour `12Z`; with four digits, decades from the 1100s to
the 2190s), which say when rather than what. Timestamps such as `2027-01-05T10:00:00.123Z` and the
compact `20270105T100000Z` (years 1900 to 2099) are skipped too. The match goes by shape, so a name
with one of these shapes is skipped too, such as `45th` in "the 45th tournament". The period codes
`FY27`, `2027Q1` and `1H27` are checked, and so are `14H` and `1990S`, written with a capital,
`24h`, which can be a name or a duration, and the rare spelling `1030am`.
An absent token demotes otherwise `ok` hits to `unknown_term` and
the result abstains. `recall_search` then lists no `upcoming.candidates`. Other verdicts and raw
candidate scores retain their existing meaning.

Python results expose `diagnostics.unknown_term_check` and `diagnostics.unknown_terms`. Search
and evidence JSON, including in-process agent responses, expose those two fields directly:

| State | Meaning |
|---|---|
| `checked` | The vocabulary check completed. `unknown_terms` lists absent query tokens. |
| `unavailable` | The store lacks this capability, or a constrained request cannot safely use its global vocabulary. No lookup of excluded sources occurs and verdicts are unchanged. |
| `disabled` | `RECALL_UNKNOWN_TERM_GATE` disabled the optional check. |
| `not_run` | No check was reached or an older payload omitted these additive fields. |

An unavailable vocabulary check is not evidence that a term was absent. Calibration and
`trust_state` still govern trust; this check does not replace them. Source, folder, facet and
authorization constraints report `unavailable` until scoped vocabulary checking is supported.
`RECALL_UNKNOWN_TERM_GATE` defaults to `1`; `0`, `false`, `no`, or `off` disables it, ignoring case
and surrounding whitespace. An explicitly supplied `env` mapping controls the request even when
the process environment differs. See [ENVIRONMENT.md](ENVIRONMENT.md).

## Command Line

Every `recall` subcommand, in `recall --help` order. `tests/test_api_doc_drift.py` diffs this
table against the registered parsers, so a command cannot ship undocumented or linger here after
removal.

Global option abbreviations have the same meaning for every command. PostgreSQL driver exceptions
that reach the CLI entry point produce a generic diagnostic without the original driver text.

| Command | Purpose |
|---|---|
| `recall setup` | Guided local setup: embedder and reranker choices and optional CLAUDE.md/memory scaffolding. Without `--lite` it does not calibrate; `recall wizard` does. With `--lite` it calibrates the store it builds. Refuses a flag it would not apply: `--embedder` (the interview chooses it), `--tenant` other than `default`, and `--memory`, `--store` and `--no-register` without `--lite`; with `--lite`, `--tenant` and `--table` other than their defaults and a typed `sqlite:///` `--serving-dsn` (`--dsn`). |
| `recall wizard` | Build, calibrate, publish, and promote a generation, interactively or from a saved config with `--headless --config` ([WIZARD.md](WIZARD.md)). Ordinary `recall setup` configures the installation and neither calibrates nor builds a generation. |
| `recall uninstall` | Remove what setup installed: MCP registrations, hooks, and optionally the database stack. |
| `recall doctor` | Diagnose an install end to end and change nothing: interpreter, package, console scripts on PATH, embedder backend, Docker, database, pgvector, schema, whether the configured table and tenant actually hold chunks, calibration, and the Claude Code registration. Reports the active immutable generation or the selected physical table and gives repair instructions. An explicit development trust mode in a production environment emits the production warning. `--json` for machines. Exits non-zero only when something is blocked, so a missing calibration does not fail a script. |
| `recall quickstart` | From a fresh `pip install` to a real answer: start a throwaway PostgreSQL, index the bundled 22-document demo corpus into `quickstart_chunks`/`quickstart`, answer three queries, and show how to read the connection settings from the generated Compose file for the Claude Code plugin. `--remove` destroys the demo stack and its volume. Provisioning and removal for the same Compose path run one at a time. Docker provisioning requires a local Unix socket or Windows named pipe. It records a unique project name and the engine identity in the Compose file before creation. Quickstart reuses or removes only the recorded project on its recorded engine. For an older or unreadable Compose file, keep it, verify the original engine, back up any data you need, and manage the stack manually on that engine. To use its running database with quickstart, pass the verified database DSN with `--existing-dsn`. Calibrates nothing and registers nothing. |
| `recall schema` | Apply, inspect, and plan PostgreSQL schema migrations (`status`, `plan`, `apply`, `grants`), and rewrite the chunk and fact tables after erasure (`compact`, PostgreSQL 19 or later). Database guards check the selected schema connection. Generate strict serving grants and the controller role grants in separate invocations. |
| `recall manifest` | Build and verify index manifests (`create`, `inventory`, `verify`). Create publishes a complete file atomically and reports pins for the bytes it wrote. Its output directory must allow replacement and use of the persistent `.recall-output-<64 hex digits>.lock` sidecar that coordinates manifest publishers. These sidecar names are reserved. An existing target must be a writable regular file with one hard link. RE-call must be able to preserve its mode and, on POSIX, its owner and group. On Linux it needs permission to read and reproduce existing extended attributes, including access ACLs. On Windows it needs permission to read an existing target's access list and, if the new file's differs, to set it on the replacement; a shared folder that withholds the right to change permissions can refuse the replacement, and a list that differs when it is read again after the content is written refuses it. Verification reports manifest decoding errors and refuses empty or mixed-scheme object lists. An S3-hosted manifest must list S3 objects. |
| `recall lite` | The one-file local store (`recall setup --lite`). `refresh` indexes what changed in the memo folder under the store's write lane and recalibrates. It refuses to index if the recorded embedder changes while it waits. Forced refresh, prune overrides, and binding changes wait for their own turn. `--check` reports what a refresh would find and writes nothing. The MCP server runs the same refresh on its own when `RECALL_INDEX_ROOT` names the folder: at start, and before a search at most every `RECALL_LITE_REFRESH_INTERVAL` seconds (30), waiting up to `RECALL_LITE_REFRESH_WAIT` (3); `RECALL_LITE_AUTO_REFRESH=0` turns it off. A refresh that indexes a memo new to the store proposes the older memo it most likely replaces and lists the claim under `supersedes?`; `review` decides them: `review list` shows the claims waiting, `review accept <claim>` writes `supersedes:` into the newer memo and `review reject <claim>` records the claim so it is never proposed again (`--note` keeps your reason). A decision that requires reconciliation exits 1. Review refuses an explicit tenant or table that does not match the store. Lite commands refuse a broken dotenv file before resolving their store unless you use `RECALL_IGNORE_BROKEN_DOTENV=1`. |
| `recall generation` | Immutable generation lifecycle (`build`, `validate`, `promote`, `abandon`, `rollback`, `list`, `gc`, `hold` and `release`: keep one generation from `gc` until it is released, with a recorded reason; `stated-facts`: record the facts a generation's memos state, the active one by default; `rescue`: build the atomic rescue artifact a generation serves with, the active one by default, which `promote` and `rollback` do themselves under an active rescue). A build reports manifest decoding errors and refuses empty or mixed-scheme object lists. The build summary names the tenant and generation to validate with the same database selection. After validation makes the generation readable, the CLI runs the configured drift advisory. Auto mode also attempts to bind calibration to the validated generation when drift is stable. Use the same embedder configuration as the build. The advisory checks it against the generation’s recorded pipeline before scoring. If stated facts could not be recorded after promotion or rollback, the warning identifies the tenant and generation to use when retrying against the same database. `promote` and `rollback` also print how many memos the activation added, removed or changed, and record which ([GENERATIONS.md](GENERATIONS.md#what-an-activation-changed)). |
| `recall graph` | Inspect (`status`) or rebuild (`rebuild`) the deterministic Evidence Graph V1 without changing chunks or generation identity. On PostgreSQL `rebuild` takes `--generation`; on a lite store the graph belongs to the file's one corpus, so `--generation` is optional (see [LITE.md](LITE.md#see-how-memos-link)). `compile` builds the opt-in LLM-compiled graph (`RECALL_COMPILED_GRAPH_*`, off by default) for the corpus in force. A Lite build must use the store's recorded embedder settings. `--dry-run` estimates its cost without initializing an embedder or sending a provider request, `--force` clears a backoff left by a credit or provider stop, `--retry-rejected` sends cached refusals again. |
| `recall index` | Index a folder of supported documents or code. For a Lite store, verifies the embedder binding under the write lock and asks for a retry if it changed while the command waited. An empty `--embedder` value does not authorize switching models. After writing, it prints calibration and stated-facts results as they become available and completes upkeep even if output fails. |
| `recall forget` | Permanently erase indexed sources; the right-to-erasure path. Facts whose only evidence they were are retracted, and the values the sources supplied are erased from the fact ledger and the evidence cards (rewritten in place under fresh ids); the replay receipts naming them are deleted. A recorded index prune keeps a saved evidence card until its source is intentionally erased. The preview and `--yes` accept the stored source or the root-relative file that a search hit or `recall provenance current` shows. To choose one memo, give its full source path: a file name other memos have or had can choose another memo, be refused or leave facts in place. The table is in [which memo a file name stands for](PROVENANCE_CONTROLLER.md#which-memo-a-file-name-stands-for). `--vacuum` also compacts a lite file. Lite erasure uses the stored vector width. Embedder construction for calibration runs only after a deletion commits. |
| `recall withdraw` | Erase indexed sources that were a mistake, as `recall forget` does (fact values included), and give back what they superseded: their `supersedes:` claims become void and the chain is spliced; each fact statement accepted on their evidence alone is withdrawn and stops retiring what it superseded (a fact another memo still states stays current and can keep retiring that value; see `recall_withdraw`). It then records the facts the served memos state, as an index does, so a value the withdrawn memo kept from being stated again is listed at once. Previews by default, `--yes` to act; served on a lite DSN. |
| `recall supersession` | The `supersedes:` declarations agents wrote through `recall_ingest` or `recall_index`, which are held for a person's approval, within the limits in the security model. `list` shows each source, what it would replace, and its full revision. Use `approve <source> --revision <revision>` to approve one reviewed revision. With source names alone or `--all`, `approve` requires a terminal and asks the operator to confirm the displayed revisions. Approval of a revised declaration requires a new review. For staged uploads on PostgreSQL v1 generation stores, editing the upload holds that revision's declaration until it is approved. Works on Lite and PostgreSQL. Under a source policy it lists and approves only the declarations the operator described by `RECALL_PRINCIPAL`, `RECALL_CLEARANCE`, and `RECALL_EGRESS_ALLOWED=1` for a rule that sets `allow_egress`, may read and whose targets are indexed and readable too. A removed target still counts as indexed if its own `supersedes:` was in effect when it was removed. `list` always says so, and `approve` says so when it finds nothing to approve. Set `RECALL_EGRESS_ALLOWED` for this command only: it also lets other commands send text the policy covers to hosted models. A reference that does not give the target's own folder is offered only to a caller the policy lets read every source its rules name. Otherwise, if the target is in a folder, write the reference with that folder and index the note again through `recall_index` or `recall_ingest`, so that it is held for review. To take an approval back, `recall withdraw` the source. See [SECURITY_MODEL.md](SECURITY_MODEL.md#supersession-is-an-assertion-by-whoever-writes-the-corpus). |
| `recall search` | Query an indexed corpus through the trust layer. Exit 0 for an answer or a development diagnostic without abstention. Exit 4 for abstention, 5 for a trust refusal, 6 when the question is out of scope, 1 for any other error, and 2 for a usage error. The refusal diagnostic starts with the failure code on stderr. See [Search outcomes](#search-outcomes). |
| `recall scopes` | List the folders or facets a search can be filtered by, with their sizes. Lite metadata commands require an existing store with a valid identity and corpus schema. |
| `recall reasoning` | Inspect projections (`projection`), proposals (`proposals`), queries (`query`), traces (`trace`), audits (`audit`), and opt-in reasoning without changing ordinary retrieval behavior. Query and trace accept `--graph-expansion auto|off|one-hop`; `auto` uses bounded global one-hop expansion for nonempty queries. |
| `recall extract` | Extract structured truth claims from memo prose (`run`, `show`). Reads only; writes nothing. Off unless `RECALL_TRUTH_EXTRACTION=1`. The OpenAI request timeout defaults to 60 seconds and must be finite and positive. |
| `recall rewrite` | Review extracted claims and model-judged supersession pairs (`plan`, `apply`, `reject`, `verify`) and declare accepted ones in corpus frontmatter. Applying a rewrite refuses memo files with multiple hard links. On Linux it also refuses a memo whose access control list or other visible extended attributes cannot be kept. It also refuses a memo whose owner, group or mode differs after they have been copied. On Windows it also refuses a memo whose access list cannot be kept, does not allow the replacement or differs when it is read again after the content is written. Dry run by default; `--reviewer` and `--note` are required. The supersession arbiter is off unless `RECALL_SUPERSESSION_ARBITER=1`; nonfinite confidence replies are refused and cannot produce proposals. |
| `recall dashboard` | Open a local review page (127.0.0.1 only) for supersession proposals. If the local port is busy, choose an available port with `--port`. The review page shows agent reports from `recall_report_stale` (the local sidecar, and with a connected corpus database also the `stale_report` rows of the tenants named by `--reports-tenant`, defaulting to the SQLite file's tenant or `default` for PostgreSQL, the tenant every RE-call surface opens, mapped to this folder's memos and their quotes recovered from them) and cached arbiter judgements. Accepting writes `supersedes:` into the newer memo exactly as `recall rewrite apply` does; rejecting records the claim so it is not proposed again. If either memo has changed since the review page was opened, reopen the claim before deciding. Also a reader that renders each memo with what replaced it and what links to it, a 3D memory graph, a person-only editor for `supersedes`, validity dates and status, recent activity and memory health, all from the memo files. If dotenv loading fails and neither `--root` nor an exported `RECALL_INDEX_ROOT` selects the memo root, the dashboard refuses to use the current directory unless `RECALL_IGNORE_BROKEN_DOTENV=1` is set. Without a DSN file it reads the SQLite store selected by `--serving-dsn`, `RECALL_SERVING_DSN`, or `RECALL_DSN`, in that order. `--db-dsn-file` takes precedence, must contain UTF-8 text, must not hold the published `recall:recall` credentials for a non-local host, must not name a connection service (`service=NAME`) unless it also holds both a user and a password other than that published pair or `PGSERVICE` names the same service, whose resolved values are then checked for the published credentials (`RECALL_ALLOW_INSECURE_DSN=1` turns off both refusals), and is required for PostgreSQL through a SELECT-only role (optionally with `--tunnel HOST`; SQLite rejects a tunnel). Scoped database reads set the selected tenant context for row-level security. Tenant inventory requires an authorized cross-tenant reader or a role with an explicit `recall.tenant_id` session default; a missing context is reported as unavailable. The corpus database is read over a read-only session: tenants with their embedder, size and calibration, generations, the searches recorded by the decision ledger (`RECALL_DECISION_LEDGER=1`), and a Control page counting, per memory, how often search returned it beside what agents reported with `recall_report_use`. A home page lists what needs attention; a top bar finds memos and switches corpus. The corpus picker lists the tenants that exist, the default one first; `--tenants NAME[=LABEL],...` (or `RECALL_DASHBOARD_TENANTS`) puts your own main tenants first, with labels, and only a pinned tenant that is missing is shown as not built. With the database it also draws any corpus's graph from the database (`/graph?corpus=TENANT`: supersessions, authored links and Python imports between files, plus files that share an uncommon name) and opens one file's page from it (`/corpus/source`): its state, what replaces it, its relations, imports and chunks. A Configuration page shows what RE-call runs with on this machine, in each RE-call MCP server registered for the project, and (with `--config-host HOST`) on a remote host, each report produced by `python -m recall_mcp.config_report` where the values live, so a value is withheld there when its key is flagged secret or named like a credential, and the credential shapes it recognises (URL userinfo, credential query parameters, keyword passwords, authorization values) are replaced in the values it shows; a credential in another shape is shown. Calls no model. |
| `recall demo` | Index the sample corpus and run example searches. |
| `recall code` | Index RE-call source code and run example code searches. |
| `recall image` | `add` remembers `.png`, `.jpg`, `.jpeg` and `.webp` files in the `re-call-multimodal` tenant on PostgreSQL ([MULTIMODAL.md](MULTIMODAL.md)): each original is written once under its SHA256 digest below the `file://` `RECALL_MULTIMODAL_OBJECT_ROOT`, and one row holds its reference, the text given with `--text`, `--caption` and `--ocr`, and the multimodal vector of image and text. Refused unless `RECALL_MULTIMODAL_ENABLED=1`, `--tenant re-call-multimodal` and `--embedder voyage-multimodal`; refused on a lite store and on the generation route. |
| `recall lint` | Validate memo frontmatter and corpus shape. Repair proposals use prose and resolve qualified paths within the corpus. Applying reviewed proposals holds one corpus lock for the batch and refuses memo files with multiple hard links. On Linux it also refuses a memo whose access control list or other visible extended attributes cannot be kept. It also refuses a memo whose owner, group or mode differs after they have been copied. On Windows it also refuses a memo whose access list cannot be kept, does not allow the replacement or differs when it is read again after the content is written. It reuses the graph while the corpus stays current and checks each edge against earlier writes. `--semantic` checks for missing supersession links using a temporary PostgreSQL index. By default it uses the active embedder's calibrated threshold when available and 0.70 otherwise. It skips indexing and retrieval when there are no eligible closed decisions. It can reuse matching passage embeddings from the configured cache without adding entries. Semantic lint refuses when a source policy is configured, before scanning, applying fixes, or preparing an embedder. |
| `recall check` | Validate one memo, optionally in strict mode. Prompts name memo identifiers safely and offer only candidates whose identifiers can be displayed unchanged. Each candidate appears once, in order of its first reference. |
| `recall calibrate` | Fit an abstention threshold from a labeled query file (legacy single-shot form). |
| `recall calibration` | Calibration artifact lifecycle (`calibrate`, `carry-forward`, `drift`, `auto`, `list`, `show`, `export`, `import`), the reported near-miss certificate (`near-miss`), and the served versus exact maximum diagnostic (`served-gap`). After `carry-forward` or `auto` publishes a calibration for the active generation, it attempts the configured atomic rescue rebuild before writing its publication result. Publication upkeep reuses the scoring embedder, and `auto` loads it only when scoring is needed. For `drift`, use `--glob` only with `--path`. `query-review` samples captured cases and records human reviews. |
| `recall provenance` | Apply structured facts through the deterministic provenance controller, inspect the current fact projection, rebuild the materialized current facts from the ledger, or erase every fact value of a tenant (`apply`, `current`, `rebuild`, `erase`). Managed Lite and PostgreSQL apply use the configured source policy and the CLI caller's retrieval context. Lite current facts, rebuild checks, and erase previews read existing state without migrating the store. If explicit Lite compaction fails after commit, erase emits the receipt with a cleanup warning and exits 1. With a configured controller DSN, PostgreSQL writable rebuild, reconcile, and erase verify that the controller targets the serving database and resolves the required fact relations in public. The operation connections then use a fixed public-schema search path. On PostgreSQL, `erase --yes` waits up to 300 seconds for other operations of the tenant, such as fact applications, index runs, generation gc and other erasures, to end, and otherwise erases nothing. The erase covers the observations that measured a value it erases, on both stores: their value and the hash of their output go, and the report counts them in `observations_redacted`. |
| `recall observations` | List the recorded fact observations of the tenant as JSON, each with its `expires_at` and its `live` flag, which is false once the observation is removed and ignores expiry (`list`), or remove one by its id (`remove`), which appends a removal row and undoes everything the observation caused: the facts it retired are served again and the writes it refused can be made. An unknown or already removed id is refused and nothing is written. Listing observations in a Lite store does not migrate it. An observation whose value a tenant erase erased keeps its key and its instant, lists `{"redacted": true, ...}` as its value, and refuses every claim of its key at that instant until it expires or is removed. |
| `recall observe` | Run the probe registered under an id in `~/.recall/probes.toml` on this machine, parse its output, and print the observation with `signed`, the text `recall_observe_fact(signed=...)` records. It signs with the key in `~/.recall/probe.key`, opens no store and records nothing itself. |
| `recall backup` | Inspect, create, verify, and restore encrypted Aurora backups through the explicit `status`, `create`, `verify`, and `restore` workflows. Restore requires `--confirm RESTORE_NEW_CLUSTER`. Omit `--restore-time` to restore to the latest available point. An explicitly supplied timestamp must be valid. Snapshot creation requires `rds:DescribeDBClusters` permission and affirmative encryption metadata on the source cluster and the returned snapshot before it reports success or uploads an optional receipt. `verify` checks snapshot metadata. Supplied receipt destinations must be nonempty. |
| `recall secret` | `verify`: verify that every running ECS task reports the intended nonsecret secret version identifiers. |
| `recall idempotency` | `reconcile` records an operator verified mutation result after a replay result was lost. The database and tenant select the receipt ledger. A scratch `--table` is refused. Receipt conflicts are reported as CLI refusals, including conflicts with a concurrent writer. |
| `recall records` | Look up audit records by exact key, with no embedder: `--anchors FILE` (a JSON list of `{file, symbol, code_sha}`, with `--repo`), `--id`, or `--all` for a complete dump of the tenant's records. `--repo` is required with `--anchors`; with `--id` or `--all`, only records of this repository. `--kind` filters, `--json` prints the envelope the `recall_records` MCP tool returns. Each record carries its `recall_record` exactly as authored, its anchor match (`exact`, `symbol_changed`, `file_only`), and its supersession and `caused` edges; superseded and expired records are listed and marked (`superseded_by`, `expired`), never hidden. Applies the source policy (`RECALL_SOURCE_POLICY_FILE`) as `recall search` does: a record in a denied file is left out, and a denied successor reads `<withheld>` (so does one whose file cannot be placed for the policy, a path two roots hold). A record a `supersedes:` reference names among several files reads `<ambiguous>`. Served on a lite store. A fourth form, `--select-fix FILE`, selects one fix (see [Verified fix selection](#verified-fix-selection)): it requires `--repo`, refuses `--kind`, always prints its own JSON decision (so `--json` changes nothing), and exits non-zero on a request over 4 MiB or one that fails validation. |
| `recall-enterprise` | Manage generation routing and readiness for production deployments. `status` reports the outbox depth as `pending_event_count` and never returns pending event payloads. `retire` marks the generation retired across the database. It checks the route and pending events for the named tenant. Verify that every tenant has detached before retiring a shared generation. |
| `recall repair-checks` | `prompt`: prepare a check selection prompt; `resolve`: validate the chosen checks; `feedback`: package the observations for a repair retry. See [Repair check selection](#repair-check-selection). |

The Claude Code hook uninstaller keeps saved relay process IDs until it confirms exit.
It reports status 1 when it cannot confirm all retained relays have stopped. See
[session hook shutdown](USING_WITH_CLAUDE.md#session-hooks-what-makes-the-tools-get-used).

CLI commands that use the runtime route report invalid settings such as
`RECALL_INDEX_MODE` as a command error and exit with status 1.

`recall forget --yes` and `recall withdraw --yes` print the erasure receipt, including any cleanup
warnings or informational notes. On Lite, the receipt comes before a requested `--vacuum`.
If the checkpoint after that vacuum does not finish, the command prints a separate warning.

- **Status 1** means erasure cleanup failed or the command could not verify removal of residue.
  This includes failures cleaning the migration outbox, fact ledger, staged uploads, embedding
  cache, atomic rescue, compiled graph, or memo request journal. It also covers old cache entries
  without a text digest and rescue or compiled graph roots that could not be checked. On Lite,
  a failed SQLite finalization or one-time vacuum, or a blocked checkpoint during erasure or
  after `--vacuum`, also gives status 1.
  A recorded rescue or compiled graph folder that no longer exists cannot be checked, so it can give
  status 1 on every run. If the folder was deleted and not moved, create it again, empty.
- **Status 0** means that every cleanup step this run had to do succeeded. It does not clear a warning
  from an earlier run: a repeat that finds nothing left to delete does not retry the staged uploads,
  the embedding cache or the atomic rescue, so remove what the first receipt named.
  A receipt can still note that a shared file name
  deliberately left a fact or saved evidence in place. A withdrawal can also note that a fact
  could not be traced because a memo was already missing and had no record of its chunks.
  Both notes are informational and leave the status at 0 when cleanup succeeds.

`recall-enterprise status` reads the generation registry once and reports both valid and
unusable entries. Tenant status reads the registry, migration ledger, route and pending
count from one read-only database snapshot. It shows the routed generation IDs even when
a legacy table name is unusable for serving. `recall records --anchors` validates the request even when
the Lite database file is absent.

`recall schema apply` requires `--migration-dsn` or `RECALL_MIGRATION_DSN` before inferring
the embedding dimension. `recall schema compact` also requires the migration DSN. `schema status` and `schema plan` prefer it when set, and PostgreSQL setup uses it for DDL when set. Full PostgreSQL setup rejects a Lite serving or migration DSN before opening either database. Lite has no standalone schema compaction command. An intentional Lite `recall forget` compacts its file when given both `--yes` and `--vacuum`. The erasure itself zeroes freed bytes. `recall secret verify` rejects repeated names in `--versions`
before contacting ECS. When quickstart provisions its own database, it checks for Docker
Compose 2.3.3 or newer before provisioning.

`recall-hooks logout` attempts to clear the keychain, fallback credential file, and access-token
cache for the configured account before reporting results. If any store cannot be cleared or confirmed
clear, the command exits with status 1 and writes one fixed diagnostic per failed store to stderr.
On a failed logout, stdout reports when at least one keychain entry is confirmed absent after a
delete call returns normally. It also reports matching entries removed from the fallback file
and says when the cache is clear.
The command exits with status 0 when all stores are clear. Missing entries, missing files, and the
absence of a keychain backend count as already clear.
Keychain verification is limited to entries visible to the selected backend after the delete attempt.

### Snapshot-checked SQLite rules

`recall search "account opening date" --sqlite-snapshot analytics.sqlite`
returns the evidence bundle and rendered prompt for the local SQLite file
that the caller will query. Use the returned `prompt` as the model input.
The command uses the existing retrieval trust gate and checks the selected
field notes within a read-only SQLite transaction.

A field note begins with a `table.column` line. Put a date representation on
its own line as `Format: YYYY-MM-DD` or `Format: YYMMDD`. The verifier also
accepts `in the form YYMMDD` on its own line. A note with a single supported
declaration is checked against all non-null values. A checked item carries the
format observed in the snapshot in its own `snapshot_format` field, which only
the verifier sets; the note text never states it. The prompt's system message
then tells the model what the field means and that it takes precedence over a
format stated in the text; a library caller renders it with
`recall.evidence.render_snapshot_evidence_prompt(bundle)`. If the values use the other
supported format, the declaration is removed from the prompt text. This derived
text retains the source chunk ID for traceability. The indexed text stays intact.

Field descriptions that make no format claim retain their wording when their
table and column exist. Any `Format:` or `in the form` line is a format claim,
and so is any date pattern such as `DD/MM/YYYY` or `%d/%m/%Y` in the body. A
note whose claims are not one supported declaration is omitted. A `YYMMDD` value must
also be a valid date. The check establishes physical representation and field
existence. Business definitions and units are sourced from the original notes.
Notes without a field header, notes for missing fields, and date claims that
cannot be resolved from a uniform non-empty column are omitted, as is a note
whose column scan does not finish within the two-second budget shared by the
whole bundle. Table and column names match without regard to ASCII case, as
SQLite resolves them. The bundle
abstains with reason code `no_verified_database_rules` if it has no eligible
notes. The JSON includes `snapshot_rule_checks` by chunk ID, with the observed
format when known. Rejected items also appear in `bundle.excluded` with
`snapshot_rule:<status>` as their reason. The table lists the check statuses.

| Status | Note |
|---|---|
| `field_present` | kept unchanged; it makes no format claim |
| `format_verified` | kept with `snapshot_format`; the declaration matches the snapshot |
| `format_corrected` | kept with `snapshot_format`; the declaration is removed from the text |
| `not_a_field_note` | omitted; no `table.column` header line, or nothing after it |
| `field_missing` | omitted; no such ordinary table (not a view or virtual table) and column |
| `unsupported_format_claim` | omitted; its claims are not one supported declaration |
| `unverified_format` | omitted; the column is empty, not uniformly one supported format, or its scan ran out of budget |

Pass a local SQLite snapshot with the same contents the analytics query will
use. It is read in one read transaction that holds a shared lock until the
check ends, so the check sees one consistent state of the file. The reader
waits for a writer's lock with a 0.25 second busy timeout. While the check
runs, a writer to a rollback-journal snapshot cannot commit. It waits up to its
own busy timeout: if the check ends first, the commit goes through; otherwise
it fails with "database is locked". For a
WAL-mode snapshot, an existing `-wal` file is part of the state checked, as it
is for the analytics query; it can hold committed data, so do not delete it. If
the `-wal` or `-shm` file does not exist, the read creates it beside the
database, and it remains until a read-write connection to the database closes.
In a directory the caller cannot write to, a WAL-mode snapshot missing either
file cannot be opened, and the check fails. This option is available from the
CLI and
`recall.sqlite_rules.verify_sqlite_rules(bundle, snapshot)`. The CLI output
uses the canonical text and cannot be combined with `--locale`.

### Snapshot-checked SQL planning

Python applications can opt in to a two-call workflow with one model callback.
The callback takes a system prompt and a user message and returns text.

```python
from pathlib import Path

from recall.evidence import build_evidence_bundle
from recall.sqlite_planning import generate_sql_from_evidence

result = generate_sql_from_evidence(
    build_evidence_bundle(trusted_result),
    Path("analytics.sqlite"),
    generator,
    code_fields={"account.frequency", "loan.status"},
)
```

The first call proposes fields, joins, filters, and a measure. RE-call checks
the plan in the SQLite snapshot before the second call writes SQL. The same
question, schema, and the first three field notes that pass the snapshot check
appear in both calls. The optional `code_fields` allowlist uses `table.column`
names, which, like the plan's names, match without regard to ASCII case, as
SQLite identifiers do. The second call can receive short lists of observed
values for those fields.
Membership and join overlap checks establish facts about the stored data.
The writer decides how those facts apply to the question.

A plan that parses is sent to the second call with the result of each check,
including fields that do not exist and joins that share no stored value. A
malformed plan, or a SQLite error while checking it, sends the original inputs
instead. `used_checked_plan` says whether the second call received the checked
plan, not whether every check passed. When evidence is unavailable or the
snapshot cannot supply the schema and notes, the workflow returns a
`reason_code` before calling the model. Callback exceptions propagate to the
caller. Successful calls return either `sql` or a `clarification`. When the
second reply is longer than 16,000 characters, or is neither a clarification
nor one read-only `SELECT` or `WITH` statement that compiles, the result
carries `reason_code` `invalid_read_only_sql` and no SQL.

A plan is also malformed when it exceeds a limit: 16,000 characters in all,
1,200 characters for `grain` or `measure`, 24 entries in each of `fields`,
`joins` and `filters`, 8 values per filter, and 160 characters per string
value.

Four SQLite steps each have their own two-second budget: reading the schema,
the column scans that check date formats in the notes, checking the plan, and
compiling the SQL. The lookup that checks each note's field exists has no
budget, so its cost grows with the number of notes in the bundle. A note whose
scan runs out of budget is dropped; when no note remains, the call returns
`no_verified_database_rules` before any model call. A plan check that runs out
sends the original inputs. Running out while reading the schema returns
`sqlite_snapshot_unavailable`, and running out while compiling returns
`invalid_read_only_sql`.

RE-call compiles SQL under a read-only authorizer on the same transaction
used for the checks. Run the returned statement against that same version of
the snapshot. Query execution and the choice of model provider belong to the
calling application. The read transaction stays open across both model calls.
In rollback journal mode a process writing to the snapshot file waits, or
fails with `database is locked`, until the workflow returns. In WAL mode writes
proceed, but no checkpoint can move past the workflow's read, so the WAL file
grows and a `FULL`, `RESTART` or `TRUNCATE` checkpoint waits. Use a copy of the
database that no process writes to.

A caller that is itself the model can run the same workflow one turn at a time,
with no callback and no transaction held between turns:
`plan_sql_prompt(bundle, snapshot)` returns the first turn's `system` and `user`
messages with an `evidence_digest` and a `snapshot_fingerprint`;
`write_sql_prompt(bundle, snapshot, plan, evidence_digest=..., snapshot_fingerprint=..., code_fields=...)`
checks the plan reply and returns the second turn; and
`validate_sql_reply(snapshot, reply, snapshot_fingerprint=..., used_checked_plan=...)`
returns the `SQLiteQueryResult`. The prompts are the ones the callback form sends.
Each call opens its own read transaction, so the digest and fingerprint are what
connect them: `write_sql_prompt` returns `reason_code` `evidence_changed` when the
question, schema, retrieved notes or index generation differ from the first turn's
(not the notes left after the snapshot checks, whose scans share a time budget),
and both later calls return `snapshot_changed` when the database header's file change
counter, the bytes of the `-wal` file, or either file's size or modification time
changed, or `sqlite_snapshot_unavailable` when either cannot be examined. That detects
every rollback journal commit and every WAL commit still in the `-wal` file; a WAL
commit checkpointed into the database, with the `-wal` file emptied, entirely between
two calls shows only in size and modification time. It does not prove
that two reads saw one state, so the advice above to use an unwritten copy holds.
The `recall_sql_plan` MCP tool serves this form.

### Verified fix selection

`recall records --repo owner/name --select-fix request.json` takes an explicit shortlist
request from a trusted local agent or runner. Use `-` for standard input. The pilot is
opt-in through this flag. Normal retrieval continues through `recall search` and the
existing agent integrations.

The command rechecks the requested IDs against one current record snapshot and the
configured source policy. It excludes an exact record ID when that record has an active
supersession, including when the successor is outside the request, withheld by policy,
or the relationship is marked ambiguous. Any successor must qualify as a candidate in
its own right. The selector ranks current proved bugs within the exact pre-fix revision.
A candidate is excluded before ranking unless its record is a current, unexpired bug of
tier `proved` whose stored `fix_commit` equals the candidate's `fix_commit`, and the
candidate's `pre_fix_revision` equals the request's `revision`. Positive lexical matches use the bug summary, test node and assertion text. A file match moves
ahead of other positive matches; `file_hints` are repository-relative paths, and `./` or
backslash separators are normalised before the comparison. At most three test nodes are
returned for verification.

The request contains `report`, a full 40-character Git `revision`, optional `file_hints`,
and `candidates`. Each candidate has `id`, `fix_commit`, `pre_fix_revision`, `test_node`,
optional `assertion_text`, `symptom_groups`, `failure_marker`, and `repair`. A symptom group
lists 1 to 8 alternative phrases, and a candidate has 2 to 8 groups. Every group must match
the report to establish the symptom. Phrases are compared as lowercased alphanumeric
tokens, so case and punctuation are ignored. For example,
`[["duplicate", "repeated"], ["question row", "question rows"]]`. The request is strict:
unknown keys are refused and candidate IDs must be unique.
Candidate metadata is supplied alongside retrieved IDs. The command does not infer that
metadata for existing memories.

Omit `observations` to obtain the shortlist. After a test run, submit observations with
`revision`, `test_node`, `outcome` (`fail`, `pass`, `error`, or `skipped`), and
`diagnostic`, the trusted runner's extracted failure diagnostic. Serving requires that
exactly one eligible candidate, shortlisted or not, matches the symptom, that it is in the
shortlist, and that no other eligible candidate shares its test node (`ambiguous_test_node`).
It also requires exactly one observation of any outcome for that test node and revision: a
second one, even a pass, abstains as `ambiguous_observation`. That observation must be a
`fail` whose diagnostic equals the candidate's marker. The caller is
responsible for measuring the clean checkout revision and supplying the actual diagnostic.
The command neither runs tests nor applies fixes.

The JSON response contains `decision`, `reason`, `shortlist` (entries of `id` and
`test_node`), and the `tenant_id` and `generation_id` of the snapshot it was read from
(`generation_id` is null when no snapshot was read). Only `serve` adds one `fix`, with keys
`id`, `source`, `source_commit`, `verification` (the test node), and `repair`.

| `decision` | `reason` | When |
| --- | --- | --- |
| `serve` | `observed_symptom` | every condition above holds |
| `abstain` | `ambiguous_records` | a requested ID matches more than one visible record |
| `abstain` | `superseded_fix` | the shortlist is empty and a requested record was excluded by supersession |
| `abstain` | `no_relevant_candidates` | the shortlist is empty otherwise |
| `abstain` | `ambiguous_symptom` | more than one eligible candidate matches the symptom |
| `abstain` | `symptom_not_correlated` | no eligible candidate matches, or the match is not shortlisted |
| `abstain` | `ambiguous_test_node` | another eligible candidate shares the match's test node |
| `abstain` | `missing_observation` | no observation for that test node and revision |
| `abstain` | `ambiguous_observation` | more than one observation for that test node and revision |
| `abstain` | `failure_not_matched` | the observation is not a `fail` with the candidate's marker |
| `unavailable` | `store_missing` | the lite store file does not exist; it is not created |
| `unavailable` | `snapshot_unavailable` | the backend has no single-snapshot read |

The ordinary records forms continue to return audit records. Selection supports Lite, legacy
PostgreSQL and generation-backed stores when they provide a read snapshot.

### Repair check selection

Use this opt-in workflow when a repair attempt still fails and the runner can offer a
menu of relevant checks. The CLI works locally with either store configuration. It
builds JSON for the caller's selector, validates the selected IDs and packages the
runner's observations. The caller supplies the model, executes checks on the same
failed edit, and keeps the request fixed through the three phases.

```sh
recall repair-checks prompt request.json
recall repair-checks resolve request.json selection.json
recall repair-checks feedback request.json selection.json observations.json
```

The request describes the task, the current failure, the failed edit, and a menu of
2 to 16 checks with unique IDs and both roles represented. Each description states
what to inspect and which behavior is expected. IDs have up to 64 ASCII letters,
digits, underscores or hyphens and begin with a letter or digit. For example,

```json
{
  "task": "Preserve a note's date when changing its title.",
  "failure": "The date disappears after reloading.",
  "failed_edit": "Save the title from the editor.",
  "checks": [
    {"id": "date", "role": "diagnostic", "description": "Reopen the renamed note and check its saved date."},
    {"id": "undated", "role": "preservation", "description": "Rename an undated note and verify it stays undated."}
  ]
}
```

When RE-call returns citable evidence for a distinct earlier repair, the caller can
add `prior_procedure` with the exact `source` and a `procedure` describing the relevant
way to distinguish outcomes. Verify that the source is current and that the procedure
applies. Keep the current fix and answers to the menu out of the procedure. Omit the
field when no applicable source is available. The CLI accepts this provenance from the
caller. The normal retrieval trust checks happen before constructing the request.

Give the selector the prompt's `instructions`, `input` and `response_schema`. Supply
its JSON response, for example `{"diagnostic":"date","preservation":"undated"}`, to
`resolve` before running the chosen checks. For an abstention, use JSON `null`.
An invalid response exits with an error, and the caller can continue with an abstention.

For `feedback`, supply one observation per chosen ID with `id`, `outcome`
(`pass`, `fail`, `error` or `skipped`), and optional `detail`. Use an empty array
for abstention. Each output check contains its ID, role, description and observed
result. Give that output to the repair agent alongside its current task and failed
edit. The prior procedure is scoped to selection.

Each input is UTF-8 JSON limited to 512 KiB. Use `-` for at most one input per
invocation. Text fields are limited to 4096 characters and the failed edit to 65536.
Unknown fields, duplicate JSON keys, wrong-role choices and mismatched observations
are rejected.

The `recall_repair_checks` MCP tool takes the same three documents as JSON text
arguments (`request`, `selection`, `observations`) with a `phase`, and returns the
same JSON the CLI prints. A refused input is a tool error, `invalid_arguments`.

## MCP

Start the server with `python -m recall_mcp.server`. Local stdio serves a single configured tenant
through the client's private pipe. HTTP requires bearer authentication. Production HTTP uses
OIDC, while development HTTP can use a static token file. See [authentication](AUTH.md).

For retrieval, discover the configured tools with `tools/list`. Use `recall_search` to find sources,
`evidence.citable` for eligible chunk IDs when that field is enabled, and `recall_evidence` to get
the selected passages and lineage. Check the trust outcome before using either response.

### Health endpoints

The HTTP deployment exposes `GET /livez`, `GET /readyz`, and `GET /startupz`. `livez` is
dependency free and returns `200` while the process is running. `startupz` returns `200` after
startup completed, otherwise `503`. `readyz` returns `200` only when the database, schema, pgvector,
RLS, and active generation checks pass. Its `calibration` entry reflects the enterprise startup
readiness gate, which runs once at startup; `readyz` does not re-evaluate calibration, and strict
trust still refuses an answer whose calibration is not certified. Redis limiter state is reported but does not
make reads unready, because reads have a bounded local fallback and mutations fail closed.

Mutating MCP tools require an idempotency key on HTTP deployments for writes, forget, and admin
operations. Most tools expose it as `idempotency_key`; `recall_apply_fact` exposes the same value
as `request_id`. PostgreSQL records the completed response before Redis stores its replay cache,
so a repeated mutation key returns the original response even when Redis lost the response write.
The receipt is bound to the idempotency key, tool, canonical request arguments, and the
authenticated principal, so reusing one key for a different operation, different arguments, or
from another principal of the same tenant is rejected as `idempotency_conflict`. A replay is
still a request and spends one unit of the tool's budget. Receipts and reservations written
before principal binding hold the unbound fingerprint, so a key in flight across that upgrade
cannot be replayed and needs a new key. `recall_apply_fact` keeps no receipt of a
refusal the fact ledger did not record, nor of an answer whose fact an erasure took before the
receipt was written or, on PostgreSQL, while an erasure runs. The key is then released, and a retry
is judged on the fact ledger. The
`recall_apply_fact` tool calls this public key `request_id`; other mutating tools call it
`idempotency_key`. If neither receipt is available, the server returns
`reconciliation_required` and does not execute the mutation again.

When `recall_forget` or `recall_withdraw` encounters an error while resolving assistant memo names
before erasure starts, it returns the original error and releases the unused key for retry. A
failure after erasure starts retains the existing reconciliation behavior.

The stored receipt and Redis copy of `recall_index` and `recall_ingest` leave
`ambiguous_references` empty, so a replayed answer lists none; the live answer lists those it found.
A receipt stored before an upgrade to this behavior keeps its list until it expires.

A receipt of `recall_report_use` or `recall_report_stale` that names a memo is stored only while no
forget or withdrawal has recorded that memo by its stored source, unless the store serves it again,
and, on PostgreSQL, while no erasure of the tenant is running. Otherwise the caller gets its answer,
no receipt or Redis copy is kept, and the key is released, so the request can be sent again. A stale
report that only the local queue took names its memos by file, so the check for a forgotten memo can
miss it, and its receipt is then kept unless, on PostgreSQL, an erasure is running. A retry after a
dropped receipt runs as a new request:

- If a name it gives matches no served memo, it is refused (`use_report_refused` or
  `stale_report_refused`). The one exception is a stale report that the local queue of a stdio
  server takes from the files on disk.
- If it is accepted, a use report is recorded a second time, while a stale report adds no second
  ledger row for the same claim that UTC day but, where the local queue is used, raises that claim's
  `report_count`.

If writing such a receipt fails with an error, nothing is cached. Without the shared Redis rate
limiter no key is reserved, and a retry runs again. With it the key stays reserved until the
reservation expires, so until then a retry gets `reconciliation_required` and does not run again.

An operator resolves that state only after checking the mutation's side effect in its owning
system. Save the exact JSON response, then run:

```bash
recall --tenant TENANT idempotency reconcile \
  --key KEY --operation TOOL --fingerprint FINGERPRINT \
  --result-file verified-result.json --confirm RECONCILE_IDEMPOTENCY
```

The command writes only the PostgreSQL durable receipt. It does not clear the Redis reservation and
does not execute the mutation, so a later retry replays the verified response without risking a
second side effect. Without the confirmation value it prints a dry run.

`readyz` runs one shared control-plane check and a deterministic, bounded sample of tenant stores.
The JSON response includes `checks.control_plane`, `checks.tenant_probes` (the number of stores
probed), `checks.rate_limiter`, and `failures`. Tenant inventory counts are kept out of this
unauthenticated endpoint; the full configured count and probe limit are emitted in startup logs.
The probe count is not the configured tenant count, so a `200` response is representative process
readiness only and does not prove that every configured tenant is correctly provisioned. The
`tenants` check is a deprecated alias of `tenant_probes`: it reports the probe count, not the
tenant count. Perform a
separate exhaustive tenant validation when that guarantee is required.
Durable receipts are operational replay records rather than long-term audit history. A tenant's
expired rows are pruned whenever that tenant records a new receipt, so only tenants that stop
writing keep them. The table forces row level security, so a scheduled prune must set the tenant
for each tenant it cleans, for example:

```sql
SELECT set_config('recall.tenant_id', '<tenant>', false);
DELETE FROM recall_idempotency_receipts
WHERE tenant_id = '<tenant>' AND expires_at <= now();
```

Without the tenant setting the statement matches no rows and reports nothing.

### Tool reference

The table follows registration order. A server exposes the tools enabled by its transport, tool
profile and feature configuration. The API drift test checks this list against the registrations.

| Tool | Purpose |
|---|---|
| `recall_search` | Search trusted memory. On an abstention, consult `reason` for the cause. Each hit's `indexed_via` names the channel its source first entered the index through (`cli_index`, `recall_index`, `recall_ingest`, `recall_remember`, `folder_refresh`), kept across a re-index; null for a source indexed before it was recorded or by a generation build. Each hit's `rule_scope` is its author's statement of where the memory applies; null when the author stated none, which does not mean the memory applies everywhere ([Memo scope](#memo-scope)). On a lite server with `RECALL_INDEX_ROOT`, successful `recall_search` and `recall_evidence` replies can list up to three write-time proposals in `pending_supersessions`. The MCP error payload can also carry `pending_supersessions` when `error` is `trust_refusal`. Retrieval remains refused in that case. Each proposal gives its `claim`, both memo names, and evidence excerpts from the currently indexed versions. Local review is available without a source policy. Use `recall_decide_supersession` if offered, or have the person run `recall lite review list` against the same store. See [SECURITY_MODEL.md](SECURITY_MODEL.md). In the full response, a hit from an image memory can carry `image` (the `object_uri`, `content_digest`, `media_type` and `byte_size` of its original) beside its text. A null `image` means this response supplies no original reference. The optional `image` argument, a base64 data URL of a JPEG, PNG or WebP, searches with that image together with `query`; a search with an image that reaches no tenant holding images is refused ([MULTIMODAL.md](MULTIMODAL.md)). `held_supersessions` lists up to 10 pairs, for the memories retrieved, in which `source` claims to replace `supersedes` and no person has approved it; both are served, and the older one is still current. |
| `recall_evidence` | Return a decision, selected excerpts and their chunk IDs, trust state, calibration and lineage. Cite only the returned `items` that support the claim. When query-aware packing is enabled, ordinal neighbour lookups stop once the remaining allowance falls below the minimum needed to pack an item. See [query-aware evidence packing](PRODUCTION.md#query-aware-evidence-packing). It carries `held_supersessions` as `recall_search` does. |
| `recall_current_facts` | Read the current structured fact projection. Strict Lite MCP with automatic refresh enabled returns `LITE_REFRESH_NOT_READY` without facts until it can confirm the index matches the memo folder. Each fact names its memos in `sources`; values that disagree with no supersession between their memos are listed under `contested`. `served_state` is `ok`, `degraded` (a check against the served memos failed and `served_lookups_failed` names it: after `admission` or `content` stated facts may be missing, after `presence` or `supersession` a listed fact may be retired or no longer served) or `unchecked` (a store with no such lookup). A lite store records the facts its memos state in `recall_graph` frontmatter whenever it indexes them, from the folders it refreshes, or the prefixes `RECALL_STATED_FACT_SOURCES` names (`none` turns it off). A PostgreSQL tenant records them only where that variable names places (a URI such as `s3://bucket/corpus/memory`, an absolute path, or a path under `RECALL_INDEX_ROOT`, matched against each memo's source), when a generation is promoted or rolled back, when the legacy table is indexed, and on `recall generation stated-facts`. Configure the stating rule where facts are recorded and in the server's runtime settings, since the current fact listing applies the server's rule to served memos. An admitted memo that supersedes another also retires that memo's applied facts. Uploads never state. With `subject` (and optionally `predicate`) it lists only that subject's facts and contested groups, matched ignoring case and spacing, plus `similar_subjects`: subjects whose names contain or are contained in it, so a writer can reuse an existing key's exact spelling. Each fact and contested value carries `observations`, the latest three live (not removed) observations of its key, expired ones included, each with its `expires_at`; a fact a live captured observation refutes is not served and is listed under `refuted` with `refuted_by`, the observation that retired it. |
| `recall_apply_fact` | Apply a reviewed structured fact through the provenance controller. Scope `recall:fact_write`, which `recall:write` does not imply. A claim that a live, unexpired captured observation of its key contradicts is refused `CONTRADICTS_OBSERVATION`, and the refusal is not recorded; a refuted value does not conflict with its successor, so the measured value can be applied without a supersession link. |
| `recall_observe_fact` | Run one operator registered probe (`probe`, its id in the `RECALL_PROBE_REGISTRY` file) and record what it measured as a captured observation of the probe's fact key. The server runs the probe itself, stores the probe definition's and the raw output's SHA256 with the parsed value, and replies with the observation, the facts of the key it `fits`, those it `refuted`, and the key's `contested` values. Instead of `probe`, `signed` records the `captured-local` observation `recall observe` printed on the owner's workstation; it is accepted only if its HMAC verifies under the key `RECALL_LOCAL_PROBE_KEY_FILE` names and it was observed in the last five minutes, and only once. Give exactly one of the two. An invalid probe registry, an unregistered probe or a probe registered to another tenant returns `recorded: false` and an error. The MCP tool returns `probe measurement failed` when a registered probe cannot be measured. The server reserves each probe attempt for one minute, including failed attempts. On PostgreSQL it waits up to 300 seconds for the tenant's erasures before it records the observation; when they outlast it, the call fails and nothing is recorded. Scope `recall:fact_write`. See [PROVENANCE_CONTROLLER.md](PROVENANCE_CONTROLLER.md#observations). |
| `recall_related` | Retrieve independently trusted structural related evidence: `source`, `ordinal`, `supersession`, or `caused_by` (the regression edge between audit records, both directions). The reply carries `trust_state` and `failure_code` as `recall_search` does: `degraded` with a code when the trust gate could not certify the items, in which case candidates the gate never judged are not counted in `rejected_count`. A strict server refuses instead. |
| `recall_records` | Look up audit records (bugs, false positives, lessons, retractions, and code anchors in a code tenant) by exact key: `repo` with up to 200 `anchors`, or `ids`, optionally filtered by `kinds`. Each record is returned exactly as authored, with each anchor's match (`exact`, `symbol_changed`, `file_only`), its validity and supersession (the envelope's `supersedes` is the front matter reference as written; `superseded_by` names the successor by its root-relative file, its absolute source when two roots hold that path; `recall_record.supersedes` is a record id), whether it has `expired` (computed at the lookup's time: a `valid_until` date lasts through that day, UTC, and a date-time with its offset ends at that instant), and the reverse `caused` edge. In a code tenant the chunks sharing one `code_anchor` (a split symbol, a module's module-level chunks) are one record per distinct `(repo, file, symbol, code_sha)`: `chunk_id` is the lowest-ordinal chunk and `chunk_ids` lists all of them (a memo's record lists its chunks the same way), the record's `id` is that chunk id, and its `name` and `description` are null; a code anchor with a null `repo` never matches a `repo` query. Under the caller's source policy a record in a denied file is left out and never named in `caused`, and a successor the caller may not read, or whose file cannot be placed for the policy, is reported in `superseded_by` as `<withheld>`. A record a `supersedes:` reference names among several files is reported as `<ambiguous>`, never as current. No embedding, calibration or abstention; more than 500 matches is refused, never truncated. Read only. |
| `recall_current_state` | Inspect a deterministic authored current state projection. |
| `recall_reasoning_query` | Run an explicit opt-in reasoning query over trusted retrieval. `graph_expansion` defaults to `auto`, which uses bounded global one-hop expansion for every nonempty query. `off` and `one_hop` remain explicit overrides. Direct hits are excluded before the graph candidate budget is allocated. Precision admission diagnostics and a policy fingerprint are additive response fields. Legacy `expand_retrieval` remains available when configured. See the [Reasoning API](REASONING_API.md) for expansion fallback reasons. |
| `recall_query_construction_challenge` | Start or continue bounded query construction with an original-model challenge, deterministic candidate controls, and generation-bound trusted retrieval. Status `challenge` or `complete`; `refused` (refusal_reason `generation_mismatch`) when `expected_generation_id` is stale, before retrieval; `fallback` (refusal_reason `invalid_frame`) when the frame does not parse. |
| `recall_reasoning_projection` | Inspect the generation-bound reasoning graph projection. The generation ID names the projected corpus on both PostgreSQL and Lite. |
| `recall_reasoning_proposals` | Inspect inference proposals as review candidates. |
| `recall_rewrite_plan` | Report which key a proposal would declare, in which file. Writes nothing. |
| `recall_report_stale` | Report that one memory used in a task is replaced by another, with a verbatim quote from each. Queues the claim for a person to review (`recall dashboard`); edits no memo and changes no verdict. When both memos are files under `RECALL_INDEX_ROOT` it goes to the `.recall` sidecar there; when the store is database-backed and both are in the served generation, with the quotes verbatim in the served text where the store can show it, it is (also, or only) one `stale_report` row per claim per day in `recall_audit_events`, which a dashboard on another machine reads. That row keeps a fingerprint of each quote, never the memo text. Before writing to either destination, the tool truncates optional task context and replaces NUL and surrogate code points with U+FFFD. The result's `recorded_in` says where it went; when it went to both, `stored_sources` gives the two sources the ledger recorded. Needs `recall:write`. With source policy enabled it also needs `recall:read`, validates quotes against eligible served rows, and uses the audit ledger. |
| `recall_decide_supersession` | Local Lite only, without a source policy. Put one write-time proposal (a `claim` from `pending_supersessions`, the prompt hook or `recall lite refresh`) to the person through the client's form dialog. Accept writes `supersedes:` into the reviewed memo through the dashboard review chain, with undo in the edit ledger. Reject records the decision in the rejection ledger. The tool refuses the decision if either reviewed memo changed or left the selected index. Queue preparation and closing the report leave the store available for other writers. A client without a form dialog gets `not_asked` with separate `person_runs` and `person_rejects` terminal commands. The `store_selection` field explains how to set `--store` and `--memory` for the originating server when the terminal defaults differ. Dismissing the dialog returns `not_decided`. An unknown claim raises `no_such_claim`. Requires `recall:read` and `recall:write`. |
| `recall_report_use` | After a task that searched memory, report what the memories did for it: `effect` (helped, no_difference, misled), the memories `used` and any found `wrong`, and optionally whether the task succeeded. Every memory named must exist in the served generation. Reports that name no memories skip source resolution. Appends one `use_report` row to the audit ledger, counted as agent-reported on the dashboard's Control page; changes no memo, verdict or ranking. Needs `recall:write`. With source policy enabled it also needs `recall:read` and resolves only eligible served sources. |
| `recall_reasoning_audit` | Report reasoning integration state and diagnostics. |
| `recall_index` | Index allowed files beneath `RECALL_INDEX_ROOT`. |
| `recall_tenants` | Return the tenant scopes visible to this caller (the full inventory needs `recall:admin`). |
| `recall_ingest` | Upload bounded source files and index them, debiting the tenant's byte quota. Optional `source_namespace` (1 to 64 ASCII letters, digits, underscores or hyphens) gives legacy memory uploads stable paths: a matching name replaces its source, while files omitted from a partial batch remain. Legacy namespaced replacement refuses when source security policies are configured; use reviewed source manifests for that configuration. Optional per-file `source_key` (a lowercase SHA-256 root identity) qualifies the first name component to separate projects in a shared tenant. Generation uploads keep immutable staging. Updated hosted hooks require a server exposing this parameter. |
| `recall_job_status` | Return the state of one ingest job, scoped to the caller's tenant. |
| `recall_calibration_status` | Return the latest calibration artifact bound to the caller's generation. |
| `recall_calibration_run` | Fit corpus calibration. PostgreSQL creates a draft for the active generation. Lite activates completed fits immediately: a certified fit governs serving, and a completed uncertified fit replaces the prior calibration and blocks strict answers. Attempts that cannot complete retain the prior artifact. Lite has no separate publish step. |
| `recall_calibration_publish` | Publish one certified calibration artifact. Requires `recall:admin`: publication changes what the whole tenant serves. Under an active atomic rescue it rebuilds the generation's artifact; a failed rebuild is reported in `atomic_rescue` and the publication stands. |
| `recall_forget` | Erase indexed source material, including its staged upload files, retract the facts whose only evidence it was, and erase the values it supplied from the fact ledger (`facts_redacted`). A source name matching different sources is refused as ambiguous, including matches from both indexed aliases and live manifests. To choose one memo, give its full source path: a file name other memos have or had can choose another memo, be refused or leave facts in place, and `message` says so unless a source policy may hide one of them. The table is in [which memo a file name stands for](PROVENANCE_CONTROLLER.md#which-memo-a-file-name-stands-for). Whatever a forgotten memo superseded stays retired, in the document graph and the fact ledger alike. On PostgreSQL it waits up to 300 seconds for other operations of the tenant, such as fact applications, index runs, generation gc and other erasures; when they outlast it, the tool error is JSON with `error: erasure_lock_busy`, nothing was deleted, and the same `idempotency_key` can be sent again. `recall_withdraw` does the same. With the assistant surface on, both also take a memo of the memo folder by its id, its file name, its path under the index root or its full path. The [limits of erasing a memo of the folder](#limits-of-erasing-a-memo-of-the-folder) apply to both. A short name (any but the full path) means the folder's memo only. When that memo has neither a stored row nor a file, the answer is not found, for the memo's own path or `file://` address, however often it is asked; it does not say that no memory has that name. Another memory goes by its full stored address, or, when the short name is all it is stored under, by `recall forget <exact stored address> --yes` in a terminal. While the memo is there, a short name that another stored memory also has is refused, and with it the whole call, before anything is written. Compared are the name as given, with and without `.md`, and the memo's path under the index root. A memory of the same stem under another name, such as `note-0001.txt`, or `memos/note-0001` when the id is given, is shown under the same id, is not noticed, stays stored, and is erased by its own address. The memo's full path erases the memo alone beside a memory that shares only its file name and, on a lite store, beside any other memory once the memo is stored. The exception, on every store, is a memory whose file name is that full path, or whose address or file name is that path without `.md`: while the memo's file is there, the full path is refused. When the memo's file is gone, its full path erases what is still stored of the memo and leaves every other memory. A memo whose file is not UTF-8 and has no stored row cannot be erased by these tools: the call fails before anything is erased, and the memo's file is deleted by hand. The full path is refused too, on PostgreSQL or for a memo with no stored row, while another memory is stored or filed under the memo's path under the index root: under that bare name, from another absolute path or from an object store (`s3://`). A build of a folder above or below the index root files its sources under a longer or shorter name, and counts the same way; `recall_forget_memo` below says what to do then. A stored source is the memo's own when it is written as the path of the memo's file or as the `file://` URI RE-call gives that path; an address written in any other way, or one that only leads to that file through a link, is another memory's. A path typed through a linked folder asks for the memory stored at that address as well: while there is one, the call is refused and the memo stays. Otherwise a full path typed that way is answered as the memo's own full path is. One call erases all of them, by those exact addresses, so a memory that only carries one of them as its file name stays. If the memo is stored again while the call runs, the call fails as incomplete and keeps the file; repeat it, with a new `idempotency_key` if the call had one. When a call by the memo's full path erased the rows and failed on the facts, and another memory is filed under the memo's path under the index root, the repeat can be refused as ambiguous: run `recall forget <the memo's exact stored address> --yes` in a terminal, or `recall withdraw <the memo's exact stored address> --yes` if the call was a withdrawal. Delete the file only after the erasure receipt confirms cleanup for that address. The exact stored address is the file's path on a lite store and on a PostgreSQL table without generations, and its `file://` address on a generation store. A generation store that took over an older table can hold the memo under both: give both in the one command. One call takes at most 1000 names, memos included, and a longer one is refused before anything is written. See [what the erasure lists report](#limits-of-erasing-a-memo-of-the-folder) for memos with no remaining indexed rows. A memo is erased by its own stored addresses, so under a source policy whose rules are written on file names a memo with no stored row is refused unless a record of it holds an allowed file name, and so is one with an older record from before the policy; nothing is written. The refusal repeats the name given and no stored address. For a memo with no stored row, delete its file, or index it and then forget it. For a stored memo with such a record, the terminal also refuses that address when `RECALL_SOURCE_POLICY_FILE` is set. The store operator must verify a successful erasure receipt for the exact stored address before deleting the file. Do not use the short name (`memos/note-0001.md`) there: it can erase another memory filed under that name. The facts of a memo whose only generation was collected by RE-call 0.19.2 or older are not found by the memo's address, with any of the three tools, and their values stay in the fact ledger. |
| `recall_withdraw` | For a memo that was a mistake: erase it as `recall_forget` does (fact values included), then give back what it superseded. A name that `recall_forget` refuses because a memo of the assistant's folder and another stored memory have it is refused here too, and the short name of a memo that is not there erases nothing here too; it can still give back what that memo itself had superseded. Its `supersedes:` claims become void and whatever superseded it supersedes what it superseded instead (withdrawing B in A -> B -> C leaves A retired by C). In the fact ledger, each statement accepted on its evidence alone gets a `withdrawn` event and stops retiring what it superseded; that value is current again only if no other statement keeps it retired. One exception: while another memo still states the fact, a statement that superseded a value can be left in place, with no event, and goes on retiring that value. Naming every memo that states the fact in one call takes them all back, except for memos of the assistant's folder, which are [withdrawn one after the other](#limits-of-erasing-a-memo-of-the-folder). `facts_withdrawn` counts the facts taken back that no remaining memo lists for any date. A memo forgotten or pruned earlier is withdrawn by its full source path, or by a file name only it had. The facts of a memo already forgotten are taken back by its path too, or, if it had been renamed, by the file name they cite; that name also withdraws a stored memo that has it. Those of another forgotten memo that had the name can go too ([which memo a file name stands for](PROVENANCE_CONTROLLER.md#which-memo-a-file-name-stands-for)). It then records the facts the served memos state, as an index does, so a value the withdrawn memo kept from being stated again is listed at once. Scope `recall:forget`. |
| `recall_approve_supersession` | Review whether the memory `source` may replace the one its `supersedes:` names. A declaration that arrived through `recall_ingest` or `recall_index` is held for approval, within the limits in [SECURITY_MODEL.md](SECURITY_MODEL.md#supersession-is-an-assertion-by-whoever-writes-the-corpus). A trusted local stdio client can open a form and relay the person's response. Over authenticated HTTP, or without form support, the tool returns `not_asked` and directs the operator to `recall supersession list` in `person_runs`. A dismissed dialog or a "no" returns `not_approved` and the same guidance. Both handoff responses include `operator_context` with the authorized store's `tenant` and, on the legacy route, its `table`. Use these as `--tenant` and `--table` with the deployment's operator connection and route settings. Under a source policy both also include `operator_note`: the command judges its own caller, so set the server's `RECALL_SOURCE_POLICY_FILE` and a `RECALL_PRINCIPAL` the policy admits (default `cli`), with `RECALL_CLEARANCE` and `RECALL_EGRESS_ALLOWED` if its rules need them. Set `RECALL_EGRESS_ALLOWED` for this command only: it also lets other commands send text the policy covers to hosted models. Requires `recall:write` and `recall:read`. Under a source policy, a declaration the caller may not read, or one that names a memory the caller may not read or that is not indexed, is answered as if nothing waited. A removed memory still counts as indexed here if its own `supersedes:` was in effect when it was removed; the caller must still be allowed to read it. A reference that does not give the target's own folder, is also answered as if nothing waited, unless the policy lets the caller read every source its rules name: if the target is in a folder, write the reference with that folder and index the note again through `recall_index` or `recall_ingest`, so that it is held for review. Every decision includes `decision`, `source` and `supersedes`. |
| `recall_source_status` | Check one exact stored `source` identifier in the caller's tenant. Returns only `{"status":"remembered"}` for live chunks, `{"status":"erased"}` for a retained source tombstone, or `{"status":"unknown"}` when neither is recorded. A source may be unknown after an ordinary index prune. Use the complete source identifier, with its stored spelling. HTTP scope `recall:forget`. The call uses the read budget and requires no idempotency key. Available on Lite and PostgreSQL generation stores without a source security policy. Tombstones lack the information needed to verify the historical policy identity, so policy-enabled deployments refuse the lookup. |
| `recall_inventory` | List sources with their content SHA-256. Generation storage hashes source bytes. Legacy storage hashes Markdown as UTF-8 after BOM removal, universal-newline normalization and NUL removal; other files use raw bytes. These digests differ from indexing fingerprints. Hosted hooks upload normalized Markdown to agree with both backends. Not in the `read` or `search` presets. |
| `recall_resolve_reference` | Before writing `supersedes:` into a memo file, ask which memo a reference names, by search's own rule: `resolved` (with `write`, a verified reference to that memo when available), `ambiguous` (several memos share the name; inspect `candidates` to identify the intended source), `dangling` or `self`. With a source security policy it matches among the readable sources only, so search can resolve the reference differently and write advice is omitted; it answers `dangling` for a reference that names a folder when no readable memo is at that path. Writes nothing. `recall_index` also lists, in `ambiguous_references`, every stored reference that names more than one memo. The list is empty in a replayed answer and when source policy is configured. Use `recall_resolve_reference` for an individual reference. |
| `recall_stats` | Report the store's size and freshness. A local stdio store also includes process counters and latency metrics. Tenant-routed servers return an empty metrics object. |
| `recall_sql_plan` | Registered only when `RECALL_SQLITE_SNAPSHOT_ROOT` names a directory. Writes read-only SQLite SQL from trusted field notes with the calling agent as the model, in three calls: `plan` (returns the planning prompt), `write` (checks the agent's plan in the snapshot, returns the SQL prompt) and `validate` (compiles the agent's SQL under a read-only authorizer). No state is kept between calls; see [Snapshot-checked SQL planning](#snapshot-checked-sql-planning). `snapshot` is a file name inside `<root>/<tenant>/`; anything else is refused as `snapshot_not_allowed`, and a WAL database missing its `-wal` or `-shm` file as `snapshot_wal_files_missing`, since opening it would create them; a snapshot or `-wal` file that cannot be examined returns `sqlite_snapshot_unavailable`. The agent receives the schema of every ordinary table, up to three verified notes, whether the values of each equality filter in its plan are stored and whether each join's two fields share a stored value, and for at most three of the `code_fields` it names up to three stored values each. The server never runs the SQL. Scope `recall:read`. |
| `recall_repair_checks` | Registered only when `RECALL_MCP_REPAIR_CHECKS` is on. The three phases of `recall repair-checks` (see [Repair check selection](#repair-check-selection)) with the calling agent as the selector: inputs are the CLI's JSON documents as text, outputs are its JSON. Reads no store or file. Scope `recall:read`. |
| `recall_sum_receipt_items` | Registered only when `RECALL_MCP_RECEIPT_SUM` is on. Sums all item lines from one complete verified receipt in printed integer units. Requires an exact canonical source and `scope="whole_receipt"`. See [Receipt evidence fields](#receipt-evidence-fields). Scope `recall:read`. |
| `recall_task_decisions` | Experimental. Registered only when `RECALL_TASK_DECISIONS` is on. Retrieves trusted memory for a task and asks a hosted model which past decisions govern it. Sends the task and the full text of each cited source to OpenRouter. See [Task decisions](#task-decisions). Scope `recall:read`. |
| `recall_remember` | Assistant surface (`RECALL_ASSISTANT_MEMOS` names a memo folder inside `RECALL_INDEX_ROOT`): write ONE fact as one memo, with `valid_from` and `valid_until` (a date, read as a UTC day, or a date-time with its offset; a date-time without one is refused), `supersedes` (only a memo the assistant wrote: of this folder by its memo id, or of another assistant's memo folder under the same `RECALL_INDEX_ROOT` by the id search names it by, such as `agent-b/note-0001`; written into the memo as the target's path under the index root), an optional `scope` (where the fact's rule applies, written as the memo's [`scope:` line](#memo-scope); a bad one is refused and nothing is written; an empty or blank string means none) and an optional structured `fact`, and, on a lite store, index it before returning `{memo_id}` (on PostgreSQL the memo is left to the next build of the corpus, a receipt says `index_state` `pending`, and `settle` reads only what the served generation holds; a legacy call raises if indexing fails; with a receipt the failure is reported as `index_state`, see [Memo corrections](MEMO_CORRECTIONS.md)). Optional `request_id`, `expected_revision` and `include_receipt` provide recoverable corrections as described below. With `include_receipt` and a `fact`, the receipt's `fact_key` names the fact's key, its `state` (`current`, `contested`, `not_in_force`, `not_single_valued` or `unchecked`), the values `in_force` with their memos, and the `proposals` rule `deterministic.stated_key_successor` makes (each `requires_review`): of the memos stating one single-valued key, each supersedes the one of the latest earlier `valid_from`, whatever the value. Optional `settle` writes that proposal into the new memo as its `supersedes`, when the operator has set `RECALL_ASSISTANT_SETTLE_SUCCESSORS` (otherwise the call is refused): only when the writer named no `supersedes`, the caller has the read scope, no source security policy is configured, the memo is dated, RE-call's predicate table calls the predicate single-valued (spaces and hyphens in it read as underscores, so `phone number` is the table's `phone_number`), the one earlier memo it would supersede is the only memo holding the key, and that memo is an assistant memo file with no successor yet, indexed or not. The answer's `settle` is `{"settled": <memo id>}`, `{"settled": null}` (nothing to settle) or `{"declined": <reason>}` (`writer_named_supersedes`, `no_fact`, `unchecked`, `invalid`, `not_single_in_table`, `not_single_valued`, `undated`, `several_older_memos`, `other_memos_hold_key`, `not_assistant_memo`, `target_has_successor`, `target_missing`), and a declined call is written without the edge. Each settled memo is listed under `settled` in the folder's authorship ledger. With the surface on, `recall_search`, `recall_evidence`, `recall_current_facts` and `recall_apply_fact` answer in a compact view naming each hit by its memo id; the `assistant` preset serves exactly these six tools. Unset, none of this is registered. Scope `recall:write`. |
| `recall_forget_memo` | Assistant surface: forget one memo of the memo folder by its id, retracting the facts whose only evidence it was and erasing their values from the fact ledger, then delete its file. `{deleted: 0}` for an id that has no memo file there. When the file was deleted by hand, rows of the memo can still be stored: `recall_forget` with the same id erases them. Beside another stored memory of that name both tools refuse the id while such rows are stored; then `recall_forget` with the full path the file had erases them. An id that is also the name of another stored memory is refused as `recall_forget` refuses it, as is a memo the source policy denies, and so on PostgreSQL is every memo built from an object store (`s3://`). The refusal lists the path of the memo's file, stored or not, and the stored addresses that have its name. An address listed there need not be this memo: when no build has read the memo, each belongs to another memory. So look before erasing. `recall dashboard` shows a source by its exact stored address at `/corpus/source?file=<exact address>`, percent encoded (a `%20` in the address is written `%2520`), on a lite store and for the active generation. It does not read a PostgreSQL table without generations. There the address is normally the path of the indexed file, so open that file, or use `recall_search` with `source=<exact address>` on a server without `RECALL_ASSISTANT_MEMOS` and with `RECALL_TRUST_MODE=development`; the strict default refuses that search. Two memories can hold the same text, and then only the address tells them apart. Erase an address only if it is the memory meant; the `assistant` tool preset has no `recall_forget`, so there a person runs `recall forget <address> --yes` in a terminal. Once no other stored memory has the name, asking for the memo by its id removes its file and its request key. Every kept generation counts, so after a corpus moves from `s3://` to local files the memo stays refused until the old address is erased or the old generation is collected. To withdraw, run `recall withdraw <address> --yes`. Both commands preview the operation without `--yes`. To keep the other memory while the memo's full path is refused too, use `recall forget <exact stored address> --yes` with the memo's own stored address, if it has one. Delete the memo's file by hand only after the erasure receipt confirms cleanup for that address. Its request key stays, so repeating the original `recall_remember` request does not write the memo again. A memo with no stored row is kept, and the call fails, when another stored memory of its file name holds the same bytes (nothing is erased then), or when the memo's file is not UTF-8. If cleanup remains incomplete after the memo is deleted, the receipt includes a `warning` describing it. The receipt retains that warning if a follow-up refresh also fails. While another run holds the memory it fails with `lite_writer_busy`, or `erasure_lock_busy` for the tenant's erasure lock; nothing was deleted, so retry. Scope `recall:forget`. |

In compact assistant `recall_search` and `recall_evidence` replies, a held claim whose claimant has a
visible relative path includes `approval_source`. Pass that value as `source` to
`recall_approve_supersession`.

A replay with `known_as_of` uses an approved declaration from its approval time onward.
Existing declarations without a recorded approval time still use the chunk's first index time.
The successor's `valid_from` and `valid_until` still determine when it applies in valid time.

For an evaluation that replays simulated days, `RECALL_EVAL_CLOCK=<file>` (lite only) makes the
server read "now" from that file, one ISO 8601 time with an offset, re-read on every call: search
verdicts, row write times, fact application and the current facts follow it, while a caller that
passes its own time keeps it. A missing or offset-less time fails the call rather than falling back
to the wall clock (`recall.eval_clock`).

Search's `abstained`, `decision_state`, and `evidence.citable` describe present-state support.
For a question about an earlier time, the optional `historical` field lists individually relevant,
certified superseded or expired chunk identifiers in `historical.candidates`. Its scope is
`historical_only`, and `requires_validity_check` is always true. Before citing a candidate as a
fact at the requested time, match that time to the hit's `valid_from` and `valid_until` and its
text. If they do not establish that time, describe only the archived assertion, without claiming
it held then. These candidates never expand present-state citations. Setting
`RECALL_SEARCH_EVIDENCE` to `off` (or `0`, `false`, `no`) sets both evidence fields to null and
removes their citation advice.

When `RECALL_UPCOMING_EVIDENCE` is enabled (the default), search also lists individually relevant,
certified hits whose `valid_from` is still ahead (verdict `not_yet_valid`) in `upcoming.candidates`,
with scope `upcoming_only`, and `advice` ends with how to use them. Use one only for a question about
a time between its `valid_from` and `valid_until`. Cite its `chunk_id` from `recall_search` for that
time even if the search abstains for the present. For the present, and for any other date, answer
from `evidence.citable` as if it were not listed. A memory is left out when an approved successor
(`supersedes`), direct or through a chain, is valid during any part of its period, even if search did
not retrieve that successor. A successor whose period only touches the memory's at one end does not
count, unless one of the two lasts a single instant; one whose validity cannot be read counts as
valid throughout. The cost: an open-ended price from January, superseded by a price from July, is
not offered for a question about February. Under dependency `enforce` mode, a memory is also left out
when its own source or a prerequisite is invalid now, other than by not having started yet, or, if it
declares prerequisites, when its own source or a prerequisite is invalid at the start of its period
([rules](REASONING_GRAPH.md#authority-and-dependency-invalidation)). The field is absent (null in a
localized answer) when there is no such hit, when `unknown_terms` is not empty (the vocabulary check
reported a term of the question absent from this memory), when the switch is off, or when search
evidence is off. An unknown term does not remove `historical.candidates`.
`recall_evidence` does not list upcoming memories: its items stay the citable ones.

MCP operators can enable [compact evidence](ENVIRONMENT.md#mcp-compact-evidence) for one approved
tenant. The canonical reader message then has an 8,000-token cap when the retrieval is on that
tenant, calibrated, fresh, not abstained and bound to a generation, `RECALL_FEDERATION_MODE` is
`off`, and no related expansion is requested (by `include_related` or by the route). Otherwise
the ordinary projection is returned without the cap, and `details.textual_packing` is absent.
For `recall_search` the stage also requires search evidence to be on. Voyage can choose which whole
passages fit, and the result presents those passages in retrieval order with their original
citations. Under `explain=true`, `details.textual_packing` reports the stage outcome, candidate and
item counts, timing and provider usage. Its `status` is `no_selection_needed` (voyage mode, no limit
binds), `original` (original mode, or one candidate when a limit binds), `egress_denied` or
`unavailable` (nothing was sent to Voyage), `voyage` (Voyage ordered admission) or `fallback` (the
request was sent and failed, timed out or returned an invalid ranking). Every status but `voyage`
admits in retrieval order. The search tool's citable IDs use the same selection
policy as the evidence tool's items at the same effective depth and item limit.

`recall_search` and `recall_evidence` carry `atomic_rescue_skipped`, an empty string unless
`RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip` let an active rescue answer without its artifact; it then
says why (missing, for another calibration, damaged, or uncalibrated: no calibration in force). See [ENVIRONMENT.md](ENVIRONMENT.md#atomic-rescue).

For a dedicated Jira connector canary, set `RECALL_JIRA_EXACT_ID_BASE_URL` to its canonical HTTPS
base. The default route expects each issue at its full canonical browse URL. For a generation
imported from Jira exports, set `RECALL_JIRA_EXACT_ID_SOURCE_PREFIX` to the dedicated `file://`
or `s3://` directory containing one `KEY.md` file per issue. Configure one prefix for one Jira
connector. The route matches those exact indexed URIs and still applies the source policy.
With a source policy and
caller context, a query naming one unambiguous Jira key first searches within that exact source.
Both attempts use the same pinned generation and existing authorization and trust checks. If the
exact search cannot return a current, trusted hit, ordinary retrieval supplies the result. An
explicit caller source filter takes precedence. Clear the setting to restore ordinary retrieval.

`recall_search` and `recall_evidence` also accept an optional `locale` argument for presentation
localization. When supplied, the response gains an additive `localized` object containing display
text keyed by `chunk_id`. Canonical hit text, provenance, evidence items, `system_prompt`, and
`user_message` are never translated in place. Localization is disabled unless
`RECALL_TRANSLATION_ENABLED=1` configures a validated HTTPS text endpoint. Provider failures are
fail soft and return canonical values with a fixed warning. Enabling the provider sends selected
retrieved passage text to that endpoint, so deployments with sensitive corpora should use a
self-hosted endpoint and should treat localized values as display data only. The explicit
`RECALL_TRANSLATION_ALLOW_HTTP=1` override permits cleartext HTTP for a deliberately controlled
endpoint and must not be used across an untrusted network.

Both tools also accept optional `scope`, `modality`, and `route_id` fields for request aware
retrieval planning. `RECALL_RETRIEVAL_PLANS_JSON` enables the versioned planner. It selects one
primary physical tenant and, only for an ambiguous request, at most one bounded rescue tenant.
The response carries `retrieval_plan` with the route id, selection reason, allowed tenant set,
per leg limits, latency bound, and selected tenant identities. The planner never compares scores
between tenants. When bounded federation is explicitly enabled, the serving adapter executes the
selected certified legs through isolated stores and adds federation diagnostics to `recall_search`
without changing the compatibility route. `recall_evidence` always runs single tenant, so it
returns no federation diagnostics. An unset plan starts with the single tenant search behavior.
On servers with federation enabled, `recall_search` can add the authorized image tenant to that
plan under the [multimodal search conditions](MULTIMODAL.md#searching-image-memories). With the opt-in
`RECALL_VISION_RERANK`, `recall.vision_rerank.VisionReranker` reorders that tenant's hits through
a hosted vision model after trust evaluation and the result cutoff. This changes presentation order only. Invalid
route configuration, unknown route ids, unallowed tenants,
retired generations, and runtime embedding-profile mismatches fail closed; calibration and trust
remain bound to the existing serving trust boundary.

The static README viewer uses these provider locale identifiers: `english`, `italian`, `spanish`,
`french`, `german`, `portuguese`, `chinese_simplified`, `japanese`, `korean`, `russian`, `arabic`,
`hindi`, and `turkish`. Other provider identifiers may be passed to the MCP or CLI presentation
surfaces. An unsupported identifier or provider failure leaves canonical text unchanged and marks
the localized object as a fallback.

Related expansion and structured retrieval explanations are disabled by default. With
`explain=true`, `recall_search` and `recall_evidence` also return a count only memory audit under
`explanation.details.memory_audit`; see [MEMORY_OBSERVABILITY.md](MEMORY_OBSERVABILITY.md). Graph expansion in
reasoning uses bounded global one-hop activation for nonempty queries. Set
`RECALL_ROUTING_MODE=active` only for a preregistered routing experiment. The default `shadow`
mode records the deterministic decision without changing retrieval behavior. See
[Active routing promotion gates](ROUTING_GATES.md) before enabling active mode.
Bounded specialist federation is a separate opt in layer. See
[FEDERATED_RETRIEVAL.md](FEDERATED_RETRIEVAL.md). Its default is `RECALL_FEDERATION_MODE=off`,
which searches only the caller's authenticated tenant; the attached `retrieval_plan` is advisory
in that mode. `shadow` executes a bounded plan without changing
the served control result; `active` is required before a caller may serve the merged result.
`recall_current_state`
defaults to a fail closed maximum of 1000 source records and accepts an explicit `max_records`
bound; use `source` to project one authored lineage when a tenant is larger. A record's `state_id`
changes when any field the record serves changes, its validity dates and chunk ids included. It also
covers `as_of`, so compare ids only between calls given the same `as_of`.

`recall_ingest` accepts a JSON object with `files`, `category`, optional `tenant`, and optional
`idempotency_key` fields. Each `files` entry has `name` and base64 encoded `content_b64` fields.
`category` is one of `documents`, `code`, or `memory` and defaults to `memory`. Upload count,
decoded byte, filename, path, and staging limits are enforced before indexing. HTTP mutations must
provide an idempotency key, and reusing a key with a different category or file payload returns
`idempotency_conflict`; a completed retry returns the original JSON response, except that its
`ambiguous_references` list is empty. The response is the same bounded indexing result used by
`recall_index`, with the staged job id included when the ingest path creates an asynchronous job.
See `docs/ENVIRONMENT.md` for the upload limits.

When another run is writing the same memory and does not finish within the wait, `recall_index` and
`recall_ingest` fail with the error code `index_busy`. The wait is a fixed 20 seconds on PostgreSQL;
on Lite it is `RECALL_LITE_WRITE_WAIT` seconds, 300 by default (see
[ENVIRONMENT.md](ENVIRONMENT.md)). The call indexed nothing and its idempotency key is free again,
so retry with the same key once that run ends; if the server could not free the key, a retry with it
is answered `reconciliation_required` and needs a new key. A call refused this way is not charged to
the tenant's byte quota. The quota is checked after the wait, so a call over it waits for the other
run too, and is answered `index_busy` if that run does not finish.

The CLI accepts the same additive presentation option, for example:

```console
recall search "deployment notes" --locale italian
```

Use `recall_rewrite_plan` to propose a corpus rewrite. A human applies that plan through
`recall rewrite apply` with a reviewer and audit note. Local Lite supersession review is a
separate path. `recall_decide_supersession` applies a person's decision from the client dialog
after checking the memo versions shown. See [Lite review](LITE.md#supersession-proposals).

`recall_rewrite_plan` hands off a **claim key**, not a proposal id. Its proposals come from the
deterministic rules over the store graph while `recall rewrite apply` resolves ids against the
filesystem extractor, and provider, tenant, generation and pipeline are all hashed into a
proposal id, so those two id spaces are disjoint. Claim keys are generation independent, which is
also why the rejection ledger is keyed by them.

Authentication, tenant isolation, and transport modes are documented in [AUTH.md](AUTH.md).
Reasoning policy and operational behavior are documented in
[REASONING_OPERATIONS.md](REASONING_OPERATIONS.md).

## Memo scope

A memo's author can say where its rule applies, in one `scope:` line of the front matter:

```markdown
---
name: handbook-sitemap
scope: "The docs monorepo only. Not for repositories whose build output sits at the top level."
---
```

RE-call stores the text on every chunk of the memo as `rule_scope` and returns it with every search
hit from that memo, whichever chunk matched. The written and served names differ because
`recall_search` already has a `scope` argument, which is something else: the request scope used for
routing.

| Where | What it shows |
|---|---|
| `recall_search`, full answer | `rule_scope` on every hit, null when there is none |
| `recall_search`, compact assistant answer | `rule_scope` only on a hit that has one |
| OpenCode and Hermes plugins | a `Scope:` line under a hit that has one |
| `recall search` | a `scope:` line under a hit that has one |
| Write-time hook (`PreToolUse`) | a `Scope:` line between the memo's name and its text, for a hit that has one |
| LangChain and LlamaIndex adapters | `rule_scope` in the metadata; LlamaIndex leaves it out of the text it embeds |

`recall_evidence` does not return it, and the prompt-time hook does not show it. The scope changes no
ranking, verdict, confidence, chunk text or vector. RE-call does not judge whether a question falls
inside it; the reader does.

An agent can state a scope too: `recall_remember(scope=...)` writes the line, quoted and escaped, into the
memo it saves. A control character or line separator anywhere in the input causes a refusal, with no memo
written. RE-call then trims surrounding whitespace and refuses text longer than 500 characters. It quotes
valid text so it reads back exactly. An empty value after trimming means no scope.

Say where the rule holds before you name an exception: "Applies in every case except when X", not
"Except when X" or "Exception to the rule: X". A reader can take an exception alone for the place
where the rule holds, which is its opposite. `recall_remember` refuses a scope that opens that way
and says how to write it; a retry that repeats the `request_id` of a memo it already saved still
returns its receipt. In a file written by hand the scope is served as written, and indexing logs
a warning that names the file when it processes the file: when the file is new or changed, or is
rebuilt under different settings. An unchanged file that indexing skips or reuses gives no warning.
The check reads these English openings: "except" followed by "when", "where", "if", "for", "in",
"on", "at", "during", "that", "while", "under", "with", "from" or "by"; "unless"; "exception to" or
"exceptions to"; "exception for"; "exception when"; and "exception:" or "exceptions:". It does not
notice "Except" followed directly by a noun, as in "Except local builds". It cannot tell whether
other wording states where the rule holds.

The line follows these rules:

- It is at the top level of the front matter of a markdown file. An indented `scope:` belongs to
  another key and is ignored.
- It is written on one line, and the text holds 1 to 500 characters once its quotes and escapes are
  read and the spaces around it are removed.
- The value is plain, double-quoted or single-quoted. Inside double quotes the only escapes are `\"`
  for a quote and `\\` for a backslash. Inside single quotes, two single quotes mean one.
- A plain value is read as text, so `true` and `[a, b]` are text too. The exceptions are `null`,
  `Null`, `NULL` and `~`, which count as empty, and a value that is only a block marker, such as `|`
  or `>`, which makes the line bad.
- A value that starts with a quote must end with the quote that closes it.
- A comment on a separate line does not count as part of the scope. A comment on the scope line
  stays in a plain value and makes a quoted one invalid.

A bad line is left out whole, never shortened. The memo is still indexed, and a warning names the
file and the reason. A line is bad when:

- it is empty (an unquoted `null` or `~` included), too long, written twice, continued on the next
  line or only a block marker;
- it starts with a quote that does not close at the end of the line, as in `'tis only for docs`, has
  text after the closing quote, or holds a lone single quote inside single quotes;
- it holds another escape inside double quotes, a control character or a line separator.

The text is untrusted, like the rest of the memo: see
[SECURITY_MODEL.md](SECURITY_MODEL.md#a-memos-scope-is-untrusted-text).

## Relative dates

A memo that says "yesterday" is hard to use a year later. With `RECALL_RELATIVE_DATES=1`, RE-call
works out the real dates of such words and returns them beside the text of a search hit or an
evidence item. It is off by default.

State `said_at` only on memos in which people talk about their own days. On general chat with pasted
text, more than half of the dates it showed in our measurement were wrong (30 of 50), because RE-call
cannot tell whose days the words count from.

The memo states the day its words were written or spoken in its front matter:

```markdown
---
said_at: 2023-05-10
---
We repaired the harbour crane yesterday. We ordered a spare cable two months ago.
```

A hit on that memo then carries `dates`:

```json
{
  "said_at": "2023-05-10",
  "note": "RE-call worked these dates out from `said_at`, the day the memory says it was written or spoken. They are not part of the stored text.",
  "phrases": [
    {"words": "yesterday", "start": 30, "end": 39, "date": "2023-05-09"},
    {"words": "two months ago", "start": 66, "end": 80, "first_day": "2023-03-01", "last_day": "2023-03-31", "approximate": true}
  ]
}
```

`start` and `end` are positions in the text as stored, which is the hit's `text`. They count Unicode
characters (code points), as Python does. The LangChain and LlamaIndex adapters put a warning in front
of the text of a hit that is not trusted, so there the positions count from the first character after
that warning and its line break.

A phrase has one `date`, or a `first_day` and `last_day`. Nothing else changes: ranking, verdicts,
chunk ids, revisions, citations and vectors are the same with the switch on or off, and a passage with
no dates has no `dates` key. The dates do take room, so a server that packs evidence into a token
budget may fit fewer passages.

The `said_at` line itself is stored and passed on with the switch off too. It is in the metadata the
LangChain and LlamaIndex adapters give, LlamaIndex shows it to the model, and the chunk nodes of the
reasoning graph carry it, which changes that graph's fingerprint. A memo without the line is unchanged.
An upgrade alone changes nothing here: no memo is indexed again and no stored graph is rebuilt for it. Once a
memo with the line is indexed again, the next query works out its cached reasoning again, once in each process.

| Where | What it shows |
|---|---|
| `recall_search`, full and compact answers | `dates` on a hit that has them |
| `recall_evidence`, and the prompt built from it | `dates` on an item that has them |
| `recall_related` | `dates` on an item that has them |
| `recall search`, `recall demo`, `recall quickstart` and `recall code` | a `dates:` line under a hit that has them; `recall search --evidence` also prints the field |
| LangChain and LlamaIndex adapters | `recall_dates` in the metadata of a hit that has them; LlamaIndex leaves it and `said_at` out of the text it embeds. `evidence()` and `evidence_prompt()` give `dates` on an item that has them, unless the caller passes its own `policy`, which then decides |
| `EvidencePolicy(relative_dates=True)` | `dates` on the items of `build_evidence_bundle` |

Some surfaces show what memory holds without these dates, even with the switch on: for example
facts, audit records, reasoning answers (`recall_reasoning_query` and `recall reasoning query`),
`recall_sql_plan`, `recall_task_decisions`, the hooks and the dashboard.

The Hermes and OpenCode plugins do not pass the switch to the server they start, so they show no
dates.

A reader that cannot take a separate field can use `recall.relative_dates.with_brackets(text, said)`,
which returns a copy such as `yesterday [= 2023-05-09]`, or `two weeks ago [≈ 2023-04-26]` for an
approximate date.

### What is dated

| Words | Date |
|---|---|
| yesterday, last night, tomorrow, the day before yesterday, the day after tomorrow | that day |
| three days ago, two weeks ago | that day, approximate |
| two months ago, three years ago | that whole month or year, approximate |
| last week | Monday to Sunday of the week before |
| last weekend | the Saturday and Sunday before this week |
| last month, last year | the whole calendar month or year before |
| last Friday | the Friday of the week before |

Counts run from one to twelve in words and to 99 in digits. The words must be English.

RE-call would rather show no date than a wrong one. It looks for signs that a date could be wrong and
does not try to understand the sentence, so it also leaves out many dates a person would get right. It
leaves a phrase alone when:

- its sentence holds another sign of time: a weekday, a month, a year, "today", "last", "next", "3:30",
  "2nd", a word such as "hour", "day" or "week", as in "We worked one hour yesterday", or a second phrase
  from the table. "We met yesterday and left last week" gets no date; "We met yesterday. We left last
  week." gets two. The stop of "p.m." or "e.g." does not end a sentence here, so the next sentence
  counts too: "On Monday we stopped at 5 p.m. We left yesterday." gets no date, and neither does
  "The call is at 3:30 p.m. We shipped the parser yesterday.", where it would have been right;
  more on where a sentence ends below;
- it is in a list, and the line right above the list ends in a colon and holds such a sign, itself or in
  the rest of its sentence, as "Standup on 3 May:" over "- Ann shipped the parser yesterday" does; more
  below;
- it stands under a title that names another day: "## 3 May", "**Monday**" or "## May 2023"; more below;
- it is a count, and its sentence holds another number or a word such as "about", "over" or "maybe",
  as in "5 or 6 days ago";
- it is a count right after the word "or", as in "in the nineties or ten years ago", or right before it,
  also with a mark between them, as in "ten years ago, or in the nineties". This also leaves out "two days
  ago, or so he says" and "two days ago, or_total was wrong";
- its paragraph holds one of the quotation marks `"`, `“`, `”`, `„`, `‟`, `«`, `»` and `‘`, a backtick, an
  apostrophe outside a word ("my parents' house"), a line that starts with `>`, or a code block, or it
  follows a quotation in double marks (`"` or `“`) that was not closed, which a lone mark such as the one in
  `27"` also looks like. A line indented by four spaces or a tab counts as code at the start of a paragraph,
  after a `|` in its paragraph, and under a heading, a line of digits, or a line with `<` or `>`. So does text
  with a wide gap, such as five spaces, after its list marker. Some indented prose is left out too, because it
  looks like code;
- a block of code (opened by three or more backticks or tildes) or of quoted HTML (`<pre>`, `<code>`, `<q>`,
  `<blockquote>`) without an end stands before it, also where a sentence only names the mark or the tag, as
  in "Use the `<code>` tag.": no date is shown after that sentence, also when a closed block such as
  `<code>make</code>` follows, unless an end tag of that kind without its opening tag follows. A later block of
  code can end a mark, see the known limits below;
- people read it two ways: "next Friday", "this week", "a few days ago", "last week" said on a Sunday,
  and "last Monday" said after that week's Monday;
- a word such as "the", "my", "one", "a" or "very" stands right before "last", where "last" can mean
  final. This also leaves out ordinary sentences such as "I liked this one last night", and a "last
  night" in small letters right under a plain title or a list item that ends in such a word, such as
  `- # Phase one`;
- "day after tomorrow" or "day before yesterday" stands without "the" right before it and is not seen to
  open its sentence, as in "any day after tomorrow". This also leaves out "See you day after tomorrow", and
  the phrase in small letters in most places where other text stands before it in its paragraph, as in "We
  rest. day after tomorrow we paint";
- it is in a title such as "Last Week Tonight", or the passage gives its day another weekday, as in
  "We hike tomorrow. Will it be busy, since it's a Saturday?" when it is not;
- the memo was cut into pieces for the index, and the piece alone would show a date that the whole
  memo does not. No date is shown for that piece. Words that stand several times in the memo count only when
  every place where the piece can stand shows the date, and at more than 50 such places no date is shown.
  A chunker of your own that repeats text across a blank line, or that changes or leaves out text, can lose
  the dates of that piece and of every later one.

Where a sentence ends decides which signs of time count for a phrase. Leave a blank line after a heading:
right under "## May notes", "The crane broke yesterday." gets no date. A sentence goes on:

- past a full stop after a short name, a capital and up to three small letters from a to z: "We left last
  week with Anna. We met Bob yesterday." gets no date, with "Joanna" or "IBM" it gets two;
- before a small letter or a digit: "We met yesterday. 3 people left last week." gets no date;
- past a line break, unless a blank line, a heading, or an item starts there: "-", "*", "+" or a number such
  as "1." or "1)", with a space after it.

A list under a line that gives its day is left alone as a whole:

- **What belongs to it.** Its nested lists, the paragraphs inside its items, and plain text right under its
  last item. Blank lines and code blocks between the line and the list do not matter.
- **What a list item is.** A line that begins with a sign such as "-", "•", "✅" or "->" and a space, with a
  number or a letter and its sign, such as "1.", "a)", "(1)" or "**1.**", or with the name of an emoji such
  as ":tada:". After some of them the space can be missing, as in "-Ann", "•Ann" and "1.Ann". A line that
  begins with "#", ">", "|", "=", "<" or a backtick is no item.
- **Where it ends.** At a heading and, after a blank line, at plain text, unless an indent makes them a part
  of an item. Also at the next item of the list that the line itself is in: "✅ Ann shipped it yesterday"
  gets a date after "✅ Friday:" and "- Bo is out". An item with another mark right under such a line
  belongs to it, as "- Ann shipped it yesterday" does under "✅ Friday:". After a blank line, a line that
  begins with an emoji such as "🎉", a long dash or dots, also in bold, is plain text too, unless the list
  itself began with a mark of that kind.

This also leaves out correct dates:

- in a list under any line with a colon and a sign of time: "Done today:", "Next steps:", "What may
  break:" ("may" counts as the month), "Release 1.2:", "PR 1976:" (four digits count as a year), and
  "Fixed:" when "## Release 1.2" or "Date: 3 May" stands right above it, without a blank line between. The
  end of a wrapped item does the same: "Bo:" right under "1. Cy is out until" and "Friday or later". So
  does a line that begins with a dash: `– Parser:` right under "We met on Friday";
- in a section that begins with an emoji, also in bold, after a list with emoji items: "🚀 Launch:" over
  "✅ Ann shipped it yesterday", after "📅 Friday:" over "✅ Bo is out". Without a blank line between the two
  sections, this also happens when the items begin with "-";
- under a label, or in other plain text, right under the list, without a blank line between: "Parser:"
  over "- Ann shipped it yesterday", or "We met yesterday", after "Friday:" over "- Bo is out". A line of
  dashes right under the list does not change this;
- in a second list with another mark and no line of its own: "- Ann shipped it yesterday" after "Friday:"
  over "1. Bo is out", also after a blank line. A title such as "**1. Parser**" counts as such an item, and
  "[x]" counts as another mark than "[ ]". So does a divider with spaces in it, such as "--- Parser ---" or
  "* * *": a list after it without a line of its own, or text right under it, gets no date;
- in the next item of an outer list, when the dated line follows a blank line and is indented by less than
  the text of its item: "2. Ann shipped it yesterday" after "1. Topic", a blank line, and "Friday:" over
  "- Bo is out", both indented by two spaces;
- in a paragraph that begins like an item, after the list or after a blank line under its first line: "A.
  Smith left yesterday", or "🎉 We shipped it yesterday" after a list of emoji items. Right after that blank
  line `— Ann left yesterday` is left out too. A paragraph that begins with an invisible character or with
  “ is also read as an item, and the list after it as a part of the same list;
- in a whole memo that the index stores as one piece, when only an indent after a blank line shows that
  something belongs to such a list: "- Friday:", a blank line, then an indented "- Ann shipped it
  yesterday". The index drops the indent, so the dates cannot be checked, and "We met yesterday" elsewhere
  in that memo loses its date too. The lost indent can also hide that a list has ended: "2. We shipped the
  build yesterday" gets no date after "1. Fix the parser", a blank line, and an indented "What may break:"
  with its list.

Text under a title that names another day is left alone, because "yesterday" can mean the day before that day:

- **What a title is.** A heading that begins with "#" or has a line of "=" or "-" right under it, and a line
  that ends in a colon, is all in bold, or holds nothing but a day or a month. A line that begins like a list
  item is no title, unless the item itself is a heading with "#", as in "- ## 3 May". Neither is a sentence
  with its full stop, "?" or "!" over a line of "=" or "-", or a day with a full stop.
  When a list follows a line with a colon that is no heading, only the rule on lists above applies.
- **What names another day.** A weekday, a calendar date, "Week 18", a month with its year, or a month and
  nothing else. The full date of the memo itself does not, when it is written like "10 May", "2023-05-10" or
  "10.05.2023": said on that day, a phrase gets its date under "## 10 May" and "# Log 2023-05-10", but not
  under "## Wednesday" or "## May".
- **How far it reaches.** To the next heading of the same or a higher level. A title that is no heading
  reaches to the next heading or the next title that names a day, also the day of the memo itself.

This also leaves out correct dates, when the text counts from the day of the memo:

- under a title that is only a plan, such as "## Plan for 19 May";
- under a lower title in the section of another day or a month: "### Parser" inside "## 3 May", "Parser:"
  after "3 May:", or "## 10 May" inside "# May 2023";
- under the memo's own day with slashes ("## 05/10/2023"), whose order cannot be known, with a short year
  ("## 10.05.23"), or beside another number that can be a day ("## Sprint 4 - 10 May"), or with the month
  first and right behind any number but a clock time such as "10:30" or "9am" ("## 2023 May 10", "## Q2 May 10");
- under words that only look like a day, such as "## Part 1/2", "## Support 24/7" or "## Sun exposure".

So short sentences with one date each, in paragraphs without quotations, are dated best.

Known limits, where a wrong date can be shown:

- a count of months or years gives one whole calendar month or year, which can end before the day that is
  meant, or begin after it: said on 2023-12-10, "close to a year ago" gets 2022-01-01 to 2022-12-31,
  although it can mean January 2023;
- a quotation of several paragraphs, such as a letter copied into a memo, is followed only from one straight
  (`"`) or curly (`“`) double mark to the next. A paragraph inside it that holds no mark itself gets a date when
  the quotation stands between other marks: single ones (`'Dear Bo`), `« »` or `„ “`. So it does between double
  marks when the text holds one more of them, as in `27"`, or when each paragraph repeats the mark;
- a quotation between marks that are not named above, such as `‹ ›`, is not seen:
  `‹I broke the crane yesterday.›` gets a date;
- a block of code ends at the first line that begins with its mark, also when the line is indented, begins
  with `>`, or goes on after the mark. So a Markdown example that shows a block of its own is taken to end
  there, and what follows inside it can get a date. The same happens when the first line of a block holds
  the mark twice. A mark that a sentence only names, or a block of code without an end, can also take its end
  from a later block: a mark that is not repeated on its own line ends at the next line that begins with it,
  such as the first line of a real block of code. The text of that block, and of later blocks with the same
  mark, can then get a date;
- a block of quoted HTML ends where as many tags of its kind are closed as were opened. An end tag without
  its opening tag, such as a `</q>` that a sentence only names, ends it too early, and the rest of the
  quotation can get a date. When that end tag stands in a block of code, so can the rest of that block and the
  text of later blocks with the same mark. After a sentence that only names an opening tag, all text up to such
  an end tag counts as quoted: a title of another day, such as "## 3 May", or a dated line above a list is not
  seen there, and the text below the end tag can get a wrong date. A tag whose name goes on with a hyphen, such
  as `<code-block>`, counts as an opening `<code>` that its own end tag does not close, so the dates after it
  can be left out;
- where no title names another day, a day above a list counts only in the line right above it, or in the rest
  of that line's sentence, and only when the line ends in a colon. "- Ann shipped it yesterday" gets a date
  under "Notes from Friday's standup", and also when "Bo took the notes." stands after a blank line between
  two items of a list under "Standup on 3 May:". Above a list the stop of "p.m." or "e.g." does end a sentence
  unless a small letter or a digit follows, or a sign such as a comma stands right behind the stop, so "- Cy
  left yesterday" gets a date under the two lines "On Monday at 3 p.m. Ann met Bo" and "and they agreed:";
- some lists under a dated line are not seen as its list, so their items get a date: items with the mark
  and the indent of the line itself ("- Friday:" over "- Ann shipped it yesterday"); a list further left
  than "- Friday:" when that line is indented by four spaces right under plain text; and a list
  under a line with an emoji or an invisible character after its colon;
- a list under a sentence that is wrapped over several lines can get a date when one of the lines is an item
  or begins like one. The day is not seen when it stands above that line ("Standup on 3 May with Ann and",
  then "J. Smith:"), or above the first line after it that is indented by less than the item's text, or not
  at all ("1. On 3 May we met Bo", then "and agreed:" indented by two spaces; "1️⃣" counts as three
  characters). A line that begins with `–` or `—` hides the day above it only when another line of the
  sentence follows ("On 3 May we met Bo", `– who was late –`, "and agreed:") or an item stands above it;
- when a second dated line stands right under the list of a first one, without a blank line between, items of
  the second list can get a date: after a blank line between two items that begin with an emoji, a long dash
  or dots ("Monday:", "- Ann did it", "Friday:", "✅ Cy came", a blank line, "✅ Dee shipped it yesterday"),
  or from an item with the mark of the first line itself ("✅ Monday:", "- Ann did it", "Friday:", "- Cy
  came", "✅ Dee shipped it yesterday"). So can a paragraph inside an item of the second list, when the first
  line is indented further than the second: "Dee shipped it yesterday." after "Monday:", "- Ann did it",
  "Friday:", "- Cy came" and a blank line, all indented by two spaces but "Friday:" and "- Cy came";
- a title names a day only in the forms above, so text gets a date under "## Next steps", "## Release 1.2",
  "## April plans", "## Jan" and "## Yesterday", under "1. 3 May:" and "📅 3 May:", which begin like an item,
  each with a blank line after it, and after "Friday: Bo left.", which goes on after its colon. Of a
  line with a colon only the last sentence counts, so text gets a date after "Standup on Monday. Notes:" and,
  below a blank line, after "Standup on Monday at 3 p.m. Notes:". Only the line with the colon is read, so
  text below a blank line gets one too after "On 3 May we met Bo" and "and agreed:", and so does text after a
  blank line under the list of "Standup on 3 May:". A line that ends in a full stop is a sentence and no
  title, so text below a blank line gets a date after "3 May." alone on its line and after "Crew log, 3 May."
  over a line of "=". So does text under a title that ends in "?" or "!" over such a line ("What did we do on
  3 May?");
- some spellings of a day in a title are not seen, so text under them gets a date: "## 20230503",
  "## 3-5-23", "## May-2023", "## 2023/04", "## 04.2023", "## April (2023)", "- ## May", "## Weeks 18-19",
  "## Week #18", "## W18", "***Crew, 3 May***", and "## 3 May" with two spaces or a no-break space before
  "May". So are these on a line without "#", bold or a colon: `Monday — 3 May`, "Monday/Tuesday", "3 to 5
  May" and "2023-05-03T09:30";
- a title with the memo's own day can count as that day although it also names another day or another year, for
  example in "## 2022 10 May", "## 2022, 10 May", "## 2022, May 10", "## 10 May 22", "## 10 May (2022)",
  "## 9, 10 May", "## May 10, 11", "## 9 or 10 May", "## 9 through 10 May", "## May 10 until 12", `## 8—10 May`,
  "## 09.-10.05.2023" and "## Wed 3 - Wed 10 May";
- a day such as "05-03-23" is not seen above a list or in a sentence: "We met Bo on 05-03-23 and he left
  yesterday." gets a date;
- a section under a dated title can end too early, so the text after it gets a date: at a list item that is
  wrapped onto a second line right over a line of "-", at a heading inside an item ("- # Phase one"), at a
  line of "-" right under a table, a line that starts with `>` or a line of HTML, and at a bold line with a
  blank before its closing stars (`**On 10 May the demo is off. Notes: **`), which is read whole;
- some marks are not seen, so items with them can get a date: letters or digits in other forms ("1a.",
  "ii.", "1 -", "#1", "[DONE]", "①"), other signs ("ℹ️", ":+1:"), a number right before a word of one letter
  ("2.I left yesterday"), marks such as "a)" or "->" right before a word, and any mark right before a word in
  bold or italics (`•**Ann** shipped it yesterday`). So can the items under a lone "•";
- a paragraph inside an item of the list can get a date when a nested item of an earlier list stands right
  above the dated line, without a blank line between, or when the dated line is indented further than its
  list: "Ann shipped it yesterday." after "Standup on 3 May:", both indented by two spaces, with "- Bo is
  out" at the margin and a blank line between them;
- an item that begins with an emoji, a long dash or dots after a blank line, in a list that began with
  another kind of mark, is read as a paragraph after the list: "✅ Ann shipped it yesterday" gets a date
  after "Standup on 3 May:", "- Bo is out" and a blank line;
- when a source policy (`RECALL_SOURCE_POLICY_FILE`) redacts secrets, a day right behind a word such as
  "Password:" is hidden as if it were the secret, and no longer counts as a day. So text gets a date under
  "## Password: 3 May", which is stored as "## [REDACTED:secret] May";
- "last" as a verb can be read as the month, week, year or night before: "Can they last month without pay?"
  gets the dates of the month before;
- "last" can also mean final after other words, such as "and" or "to": "our first and last week" and "the
  second to last night" get a date;
- a word before "last" is not seen when it is in italics, bold or brackets: `the *very* last night` gets a
  date;
- "Last night", "Day after tomorrow" or "Day before yesterday" with a capital letter at the start of a line
  is taken as the start of a sentence, even when the line above ends in "one" or "any" and the sentence
  runs on;
- a word that is left out is not seen: "[...] day after tomorrow is free" gets a date;
- dots, an ellipsis, a question mark, an exclamation mark or the full stop of an abbreviation inside a
  sentence can be taken for its end, which hides the words on the other side: "The . . . day after tomorrow
  is free", "The [ ... ] day after tomorrow is free", "The… [...] day after tomorrow is free", "The first
  working (?) (day after tomorrow) is free" and "Any etc. (day after tomorrow) is free" get a date, and so
  do "On Monday at 3 pm. Anna said that he had left yesterday." and "On Monday _Dr. Bo_ said that he had left
  yesterday.";
- beside a count, a word such as "zero" is not seen as a number: "It broke zero to three days ago" gets a
  date. Before the count, "or" is not seen in capitals, right after an underscore, or with a mark or another
  word between it and the count: "in the nineties _or ten years ago, I think_", "in the nineties or, ten years
  ago" and "in the nineties or even ten years ago" get a date. After the count it is not seen in capitals
  behind a mark, behind another word, or where it opens the next sentence: "ten years ago, OR in the nineties",
  "ten years ago, I think, or in the nineties" and "Ten years ago. Or in the nineties." get a date;
- beside a phrase that is not a count, such as "yesterday" or "last month", "or" is not seen, before or after
  it, when a mark or another word stands between them: "It broke yesterday, or in the night before.", "She
  moved last month _or_ in the spring." and "It broke in the night or maybe yesterday." get a date, and so
  does "We left yesterday, or so I think.", where it is right;
- a piece of a memo that was cut for the index shows these wrong dates too. When the piece alone would
  show a date that the whole memo does not, it shows no date at all.

A pasted article, a mail thread, a story or a sample letter also uses these words, and its days are not
the author's. RE-call cannot tell, and most dates it worked out on such text would be wrong. State
`said_at` only on memos in which people talk about their own days, and leave it off general chat,
pasted documents, fiction and templates.

### The `said_at` line

- It is at the top level of the front matter of a markdown file, once.
- It is a date, or a time with its offset such as `2023-05-08T23:30:00-05:00`. The day is the one
  written, in the writer's own offset.
- Nothing stands in for it. `valid_from` says when a claim starts to hold, and the time of indexing
  says nothing about when words were said, so a memo without `said_at` gets no dates.
- A bad line is left out with a warning that names the file. So is a good one in a memo that holds
  another message below its own text, such as a forwarded mail, because those words were said on
  another day.
- `said_at` is stored when a memo is indexed. A memo indexed by an earlier version of RE-call gets
  its dates after it changes and is indexed again.

RE-call does not check that `said_at` is true. It is the author's word, like the rest of the memo.

## Stability Boundary

Benchmark harnesses under `benchmarks/`, result builders under `results/`, and experimental code
under `benchmarks/finetune/` are not the library API. They are retained for reproducibility and
evidence review.

## Retrieval eligibility and answerability

Reasoning response decoding preserves these diagnostics and accepts older payloads with the
same unchecked and unmeasured defaults. Retrieval expansion and proof repair retain identical
coverage reports. When merged results disagree about coverage, the aggregate is unmeasured
without a report; its calibration ID is retained only when all merged diagnostics name the same
fit. Read from the store, a report with inconsistent counts, rates, measurement states or
provisional warnings is an `unavailable` diagnostic and does not change evidence admission;
decoding a reasoning response whose diagnostics are inconsistent (a report that disagrees with its
status, coverage naming another calibration than the response, or a judged `query_support` on a
bundle with no items) raises `EvidenceValidationError`.

Search and evidence responses add `query_support` and `calibration_coverage`. Existing
`decision_state`, `decision`, `abstained`, verdicts, confidence and citation eligibility retain
their behavior. `supported`, `answer` and a citable chunk mean that retrieval trust checks admitted
evidence; they do not establish that the requested detail is stated or that a generated claim is
correct. Callers must establish support for each claim from the eligible passages.

`query_support` is `{ "status": ..., "scope": "returned_evidence", "method": ..., "model": ... }`.
With the opt-in answerability judge off (the default) it is `not_checked` with `method` and `model`
null, on certified, degraded and empty results alike. It is also `not_checked` on `recall_search`
while `RECALL_SEARCH_EVIDENCE=off`: that response cites no passages, so the judge is not called.
With a source policy configured it is `not_checked` for a caller not allowed egress as well, because
the judge is hosted: see [the security model](SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
With `RECALL_ANSWERABILITY_JUDGE=1` the judge reads the passages the response cites and `status` is
its verdict, `stated` or `not_stated`, or `failed` (the call raised, timed out or was refused by the
judge's limits) or `unparsed` (no reply passed the strict parser) when it gave none; `method` is
`llm_judge` and `model` names the judge's model exactly when `status` is not `not_checked`. A
verdict covers exactly the passages the judge read: a bundle or result that cites other passages
(another evidence policy, retrieval expansion, proof repair, a SQLite snapshot rule check) or none
reports `not_checked`. In `annotate` mode, the verdict is advisory: it never changes verdicts,
abstention or what is citable. In either mode, it checks no claim, so callers establish support for
each claim whatever it says.
With `RECALL_ANSWERABILITY_JUDGE_MODE=gate`, a `not_stated` verdict on top hits the threshold
passed gives each of them the verdict `not_stated`, and a result left with no `ok` hit abstains
with the judge's reason. A `stated` verdict only fills `query_support`; it never turns a
`low_confidence` hit into `ok`. A `failed` or `unparsed` verdict changes no retrieval verdict.
A `not_stated` verdict does not remove `upcoming.candidates` either: the judge receives each passage's
chunk id, source name and text, but not its `valid_from` and `valid_until`, so it can take a plan's
period into account only when the text or source name states it. The judge is also not called when no
top hit is `ok` or `low_confidence`, so a plan found alone is never judged.
The removed `admit` mode is rejected. See `docs/ENVIRONMENT.md`.
`validate_answer` still checks structure and citation identity only.

`calibration_coverage` contains the selected `calibration_id`, a `status`, a `method` and a
`report`. When available, `method` is `synthetic_corpus_probes` and `report` preserves the stored
`calibration_id`, the `unknown_entity` and `in_vocabulary` counts, rejection rates, per-class
measurement states, the `provisional_in_vocabulary` warning and `unknown_term_gate` (`checked`,
`unavailable`, `disabled` or `not_run`). These are synthetic diagnostics, not audited labels or
per-query semantic support. `measured` means both probe classes were measured, not that the gate
passed them: a measured report can still be provisional.

Missing measurements, a backend without this optional reader, or a report for another calibration
produce `unmeasured` and a null report. A stored report in which a class has fewer than 10 probes
is `unmeasured` too, and still carries its report. Reader failures produce `unavailable`. A carried calibration
does not inherit near-miss measurements from the parent fit. Coverage is read in the search's
snapshot for the calibration actually selected, without refitting or changing admission.

The Python trusted result and evidence bundle carry the same dataclasses. MCP, the in-process
agent tools, the compact assistant view and CLI report the distinction. Older MCP payloads without
these additive fields remain readable, defaulting to not checked support and unmeasured coverage.

### Search outcomes

| Outcome | `recall search` exit | MCP `recall_search` | MCP `recall_evidence` |
|---|---|---|---|
| Answer | 0 | `abstained: false`, `decision_state: supported` | `decision: answer` |
| Abstention | 4 | `abstained: true`, `decision_state` is `corpus_gap` or `no_supporting_evidence` | `decision: abstain` |
| Out of scope | 6 | `abstained: true`, `decision_state: out_of_scope`, no hits | `decision: abstain`, `reason_code: out_of_scope` |
| Trust refusal | 5 | Tool error with the failure code | Tool error with the failure code |

The refusal diagnostic starts with its failure code on stderr. Other warnings can precede it.
Dependency failures can cause a trust refusal in development mode too.
CLI errors use exit 1 and usage errors use exit 2. `recall lite refresh` uses 3 for a busy store.
Lite search checks the full embedding fingerprint when the current vectors and calibration record
one. A refresh reindexes unchanged memo files when that fingerprint changes. The first refresh of
a legacy store records the fingerprint by indexing its memos again. Existing image rows without a
fingerprint must be imported again if the store also has newly indexed rows. Until a legacy store
records a fingerprint, its original model and width checks still apply. The read-only
`recall lite refresh --check` compares files and stored state without loading the runtime embedder.
Out of scope is a question that asks when something happened, put to the image tenant without an
image: that tenant is not searched ([the multimodal guide](MULTIMODAL.md#temporal-questions)).
`--evidence` prints a bundle alongside the listing. The exit code follows the listing.
With `--sqlite-snapshot`, exit 4 also covers the case where verification removes every citable note.
Development results are marked `DEGRADED`. When the gate cannot assess the query and development
mode returns a diagnostic without abstaining, the CLI exits 0 even if the bundle is empty.

MCP `recall_search` also reports `evidence.decision` when search evidence is enabled. That field
describes the citation set. Compact packing can leave it empty even when retrieval found `ok` hits.
Use `evidence.citable` for a search response and the returned `items` for an evidence bundle.
An `ok` hit is eligible for evidence selection. Eligibility alone does not establish support for
what the caller intends to say.

`answer_check` reports which answerability signal applies to the citable passages. The judge gives
an opinion on this query, while calibration coverage summarizes synthetic probes. Callers must
still establish support for each claim from the cited passages. See [EVIDENCE.md](EVIDENCE.md).

| `answer_check` | Meaning |
|---|---|
| `unconfirmed` | no judge said `stated`, and either there is no coverage report or the report has `provisional_in_vocabulary` true. An `ok` hit may be about a neighbouring topic |
| `judge_stated` | the answerability judge said the cited passages state the answer |
| `calibration_covered` | the fit rejected at least 90% of its in-vocabulary near-miss probes |
| `not_applicable` | the response cites no passages, including with search evidence disabled |

On `unconfirmed`, MCP `advice` gains a sentence telling the agent to read the cited passages and
say it does not know if none states the answer, and the CLI listing prints the flag `UNCONFIRMED`,
an `answer check:` line and each `ok` hit as `ok?`. Verdicts, `evidence.citable`, the bundle's
items and the rendered prompt do not change, so a client that ignores the field reads the response
as before; one that omitted it reads `not_applicable`. `recall search --evidence` adds the same
`answer_check` to its JSON. The optional answerability judge requires `RECALL_ANSWERABILITY_JUDGE=1`
and `OPENROUTER_API_KEY`. When a source policy is configured, `recall search` and
`RecallAgentMemory` also require `RECALL_EGRESS_ALLOWED=1`, and an MCP caller the `egress_allowed`
claim. The judge sends the query and passage text to OpenRouter.

## Limits of erasing a memo of the folder

These hold for `recall_forget` and `recall_withdraw` with `RECALL_ASSISTANT_MEMOS` set, and for
`recall_forget_memo` too, except those on several memos and on a path through a linked folder: it takes one
memo, by its id.

On Lite, `recall_forget` and `recall_withdraw` hold the store's write lane from checking memo names
through erasure.

When a source policy applies, exact memo erasure uses the addresses approved for the request to
clean pending migration events and compiled graph artifacts. It also checks requested exact addresses
held only in a pending migration event. The event's source metadata must match the current policy and
allow erasure before that copy is scrubbed.

- **What the erasure lists report.** In `recall_forget` and `recall_withdraw`, `sources_removed` and
  `sources_withdrawn` list the names the erasure reports as found. `sources_not_found` lists names reported
  as missing. A memo with no stored rows can be absent from both the erased list and `sources_not_found`
  when the call deletes its file or finishes erasing its facts. Check `message`, `facts_retracted` or
  `facts_withdrawn`, and `facts_redacted` for the cleanup outcome.
- **Pending migration events.** `recall_forget` and `recall_withdraw` count each changed event once
  per call in `outbox_events_scrubbed`, even when it held several requested memos. If any outbox
  scrub fails, the count is `-1`. Repeat the call before the next migration replay. Use a new
  `idempotency_key` if you supplied one originally. The same key returns the stored failure receipt.
- **Several memos in one withdrawal.** Memos of the folder are withdrawn one after the other, in the order
  given. When two of them state the same value and one of them replaced a different value, that different
  value may not come back, though the call reports success. Check `recall_current_facts`; if a value is
  missing, withdraw all the memos of that call again, in the same order, with a new `idempotency_key` if you
  send one. The answer can say that they were not found, and the value comes back all the same.
  `facts_withdrawn` can count a fact once per memo that stated it.
- **Receipt lists on a generation store.** In `recall_forget` and `recall_withdraw`, an exact erasure
  counts an address as found when its committed deletion removes indexed rows. A manifest entry on its
  own can still be marked to prevent future indexing and reported as not found.
- **Request hashes on a generation store.** For a memo stored under its `file://` address, the folder's request
  journal keeps the hashes of the request that wrote it when its file was deleted by hand before the call, and
  when the memo is erased by that address, as in a terminal. The answer does not say so. To have them removed, erase the memo with one of these
  tools, by its id, while its file is there.
- **A copy under another address.** A call erases the memo's own addresses only. The same text stored under
  another spelling of the path stays. When that spelling is a path that leads into the memo folder, these tools
  refuse it, and a person erases the copy in a terminal with `recall forget <that exact address> --yes`.
  A memo that another program stored under another spelling of its address counts as such a copy too.
  The assistant checks the decoded path against the index root before asking the filesystem about a stored
  address. Paths with parent directory segments remain possible copies without a lookup. A link remains
  a possible copy if its target is outside the root.
- **A refused memo.** When two indexed folders each hold a file of the same name and the memo is asked for by its
  short name, the call is refused, because RE-call does not guess which of the two is meant; so it can be when
  another program stored a memory under another spelling of the memo's address. To erase the memo all the same,
  run `recall forget <its exact stored address> --yes` in a terminal. Delete its file only after the erasure
  receipt confirms cleanup for that address. Without `--yes` the terminal command only shows what it would erase.
- **A path through a linked folder, on a generation store.** It can stay refused after the other memory at that
  address was erased, for as long as a build that lists the address is kept. Use the memo's id or its own path.
- **What a refusal says.** An MCP client may show only a general tool error in place of the refusal. A refused
  call has erased nothing, and a call that failed as incomplete may have erased part; from a general error the
  two look the same. The reason is in the server's log. An ambiguity refusal shows the memo path and
  stored addresses only if the caller may erase each by the spelling shown. If a memo exists only as a file,
  a policy that allows its root-relative name without matching its full addresses can let the refusal show
  that relative name. When the rule for an address or memo path does not allow it to be shown, the refusal
  repeats the name the caller supplied. A detailed refusal gives each stored address as it is stored, ready for
  `recall forget`, except one with a line break or another character that has no visible form, or with both kinds
  of quotes. Such an address is written with an escape like `\n` and cannot be typed as shown: that text can be the
  address of another memory. Repeat a call that failed as incomplete, with a new `idempotency_key` if you sent
  one. Each memo of a call waits for the erasure lock by itself. If a later part is refused after an earlier
  part completed, `erasure_incomplete` leaves any reserved key in place for reconciliation. A keyed Lite
  request stores a `reconciliation_required` receipt. Check the requested sources before retrying.
  `recall_inventory` does not prove that an erasure finished: it shows no fact values and no files, and on a
  generation store it lists the active generation only.
- **An address that cannot be read.** On Python 3.11 and 3.12, when another memory of the same name is stored
  under a `file://` address whose file has become a link that leads back to itself, the call fails with a
  general error and nothing of that memo is erased. The error in the server's log names the file: repair it and
  repeat the call, with a new `idempotency_key` if you sent one.
- **Source policies.** A rule that denies erasure of the memo file by its full path also refuses an
  assistant erasure that would delete that file. Policies written on relative names still use the
  existing checks on stored names. An answer can let a caller infer that a memo the policy hides
  exists, and the check of a memo's older records is not complete. Give the `erasure` purpose only to
  callers who may know which memos exist and may erase them
  ([SECURITY_MODEL.md](SECURITY_MODEL.md#erasing-under-a-source-policy)).
- **Cost.** Each memo is checked by itself, with about ten name lookups, so a call that names many memos
  takes correspondingly longer.

## Assistant memo corrections

See [Memo corrections](MEMO_CORRECTIONS.md) for optional request identities, revision preconditions,
write receipts, conflict behavior and legacy compatibility.

## Task decisions

`recall_task_decisions` is experimental and off by default. An agent calls it once, at the start of a
task, with up to 32,768 characters of task text. `query` replaces the task as the search text. Supply
a query of at most 4,096 characters when the task exceeds that search limit. The `source` filter
works as in `recall_evidence`. The requested depth `k` defaults to 10 hits. The tool clamps it to the
range from 1 to 50 and applies the profile's `returned_k` cap on non-legacy profiles. It uses that
depth even when adaptive paged depth is enabled for `recall_evidence`.

RE-call retrieves memory for the task under the ordinary trust gate. It then sends the task and the
full text of cited sources within the memory limits to one hosted model on OpenRouter, in up to three
paid calls. The model names the past decisions that govern the task. The tool changes no verdict,
ranking or citable evidence.

The reply is JSON:

| Field | Meaning |
|---|---|
| `status` | See the next table. |
| `reason_code` | Why retrieval gave no trusted evidence, as in `recall_evidence`; null when it gave some. |
| `decisions` | Each `rule`, the reason it covers the task (`why`), its `source`, and the `chunk_ids` cited from that source. The ids show where the source was cited, not which passage states the rule. |
| `lines` | The same decisions as text, one per line, or an empty string. |
| `evidence` | The cited passages: `chunk_id`, `source` and `text`. |
| `omitted_sources` | Cited sources excluded during source preparation or by memory limits. The list can be empty on `egress_not_allowed` or `unavailable`, including when the model receives no sources. |
| `index_generation` | The index generation that was read. |

| `status` | Meaning |
|---|---|
| `found` | At least one decision. |
| `none` | The model named no decision. It does not prove that none exists. |
| `no_evidence` | Memory was searched and gave nothing trusted, so nothing was sent. |
| `egress_not_allowed` | A source policy keeps this memory on the host, so nothing was sent. |
| `unavailable` | No usable answer within 45 seconds, over the call budget, four calls already running, or no cited source could be assembled because the sources disappeared or exceeded a memory limit. |

A trust gate that cannot establish trust is a tool error, `trust_refusal`, and never an empty answer.
The tool returns an `invalid_arguments` error if the task is blank or either text exceeds its limit.

Limits to know before turning it on:

- The gain was measured on transcripts of coding sessions. The effect on a collection of memos, which
  is what most RE-call users have, is not measured.
- A decision is a model's reading of a note. The model can miss one or name one that does not apply,
  and a note can be wrong, out of date or planted. Check a rule against its evidence before relying on
  it. See [the security model](SECURITY_MODEL.md#task-decisions-send-whole-sources-to-a-hosted-model).
- Before assembling a source, the tool omits it if its eligible chunks total more than 240,000
  characters, counting overlaps. The model receives at most 120,000 characters of assembled memory
  across sources. The tool names sources omitted by either limit in `omitted_sources`.
- With a source policy configured, the hosted answerability gate and task decisions model require
  the `egress_allowed` claim, which stdio callers lack. Without the claim, the tool returns
  `egress_not_allowed` before retrieval if hosted answerability admission is required. Otherwise,
  it returns `no_evidence` on abstention, raises a `trust_refusal` tool error if trust cannot be
  established, or returns `egress_not_allowed` if retrieval finds trusted evidence.

The settings are in [ENVIRONMENT](ENVIRONMENT.md).

## Query answerability review

Use the tenant-scoped operator command `recall --tenant TENANT calibration query-review` to
sample captured queries, record human labels, and stage private archived requests. See
[the decision ledger](DECISION_LEDGER.md#reviewing-answerability) for inputs and retention.
