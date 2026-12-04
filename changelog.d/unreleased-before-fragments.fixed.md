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
