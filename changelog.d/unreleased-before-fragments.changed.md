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
