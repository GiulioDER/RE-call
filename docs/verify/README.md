# RE-call verification map

What a user can do with RE-call, how to reach it, how to drive it, and what proves it works. Each
file is named after a feature id in `docs/feature_map.toml` and is that feature's `verify` file;
the map says where the code lives, this one says how to prove it works.

Each file has four sections: **Reach it** (how a user gets to the feature), **Drive it** (the exact
commands, with every step a machine can run safely in a fenced `verify` block that exits 0 when the
feature works), **Evidence** (what to keep as proof) and **Gotchas** (what broke before, and what
looks broken but is not). A step that needs a person, a desktop, a login or live data is prose under
a warning line, never in a `verify` block. `.claude/skills/verify-recall/walk.py` runs every block nightly on Linux, Windows and
macOS.

## Baseline preconditions

- A run from `launch` on this checkout, and `doctor --run <run>` healthy before the first drive.
- The seed is `recall/eval/corpus`: 22 memos, among them two supersession pairs
  (`cache_ttl_v2.md` replaces `cache_ttl_v1.md`, `rollout_flag_v2.md` replaces `rollout_flag_v1.md`).
- Embedder `hashing` unless the feature says otherwise, so strict search refuses. Use
  `--development` for ranking and supersession; never to prove trust.
- Start each recipe from a fresh run when it depends on the seed being untouched.

## Proof and skip reporting

- Record the run id and the evidence files with every claim.
- Show the action and a read-only second view of the result.
- A path that cannot be reached here (a certified answer, PostgreSQL, a hosted embedder) is reported
  as unreachable with its prerequisite, never replaced by a weaker drive that passes.

## Features

One file per feature id. The seven marked *walked* are also driven step by step through
`.claude/skills/verify-recall/control_recall.py` by the scenario in the walk.

- [install](install.md): Install, setup wizard and uninstall.
- [doctor](doctor.md): Doctor and capability diagnostics (walked).
- [cli](cli.md): The `recall` command line.
- [hooks](hooks.md): Claude Code and Codex hooks.
- [indexing](indexing.md): Indexing and ingest (walked).
- [embeddings](embeddings.md): Embedders, profiles and the embedding cache.
- [multimodal](multimodal.md): Multimodal memory.
- [generations](generations.md): Generations, promotion and routing.
- [manifests](manifests.md): Corpus manifests.
- [search](search.md): Search, evidence and the trust gate (walked).
- [sqlite-planning](sqlite-planning.md): SQLite query planning.
- [calibration](calibration.md): Calibration and drift.
- [atomic-rescue](atomic-rescue.md): Atomic rescue.
- [graph](graph.md): Semantic graph and related evidence.
- [reasoning](reasoning.md): Reasoning, proposals and query construction.
- [supersession](supersession.md): Supersession and write-time lint (walked).
- [facts](facts.md): Fact ledger and provenance controller.
- [claim-extraction](claim-extraction.md): Claim extraction and rewrite.
- [forget](forget.md): Forget and withdraw (walked).
- [audit-records](audit-records.md): Audit records.
- [repair-checks](repair-checks.md): Repair check selection.
- [agent-reports](agent-reports.md): Agent stale and use reports.
- [mcp-server](mcp-server.md): MCP server (walked).
- [auth](auth.md): Authentication, tenancy and source policy.
- [assistant](assistant.md): Assistant memory surface.
- [lite](lite.md): Lite store (one SQLite file) (walked).
- [dashboard](dashboard.md): Review dashboard.
- [desktop](desktop.md): Windows desktop app.
- [integrations](integrations.md): Agent SDK and framework integrations.
- [storage](storage.md): PostgreSQL store, schema and receipts.
- [operations](operations.md): Production operations.
- [observability](observability.md): Observability and the decision ledger.
- [evaluation](evaluation.md): Evaluation harness and consistency audit.
- [benchmarks](benchmarks.md): Benchmark runners, live probes and the claim gate.
- [repo-gates](repo-gates.md): Repository gates and release.
- [site](site.md): Project site.
- [foundation](foundation.md): Shared foundation.
- [plugins](plugins.md): Agent plugins and registry listings.
- [project](project.md): Project documents, licences and governance.
- [test-harness](test-harness.md): Test harness, fixtures and the per-checkout database.
- [repair-rule-shadow](repair-rule-shadow.md): Repair rule shadow selection.
- [supersession-proposals](supersession-proposals.md): Write-time supersession proposals.
- [lessons](lessons.md): Rules apart from observations.
- [fact-observations](fact-observations.md): Fact observations and probes.
- [Receipt evidence fields](receipt-fields.md)
- [Exact source status](source-status.md)
- [supersession-approval](supersession-approval.md): Approval of agent-written supersession.
- [task-decisions](task-decisions.md): Task decisions.
- [forget-requests](forget-requests.md): Forget requests in a conversation.
