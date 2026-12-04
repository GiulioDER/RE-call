# Red proof ledger: design

> This is a record. It was true as of its own date and is not kept in step with the code; for what
> ships now, read the code and `docs/FEATURE_MAP.md`.

Status: approved by the owner 2026-11-28; implemented on branch `claude/red-proof-ledger`, 2026-11-29.

Outcome of the safety core migration (goal 6), measured on CI 2026-11-29 with `discover`:
17 of the 21 mutations failed their tests in an assertion and moved in as rows. Four were caught
only by a second, independent guard, so their tests crashed instead of failing an assertion: three
gained a focused test that asserts the removed guard directly, and one was dropped.
`active-generation-retirement-is-removed-during-promotion` cannot be a row: the unique index
`recall_generations_one_active_idx` makes `promote` raise and roll back before any wrong state
exists, so that index, not a test, is what guards the removed block. The old runner counted all
four as killed because it read any non-zero exit as red.

## Why

This repository's rule is that a test is evidence only after it has been seen to fail for the defect
it guards. The rule is followed when a test is written and never again. A red proof is prose in a
docstring, recorded once, against code that later moves, is rewritten or is refactored into another
module. Nothing re-runs it, so a test can stop guarding its code while its docstring still says it
does.

What exists on `origin/master` at `e782730ed`:

| Mechanism | What it does | What it does not do |
|---|---|---|
| Docstring red proofs (558 of 1,025 test files mention one) | record that a mutation once turned the test red | run again, or name anything a program can check |
| `scripts/safety_core_mutations.py` (21 mutations over five safety modules) | apply each mutation, run its tests, report killed or survived | run in CI; tell an intended assertion failure from an `ImportError` or collection error (`_run` counts any non-zero exit as red); disable bytecode caching |
| `tests/test_safety_core_mutation_anchors.py` (in the suite since 2026-10-03) | fail when a mutation's anchor text is not found exactly once | prove that the tests still kill the mutation |
| CI job `mutation` (mutmut, report only) | list mutants of changed lines that no test kills | keep a record, or hold a proof that was already established |

The anchor test was added after nine of the 21 mutations were found stale on 2026-10-03. That
covers the anchor. Nothing yet covers the kill.

## Goal

A recorded red proof is re-checked by CI whenever the code it covers changes, and a proof that no
longer holds fails the pull request that broke it.

### Goals

1. One ledger file holding every executable red proof: the mutation, the code it targets, and the
   test nodes that must fail.
2. A runner that counts a row as killed only when every listed node fails in an assertion, never
   through import, collection, fixture setup or timeout.
3. A CI job that runs, on each pull request, the rows whose target function, ledger row or listed
   tests changed, and fails on a survivor, a stale anchor or an inconclusive run.
4. A nightly run of every row, which opens or comments on one issue when any row fails.
5. A ratchet that stops red proof prose from growing: a new test records its proof as a ledger row,
   and the count of prose proofs per file may fall and never rise unreviewed.
6. The 21 safety-core mutations move into the ledger, and `scripts/safety_core_mutations.py` and its
   anchor test are replaced, with nothing lost.

### Non-goals

- Converting the 558 existing docstring proofs. They move into the ledger over time, as files are
  touched; the ratchet makes that one way.
- Generating mutations automatically. The mutmut job keeps that role, report only.
- Stateful models of the forget, withdraw and supersession lifecycle. They are the next project and
  will record their red proof as ledger rows.
- Requiring a ledger row for every new test node. Goal 5 is the prose ratchet only. A proof a row
  cannot express (a mutation across several files, a non-Python target, a guard tested from a shell
  script, proof against the pre-fix commit, a test that skips in CI) stays prose, and its file's
  count rises in the baseline file, where the reviewer sees it in the diff.
- Running on a developer workstation or on a shared server. A workstation may refuse heavy pytest
  runs, and a shared server runs other services. The runner runs in CI only, including the
  migration's red runs.

### Anti-goals (a failure even if it works)

- A ledger that every ordinary pull request must edit. No stored code hash and no sync step: the
  same churn was removed from `docs/ARCHITECTURE_MAP_GENERATED.md` on 2026-10-28.
- A green row that observed nothing: a mutation that breaks import, a listed node that was not
  collected, or a baseline that was already red.
- A job that blocks a pull request for gaps it did not create. Only rows already recorded can fail
  it, and a row fails only when the change touched what it covers.
- A source file left mutated after the runner exits, on any path, including a timeout or a signal.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | Data file ledger, CI re-runs rows whose covered code changed | reuses the existing runner and the changed-function detection in `scripts/mutation_code_changes.py`; no file is edited by ordinary pull requests | **chosen by the owner, 2026-11-28** |
| B | Hash ledger with a sync note (the 100x-engineer-skill design) | forces a person to read each change to covered code, but every pull request touching it must edit the ledger, and open pull requests conflict on it | rejected: the architecture map churn, again |
| C | A `@red_proof(...)` decorator on each test, collected by a pytest plugin | the proof sits beside its test, but the registry is spread across 1,025 files and listing it means importing every test module | rejected; a ledger row can name its test, which gives most of the locality |

## Design

### The ledger: `tests/red_proofs.toml`

One table per proof, read with the standard library's `tomllib`.

```toml
[[proof]]
id = "trust-superseded-hit-served-as-current"
label = "superseded hit is treated as current"
target = "recall/trust_gate.py"
symbol = "classify_hit"            # module level function, or Class.method
find = '''    if successor is not None:
        return "superseded", validity'''
replace = '''    if False:
        return "superseded", validity'''
tests = ["tests/test_trust.py::test_superseded_hit_is_not_current"]
expect = "assertion"               # or "did-not-raise" for a pytest.raises that no longer raises
db = false                         # true when a listed node needs RECALL_TEST_DSN
timeout_seconds = 240
recorded = "2026-11-28"
```

The symbol name above is illustrative; the real one comes from the migrated mutation.

Rules the loader enforces before any mutation runs, each a refusal naming the row:

- `id` is unique and kebab case, and rows are sorted by `id`, so a new row goes at its own place
  in the file and two pull requests that add rows rarely touch the same lines. `find` occurs exactly once in `target`, and that occurrence lies
  inside the line span of `symbol` as `ast` reports it. `replace` differs from `find`.
- `tests` lists node IDs, never whole files, so a row cannot be killed by an unrelated test in the
  same file. `check --collect` confirms each listed node is collected (`pytest --collect-only
  -q`); CI runs it before `run`, which itself does not collect.
- `expect` is one of the two values above.

The migrated safety-core rows name whole test files today. Migration resolves each to the nodes
that actually fail under that mutation, from a red run on the Linux host, and records only those.

### The runner: `scripts/red_proof_ledger.py`

```
python scripts/red_proof_ledger.py check                 # load and validate the ledger; runs nothing
python scripts/red_proof_ledger.py run --all
python scripts/red_proof_ledger.py run --changed BASE    # rows selected as below
python scripts/red_proof_ledger.py run --id ID [--id ID]
python scripts/red_proof_ledger.py prose-ratchet         # the docstring ratchet
```

For each selected row:

1. **Baseline.** Run the row's nodes on unmodified code. All must pass; otherwise the row is
   `inconclusive` with the baseline output, and nothing is mutated. Baselines are shared between rows
   with the same node set.
2. **Mutate** `target` in place, by bytes, one row at a time.
3. **Run** `python -m pytest -p no:cacheprovider -q --junitxml=<tmp> <nodes>` with
   `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUTF8=1`.
4. **Restore** in `finally`, and also from a signal handler for SIGINT and SIGTERM; then compare the
   file's SHA-256 with the original and exit 3 on any mismatch, or on a restore write that fails,
   before the next row.
5. **Classify** from the JUnit XML, not the exit code:
   - `killed`: every listed node is present, and each has a `<failure>` whose message matches
     `expect`. pytest writes no `type` attribute on `<failure>`, so the match is on the start of the
     message: `assert ` or `AssertionError` for `assertion`, `Failed: DID NOT RAISE` for
     `did-not-raise`.
   - `survived`: any listed node passed.
   - `inconclusive`: a node is missing, has an `<error>` (setup, collection, import), was skipped,
     failed with another type, or the run timed out.
   - `stale`: the anchor check above failed.

Output: one line per row, a summary line, and with `--json` a machine readable report. While it
runs, each baseline and each mutated row also prints a line to stderr as it finishes, so a run the
job timeout kills still shows how far it got. Exit 0 only when every selected row is `killed`, or
`broken on base` under `--changed`; 1 otherwise; 2 when the ledger cannot be loaded or is invalid;
3 on a restore failure. `--json-file PATH` writes that report to PATH and keeps the
lines on stdout, so CI's log shows the pytest output of every row that did not pass; the JSON
carries it too, as `output_tail`.

### Selecting rows on a pull request

A row is selected when any of these changed against the merge base:

- a line inside the row's `symbol` in `target` (by `changed_lines` and `symbol_span` in
  `scripts/red_proof/select.py`, applied to the diff of that file; a pure deletion counts the lines
  on both sides of it);
- the row itself in `tests/red_proofs.toml` (a new or edited row always runs);
- a file holding one of the row's listed nodes;
- the row's `target` absent at the merge base;
- `scripts/red_proof_ledger.py` itself, anything under `scripts/red_proof/`, or any `conftest.py`
  under `tests/`, which select every row, as does a ledger that cannot be read at the merge base.

A pull request that touches no covered code runs `check` only, in seconds.

### A row broken by something it does not cover (builder's call, 2026-11-28)

A helper the symbol calls, or a fixture, can change on `master` and break a row whose own code did
not change. When a selected row is not `killed` on a pull request, the runner runs that row once more
on the merge base. If it fails there too (it survives, or is stale), the row is reported `broken on
base`, the pull request is not failed for it, and the nightly issue carries it. A base run that is
`inconclusive` decided nothing, so the row keeps its branch result. Otherwise the pull request broke
it, and it fails. The remedy is always to fix forward; the ledger has no quarantine or skip field.

### Baselines run alone, never batched (owner decision, 2026-11-29)

A row's baseline runs its node set in its own pytest process, with the same `run_nodes` invocation
the mutated run uses; rows with an identical node set share that one run, and nothing else is shared.
A baseline batched per test file, or over the union of every selected row, would start fewer
processes, but it observes the nodes beside other tests. A node that passes only because another test
left state behind would then read green, fail alone under the mutation for that reason, and be
reported `killed`: the green row that observed nothing. Rerunning a not green node set alone fixes the
opposite case (a spurious `inconclusive`) and not this one, so a fallback does not save it.

The cost falls only on runs that select every row: a change under `scripts/red_proof/`, to the
ledger script or to any `conftest.py`, and the nightly run. The CCA audit of the first build
(finding PERF-001, 2026-11-29) put baselines and job setup together at about 300 s of a 665 s run
step (CI run 46265971381, 93 rows, about 81 distinct node sets); the share that is process startup
was not measured. Revisit only with that share measured and a batching scheme that keeps the
invariant above.

### CI

A new job `red-proofs` in `.github/workflows/ci.yml`, with the same pgvector service and locked
install as `test`, so `db = true` rows run. It runs `check`, then `run --changed origin/$BASE_REF`,
then `prose-ratchet`. Serial, since each row mutates a shared file.

**It is a required check (owner decision, 2026-11-28):** `red-proofs` joins the `needs` list of the
`merge-gate` job. Because it blocks merges, `inconclusive` and timeout results must be reliable from
the first run: an `inconclusive` row fails the job with the output that explains it, and the
per-row timeout is set from measured CI durations of the row's nodes, not guessed. A row with no
measured `timeout_seconds` uses the 240 s default (`DEFAULT_TIMEOUT_SECONDS` in
`scripts/red_proof/rows.py`).

A scheduled workflow runs `run --all` nightly on `master` and opens, or comments on, the issue
"red proof ledger nightly run failed", in the same shape as the `verify-recall walk` workflow.

### The prose ratchet

`scripts/red_proof_prose_baseline.json` records, per test file, the number of lines matching
`red proof` (case insensitive) that do not name a ledger row as `red_proofs.toml#<id>`. A file may
hold no more than its recorded count; a lower count is written back by
`prose-ratchet --update`. A new test file starts at zero, so its proof goes in the ledger. This is the
same shape as `scripts/public_tree_baseline.json` and `scripts/check_comment_ratchet.py`.

### Migration of the safety core

1. Move the 21 `Mutation` entries into ledger rows, adding `symbol`. To resolve each row's test
   files to nodes, the runner gains `discover --id ID`, which applies the mutation, runs the whole
   files, and prints the nodes that failed in an assertion. It runs in the `red-proofs` job, started
   by `workflow_dispatch` on the migration branch, never on a shared server or a workstation.
2. The migration pull request adds all 21 rows, so its own `red-proofs` run executes every one;
   every row must be `killed`. A row that is `inconclusive` under
   the new classification was never a valid proof: fix the test or the mutation, and say which in
   the pull request.
3. Delete `scripts/safety_core_mutations.py` and `tests/test_safety_core_mutation_anchors.py`; the
   loader's anchor rules and `check` in CI replace the anchor test.

## Testing the runner

The runner guards every other proof, so its own tests carry red proof (recorded as ledger rows,
once the ledger exists):

- Unit tests over a fixture package under `tests/fixtures/red_proof_ledger/` with a tiny module, a
  test that kills its mutation, one that survives, one whose mutation breaks import, one with a
  fixture error and one that skips. Each must classify as `killed`, `survived`, `inconclusive`,
  `inconclusive` and `inconclusive`.
- Restoration: a mutation run interrupted by a timeout and by SIGTERM leaves the file byte
  identical.
- Selection: a diff touching a line inside, and one touching a line outside, the row's symbol.
- The classification is mutated (counting any non-zero exit as killed, the defect in
  `safety_core_mutations.py` today) and the import-breaking fixture must then fail its test.

## Left to the builder

The JSON report's field names, the summary format and the exact JUnit parsing, as long as the
classification rules above hold. How baselines are shared is no longer the builder's call: see
"Baselines run alone, never batched".
