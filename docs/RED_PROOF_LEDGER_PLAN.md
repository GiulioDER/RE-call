# Red proof ledger implementation plan

> This is a record. It was true as of its own date and is not kept in step with the code; for what
> ships now, read the code and `docs/FEATURE_MAP.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every recorded red proof is re-run by a required CI job whenever the code it covers changes, and counts as killed only when its listed tests fail in an assertion.

**Architecture:** A TOML ledger (`tests/red_proofs.toml`) read by a small package `scripts/red_proof/` (rows, classify, mutate and run, select, base re-run, prose ratchet), driven by the entry point `scripts/red_proof_ledger.py`. A `red-proofs` job in `ci.yml` runs it on every pull request and joins `merge-gate`; a scheduled workflow runs every row nightly and files one issue.

**Tech Stack:** Python 3.11+ standard library only in the runner (`tomllib`, `ast`, `xml.etree.ElementTree`, `subprocess`, `signal`, `hashlib`), pytest's `--junitxml`, git, GitHub Actions.

**Spec:** `docs/RED_PROOF_LEDGER_DESIGN.md` (commit `6ec623a4c`). Read it before any task.

## Global Constraints

- The runner imports nothing outside the standard library, so the job cannot fail on dependency resolution (same reason as `citation-anchors`).
- Classification reads JUnit XML, never the exit code. `killed` only when every listed node is present and each has a `<failure>` whose message starts as `expect` requires (pytest writes no `type` attribute): `assert ` or `AssertionError` for `assertion`; `Failed: DID NOT RAISE` for `did-not-raise`.
- Every pytest child runs with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUTF8=1` and `-p no:cacheprovider`.
- A mutated file is restored in `finally` and on SIGINT and SIGTERM, then compared by SHA-256; a mismatch exits 3 before any further row.
- No stored code hash and no sync step. No quarantine or skip field on a row.
- `tests` holds node IDs only, never a bare file.
- Exit 0 only when every selected row is `killed` (or `broken on base`, on a pull request).
- The runner never runs on a shared server. On a developer workstation, `pytest` is refused by `local_check_guard`; the focused commands below are light checks and carry its escape word as a trailing shell comment, `# ALLOW_LOCAL_CHECK`. The DB rows and the full migration run only in CI.
- Lint `python -m ruff check .`; never `ruff format`. Stage by pathspec. Commits signed. No `TODO`, `FIXME` or bare suppression markers (comment ratchet).
- Every new behaviour test carries red proof. Until the ledger exists (Task 7) record it in the test docstring; Task 7 moves the runner's own proofs into ledger rows.
- Pushing the branch and dispatching CI are done only with the owner's go-ahead at that moment.

## Review Focus

1. **A deletion inside the covered function.** A hunk that only deletes lines (`+N,0`) adds no new line, so `added_lines` in `scripts/mutation_code_changes.py` returns nothing for it. A reasonable person expects the row to run. Pinned in Task 4 by `test_a_pure_deletion_inside_the_symbol_selects_the_row`.
2. **A parametrized or class-based node ID.** `tests/test_x.py::TestC::test_y[a-1]` must map to JUnit `classname="tests.test_x.TestC"` and `name="test_y[a-1]"`. A wrong mapping reads as "node missing", which is `inconclusive` and blocks a merge. Pinned in Task 2.
3. **A mutation whose replacement still compiles but breaks an unrelated import of the same module.** It must read `inconclusive`, not `killed`. Pinned in Task 3 by the `breaks_import` fixture.
4. **The runner killed by the job's own timeout mid-row.** The source file must be byte identical afterwards. Pinned in Task 3 by `test_sigterm_mid_row_restores_the_file`.
5. **A row new in this pull request that fails.** The merge base has no such row, so it can never be `broken on base`; it must fail the pull request. Pinned in Task 5.

---

### Task 1: Ledger rows, loading and static validation

**Files:**
- Create: `scripts/red_proof/__init__.py` (empty), `scripts/red_proof/rows.py`
- Test: `tests/test_red_proof_rows.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Row: id: str; label: str; target: str; symbol: str; find: str; replace: str; tests: tuple[str, ...]; expect: Literal["assertion", "did-not-raise"]; db: bool; timeout_seconds: int; recorded: str`
  - `load_ledger(path: Path) -> list[Row]` (raises `LedgerError(problems: list[str])` on unknown or missing keys, wrong types)
  - `validate(rows: list[Row], root: Path) -> list[str]`: one message per problem, each starting with the row id
  - `symbol_span(source: str, symbol: str) -> range | None`: lines of a module level `def` or a `Class.method`, by `ast`, decorators included

- [ ] **Step 1: Write the failing tests** in `tests/test_red_proof_rows.py`, building a tmp root with `pkg/mod.py` and a ledger file:
  - `test_a_valid_row_has_no_problems`: `validate(...) == []`
  - `test_an_anchor_found_twice_is_a_problem`: message contains `"found 2 times"`
  - `test_an_anchor_outside_its_symbol_is_a_problem`: anchor in another function; message contains `"outside"` and the symbol name
  - `test_a_bare_test_file_is_refused`: `tests = ["tests/test_a.py"]`; message contains `"node ID"`
  - `test_duplicate_and_non_kebab_ids_are_refused`
  - `test_replace_equal_to_find_is_refused`
  - `test_unknown_expect_is_refused`
  - `test_symbol_span_finds_a_method_and_a_decorated_function`
- [ ] **Step 2: Run them, expect failure on `ModuleNotFoundError`** (setup only, not red proof)
  Run: `python -m pytest tests/test_red_proof_rows.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `rows.py`.** Anchor checks read the target as bytes and encode `find` as UTF-8; the "inside" check compares the 1-based line of the single occurrence's start with `symbol_span`.
- [ ] **Step 4: Run them, expect PASS.** Red proof: change `!= 1` in the anchor count check to `< 1`; `test_an_anchor_found_twice_is_a_problem` must fail in its assertion. Restore. Record both in the module docstring.
- [ ] **Step 5: Commit** `scripts/red_proof/__init__.py scripts/red_proof/rows.py tests/test_red_proof_rows.py`: `feat(red-proof): ledger rows and static validation`

### Task 2: Classification from JUnit XML

**Files:**
- Create: `scripts/red_proof/classify.py`
- Test: `tests/test_red_proof_classify.py`

**Interfaces:**
- Produces:
  - `class Status(str, Enum): KILLED = "killed"; SURVIVED = "survived"; INCONCLUSIVE = "inconclusive"; STALE = "stale"; BROKEN_ON_BASE = "broken on base"`
  - `junit_key(node_id: str) -> tuple[str, str]`: `tests/test_x.py::TestC::test_y[a-1]` to `("tests.test_x.TestC", "test_y[a-1]")`; path separators to dots, `.py` dropped
  - `classify(junit_xml: str, nodes: tuple[str, ...], expect: str) -> tuple[Status, str]`: status plus a one-line reason naming the first offending node
  - `baseline_green(junit_xml: str, nodes: tuple[str, ...]) -> tuple[bool, str]`: every node present and passed

- [ ] **Step 1: Write the failing tests** with handwritten JUnit strings:
  - `test_all_nodes_failing_with_assertion_error_is_killed`
  - `test_one_node_passing_is_survived`
  - `test_an_error_element_is_inconclusive` (`<error type="ImportError">`)
  - `test_a_missing_node_is_inconclusive`
  - `test_a_skipped_node_is_inconclusive`
  - `test_a_failure_of_another_type_is_inconclusive` (`type="KeyError"`)
  - `test_did_not_raise_needs_failed_with_that_message`: `message="Failed: DID NOT RAISE <class 'ValueError'>"` (no `type` attribute) is killed under `did-not-raise`, inconclusive under `assertion`
  - `test_parametrized_class_node_maps_to_its_junit_key` (Review Focus 2)
- [ ] **Step 2: Run, expect `ModuleNotFoundError`.**
  Run: `python -m pytest tests/test_red_proof_classify.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `classify.py`.** Precedence: missing, error or skipped node gives `inconclusive`; any passed node gives `survived`; then every failure type must match.
- [ ] **Step 4: Run, expect PASS.** Red proof: make `classify` return `KILLED` whenever any `<failure>` or `<error>` exists (the `safety_core_mutations.py` defect); `test_an_error_element_is_inconclusive` must fail in its assertion. Restore and record.
- [ ] **Step 5: Commit** `scripts/red_proof/classify.py tests/test_red_proof_classify.py`: `feat(red-proof): classify a mutation run from JUnit XML`

### Task 3: Mutate, run and restore

**Files:**
- Create: `scripts/red_proof/run.py`
- Create: `tests/fixtures/red_proof_ledger/` holding `pkg/__init__.py`, `pkg/calc.py`, `tests/test_calc.py`, `conftest.py`, `red_proofs.toml`, a small project with one row per outcome: `kills` (an assertion catches it), `survives` (no test notices), `breaks_import` (replacement raises `NameError` at import time), `fixture_error` (a fixture that fails under the mutation), `skips` (`pytest.importorskip` of a module the mutation renames)
- Test: `tests/test_red_proof_run.py`

**Interfaces:**
- Consumes: `Row`, `load_ledger`, `validate` (Task 1); `Status`, `classify`, `baseline_green` (Task 2)
- Produces:
  - `@dataclass class RowResult: row_id: str; status: Status; reason: str; seconds: float; output_tail: str`
  - `mutated(path: Path, find: bytes, replace: bytes) -> ContextManager[None]`: applies once, restores on exit and on SIGINT and SIGTERM (handlers installed for the duration, previous handlers restored), raises `RestoreError` on digest mismatch
  - `run_nodes(root: Path, nodes: tuple[str, ...], timeout: int, env: Mapping[str, str]) -> tuple[str | None, str, bool]`: JUnit text or `None`, combined output, timed out
  - `run_rows(rows: list[Row], root: Path) -> list[RowResult]`: shared baselines per node set, then each row in ledger order

- [ ] **Step 1: Write the failing tests.** Each copies the fixture into `tmp_path` and calls `run_rows`:
  - `test_each_fixture_row_classifies_as_designed`: `{kills: KILLED, survives: SURVIVED, breaks_import: INCONCLUSIVE, fixture_error: INCONCLUSIVE, skips: INCONCLUSIVE}` (Review Focus 3)
  - `test_a_red_baseline_mutates_nothing`: break the fixture test first; status `INCONCLUSIVE`, reason contains `"baseline"`, file bytes unchanged
  - `test_timeout_restores_the_file`: a row with `timeout_seconds = 1` over a test that sleeps 5 s; `INCONCLUSIVE`, digest equal
  - `test_sigterm_mid_row_restores_the_file`: run `run_rows` in a `python -c` subprocess, send SIGTERM once the mutated bytes are observed on disk, assert the original bytes (Review Focus 4). Skip on Windows with the reason `SIGTERM cannot be delivered to a child process on Windows`.
  - `test_child_env_disables_bytecode`: the fixture test asserts `os.environ["PYTHONDONTWRITEBYTECODE"] == "1"`
- [ ] **Step 2: Run, expect `ModuleNotFoundError`.**
  Run: `python -m pytest tests/test_red_proof_run.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `run.py`.** JUnit goes to a temp file per run; output tail capped at 4,000 characters.
- [ ] **Step 4: Run, expect PASS.** Red proof: drop the restore from the SIGTERM handler (keep `finally`); `test_sigterm_mid_row_restores_the_file` must fail on the byte comparison. Restore and record. Note in the PR that this test runs only on POSIX.
- [ ] **Step 5: Commit** `scripts/red_proof/run.py tests/fixtures/red_proof_ledger tests/test_red_proof_run.py`: `feat(red-proof): mutate, run and restore one row at a time`

### Task 4: Selecting rows against a base

**Files:**
- Create: `scripts/red_proof/select.py`
- Test: `tests/test_red_proof_select.py`

**Interfaces:**
- Consumes: `Row`, `symbol_span` (Task 1)
- Produces:
  - `changed_lines(diff_text: str) -> set[int]`: new-file lines added or modified, plus, for a pure deletion hunk `+N,0`, the lines `N` and `N + 1`
  - `select_rows(rows: list[Row], base: str, root: Path, ledger: Path) -> tuple[list[Row], str]`: selected rows and the reason (`"all: runner or conftest changed"`, `"changed"`, `"none"`)

Selection rules, verbatim from the spec: a changed line inside the row's symbol; the row itself changed in the ledger (compare parsed rows by id against the ledger at `base`); a file holding one of its nodes changed; `scripts/red_proof_ledger.py`, anything under `scripts/red_proof/`, or any `conftest.py` under `tests/` changed selects every row. Diffs use `git diff -U0 base...HEAD`.

- [ ] **Step 1: Write the failing tests** against a tmp git repo with one commit as base:
  - `test_an_edit_inside_the_symbol_selects_the_row`
  - `test_an_edit_outside_the_symbol_selects_nothing`
  - `test_a_pure_deletion_inside_the_symbol_selects_the_row` (Review Focus 1)
  - `test_an_edited_row_and_a_new_row_are_selected`
  - `test_a_changed_test_file_selects_rows_that_name_its_nodes`
  - `test_a_changed_conftest_selects_every_row`
- [ ] **Step 2: Run, expect `ModuleNotFoundError`.**
  Run: `python -m pytest tests/test_red_proof_select.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `select.py`.**
- [ ] **Step 4: Run, expect PASS.** Red proof: drop the `+N,0` branch from `changed_lines`; the deletion test must fail in its assertion. Restore and record.
- [ ] **Step 5: Commit** `scripts/red_proof/select.py tests/test_red_proof_select.py`: `feat(red-proof): select the rows a change touches`

### Task 5: Re-run on the merge base

**Files:**
- Create: `scripts/red_proof/base.py`
- Test: `tests/test_red_proof_base.py`

**Interfaces:**
- Consumes: `run_rows`, `RowResult` (Task 3); `load_ledger` (Task 1)
- Produces: `recheck_on_base(failed: list[RowResult], rows: list[Row], base: str, root: Path) -> list[RowResult]`. For each failed row whose identical row (all fields equal) exists in the base ledger: create `git worktree add --detach <tmp> <merge-base>`, run that row there with this branch's runner code, and turn the result into `BROKEN_ON_BASE` when it also fails there. Rows absent or different at base keep their status. The temporary worktree is removed in `finally`.

- [ ] **Step 1: Write the failing tests** with a tmp repo built from the Task 3 fixture:
  - `test_a_row_failing_on_both_sides_is_broken_on_base`
  - `test_a_row_failing_only_on_the_branch_keeps_its_failure`
  - `test_a_row_new_in_the_branch_is_never_broken_on_base` (Review Focus 5)
  - `test_the_base_worktree_is_removed`: `git worktree list` after the call names only the tmp repo
- [ ] **Step 2: Run, expect `ModuleNotFoundError`.**
  Run: `python -m pytest tests/test_red_proof_base.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `base.py`.**
- [ ] **Step 4: Run, expect PASS.** Red proof: skip the "identical row at base" comparison; the new-row test must fail. Restore and record.
- [ ] **Step 5: Commit** `scripts/red_proof/base.py tests/test_red_proof_base.py`: `feat(red-proof): tell a row broken on master from one this change broke`

### Task 6: The prose ratchet

**Files:**
- Create: `scripts/red_proof/prose.py`, `scripts/red_proof_prose_baseline.json`
- Test: `tests/test_red_proof_prose.py`

**Interfaces:**
- Produces:
  - `prose_counts(root: Path) -> dict[str, int]`: per `tests/**/*.py`, POSIX path to the count of lines matching `(?i)red proof` that do not also contain `red_proofs.toml#`; files with zero omitted
  - `check_ratchet(counts: dict[str, int], baseline: dict[str, int]) -> list[str]`: one message per file above its baseline (a file absent from the baseline has 0)
  - `update_baseline(counts, baseline) -> dict[str, int]`: lowers counts only, drops zeros; never raises a value

- [ ] **Step 1: Write the failing tests:**
  - `test_a_new_file_with_prose_fails`
  - `test_a_line_naming_a_ledger_row_is_not_counted`
  - `test_update_lowers_but_never_raises`
- [ ] **Step 2: Run, expect `ModuleNotFoundError`.**
  Run: `python -m pytest tests/test_red_proof_prose.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `prose.py`, then generate the baseline** with `PYTHONPATH=. python -c "..."` calling `prose_counts` on the repo, sorted keys, two-space indent, trailing newline. Check the file holds about 558 files; any large gap from that figure is reported in the PR, not tuned away.
- [ ] **Step 4: Run, expect PASS.** Red proof: let `update_baseline` take the new count unconditionally; the never-raises test must fail. Restore and record.
- [ ] **Step 5: Commit** `scripts/red_proof/prose.py scripts/red_proof_prose_baseline.json tests/test_red_proof_prose.py`: `feat(red-proof): ratchet red proof prose in test files`

### Task 7: Command line, the ledger, and the safety core migration

**Files:**
- Create: `scripts/red_proof_ledger.py` (inserts the repo root at `sys.path[0]`, then calls `scripts.red_proof.cli.main`), `scripts/red_proof/cli.py`, `tests/red_proofs.toml`, `tests/red_proofs.draft.toml` (removed in Task 8)
- Test: `tests/test_red_proof_cli.py`, `tests/test_red_proof_ledger_valid.py`

**Interfaces:**
- Consumes: every earlier task
- Produces: `main(argv: list[str]) -> int` with subcommands
  - `check [--collect]`: load and `validate`; with `--collect`, also `pytest --collect-only -q` every node
  - `run (--all | --changed BASE | --id ID ...) [--json] [--root PATH] [--ledger PATH]`
  - `discover --id ID`: apply the row's mutation, run the whole files that hold its nodes, print the node IDs that failed with `AssertionError` and each one's JUnit `time`
  - `prose-ratchet [--update]`
  - Exit codes: 0 all killed (or broken on base); 1 any survived, inconclusive or stale; 2 ledger invalid, or the prose ratchet over its baseline (a red baseline makes its row inconclusive, so exit 1); 3 restore failure

- [ ] **Step 1: Write the failing tests:**
  - `tests/test_red_proof_cli.py`: exit codes 0, 1, 2 over the Task 3 fixture via `--root` and `--ledger`; `--json` carries `row_id`, `status`, `reason`, `seconds` per row
  - `tests/test_red_proof_ledger_valid.py::test_the_repository_ledger_is_valid`: `validate(load_ledger(ROOT / "tests/red_proofs.toml"), ROOT) == []`. This replaces the deleted anchor test.
- [ ] **Step 2: Run, expect failure on the missing module.**
  Run: `python -m pytest tests/test_red_proof_cli.py tests/test_red_proof_ledger_valid.py -q  # ALLOW_LOCAL_CHECK`
- [ ] **Step 3: Implement `cli.py` and the entry point.**
- [ ] **Step 4: Write `tests/red_proofs.draft.toml`** from the 21 entries in `scripts/safety_core_mutations.py`: same `label`, `find`, `replace` and target; add `symbol` (the function holding the anchor); `db = true` for every row whose tests come from `GENERATION_TESTS`; ids in kebab case from the labels; `tests` keeps the old node or file list and `timeout_seconds` the old value. The draft is read only by `discover`, which calls `validate(..., allow_files=True)` (add that keyword to Task 1's `validate`, default `False`). `check`, `run` and the ledger test never read the draft.
- [ ] **Step 5: Write `tests/red_proofs.toml` with the runner's own rows**: one row per red proof recorded in Tasks 1 to 6, each pointing at the production line that proof mutated; update those docstrings to name `red_proofs.toml#<id>`.
- [ ] **Step 6: Run `check` and the two tests, expect PASS.**
  Run: `python scripts/red_proof_ledger.py check` then the Step 2 command.
- [ ] **Step 7: Commit** the new files by pathspec: `feat(red-proof): the ledger, its command line, and the runner's own rows`. The old script and anchor test stay until Task 8 Step 7, so the safety core is never uncovered on any commit.

### Task 8: CI, node resolution and timeouts

**Files:**
- Modify: `.github/workflows/ci.yml` (new `red-proofs` job; `workflow_dispatch` input `red_proof_discover`; `red-proofs` in `merge-gate.needs` and in its result loop)
- Create: `.github/workflows/red-proofs-nightly.yml`
- Modify: `tests/red_proofs.toml` (nodes and timeouts from the discover run)

**Interfaces:**
- Consumes: `scripts/red_proof_ledger.py` (Task 7)

- [ ] **Step 1: Add the `red-proofs` job**, copying the `test` job's `services.db`, `RECALL_TEST_DSN`, checkout with `fetch-depth: 0`, setup-python 3.12, uv and `locked_install.sh` steps. Steps: `check --collect`; then, on `pull_request`, `run --changed "origin/$BASE_REF" --json > $RUNNER_TEMP/red-proofs.json`; on `workflow_dispatch` with `red_proof_discover` set, `discover --id` for each id in that input (comma separated) and upload the output as an artifact; then `prose-ratchet`. No `continue-on-error`. `timeout-minutes: 30`.
- [ ] **Step 2: Add `red-proofs` to `merge-gate`** in both places, in the same order as the job appears.
- [ ] **Step 3: Add `red-proofs-nightly.yml`**, the shape of `verify-recall.yml`: `schedule` and `workflow_dispatch`; job `run` (`run --all`); job `report` with `issues: write`, `if: failure() && github.event_name != 'pull_request'`, opening or commenting on the issue titled `red proof ledger nightly run failed`.
- [ ] **Step 4: Check workflow security locally.** Run: `uvx zizmor==1.30.1 --format plain .github`. Expected: no new findings against master.
- [ ] **Step 5: Commit** `.github/workflows/ci.yml .github/workflows/red-proofs-nightly.yml`: `ci: red-proofs job, required, and a nightly run of every row`
- [ ] **Step 6: With the owner's go-ahead, push and dispatch discovery** for the 21 safety-core ids: `gh workflow run ci.yml --ref claude/red-proof-ledger -f red_proof_discover=<ids>`. Read the artifact.
- [ ] **Step 7: Move each draft row into `tests/red_proofs.toml`**, resolved to the nodes the artifact lists as failing in an assertion, with `timeout_seconds = max(60, ceil(3 x the summed JUnit time of those nodes))`. A row that `discover` shows with no assertion failure was never a valid proof: fix the test or the mutation in this branch, and list it in the PR. Delete `tests/red_proofs.draft.toml`, `scripts/safety_core_mutations.py` and `tests/test_safety_core_mutation_anchors.py`, and drop `allow_files` from `validate`. Run `check`.
- [ ] **Step 8: Commit** the ledger and the three deletions by pathspec: `test(red-proof): move the safety core rows into the ledger, resolved to the nodes that kill them`, push, and read the `red-proofs` job on the pull request. Expected: every row `killed`; `merge-gate` green.

## Done means

- `red-proofs` is green on the pull request with every safety-core row and the runner's own rows `killed` (one of the 21 mutations could not become a row; the design's outcome paragraph says why), read from the job output, not from the job's colour.
- One deliberate survivor proves the gate can fail: on a scratch commit, weaken one safety-core guard so its row survives; the `red-proofs` job and `merge-gate` go red; drop the commit. Recorded in the PR.
- The nightly workflow ran once by `workflow_dispatch` and passed.
- `docs/RED_PROOF_LEDGER_DESIGN.md` status line updated to "implemented in PR <n>".
