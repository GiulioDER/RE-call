#!/usr/bin/env bash
# Mutation-test the shipped Python a change touched, against the tests that import it.
#
#   bash scripts/mutation_changed.sh [BASE]        # BASE defaults to origin/master
#   MUTATE_FILES="recall/x.py recall_mcp/y.py" bash scripts/mutation_changed.sh
#
# Why: this repository's rule is that a test is evidence only once it has been seen to fail for the
# defect it guards. Mutation testing asks that question mechanically for every line a change
# touches: mutmut rewrites the code one small defect at a time and reports each mutant no test
# noticed ("survived"). A survivor is either a missing assertion or dead behaviour.
#
# Scope, chosen so a run stays in minutes rather than hours:
#   * only files changed against BASE under the shipped packages (mutmut `only_mutate`), capped at
#     MAX_FILES, the rest listed as not run;
#   * only test files that import a changed module (`pytest_add_cli_args_test_selection`), at most
#     MAX_TESTS_PER_FILE (6) per changed module, the most coupled ones, the rest counted. A changed
#     module that no test imports is reported as such, which is itself the finding;
#   * mutants that fail mypy are discarded before any test runs (`type_check_command`);
#   * the mutmut run gets a time budget of its own, MUTATION_BUDGET_SECONDS (default 720), inside
#     the CI job's timeout. When it runs out the run is stopped, the summary reports the mutants it
#     finished and marks the rest "not checked", and the script still exits 0. A run stopped before
#     any mutant finished measured nothing, and fails as such.
#
# Database tests skip when RECALL_TEST_DSN is unset, as in CI, so a mutant reachable only through
# them is reported "no tests" rather than "survived". mutmut forks per mutant, which bypasses the
# per-xdist-worker databases in tests/conftest.py, so pointing this at a shared database is unsafe.
#
# POSIX only (mutmut needs os.fork): CI, WSL or a Linux host, never native Windows. Needs mutmut
# and mypy on PATH. Writes setup.cfg and mutants/ in the working tree and removes setup.cfg after.
# Report only: it exits 0 whatever survives. It exits 1 when it could not measure, and the summary
# then says "Not measured" and whether a selected test was red or the job itself failed.
set -euo pipefail

BASE="${1:-origin/master}"
MAX_FILES="${MAX_FILES:-20}"
MAX_TESTS_PER_FILE="${MAX_TESTS_PER_FILE:-6}"
BUDGET="${MUTATION_BUDGET_SECONDS:-720}"
# A bad cap would not fail on its own: the slices below would select no test file and the run
# would still exit 0.
if ! [[ "$MAX_TESTS_PER_FILE" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFUSED: MAX_TESTS_PER_FILE must be a positive integer, not '$MAX_TESTS_PER_FILE'" >&2
  exit 2
fi
PYTHON="${PYTHON:-python3}"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/stdout}"
PACKAGES=(recall recall_mcp recall_agent recall_hooks recall_rules)

cd "$(git rev-parse --show-toplevel)"
if [ -e setup.cfg ]; then
  echo "REFUSED: setup.cfg exists; this script generates its own mutmut configuration there" >&2
  exit 2
fi

# The run ends without a measurement: say so in the summary and as an annotation on the pull request,
# then fail, so that it cannot be read as a clean result. $1 is one line of plain text, $2 optional
# Markdown detail for the summary.
not_measured() {
  {
    echo
    echo "**Not measured.** $1"
    if [ -n "${2:-}" ]; then printf '\n%s\n' "$2"; fi
  } >>"$SUMMARY"
  echo "::error title=Mutation testing: not measured::$1"
  exit 1
}
JOB_FAILURE="This is a failure of the job, not a finding about the change."

nocode=()
if [ -n "${MUTATE_FILES:-}" ]; then
  read -r -a changed <<<"$MUTATE_FILES"
else
  # Quoted on purpose: git's pathspec `*` already crosses directories, and an unquoted glob would
  # be expanded by the shell against the working tree instead.
  pathspecs=()
  for package in "${PACKAGES[@]}"; do pathspecs+=("$package/*.py"); done
  # Through a variable, here and for the two lists below: a failure inside `< <(...)` is not seen,
  # and an empty list then reads as "nothing to mutate".
  touched_list="$(git diff --name-only --diff-filter=AM "$BASE"...HEAD -- "${pathspecs[@]}" | sort -u)" \
    || not_measured "git could not list the files changed against $BASE. $JOB_FAILURE"
  touched=()
  if [ -n "$touched_list" ]; then mapfile -t touched <<<"$touched_list"; fi
  # Mutate only files whose change ADDS executable code, most added code first, so the MAX_FILES
  # cap keeps the files a mutant can actually say something about. A file changed only by deletion
  # or by comment and docstring edits is listed, not mutated: mutmut mutates whole files, and on
  # PR 849 such files filled the cap and ran the job into its 20-minute timeout.
  changed=()
  if [ ${#touched[@]} -gt 0 ]; then
    code_changes="$("$PYTHON" scripts/mutation_code_changes.py "$BASE" "${touched[@]}")" \
      || not_measured "scripts/mutation_code_changes.py could not classify the changed files. $JOB_FAILURE"
    while IFS=$'\t' read -r kind _count path; do
      if [ "$kind" = code ]; then changed+=("$path"); else nocode+=("$path"); fi
    done <<<"$code_changes"
  fi
fi

files=()
untested=()
skipped=()
# Modules split out of recall/store.py (S7d), recall/calibration_v2.py, recall/desktop/ui.py,
# recall/desktop/main_window.py, recall/generations.py, recall/lite/store.py, recall_mcp/server.py,
# recall/doctor.py, recall/dashboard/server.py, recall/wizard/headless.py and recall/atomic_rescue.py.
# Tests reach them through the module they came from, which re-exports their names (and, for the
# stores, the generation manager and the desktop window, inherits the mixins), so that module's
# importers are their tests.
declare -A REACHED_THROUGH=(
  [recall.fact_current_replay]=recall.fact_current
  [recall.generation_queries]=recall.generation_store
  [recall.multimodal_media]=recall.multimodal
  [recall.rewrite_derived]=recall.rewrite
  [recall.supersession_references]=recall.supersession
  [recall.supersession_record_types]=recall.supersession
  [recall.wizard.stack_recipe]=recall.wizard.stack
  [recall.wizard.wiring_blocks]=recall.wizard.wiring
  [recall.wizard.wiring_ownership]=recall.wizard.wiring
  [recall_hooks.auditor_brief_anchors]=recall_hooks.auditor_brief
  [recall_hooks.auditor_brief_paths]=recall_hooks.auditor_brief
  [recall_hooks.auditor_brief_render]=recall_hooks.auditor_brief
  [recall_hooks.hosted_manifest]=recall_hooks.hosted
  [recall_mcp.memory_inspection]=recall_mcp.lifecycle
  [recall_mcp.oidc_config]=recall_mcp.oidc
  [recall.calibration_v2_artifact]=recall.calibration_v2
  [recall.calibration_v2_bounds]=recall.calibration_v2
  [recall.desktop.calibration_page]=recall.desktop.ui
  [recall.desktop.main_window]=recall.desktop.ui
  [recall.desktop.files_page]=recall.desktop.ui
  [recall.desktop.table_widgets]=recall.desktop.ui
  [recall.generation_retention]=recall.generations
  [recall.atomic_rescue_ranking]=recall.atomic_rescue
  [recall.atomic_rescue_types]=recall.atomic_rescue
  [recall.doctor_corpus]=recall.doctor
  [recall.doctor_result]=recall.doctor
  [recall.generation_build_execution]=recall.generations
  [recall.fact_ledger_local]=recall.fact_ledger
  [recall.fact_ledger_records]=recall.fact_ledger
  [recall.dsn_security]=recall.store
  [recall.store_connection]=recall.store
  [recall.store_mutation]=recall.store
  [recall.store_receipts]=recall.store
  [recall.store_scope]=recall.store
  [recall.store_sparse]=recall.store
  [recall.store_sql]=recall.store
  [recall.schema_migration_files]=recall.schema
  [recall.store_supersession]=recall.store
  [recall.lite.store_calibration]=recall.lite.store
  [recall.lite.store_chunks]=recall.lite.store
  [recall.lite.store_mutations]=recall.lite.store
  [recall.index_discovery]=recall.index
  [recall.index_fingerprint]=recall.index
  [recall.extracted_document]=recall.extraction
  [recall.frontmatter_validity]=recall.frontmatter
  [recall.setup_files]=recall.setup
  [recall.setup_choices]=recall.setup
  [recall_mcp.response_shaping]=recall_mcp.retrieval
  [recall_mcp.trusted_retrieval]=recall_mcp.retrieval
  [recall_hooks.command_parsing]=recall_hooks.general_knowledge
  [recall.provenance_ledger]=recall.provenance_controller
  [recall.reasoning_graph_model]=recall.reasoning_graph
  [recall.reasoning_planner_cache]=recall.reasoning_planner
  [recall.reasoning_planner_indexes]=recall.reasoning_planner
  [recall.reasoning_result]=recall.reasoning
  [recall.wizard.headless_services]=recall.wizard.headless
  [recall.wizard.headless_report]=recall.wizard.headless
  [recall.chunking]=recall.index
  [recall.dashboard.database_pages]=recall.dashboard.server
  [recall.dashboard.memo_pages]=recall.dashboard.server
  [recall.dashboard.response]=recall.dashboard.server
  [recall.dashboard.activity_health_pages]=recall.dashboard.server
  [recall.dashboard.config_page]=recall.dashboard.server
  [recall.dashboard.control_pages]=recall.dashboard.server
  [recall.dashboard.home_page]=recall.dashboard.server
  [recall.dashboard.review_pages]=recall.dashboard.server
  [recall_mcp.server_assistant]=recall_mcp.server
  [recall_mcp.server_calibration]=recall_mcp.server
  [recall_mcp.server_common]=recall_mcp.server
  [recall_mcp.server_facts]=recall_mcp.server
  [recall_mcp.server_ingest]=recall_mcp.server
  [recall_mcp.server_lifespan]=recall_mcp.server
  [recall_mcp.server_memory_admin]=recall_mcp.server
  [recall_mcp.server_reasoning]=recall_mcp.server
  [recall_mcp.server_search]=recall_mcp.server
)
# Files mutmut cannot test, with the reason the summary prints. Retire an entry when its cause is
# fixed upstream.
declare -A NOT_MUTATED=(
  # mutmut 3.8.1 replaces each function of a mutated file with a `(*args, **kwargs)` trampoline,
  # and PySide6 passes a signal's arguments to a slot that accepts them: `currentIndexChanged(int)`
  # then hands an index to `_database_mode_changed(self)`, which raises, so a desktop test fails
  # before any mutant runs ("failed to collect stats", PR 1654).
  [recall/desktop/main_window.py]="mutmut's trampolines change the arity of Qt slots connected to signals with arguments"
)
not_mutated=()
declare -A tests=()
declare -A dropped_tests=()
for file in "${changed[@]}"; do
  [ -f "$file" ] || continue
  if [ -n "${NOT_MUTATED[$file]:-}" ]; then
    not_mutated+=("$file")
    continue
  fi
  module="${file%.py}"; module="${module//\//.}"; module="${module%.__init__}"
  leaf="${module##*.}"
  escaped="${module//./\\.}"
  # `import recall.store` and `from recall.store import x`; NOT `import recall.store.sub`, which
  # imports a submodule rather than this file.
  pattern="^[[:space:]]*(import ${escaped}([[:space:],]|$)|from ${escaped}[[:space:]]+import"
  if [[ "$module" == *.* ]]; then
    # `from recall import store`, only for a dotted module: for a top-level package it would match
    # every `from recall import anything`.
    parent="${module%.*}"
    pattern+="|from ${parent//./\\.}[[:space:]]+import[[:space:]].*\\b${leaf}\\b"
  fi
  pattern+=")"
  mapfile -t found < <(grep -lE "$pattern" tests/*.py 2>/dev/null || true)
  if [ ${#found[@]} -eq 0 ] && [[ "$module" == *.* ]]; then
    # `from recall import (\n    store,\n)`: grep matches line by line, so the parenthesised form
    # needs each file read as one record (-z). Only when nothing else imports the module, so a file
    # is never listed twice.
    mapfile -t found < <(grep -lzE "from ${parent//./\\.}[[:space:]]+import[[:space:]]*\\([^)]*\\b${leaf}\\b" tests/*.py 2>/dev/null || true)
  fi
  rank_leaf="$leaf"
  if [ ${#found[@]} -eq 0 ] && [ -n "${REACHED_THROUGH[$module]:-}" ]; then
    # Code split out of a module that tests still reach through it (it re-exports or inherits it):
    # without this the moved code would be listed as untested and never mutated. Its tests are
    # ranked as that module's are, or the cap below keeps whichever importers sort first.
    rank_leaf="${REACHED_THROUGH[$module]##*.}"
    via="${REACHED_THROUGH[$module]//./\\.}"
    via_parent="${REACHED_THROUGH[$module]%.*}"
    # The parent form too, as for the module itself: `from recall.desktop import ui` is how the one
    # test of the probe split out of the desktop UI reaches it.
    mapfile -t found < <(grep -lE "^[[:space:]]*(import ${via}([[:space:],]|$)|from ${via}[[:space:]]+import|from ${via_parent//./\\.}[[:space:]]+import[[:space:]].*\\b${rank_leaf}\\b)" tests/*.py 2>/dev/null || true)
  fi
  # Only test files: conftest.py and helper modules hold no tests (pytest loads conftest.py
  # anyway), and under the cap below each one would push a real test file out.
  importers=()
  for t in "${found[@]}"; do
    case "${t##*/}" in test_*.py) importers+=("$t") ;; esac
  done
  if [ ${#importers[@]} -eq 0 ]; then
    untested+=("$file")
    continue
  fi
  if [ ${#files[@]} -ge "$MAX_FILES" ]; then
    skipped+=("$file")
    continue
  fi
  files+=("$file")
  # Keep the importers most coupled to this module, at most MAX_TESTS_PER_FILE. A module imported
  # almost everywhere (settings, a store) otherwise drags dozens of incidental test files into
  # every mutant: #847's run selected 32 files for two changed modules and took 25 minutes.
  # Ranked by: the test file is named after the module (`test_<leaf>.py` or `test_<leaf>_*`),
  # then the number of its lines naming the leaf as a whole word.
  mapfile -t ranked < <(
    for t in "${importers[@]}"; do
      named=0; case "${t##*/}" in "test_${rank_leaf}.py" | "test_${rank_leaf}_"*) named=1 ;; esac
      mentions=$(grep -cwF -- "$rank_leaf" "$t" 2>/dev/null || true)
      printf '%d %06d %s\n' "$named" "$mentions" "$t"
    done | sort -k1,1nr -k2,2nr -k3,3 | awk '{print $3}'
  )
  for t in "${ranked[@]:0:$MAX_TESTS_PER_FILE}"; do tests["$t"]=1; done
  for t in "${ranked[@]:$MAX_TESTS_PER_FILE}"; do dropped_tests["$t"]=1; done
done
# Single-quoted so `unset` parses the subscript once: a test file name is PR-controlled, and the
# double-quoted form expanded it a second time, running a `$(...)` in it and missing a name with `]`.
for t in "${!tests[@]}"; do unset -v 'dropped_tests[$t]'; done

{
  echo "## Mutation testing (report only)"
  echo
  echo "Base: \`$BASE\`. Changed shipped files: ${#changed[@]}."
} >>"$SUMMARY"

if [ ${#nocode[@]} -gt 0 ]; then
  {
    echo
    echo "**Changed only by deletion, comments or docstrings** (not mutated; no added code to test):"
    printf -- "- \`%s\`\n" "${nocode[@]}"
  } >>"$SUMMARY"
fi

if [ ${#not_mutated[@]} -gt 0 ]; then
  {
    echo
    echo "**Changed modules mutmut cannot test** (not mutated):"
    for file in "${not_mutated[@]}"; do printf -- "- \`%s\`: %s\n" "$file" "${NOT_MUTATED[$file]}"; done
  } >>"$SUMMARY"
fi

if [ ${#untested[@]} -gt 0 ]; then
  {
    echo
    echo "**Changed modules that no test imports** (not mutated; nothing could kill a mutant):"
    printf -- "- \`%s\`\n" "${untested[@]}"
  } >>"$SUMMARY"
fi

if [ ${#files[@]} -eq 0 ]; then
  echo >>"$SUMMARY"
  echo "Nothing to mutate." >>"$SUMMARY"
  exit 0
fi


MUTMUT_TYPE_FILTER_REPORT="$(mktemp)"
MUTMUT_RED_TESTS_REPORT="$(mktemp)"
export MUTMUT_TYPE_FILTER_REPORT MUTMUT_RED_TESTS_REPORT
trap 'rm -f setup.cfg "$MUTMUT_TYPE_FILTER_REPORT" "$MUTMUT_RED_TESTS_REPORT"' EXIT
{
  echo "[mutmut]"
  echo "source_paths="
  printf "    %s/\n" "${PACKAGES[@]}"
  echo "only_mutate="
  printf "    %s\n" "${files[@]}"
  echo "pytest_add_cli_args_test_selection="
  printf "    %s\n" "${!tests[@]}" | sort
  echo "pytest_add_cli_args="
  printf "    %s\n" -p no:randomly -p no:cacheprovider -q
  # Every other tracked top-level entry, because tests read the tree around them (docs, scripts,
  # results, the README) and run inside mutants/, where only what is listed here exists.
  # `.git` too (a directory in CI, a one-line gitdir pointer in a worktree), so tests that ask git
  # which files are tracked see a checkout instead of failing under mutmut's `-x`. Not GIT_DIR in
  # the environment: a test that runs `git init` in a temporary directory would then write into
  # the real repository.
  echo "also_copy="
  echo "    .git"
  git ls-files | cut -d/ -f1 | sort -u | while read -r entry; do
    case " ${PACKAGES[*]} " in *" $entry "*) continue ;; esac
    if [ -d "$entry" ]; then echo "    $entry/"; else echo "    $entry"; fi
  done
  echo "process_isolation=forkserver"
  # MUTATION_DEBUG=1 shows pytest's own output, which mutmut otherwise swallows.
  [ -n "${MUTATION_DEBUG:-}" ] && echo "debug=true"
  # The mutated files named explicitly. Without them mypy follows `[tool.mypy] files`, which names
  # packages mutmut did not copy into mutants/, and mutmut then crashes opening the missing path
  # (seen on mutmut 3.8.0 with `recall_consistency`).
  # Through scripts/mutmut_type_filter.py, which drops the errors mutmut's own rewriting causes and
  # those no mutant owns: mutmut 3.8.0 raises on the second kind and loses the run (#854, where a
  # mutated Protocol stub broke every `project_current_state(self, ...)` in recall/store.py). By
  # absolute path, because mutmut runs it from inside mutants/.
  echo "type_check_command="
  printf "    %s\n" "$PYTHON" "$PWD/scripts/mutmut_type_filter.py" \
    mypy --output json --disable-error-code unused-ignore "${files[@]}"
} >setup.cfg

# Mutate only the functions a change added code to, named the way mutmut names their mutants. A
# whole-file run of one large module is thousands of mutants for a three-line change, and on PR 849
# eleven such files ran the job into its 20-minute timeout. MUTATE_FILES (a manual run) keeps the
# whole-file behaviour.
patterns=()
if [ -z "${MUTATE_FILES:-}" ]; then
  pattern_list="$("$PYTHON" scripts/mutation_code_changes.py --patterns "$BASE" "${files[@]}")" \
    || not_measured "scripts/mutation_code_changes.py could not name the changed functions. $JOB_FAILURE"
  if [ -n "$pattern_list" ]; then mapfile -t patterns <<<"$pattern_list"; fi
  if [ ${#patterns[@]} -eq 0 ]; then
    {
      echo
      echo "None of the added code is inside a function or method (it is module-level or in a class body), and mutmut mutates only functions and methods. Nothing to mutate."
    } >>"$SUMMARY"
    exit 0
  fi
fi

echo "mutating ${#patterns[@]} function(s) in ${#files[@]} file(s) against ${#tests[@]} test file(s), budget ${BUDGET}s"
run_log="$(mktemp)"
# A budget inside the job's timeout. When the runner kills a job at its timeout it shows "cancelled"
# and reports nothing; a run stopped here reports every mutant it finished. SIGINT because that is
# the signal mutmut handles, but only once it prints "Running mutation testing": from there it stops
# its workers and keeps the results already saved (mutmut 3.8.0, the `except KeyboardInterrupt` in
# `_run`). Before that, while it generates mutants, filters them with the type checker or runs the
# stats and clean tests, SIGINT goes unhandled and nothing is saved, so a run stopped then tested no
# mutant and is reported as such. timeout(1) answers 124 when the budget ran out, and 137 if the run
# then ignored SIGINT for --kill-after and was killed (CI run 40530796478, in the type-check filter).
# Into a file, then printed, rather than through `| tee`: a process that outlives mutmut keeps a
# pipe open and tee waits for it, so the budget would stop mutmut and still hold the step until the
# job's timeout (reproduced on 2026-10-02 with a backgrounded child, 5 s past a 1 s budget).
# Through scripts/mutation_run_mutmut.py, which keeps the results file whole when the budget's SIGINT
# lands inside a write, and records a selected test that fails with no mutant in place.
set +e
timeout --signal=INT --kill-after=60 "$BUDGET" "$PYTHON" -P scripts/mutation_run_mutmut.py run --max-children "$(nproc)" "${patterns[@]}" >"$run_log" 2>&1
status=$?
set -e
cat "$run_log"
budget_reached=0
rerun="Raise the budget or run \`MUTATE_FILES=\"...\" bash scripts/mutation_changed.sh\` on a Linux host."
if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
  if ! grep -q "Running mutation testing" "$run_log"; then
    not_measured "Time budget reached before mutation testing began (MUTATION_BUDGET_SECONDS=$BUDGET): mutmut was still preparing (generating mutants, filtering them with the type checker, or running the stats and clean tests), so no mutant was tested and there are no results." "$rerun"
  fi
  budget_reached=1
elif [ "$status" -ne 0 ]; then
  if grep -q "nothing matches" "$run_log"; then
    {
      echo
      echo "The changed functions produced no mutants (mutmut skips some functions, for example ones it cannot rewrite). Nothing to report."
    } >>"$SUMMARY"
    exit 0
  fi
  if grep -q "could not find any test case for any mutant" "$run_log"; then
    {
      echo
      echo "Mutated: $(printf '`%s` ' "${files[@]}")"
      echo
      echo "**No selected test reached any mutant**, so none was tested (often: covered only by database tests, which skip here, or by tests that need a package this job does not install). Look for the coverage in the \`test\` job and the red proof ledger."
    } >>"$SUMMARY"
    exit 0
  fi
  red_tests="$("$PYTHON" scripts/mutation_run_mutmut.py --summary "$MUTMUT_RED_TESTS_REPORT")"
  if [ -n "$red_tests" ] && grep -qE "failed to collect stats\. runner returned|Failed to run clean test" "$run_log"; then
    echo "$red_tests"
    not_measured "A selected test fails with no mutant in place, and mutmut needs the selected tests green, so no mutant was tested. The cause is that test, not a defect of this job; the summary names it." "$red_tests

Look for the same test in the \`test\` job. If it passes there, it does not survive mutmut's rewriting of the changed modules (a test that reads a module's source, for example)."
  fi
  not_measured "mutmut exited $status and no selected test was recorded as failing; its output is in the job log. $JOB_FAILURE"
fi

# Read once, and checked: an unreadable results file must not become an empty count.
all_results="$(mutmut results --all true)" \
  || not_measured "mutmut ran but its results could not be read; the error is in the job log. $JOB_FAILURE"

# Results restricted to the targeted functions, so mutants that were never run do not show up as
# "not checked" in the counts.
targeted() {
  "$PYTHON" -c 'import fnmatch, sys
patterns = sys.argv[1:]
for line in sys.stdin:
    name = line.split(":", 1)[0].strip()
    if not patterns or any(fnmatch.fnmatchcase(name, p) for p in patterns):
        sys.stdout.write(line)' "${patterns[@]}"
}
results="$(targeted <<<"$all_results")"
with_status() { awk -F': ' -v status="$1" '$2 == status {gsub(/^ +/, "", $1); print $1}' <<<"$results"; }
mapfile -t survivors < <(with_status survived)
mapfile -t notests < <(with_status "no tests")
counts="$(awk -F': ' 'NF > 1 {n[$2]++} END {for (k in n) printf "%s %d, ", k, n[k]}' <<<"$results")"
finished="$(awk -F': ' 'NF > 1 && $2 != "not checked" && $2 != "no tests" && $2 != "check was interrupted by user" {n++} END {print n + 0}' <<<"$results")"
if [ "$budget_reached" -eq 1 ] && [ "$finished" -eq 0 ]; then
  not_measured "Time budget reached before any mutant finished (MUTATION_BUDGET_SECONDS=$BUDGET), so there are no results." "$rerun"
fi

{
  echo
  echo "Mutated: $(printf '`%s` ' "${files[@]}")"
  if [ ${#patterns[@]} -gt 0 ]; then
    echo
    echo "Only the ${#patterns[@]} function(s) the change added code to: $(printf '`%s` ' "${patterns[@]}")"
  fi
  echo
  echo "Against ${#tests[@]} test file(s). Outcome: ${counts%, }."
  if [ "$budget_reached" -eq 1 ]; then
    echo
    echo "**Time budget reached** (MUTATION_BUDGET_SECONDS=$BUDGET): the run was stopped, so these counts are partial and the mutants shown as \`not checked\` did not run. $rerun"
  fi
  type_filter="$("$PYTHON" scripts/mutmut_type_filter.py --summary "$MUTMUT_TYPE_FILTER_REPORT")"
  if [ -n "$type_filter" ]; then
    echo
    echo "$type_filter"
  fi
  if [ ${#skipped[@]} -gt 0 ]; then
    echo
    echo "Not run (over MAX_FILES=$MAX_FILES): $(printf '`%s` ' "${skipped[@]}")"
  fi
  if [ ${#dropped_tests[@]} -gt 0 ]; then
    echo
    echo "${#dropped_tests[@]} importing test file(s) not run (over MAX_TESTS_PER_FILE=$MAX_TESTS_PER_FILE per module); a survivor, or a mutant reached by no selected test, may be covered by one of them."
  fi
  if [ ${#notests[@]} -gt 0 ]; then
    echo
    echo "${#notests[@]} mutant(s) reached by no selected test (often: covered only by database tests, which skip here, or only by an importing test file over the per-module cap)."
  fi
  echo
  if [ ${#survivors[@]} -eq 0 ]; then
    if [ "$budget_reached" -eq 1 ]; then
      echo "No survivors among the $finished mutant(s) that finished."
    else
      echo "No survivors."
    fi
  else
    echo "### ${#survivors[@]} survivor(s)"
    echo
    echo "Each is a change to the code that every selected test still passed. Shown up to 25."
    for name in "${survivors[@]:0:25}"; do
      echo
      echo "<details><summary><code>$name</code></summary>"
      echo
      echo '```diff'
      # Drain the producer after line 40: head closes early, so a large diff makes Python
      # fail with a broken pipe and pipefail aborts this report-only job.
      mutmut show "$name" 2>/dev/null | sed -n '1,40p'
      echo '```'
      echo "</details>"
    done
  fi
} >>"$SUMMARY"
