# Repository gates and release

The checks CI runs on the repository itself.

## Reach it

`python scripts/check` runs the gates that `AGENTS.md` marks `scripts/check`, and names in a note each
one whose tool or git history is missing. `AGENTS.md` lists the gates and their CI jobs.

Run `python scripts/contract_preflight.py` before pushing to check the fast contracts affected by
the diff. It compares with the merge base of `origin/master` by default, includes local edits and
untracked files, and accepts `--base` for another target branch. `--plan` lists the selected pytest
targets without importing or running them. Run the tests with the development and analysis extras.
The selected contracts run without a database and any skipped contract is reported as a failure.

GitHub Actions runs the targeted preflight alongside the complete suite and mypy. A new revision
of a PR supersedes that PR's older CI run. Manual runs and pushes to master get separate groups.
The merge gate also fails when a job of `ci.yml` is neither in its `needs` nor in `ADVISORY_JOBS` of
`scripts/contract_merge_gate.py`, so a new job must be placed in one of them.

Open the merge gate's Actions summary to see which required jobs failed and links to the first
failed steps when GitHub supplies those details.

### Implementer brief

Before coding, save a small JSON brief outside the checkout. Write the invariant as observable
behavior. State where it applies using the [memo scope form](../API.md#memo-scope).
When a check comes from a RE-call memory, keep its evidence source and any stated `rule_scope`
in the task record. Check it against the current change before applying it.

```json
{
  "scope": "Applies to cancellation of a staged upload before the first durable write.",
  "invariant": "A refused upload leaves no staged file or held retry key.",
  "paths": ["recall_mcp/server_ingest.py", "tests/test_index_busy_tools.py"],
  "checks": [
    {"check": "Call the registered tool on each affected store and retry after refusal.", "evidence": ""}
  ]
}
```

#### Questions by kind of change

Find the rows that describe your change and answer their question with a check in the brief. Leave
out the other rows; a change that matches no row answers none.

| Your change | Question to answer with a check |
|---|---|
| Adds or changes a refusal, an unknown state, or an output that a refusal should empty | Does a refused or unknown result stay refused on every route and in every consumer? Check it beside a case that must pass. |
| Writes durable state, takes a lock, stages data or reserves a retry key | After a refusal or an interruption, who releases the lock, the staged data and the retry key, and does a retry work? Check the reply and the stored state. |
| Changes a value that is stored or passed on: its schema, encoding, parser or identifier | Does the value keep its identity and shape from producer through storage to a real consumer? Include a malformed value and an old stored record. |
| Adds, changes or moves a rule that also exists elsewhere, or adds work under a lock or for each row, request or backend | Which one place owns the rule, and what does the new work cost on the production route? |

#### Check the brief

Name the supported routes and relevant failure or retry cases in the checks. Before the first PR,
review the target diff and update the scope, paths and checks to cover the candidate. Preflight
checks the diff with rename detection disabled. For each renamed file, list both the source and
destination repository paths in `paths`; `git diff --no-renames --name-only origin/master...HEAD`
prints both. Keep the observed results in `evidence` and add `head`
with the full Git SHA of the committed candidate.
Run this from its clean checkout, substituting the path to the saved brief. Use `--base` if the PR
targets another branch.

```text
python -m scripts.contract_preflight --implementer-brief <brief.json>
```

The check compares the recorded commit and paths with Git, applies RE-call's scope validation,
and requires evidence for each check. A refusal names the paths to add or remove, at most ten of
each, or shows the expected commit beside the one given. The scope, the invariant, and each check and
its evidence are refused when they hold only punctuation, a single letter, or one of the phrases
`TODO`, `TBD`, `N/A` and `not run`. Any other text passes, true or not. Review the evidence yourself against the invariant. The
brief checker reads the evidence text and does not run commands written there. The standard
contract preflight then runs its selected tests.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python scripts/check
python tools/architecture_map.py --compare HEAD HEAD
python -m pytest -q tests/test_ci_preflight.py tests/test_contract_commands.py tests/test_public_tree*.py tests/test_comment_ratchet.py tests/test_unconfined_paths.py tests/test_citation_anchors.py tests/test_doc_citations.py tests/test_feature_map.py tests/test_verify_recall.py tests/test_red_proof_*.py tests/test_prior_art_*.py tests/test_release_script.py tests/test_verify_release_tag.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

Install Grimp with `python -m pip install -e ".[analysis]"` before comparing local commits.
Run `python tools/architecture_map.py --compare BASE HEAD` on local commits to see the
runtime import changes relative to the merge base. With `--direct` the base is the first
ref itself. The command writes UTF-8 Markdown to stdout. Exit zero means the report completed,
including when it finds a violation. Run `--check` to enforce the policy on the current
checkout. Comparison uses the maintained package roots present in each revision. Each revision
must contain the policy, the feature map, and at least one maintained Python package. An
unavailable revision or missing architecture input produces a diagnostic without a report.
The error identifies the unavailable base or head ref. A shallow clone may hide the common
ancestor, so deepen the local history if you need the merge base. Use `--direct` to compare
two available revisions when the merge base is unavailable.
Comparison disables Git transports and reads local objects in both complete and partial clones.
Obtain any missing Git objects separately before comparing again.
Portable snapshots require distinct source names under case folding and canonical Unicode
normalization. A collision stops the comparison and identifies the revision and both paths.
If a runtime lazy facade import refers to a maintained module missing from the scanned
revision graph, the comparison reports the revision, target and location of the import.
If the graph omits tracked Python sources under a maintained package root, the comparison
stops and identifies the revision and the missing source paths.

Run the lazy facade regression with:

```bash
python -m pytest -q tests/test_architecture_layers.py::test_lazy_calibration_status_import_is_rejected
```

The test checks that a layer zero module importing `CalibrationStatus` through `recall`
is refused as an import of `recall.calibration_v2` at layer three.

The [before and after CLI results](../results/lazy-facade-layer-check/cli-comparison.json)
were captured on December 20, 2026 UTC. The capture ran `python tools/architecture_map.py`
against a temporary package using the checkout's facade and layer policy. It records
the exit status and diagnostic for each import spelling and control.

Run the numbered layer regression with:

```bash
python -m pytest -q tests/test_architecture_layers.py::test_a_new_upward_import_is_rejected
```

The test checks upward imports from the facade, upward imports from an assigned Lite module,
and upward imports into an assigned Lite module. It also checks the reverse directions pass.
The architecture suite requires every Lite module to have an explicit layer.

Run the runtime import cycle regression with:

```bash
python -m pytest -q tests/test_architecture_layers.py::test_ci_refuses_function_local_import_cycles
```

The regression accepts a type-only back edge, then verifies that the CI entry point rejects the
same dependency inside a function.

The required `typecheck` job runs mypy and reports advisory Pyright diagnostics for
`recall_mcp/indexing.py` and `recall/application/memo_edit.py`. To reproduce the advisory step,
activate the Python 3.12 environment with the locked development dependencies and run the pinned
command from the [CI workflow](../../.github/workflows/ci.yml) at the checkout root with npm
available. The Pyright step's log shows its diagnostics and the Actions step duration includes
package setup and analysis.

## Gotchas

- `python scripts/check_public_tree.py` needs the private deny list (`RECALL_PUBLIC_TREE_DENYLIST`), so it is not in the block.
