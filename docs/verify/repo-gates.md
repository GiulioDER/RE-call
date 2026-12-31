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

Name the supported routes and relevant failure or retry cases in the checks. Before the first PR,
review the target diff and update the scope, paths and checks to cover the candidate. Preflight
checks the diff with rename detection disabled. For each renamed file, list both the source and
destination repository paths in `paths`. Keep the observed results in `evidence` and add `head`
with the full Git SHA of the committed candidate.
Run this from its clean checkout, substituting the path to the saved brief. Use `--base` if the PR
targets another branch.

```text
python -m scripts.contract_preflight --implementer-brief <brief.json>
```

The check compares the recorded commit and paths with Git, applies RE-call's scope validation,
and requires evidence for each check. Review the evidence yourself against the invariant. The
brief checker reads the evidence text and does not run commands written there. The standard
contract preflight then runs its selected tests.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python scripts/check
python -m pytest -q tests/test_ci_preflight.py tests/test_contract_commands.py tests/test_public_tree*.py tests/test_comment_ratchet.py tests/test_unconfined_paths.py tests/test_citation_anchors.py tests/test_doc_citations.py tests/test_feature_map.py tests/test_verify_recall.py tests/test_red_proof_*.py tests/test_prior_art_*.py tests/test_release_script.py tests/test_verify_release_tag.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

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
