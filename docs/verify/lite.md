# Lite refresh

`recall lite refresh` keeps a one-file store current with its memo folder: new and changed memos
are indexed, removed ones pruned, and calibration is re-verified or marked due for a refit.

**Sub-features:**

- `refresh-check`: reports what a refresh would find; changes nothing.
- `refresh-apply`: indexes what changed and records the run.

## Reach it

Run `recall lite refresh --store <store> --memory <folder> [--check] [--json]`.

## Drive it

The nightly walk drives the steps below through `control_recall.py` and checks each end state (`walk.py`). This block runs the feature's own tests and exits 0 when it works:

```verify
python -m pytest -q tests/test_lite_cli.py tests/test_lite_rank_positions.py
```

- **Baseline.** On a fresh run, `refresh --run <run>` then `refresh --run <run> --check`:
  `report.current` is `true`.
- **Add a memo.** Run `write-memo --run <run> zephyr_rollout.md "# Zephyr rollout ... the zephyr
  flag ..."`. Then `refresh --check` reports `current` `false` and `files_seen` 23.
- **Apply.** Run `refresh --run <run>`: `report.indexed_files` 1, `chunks_written` 1,
  `chunks_total` 23.
- **Second view.** Run `search --run <run> --development "zephyr rollout waves"`: the first row's
  `source` is `zephyr_rollout.md`.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. For a drive through `control_recall.py`, name the run id and its `evidence/` files.

The [raw Obsidian vault capture](../results/lite-startup-refresh-obsidian/mcp-raw.json)
records a separate strict stdio regression check from December 20, 2026. A synthetic
replacement memo declared `supersedes` and the retired memo had the newer file timestamp.
Both MCP tools refused while the startup worker waited for the writer lane. After the lane
was released, automatic refresh completed, current evidence cited the replacement, and the
retired memo appeared as a historical candidate. The same server handled both phases.

## Gotchas

- `--check` exits 1 for "not current" with a full JSON report; that exit is the answer, not a
  failure. `control_recall` decides on the report.
- After a refresh that changes the corpus, calibration moves from `uncertified` to `stale`, and
  strict search's code changes with it.
