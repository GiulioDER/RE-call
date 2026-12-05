# Indexing

Indexing turns a folder of memos into chunks and vectors in a store, then attempts calibration.

**Sub-features:**

- `index-folder`: one chunk per short memo, one row per source.
- `index-calibrate`: calibration is attempted after the write and reported on the last lines.

## Reach it

Run `recall --serving-dsn sqlite:///<absolute path>/memory.db --embedder hashing index <folder>`.
`launch` does exactly this for the seed corpus.

## Drive it

The nightly walk drives the steps below through `control_recall.py` and checks each end state (`walk.py`). This block runs the feature's own tests and exits 0 when it works:

```verify
python -m pytest -q tests/test_index_unreadable_files.py tests/test_index_glob_confinement.py tests/test_frontmatter*.py tests/test_validity_instants.py tests/test_validity_frontmatter_2_0.py
```

- **Index.** Run `launch`. The JSON has `"index_exit": 0`, and its evidence file's stdout reads
  `indexed 22 chunks from 22 files`.
- **Calibration result.** The same JSON has `"calibration": "uncertified"` with `hashing`.
- **Second view.** Run `refresh --run <run> --check`: `report.chunks` is 22 and `report.files_seen` 22.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. For a drive through `control_recall.py`, name the run id and its `evidence/` files.

## Gotchas

- A lite DSN must be absolute: on Windows `sqlite:///C:/...`, elsewhere `sqlite:////home/...`
  (four slashes). The CLI's error says which.
- Six memos are too few to calibrate at all (`CALIBRATION_MISSING`: 20 distinct chunks needed);
  that is why the seed is the 22-memo corpus, not the repository's root `corpus/`.
- A store built by `index` has no recorded refresh, so the first `refresh --check` reports
  `"current": false` with exit 1 even though nothing changed.
