# Doctor

`recall doctor` says which part of an install is wrong, and writes nothing. On PostgreSQL it
checks the resolved route. The immutable generation route reports the active generation and its
calibration even if the legacy table contains other data. Enterprise mode inspects the selected
physical table and points to the enterprise commands for route and calibration checks. Catalog,
migration, and generation calibration reads share the diagnostic session's statement timeout.
For lite refresh diagnostics, doctor walks the watched folders only when checking whether a recorded
failure has been superseded.

**Sub-features:**

- `doctor-json`: one entry per check with `name`, `status` (`ok`, `warn`, `fail`, `skip`), `detail`.

## Reach it

Run `recall --serving-dsn <dsn> doctor --json --project-root <project>`.

## Drive it

The nightly walk drives the steps below through `control_recall.py` and checks each end state (`walk.py`). This block runs the feature's own tests and exits 0 when it works:

```verify
python -m recall.cli doctor --help >/dev/null
python -m pytest -q tests/test_doctor*.py tests/test_capabilities*.py
```

- **Health.** Run `doctor --run <run>`. `healthy` is true, `checks.database` and `checks.corpus` are
  `ok`, `checks.docker` is `skip` (a lite store needs none).
- **Which code ran.** The evidence file's `recall package` detail names this checkout's `recall`
  directory; `control_recall doctor` fails if it names anything else.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. For a drive through `control_recall.py`, name the run id and its `evidence/` files.

## Gotchas

- `calibration` always warns (hashing never certifies). `claude code` warns where a Claude Code
  configuration exists and is skipped where none does, such as CI; the run is registered with no
  client on purpose.
- Doctor checks the embedder it is given, else the default `fastembed`, which CI does not install;
  `control_recall doctor` passes the run's own (observed on CI 2026-11-25: `embedder: fail` before).
- `--project-root` is the run's scratch folder, so doctor never reads the checkout's own client
  configuration as if it were the run's.
