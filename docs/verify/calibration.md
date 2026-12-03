# Calibration and drift

Fit, publish and carry forward the abstention threshold, and watch drift.

## Reach it

Run `recall calibration --help`, or call `recall_calibration_status` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli calibration --help >/dev/null
python -m pytest -q tests/test_calibration.py tests/test_calibration_path_reporting.py tests/test_near_miss_properties.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The `hashing` embedder never certifies, so a lite run proves refusal codes, not a certified answer.
