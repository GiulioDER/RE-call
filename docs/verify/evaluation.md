# Evaluation harness and consistency audit

Reproducible retrieval evaluation and the corpus consistency report.

## Reach it

Run the harness modules under `recall/eval/`; see `docs/BENCHMARKS.md`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_eval_metrics_properties.py tests/test_eval_calibrate.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
