# Benchmark runners, live probes and the claim gate

Benchmark runners, judges, live probes, and the gate that ties every published number to an artifact.

## Reach it

Run a runner under `benchmarks/`; see `docs/BENCHMARKS.md`. Published numbers are checked by the claim gate.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_published_numbers_have_artifacts.py tests/test_bench_judge_score_validation.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

> ⚠️ Spends credit: a real benchmark run calls hosted models and is never part of the walk.
