# Atomic rescue

Small word-window views per generation, so a fact buried in a long chunk can still pass the trust gate.

## Reach it

Library only: search calls it when a generation has atomic views built.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_atomic_rescue_view_gate.py tests/test_atomic_rescue_numeric_release.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
