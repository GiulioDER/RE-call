# Shared foundation

What everything imports: errors, limits, the version, safe file replacement and path containment.

## Reach it

Library only: `import recall` reaches it.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -c "import recall; print(recall.__version__)"
python -m pytest -q tests/test_smoke.py tests/test_confinement.py tests/test_error_hierarchy.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
