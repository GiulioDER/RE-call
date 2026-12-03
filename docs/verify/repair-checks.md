# Repair check selection

After a failed repair, choose checks from a fixed menu and package their results for the retry.

## Reach it

Run `recall repair-checks --help`, or call `recall_repair_checks` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli repair-checks --help >/dev/null
python -m pytest -q tests/test_repair_checks.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
