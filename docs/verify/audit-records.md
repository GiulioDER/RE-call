# Audit records

Bug and fix records keyed to the code they describe.

## Reach it

Run `recall records --help`, or call `recall_records` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli records --help >/dev/null
python -m pytest -q tests/test_records_cli.py tests/test_anchors.py tests/test_records_lookup_steps.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
