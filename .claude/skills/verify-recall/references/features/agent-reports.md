# Agent stale and use reports

An agent reports stale memory or how memory helped; a person accepts or rejects it.

## Reach it

An agent calls `recall_report_stale` or `recall_report_use` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_stale_reports.py tests/test_report_use_plain_lite.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
