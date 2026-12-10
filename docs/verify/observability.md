# Observability and the decision ledger

Logging, metrics, timing, and the append-only ledger of what the trust layer decided.

## Reach it

Library only: every search and index call logs and times through `recall.observability` and `recall.timing`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_observability*.py tests/test_decision*.py tests/test_timing.py tests/test_mcp_stats_metrics_scope.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The decision ledger's tests need PostgreSQL for the stored half and skip without it.
