# Test harness, fixtures and the per-checkout database

What every test leans on: conftest, helpers, fixtures, the red proof ledger and the per-checkout database.

## Reach it

Run `eval "$(scripts/session-db.sh up)"` for a database, then `python -m pytest tests/ -q -n 3`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_paid_api_guard.py tests/test_requires_db_coverage.py
```

The [repository gates](repo-gates.md) block checks the red proof ledger.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- With `RECALL_TEST_DSN` unset the database tests skip and say so; several hundred skips mean they never ran.
