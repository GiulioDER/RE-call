# Production operations

Backup and restore drills, secret rotation, health controllers and readiness.

## Reach it

Run `recall backup --help` and `recall secret --help`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli backup --help >/dev/null
python -m recall.cli secret --help >/dev/null
python -m pytest -q tests/test_rotation_task_health.py tests/test_ops_health.py tests/test_db_retry.py tests/test_cca_restore_requests.py tests/test_restore_validation_steps.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

> ⚠️ Live data: a restore drill against a real cluster is run by an operator, never by the walk.
