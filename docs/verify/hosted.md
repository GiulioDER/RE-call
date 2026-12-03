# Hosted memory API (AML)

The hosted memory service behind the Add, Search and delete contract.

## Reach it

A client calls the hosted service's HTTP API; see `docs/RECALL_HOSTED_INTEGRATION.md`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_aml_hosted_preflight.py tests/test_aml_delete_configuration.py tests/test_aml_promotion_gate.py tests/test_aml_textual_compact.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
