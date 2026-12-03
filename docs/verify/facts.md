# Fact ledger and provenance controller

The fact ledger: provenance, what is in force now, stated and declared keys.

## Reach it

Run `recall provenance --help`, or call `recall_current_facts` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli provenance --help >/dev/null
python -m pytest -q tests/test_provenance_regressions.py tests/test_declared_keys_cca_regressions.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
