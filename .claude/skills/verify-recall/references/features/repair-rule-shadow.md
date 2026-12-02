# Repair rule shadow selection

Observe governing rules in the trusted candidate pool before evidence packing.

## Reach it

Set `RECALL_REPAIR_RULES=shadow` and `RECALL_REPAIR_RULES_TENANT` for one tenant.
Send a repair query through `recall_search` on that tenant.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_repair_rules.py
```

## Evidence

The serving fixture checks that a trusted rule below the returned hit cutoff appears
in shadow telemetry and that the returned hits and evidence match the flag-off response.

## Gotchas

- The default hashing store exercises refusal and does not provide certified candidates.
- A selected event records a source span digest and offsets. The solver receives the existing evidence.
