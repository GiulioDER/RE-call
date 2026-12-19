# Generations, promotion and routing

Immutable index generations: build, promote, roll back, and the routing control plane.

## Reach it

Run `recall generation --help`, or `recall-enterprise` for the operator commands.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli generation --help >/dev/null
python -m pytest -q tests/test_runtime_route.py tests/test_generation_provenance.py tests/test_promotion_manifest.py tests/test_generation_state_changes.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Most generation tests need PostgreSQL and skip without `RECALL_TEST_DSN`.
