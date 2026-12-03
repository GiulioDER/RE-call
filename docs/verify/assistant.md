# Assistant memory surface

One fact per memo, remembered and forgotten by memo id, on a lite store.

## Reach it

An assistant calls `recall_remember` and `recall_forget_memo` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_assistant_surface.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
