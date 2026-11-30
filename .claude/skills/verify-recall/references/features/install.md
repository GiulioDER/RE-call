# Install, setup wizard and uninstall

Take a machine from nothing to a calibrated corpus wired into a client, and take it apart again.

## Reach it

Run `recall-install` (or `recall setup`, `recall wizard`, `recall quickstart`), and `recall-uninstall` or `recall uninstall` to remove it.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli setup --help >/dev/null
python -m recall.cli uninstall --help >/dev/null
python -m pytest -q tests/test_setup_writes_only_live_answers.py tests/test_codex_install_parity.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A real install downloads a model and starts a database; the block drives only the offline half.
