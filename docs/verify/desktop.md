# Windows desktop app

The Windows desktop client: install front end, drag and drop ingest, runtime profiles and updates.

## Reach it

Run `recall-desktop` on a machine with the `desktop` extra (PySide6).

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_desktop*.py tests/test_github.py tests/test_installer_workflow.py tests/test_fastembed_cache_default.py tests/test_pr369_360_regressions.py tests/test_pr439_gateway_regressions.py tests/test_pr449_440_selftest.py tests/test_pr449_440_release_context.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Without PySide6 the Qt tests skip, so a green block on a machine without the extra proves the headless half.
> ⚠️ Needs a person: clicking through the installer window, and the signed Windows build, are checked by hand.
