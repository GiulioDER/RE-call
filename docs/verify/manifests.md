# Corpus manifests

Canonical corpus manifests and allowlisted S3 object retrieval.

## Reach it

Run `recall manifest --help`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli manifest --help >/dev/null
python -m pytest -q tests/test_manifest_cli.py tests/test_reader_for_manifest.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
