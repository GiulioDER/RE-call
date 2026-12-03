# Project site

The static homepage under `site/`.

## Reach it

Open `site/index.html` in a browser; the published site serves the same files.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_site_metadata.py tests/test_brand_assets.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

> ⚠️ Needs a person: how a page looks is checked in a browser.
