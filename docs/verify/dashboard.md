# Review dashboard

A local page to review proposals and reports and browse the corpus.

## Reach it

Run `recall dashboard`, then open the address it prints.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli dashboard --help >/dev/null
python -m pytest -q tests/test_dashboard_outcome_counts.py tests/test_dashboard_refusal_outcomes.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- If either memo changes while a claim is open, reload the page and review both versions before accepting or rejecting.
- The page itself needs a person and a browser; the block drives the server's responses only.
