# Project documents, licences and governance

The README, the agent contract, the changelog, the licences and the documentation index.

## Reach it

A reader opens `README.md`; an agent reads `AGENTS.md` first.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_check_docs.py
```

The [repository gates](repo-gates.md) block checks the live documents.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A record (a dated design, plan or study) needs `This is a record` in its first ten lines, or the doc check fails.
