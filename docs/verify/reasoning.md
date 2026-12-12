# Reasoning, proposals and query construction

Opt-in multi-hop reasoning over trusted evidence, proposals, and query construction.

## Reach it

Run `recall reasoning --help`, or call `recall_reasoning_query` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli reasoning --help >/dev/null
python -m pytest -q tests/test_proof_obligations.py tests/test_reasoning_session1.py tests/test_reasoning_proposals.py::test_a_supported_supersession_cue_is_shared_by_both_deterministic_paths
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
