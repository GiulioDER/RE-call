# Claim extraction and rewrite

Model-backed extraction of structured claims, and writing a reviewed promotion back to its file.

## Reach it

Run `recall extract --help` and `recall rewrite --help`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli extract --help >/dev/null
python -m recall.cli rewrite --help >/dev/null
python -m pytest -q tests/test_truth_extraction_fenced_json.py tests/test_rewrite_routing_contract.py tests/test_reasoning_proposals.py::test_a_supported_supersession_cue_is_shared_by_both_deterministic_paths
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Extraction calls a model; its tests replace the transport, and a live run spends credit.
