# Embedders, profiles and the embedding cache

Embedders, the profile registry, learned sparse retrieval and the embedding cache.

## Reach it

Library only: indexing and search reach it through `recall.embeddings` and the profile named by `RECALL_EMBED_PROFILE`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_cache.py tests/test_embeddings_batch.py tests/test_profile_identity_gates.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A hosted embedder spends credit: its tests skip unless `RECALL_RUN_PAID_TESTS=1` and a key are both set.
