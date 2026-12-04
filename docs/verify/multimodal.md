# Multimodal memory

Images in memory: bounded provenance and the isolated Voyage multimodal tenant.

## Reach it

`recall image add` writes image memories (needs `RECALL_MULTIMODAL_ENABLED=1` and PostgreSQL); `recall_search` reaches the tenant when it holds images, serves each image hit with the reference to its original, and accepts an `image` to search with.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_multimodal_image_measurements.py tests/test_multimodal_request_bound.py tests/test_image_memory.py tests/test_image_tenant_routing.py tests/test_image_delivery.py tests/test_image_query.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
