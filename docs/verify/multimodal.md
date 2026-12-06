# Multimodal memory

Images in memory: bounded provenance and the isolated Voyage multimodal tenant.

## Reach it

`recall image add` writes image memories to legacy PostgreSQL when `RECALL_MULTIMODAL_ENABLED=1`.
`recall generation build` builds the image objects of the `re-call-multimodal` tenant's manifest
into a generation, which `recall_search` can federate into once it is certified. The fixture
tests below check ingestion, the generation build and serving with a test database, a
simulated certified route and a substitute embedding provider.

## Drive it

Run from the checkout root. The recipe exercises image admission, local object publication,
and an enabled CLI ingest with a fake Voyage provider. Run with the checkout's disposable
PostgreSQL database to check that retained image rows stay out of the directory prune inventory.

```verify
python -m pytest -q tests/test_multimodal_image_measurements.py tests/test_multimodal_request_bound.py tests/test_image_memory.py tests/test_image_tenant_routing.py tests/test_image_delivery.py tests/test_image_query.py tests/test_image_generation.py tests/test_temporal_scope.py tests/test_delivery_record.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Automatic federation omits the image tenant for a text question that asks when something
  happened. A direct search returns `decision_state: out_of_scope` with no hits, and
  `recall search` exits 6.
  A search that sends an image is not set aside.
- A search hit whose `file://` original was deleted from the object root goes out as its caption,
  and the delivery record names it `media_missing`. The row itself stays until the source is
  forgotten or rebuilt.
