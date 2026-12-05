* `recall generation build` now builds the JPEG, PNG and WebP objects of the `re-call-multimodal`
  tenant's manifest as image memories, so that tenant can have a generation to validate, certify
  and promote for federated image search. Each image is admitted as `recall image add`
  admits one, its original is kept once under its digest in the object root, and its row is
  embedded from the image alone. A source forgotten before the build is skipped before it is read.
  The build refuses images that require source redaction or belong to another tenant. It requires
  `RECALL_MULTIMODAL_ENABLED=1`, a local object root, and an embedder that supports images.
  `recall manifest inventory` lists images only under an explicit glob such as
  `--glob '**/*.png'`, since its default scan skips them. `recall image add` on the generation
  route now names this path in its refusal.
