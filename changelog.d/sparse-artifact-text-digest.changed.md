* `scripts/encode_sparse.py` records the SHA-256 of each encoded text as `text_sha256` in its
  artifact. An artifact without it, which is every one saved by an earlier version, is refused by
  `scripts/load_sparse.py` and by `--resume`: encode the passages again. A load also exits with
  status 1 when a chunk's text has changed since it was encoded.
* `PgVectorStore.upsert_sparse` takes `(text_sha256, weights)` for each chunk id instead of the
  weights alone. `recall.types.source_content_digest` computes the digest of the encoded text.
