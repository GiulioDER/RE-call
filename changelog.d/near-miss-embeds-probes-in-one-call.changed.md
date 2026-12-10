* Near miss coverage, measured at calibration, now embeds every probe the vocabulary check lets
  through in one call where the embedder can batch queries: on the standard Voyage embedder
  (`voyage:`) that is one request per batch instead of one request per probe. Other embedders,
  `voyage-context:` included, embed each probe as before, so their vectors do not change.
  `recall.embeddings.embed_queries` is the batched counterpart of `embed_query`.
