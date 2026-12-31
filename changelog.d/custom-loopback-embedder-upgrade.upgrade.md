* If you configure `OpenAICompatEmbedder` with a loopback URL, check which embedding model and
  revision the old proxy route served. You can keep the existing generation if both routes serve
  the same model and revision with the same encoding settings. If they differ, or you cannot verify
  that they match, build a new generation and re-embed the whole corpus before serving queries
  with the direct client. Different backends can advertise the same model name and return vectors
  of the same width even when those vectors are incompatible.
  Before building, set `RECALL_EMBED_CACHE` to a new, unused cache file or set
  `RECALL_EMBED_CACHE=0` to disable the cache. Use the same setting in the server and any indexing
  processes for the new generation so they cannot pick up vectors cached from the old route.
  [Calibrate the new generation](docs/GENERATIONS.md) before promotion if your deployment
  requires calibration.
