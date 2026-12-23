* Declarations already in the index stay in effect, and nothing needs migrating. New ones that
  arrive through `recall_ingest` or `recall_index` wait for approval. If you index your own notes with
  `recall_index`, or sync them through `recall_ingest`, run `recall supersession list` after the first
  run and `recall supersession approve --all` if they are yours. `recall index` holds nothing in your
  own folders; it does hold what lies under `uploads/<tenant>/`.
