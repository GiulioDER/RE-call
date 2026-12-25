* Existing declarations retain their status and scope. Lite applies the schema update when the store
  opens. On PostgreSQL, apply migration 0048 with `recall schema apply`, then rerun
  `recall schema grants` for the serving role, before starting the updated service.
  New declarations that arrive through `recall_ingest` or `recall_index` wait for approval. If you
  index your own notes with `recall_index`, or sync them through `recall_ingest`, run
  `recall supersession list` after the first run and `recall supersession approve --all` if they are yours.
  Start with `recall index` to index your own folders without creating holds. It keeps an existing
  hold while the note keeps its path and its declaration and is not forgotten or withdrawn, and creates
  holds under `uploads/<tenant>/`.
  Historical replay applies a newly approved declaration from its approval time. Existing
  declarations without a recorded approval time keep their index-based dates.
