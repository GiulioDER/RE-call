* `touch_files` now advances the tenant's supersession revision in the same transaction whenever it
  rewrites a row's dates. Other processes validate their cached supersession graph on the
  newest `indexed_at`, the row count and that revision; a touch that clamped one row's future first
  write while another row's future `indexed_at` stayed the maximum changed none of them, so those
  processes kept serving the unrepaired date. The touch and the upsert now share one revision
  statement.
