* `recall_search` returns the caption alone for unavailable local image originals. The delivery
  record uses `media_missing` when the file is absent or inaccessible, and `media_denied` when
  it resolves outside the configured object root. Search checks file metadata before returning
  an original reference.
