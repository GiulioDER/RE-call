* `recall_search` no longer hands out the reference to an image original that has been deleted
  from the `file://` object root. The hit goes out as its caption, and the delivery record
  names it `media_missing`. The search checks only that the file exists and never reads it.
