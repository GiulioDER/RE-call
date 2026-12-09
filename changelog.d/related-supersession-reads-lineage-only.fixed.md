* `recall_related` with `relation="supersession"` no longer reads the text of every chunk in the
  tenant to find a document's lineage. It matches the lineage on rows read without text and fetches
  only the matching chunks, as `caused_by` already did. The items it returns are unchanged.
