* On Lite, the first refresh after the upgrade reads each memo folder once in full, to pick up the
  new `scope:` line. Files that did not change are not embedded again, except memos that already
  have a `scope:` line, which are indexed again. The next `recall index` of a PostgreSQL store
  indexes the same memos again.
* The next `recall generation build` rebuilds once every memo that declares `scope`, `supersedes` or
  `recall_record`. The last two are included because two earlier changes to how they are stored
  never reached memos indexed before those changes. Vectors come from the embedding cache where it
  is on and still holds the text for the same model. A contextualized embedder, which encodes a
  document's chunks together, does not use that cache, so it embeds the rebuilt memos again, with
  any memo that shares their context group.
