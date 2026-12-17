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
* A rollback, or two versions working on one store, costs extra indexing. On a generation store,
  once this version has built a generation, a build by an earlier version cannot reuse that
  generation's chunks. It derives every source again, except one it can still reuse from an older
  generation, and embeds again any text that is not in the embedding cache.
* Do not run this version and an earlier one against one store on Lite or with `recall index`. After
  one has indexed a memo that has a `scope:` line, the other indexes it again, and the earlier
  version stores it without its scope. With `recall index` this happens every time they alternate.
  On Lite it happens after the earlier version refreshes a folder that changed, and the next refresh
  by this version also reads the whole folder again.
