* On a generation store, erasing a memo by its full path now takes the facts of that memo and of no other,
  as on the other stores. When several memos shared a file name, the facts of the erased one could stay listed, or the
  facts of another could be erased with them.
* `recall generation gc` now records the chunk ids and file names each memo loses, never its text, so that a later
  erasure can still tell whose facts are whose. Facts from generations that 0.19.2 or older collected have no such
  record and are still decided by the file name they cite. Before it deletes anything, gc waits up to 300 seconds for
  an erasure of the tenant to end; if the erasure lasts longer, gc collects nothing and says so.
* On a generation store a file name that several removed memos had now erases none of their facts, and the answer asks
  for the full path unless a source policy may hide one of the memos. Once neither a generation nor the legacy table
  the store took over holds a stored memo under its former file name, that name no longer erases the memo's facts there
  either, except a fact whose text 0.19.2 or older removed: give the memo's present name or its full source path.
* Under a source policy, a caller allowed every file name recorded for a removed memo of a generation store can now
  repeat its erasure or withdrawal by its path when an index under a source policy recorded those names, and one
  denied any of them is refused: see [SECURITY_MODEL.md](docs/SECURITY_MODEL.md#erasing-under-a-source-policy).
* On PostgreSQL an erasure is now faster on a store with many recorded removals and many facts.
