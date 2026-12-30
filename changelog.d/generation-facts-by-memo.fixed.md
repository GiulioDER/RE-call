* On a generation store, erasing a memo by its full path now takes the facts of that memo and of no other,
  as on the other stores. When several memos shared a file name, the facts of the erased one could stay listed, or the
  facts of another could be erased with them.
* `recall generation gc` now records the chunk ids and file names each memo loses, never its text, so that a later
  erasure can still tell whose facts are whose. Facts from generations that 0.19.2 or older collected have no such
  record and are still decided by the file name they cite.
* On a generation store a file name that several removed memos had now erases none of their facts, and the answer asks
  for the full path unless a source policy may hide one of the memos.
* Under a source policy, a caller allowed every file name recorded for a removed memo of a generation store can now
  repeat its erasure or withdrawal by its path, and one denied any of those names is refused.
