* Forgetting or withdrawing a memo by its file name no longer erases the fact of another memo that had the same
  name. When two memos indexed from different folders shared a name such as `x.md` and both files were gone from
  disk, the name was taken to mean only the one a fact cited. An index now records the file names of a memo whose
  chunks it removes, so a name two memos carried erases the facts of neither: use the full path. Memos pruned
  before this release have no recorded name, so a name one of them shared can still be taken for the other.
* `recall_withdraw` now says when it found a memo only by an old record and could not trace a fact to it, instead
  of reporting only success.
