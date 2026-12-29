* To choose one memo, give its full source path. On a lite store or the legacy PostgreSQL table, a file name that
  several memos no longer indexed had could erase the facts of the wrong one; it now erases none of them,
  except to finish an interrupted erasure, and the answer asks for the path unless a source policy may hide one of the
  memos.
* A generation store is unchanged: once no stored memo has a file name, erasing by it erases the facts of every memo
  that had it, and a full path does not separate them.
* Withdrawing by a file name that several memos had is now refused when one of them is gone and had replaced another
  memo. Forgetting is refused too when no stored memo has the name and one of those memos was removed while its
  `supersedes:` waited for approval; give the full path.
