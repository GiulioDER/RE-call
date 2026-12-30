* On a lite store or the legacy PostgreSQL table, the former file name of a memo that is still indexed no longer
  erases its facts, nor, in most cases, does a name that only a fact's evidence holds. Give the memo's present name or
  its full source path.
* On the same stores, withdrawing a pruned memo by any file name only it had now takes back both its facts and its
  `supersedes:` claims. An earlier name took back the facts alone and said that nothing was found.
* An existing lite store adds a database index the first time it is opened for writing; that took about 2 s with
  200,000 audit records in one measurement. On the legacy PostgreSQL table with `RECALL_FACT_WRITE_DSN` set, an index
  run that changes a memo's file name now connects with it, and stops with the rows kept if it cannot use it.
