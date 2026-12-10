* `recall_related` under a source policy now refuses a seed outside the caller's scope exactly as it refuses
  a seed that does not exist (`seed chunk not found`). It raised a distinct `PermissionError`
  before, and since chunk ids are digests of a path and an index, a restricted caller could test
  whether a guessed source outside its scope exists.
