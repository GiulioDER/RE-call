* Forgetting a fact that superseded another only inside a bounded validity window no longer hides
  the older fact at every instant. The erased fact's marker now keeps its `valid_from` and
  `valid_until`, so the older fact stays hidden inside that window and current outside it, as
  before the forget. A forget keeps the window only on the marker of an erased successor whose
  window the projections read, because that window bounds what it hides, and on those of its
  DUPLICATEs, one of which takes its place if it is withdrawn later: not on a successor already
  withdrawn when it is erased, a refusal or a fact that supersedes nothing. `recall provenance
  erase` keeps none, and it removes the window an earlier forget kept. A fact erased by an earlier
  version kept no window. The window cannot be recovered, and the fact still hides what it
  superseded at every instant.
