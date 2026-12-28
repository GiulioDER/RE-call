* `recall_search` lists memories whose period has not started. Relevant and certified ones appear in
  `upcoming.candidates`, and the advice tells the model to use one only for a date inside its period. A
  memory that an approved successor replaces during any part of its period is left out, and so, when
  dependency invalidation is enforced, is one whose own source or prerequisites do not hold. None are
  listed when the unknown-term check reports a term of the question absent from the memory. Without
  this, a model that follows `evidence.citable` can answer "unknown" about a plan the store holds. The
  Hermes and OpenCode integrations show these memories apart, with their dates, and the `CLAUDE.md`
  block that `recall setup` writes says when one may answer. This is on by default;
  `RECALL_UPCOMING_EVIDENCE=off` turns it off.
