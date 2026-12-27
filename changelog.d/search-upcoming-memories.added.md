* `recall_search` can list memories whose period has not started. With `RECALL_UPCOMING_EVIDENCE=on`,
  relevant and certified ones appear in `upcoming.candidates`, and the advice tells the model to use one
  only for a date inside its period. A memory that an approved successor replaces during any part of its
  period is left out, and so, when dependency invalidation is enforced, is one whose own source or
  prerequisites do not hold. None are listed when the unknown-term check reports a term of the
  question absent from the memory. Without the switch, a model that follows `evidence.citable` can
  answer "unknown" about a plan the store holds. The switch is off by default. While it is off the
  answer is unchanged, except that a localized one carries `upcoming: null`. The Hermes and OpenCode
  integrations show these memories apart, with their dates.
