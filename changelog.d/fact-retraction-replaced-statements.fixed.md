* Forgetting a memo, and generation garbage collection, now treat a value that another value has
  replaced as replaced. A memo that had only repeated the value before it was replaced no longer
  keeps a later statement of it listed by `recall provenance current` once that statement's memo is
  forgotten, unless that statement is on the same evidence card as the one the memo repeated.
  A replaced value is retracted too once every memo it was accepted from is forgotten or collected, so
  withdrawing the memo that replaced it no longer lists it again in `recall provenance current`. The
  number of retracted facts both report (`facts_retracted` for a forget) now counts only the facts
  that left the ledger's listing for every date, not a value that had already been replaced. A memo
  that states a replaced value and returns after `recall generation gc` removed it no longer makes that
  value current again beside its replacement; withdrawing the replacement with `recall withdraw` or
  `recall_withdraw` lists the value again at once, and when recording it failed or was interrupted,
  running the same withdrawal again records it (a `recall_withdraw` sent again with the same
  `idempotency_key` returns its stored receipt instead: a new key, or the next stated reconcile,
  records it).
