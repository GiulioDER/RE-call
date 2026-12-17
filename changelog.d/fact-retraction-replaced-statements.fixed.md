* Forgetting a memo, and generation garbage collection, now treat a value that another value has
  replaced as replaced. A memo that had only repeated the value before it was replaced no longer
  keeps a later statement of it listed by `recall provenance current` once that statement's memo is
  forgotten, unless that statement is on the same evidence card as the one the memo repeated.
