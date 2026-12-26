* `python scripts/check` runs more of the gates a pull request must pass: it now also covers
  lint, both citation checks, function length, module size, broad exceptions, import contracts, dead
  code and dependencies, and notes a ratchet rise. A gate whose tool or git history is missing is
  named and left to CI. It takes less time than before, because the red proof ledger check parses
  each file once and the citation check asks git its questions side by side.
