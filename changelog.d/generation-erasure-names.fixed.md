* `recall forget` and `recall withdraw` on the generation route now find a memo by the
  root-relative name that a search hit and `recall provenance current` show. The preview matched
  the stored URI only, so it called such a name "not present", and `--yes` erased the memo and then
  printed that it was "NOT erased". The preview now asks the same resolution and source policy
  check as the erasure, so it also refuses a name two memos share, and a memo whose identity the
  policy cannot verify, instead of leaving `--yes` to refuse them.
