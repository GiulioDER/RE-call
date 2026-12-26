* Editing an existing file through RE-call on Linux keeps its access control list and the other
  extended attributes the user running it can see. `recall lint --fix --apply`, a reviewed
  promotion, a memo edit and the writers of the Claude Code and Codex hook settings replaced the
  file with its owner, group and mode only, so a user named in the list lost access, and a member of
  the owning group whom the list refused could read the file. If one of these attributes cannot be
  kept, the edit is refused and the file is left as it was.
