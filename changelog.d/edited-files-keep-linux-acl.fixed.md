* On Linux, `recall lint --fix --apply <ids>`, a reviewed promotion, a memo edit and the
  installers' changes to Claude Code's `settings.json` and Codex's `hooks.json` keep the file's
  access control list and the other extended attributes the user running them can see. They replaced
  the file with its owner, group and mode only, so a user named in the list lost access, and a member
  of the owning group whom the list refused could read the file. If one of these attributes cannot be
  kept, or the file's owner, group or mode changes during the edit, the edit is refused and the file
  is left as it was. Files saved with owner only permissions because they hold credentials do not
  keep these attributes.
