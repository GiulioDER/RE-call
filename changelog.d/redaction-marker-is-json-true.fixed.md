* A stored fact or evidence card now counts as erased only when its `redacted` is the JSON boolean
  true, on PostgreSQL and in a lite file. PostgreSQL took any `redacted` key for it, so an erase could
  refuse or skip a value holding `redacted: false`, and a lite file's triggers took `1` for `true`. No
  version of RE-call writes such a value; one put there by hand or by another tool is now erased.
