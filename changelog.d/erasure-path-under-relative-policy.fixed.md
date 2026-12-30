* Under a source policy written on relative names, a memo's full path is now accepted when the policy allows the file
  names recorded for it and an index under a policy recorded them. A rule that allows the path no longer overrides a
  denied name of a memo that is gone.
* Under a source policy, a file name now reaches a memo that is gone only if the policy allows every name that decides
  it and, when the memo was already forgotten, the caller may erase every memo recorded under the name. This can refuse
  callers who could withdraw their own memo before, for example one forgotten by 0.19.2: see
  [SECURITY_MODEL.md](docs/SECURITY_MODEL.md#erasing-under-a-source-policy).
