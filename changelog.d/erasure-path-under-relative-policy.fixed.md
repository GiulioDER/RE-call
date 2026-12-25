* Under a source policy written on root-relative names, `recall forget`, `recall withdraw` and their MCP
  tools now accept a memo's absolute path when the policy allows every name that decides that memo: the names it
  was erased under when an erasure recorded them last, otherwise every name recorded for it. The
  path was refused before, although it is the only way to name a memo whose file name another memo also
  had. A rule that denies the path still denies it, and a memo with no recorded name is still refused,
  as is one whose removal, erasure or renaming was recorded while it was indexed under no policy, or whose
  removal was recorded by 0.19.2. Name that one by its file name, once it is indexed again under the policy if
  it is still indexed, or, when another memo has or had that name, add a rule that allows its path. A generation store records no file names, so there the path is refused once
  the memo is erased: repeat an unfinished erasure by its file name, if no other memo has or had that name.
* A rule that allows a memo's absolute path no longer lets a caller erase the facts of a memo no longer
  indexed when the policy denies a name that decides it. The call was already refused while the memo was
  indexed.
