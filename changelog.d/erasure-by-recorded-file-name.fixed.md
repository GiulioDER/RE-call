* On a lite store or the legacy PostgreSQL table, forgetting or withdrawing by a file name a memo no longer has
  now reaches that memo when no other memo had the name. After an index from another folder gave the memo a
  new name, the old name erased a fact that cited it and left the memo in place; it now erases the memo too. Once
  the memo was gone, its last name left a fact that cited an earlier one; it now erases that fact.
* Under a source policy, an allowed file name no longer erases the facts of a memo no longer indexed when
  another recorded name of that memo is denied. The full path was already refused.
* A forget or withdrawal repeated after its fact step failed now finds what the first run recorded even when the
  memo was indexed again under another name in between. The fact was left for good.
