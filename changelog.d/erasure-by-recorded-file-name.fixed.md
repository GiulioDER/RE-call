* On a lite store or the legacy PostgreSQL table, after an index from another folder gave a memo a new file
  name, forgetting or withdrawing by the old name erased a fact that cited it and left the memo in place. It now
  erases neither. The memo's full source path erases both. Once the memo was gone, its last name left a fact that
  cited an earlier one; it now erases that fact, when no other memo had the name.
* On the same stores, withdrawing a memo no longer indexed by a file name it had before its last one now takes
  back its facts and its `supersedes:` claims in one call. It took back facts that cited it under that name, left
  the claims in force and answered that the name was not found. Withdrawing by the name an index had removed a
  memo under no longer deletes the memo once it is indexed again under another name.
* On the same stores, under a source policy, an allowed file name no longer erases the facts of a memo no longer
  indexed when the policy denies another name recorded for that memo. When an erasure recorded its names last,
  only those count.
* On the same stores, a file name that only a fact's evidence holds, not a record, erased that fact though the
  memo was indexed or recorded under another name, which a source policy could deny the caller. It now erases
  nothing: use the memo's present name, a recorded one once it is no longer indexed, or its full source path.
  Such a name still decides some memos no longer indexed, mainly those an older release removed. The same holds
  after an erasure that stopped before the facts were erased.
* On the same stores, a former file name of a memo that had been forgotten under it and then indexed again under
  another erased the memo's new facts that cite the former name, with no note. It now erases nothing and says
  that a fact or saved evidence stayed.
* Under a source policy, withdrawing by a file name now withdraws the facts of memos already forgotten only
  when a memo is recorded under that name and the caller may erase each one by its full source path or, for a
  forgotten memo whose path no rule denies, the policy allows every name recorded for it. This can also stop
  callers from withdrawing the facts of their own memo, for example one forgotten by 0.19.2;
  [SECURITY_MODEL.md](docs/SECURITY_MODEL.md) lists the cases and the known limits. On a lite store
  or the legacy table, the same check now decides who can complete an unfinished erasure by a name another memo
  had too.
* On the same stores, when the fact step of a forget or withdrawal failed and the memo was then indexed again
  under another name, erasing it by that new name now also erases the facts the first run left when the memo
  has become too short to still have the chunk they cite. That call left them in place.
* On the same stores, a forget or withdrawal that takes a fact back for good now also erases the value that
  another memo's interrupted erasure had left when the fact cites that memo by another file name. The value
  stayed. When the fact cites both memos by the same file name and no indexed memo had that name any more, 0.19.2
  already erased the value, on a forget and on a withdrawal, and also took back any other fact supported only
  under that name. The value now stays, whatever the name, while the evidence of that memo also supports a
  statement that still stands: another fact, or, after a withdrawal, that memo's own statement of the same fact.
  Repeating that memo's own erasure erases it.
* On the same stores, until a memo pruned while its `supersedes:` waited for a person's approval is erased or
  indexed again, a file name it had is refused, and erases nothing, when another memo no longer indexed, or one
  still indexed under another name, had it too. If an indexed memo has the name now, it stands for that memo alone, but a withdrawal by it
  is refused when a memo no longer indexed that had the name left a supersession record that took effect.
  Under a source policy, every file name recorded for the pruned memo must be allowed. An earlier file name of
  such a memo now decides it too, so erasing by it also removes the waiting declaration.
* Under a source policy, repeating a forget or withdrawal of many file names no longer searches the removal
  records by file name again for each one, which slowed the call down with every name. A lite store now also reads
  the names recorded for a memo through an index; an existing store file gets it the first time it is opened for
  writing, which took about 2 s with 200,000 audit records in one measurement.
