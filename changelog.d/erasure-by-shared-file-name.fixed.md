* On a lite store or the legacy PostgreSQL table, RE-call 0.19.2 stopped a file name such as `x.md` from erasing
  the fact of one of two memos an index had removed. It did so only when an index removed the other memo. The file
  names of a memo are now also recorded when the memo is erased and when it is indexed again from another folder,
  so a name that any two memos no longer indexed carried erases the facts of neither: use the full path. A memo
  erased or renamed before this release, or removed before 0.19.2, counts only when a fact cites it or a forget
  recorded that name, so a name it shared can still be taken for the other's.
  A generation store is unchanged: it decides facts by memo name, so once no stored memo has a name, erasing by it
  erases the facts of every memo that had it, and a full path does not separate them.
* Withdrawing by a file name that two memos no longer indexed had is now refused, with both full paths listed,
  when only one of them declared `supersedes:`. It was refused only when both did, and otherwise withdrew the
  one that declared it. On a lite store or the legacy PostgreSQL table, any file name that memo had counts, not
  only its last, also when the other memo is still indexed. On a generation store, a second memo that no
  generation holds any more is seen only if it was erased by that name or while a fact cited that name, or if it
  declared `supersedes:` too and that was its last name.
* When a forget or a withdrawal fails to erase facts after the deletion, its warning now says to repeat it with
  the memo's file name if its full source path is refused and no other memo has or had that name. A withdrawal's also
  says to use the path if the name is refused because another memo had it. Both named only the same source names,
  which a refusal can stop.
* Under a source policy, a refused forget or withdraw no longer prints a denied name that only the record of a
  memo no longer indexed holds, nor the paths of memos sharing a name that the caller may not all erase by path.
  It names what the caller typed. `recall forget` and `recall withdraw` without `--yes` now refuse a path that
  `--yes` refuses, instead of reporting it as not found.
* On a lite store or the legacy PostgreSQL table, the note that a file name left a fact or saved evidence in
  place is reworded, and now given for every name the memo had, not only the one its fact cites, and for a
  former name of a memo still indexed under another. Before, a call by such a name that left the fact did not
  say so. Under a source policy it is now shown only to a caller who may erase every memo that had the name; to
  others it told that such a memo exists.
* On the same stores, a file name no longer erases the fact of a memo that is gone when another fact cites that
  name for a memo still indexed under another one. An index run by an earlier release kept no record of the
  change of name.
* On the same stores, `recall_withdraw` now names each memo it found only by an old record that does not say
  which chunks the memo had, since a fact that cites it may still be listed, instead of reporting only success.
  It says so when other memos of the same call were withdrawn in full, and again each time the call is repeated.
  It never says so for a memo whose chunks a record holds.
