* **Forgetting by a bare name no longer picks one of two removed memos.** When two indexed folders each held
  a memo with the same name and both files were deleted, `recall forget x.md --yes` forgot the one a fact cited and
  retracted that fact, though the name stood for two memos. An index now records the name of each memo it
  prunes, so such a name forgets neither; give the memo's absolute path instead. The reply of
  `recall forget` and `recall withdraw` now says when a name was declined for this reason.
  A memo pruned by an earlier version has no recorded name, so its namesake is still not seen.
