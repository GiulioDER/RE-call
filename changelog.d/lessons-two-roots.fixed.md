* `recall.lessons` now tells apart two memos that hold the same relative path under two indexed
  folders. Such a path read as not current, so a live rule was reported `retired` and never served,
  and the second folder's claim was dropped. Each copy now keeps its own claim and state, and is
  named by its absolute source, as the current state projection names it; a path only one folder
  holds keeps its relative name.
