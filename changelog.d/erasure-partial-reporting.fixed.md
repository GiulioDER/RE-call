* `recall forget` and `recall withdraw` print their erasure receipt and exit with status 1 when
  cleanup fails or residue cannot be checked, including after a blocked Lite vacuum checkpoint.
  `recall_forget_memo` keeps an incomplete-cleanup warning in the receipt even if a follow-up
  refresh fails.
