* The auditor-brief hook applies CCA's memory holdout to the run that launched the auditor. Codex
  starts every auditor in the main checkout, so the hook read the open CCA run in every worktree
  and let them vote: a run abandoned before L1 withheld briefs from other runs, and a holdout run
  that overlapped a brief run made the vote ambiguous, which fails open, so the holdout run's
  auditors were briefed. A run whose `check-dispatch` receipt names the launching Codex thread
  (SubagentStart's `session_id`; cca-audit records it as `session`) now decides alone. The open
  runs still vote when no receipt names the thread: Claude runs, and a cca-audit that records no
  session.
