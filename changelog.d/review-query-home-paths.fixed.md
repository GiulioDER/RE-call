* Query review mode now redacts a home path written as `~/...` or `~\...` and a path under
  `/root/`. Before, a query such as `open ~/notes/plan.md` was captured unchanged with status
  `complete`, though review mode promises to redact home paths.
