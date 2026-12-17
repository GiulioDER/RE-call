* **The lite store refuses a misshapen observation, as PostgreSQL does.** Its table accepted an
  `observed` row with no `observed_at`, and such a row made `recall_current_facts` fail without
  saying which row was at fault. No probe or signed observation writes one. The lite table now has
  PostgreSQL's check, and a row an older file already holds is refused by an error that names it.
