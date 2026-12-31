* `python scripts/check` and a new CI job, `unconfined-paths`, refuse new code that opens, writes, lists
  or tests a path it joined or walked under a root by hand, in the forms the check can see; the script's
  docstring lists the main ones it does not. The path has to come from `recall.confinement`, or the one
  comment line directly above the line where the call starts gives the reason, in three words or more, as
  `# UNCONFINED: <reason>`. Existing sites are recorded per file in
  `scripts/unconfined_paths_baseline.json`; a file over its count fails.
