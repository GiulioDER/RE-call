* `python scripts/check` and a new CI job, `unconfined-paths`, refuse new code that opens, writes, lists
  or tests a path it joined or walked under a root by hand. The path has to come from
  `recall.confinement`, or the line above gives the reason as `# UNCONFINED: <reason>`. Existing sites
  are recorded per file in `scripts/unconfined_paths_baseline.json`; a file over its count fails.
