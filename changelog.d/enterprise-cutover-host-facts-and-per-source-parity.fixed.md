* `recall-enterprise cutover --allow-divergent-corpus` no longer promotes a shadow generation whose
  index is invalid or whose row level security is not forced. The flag waives the corpus comparison
  only; before, it skipped these catalog checks too and could promote a generation the serving
  store refuses to open. A refusal caused by those checks no longer suggests the flag, and it
  names the generation that fails (active, shadow or both).
* Generation parity (`recall-enterprise parity` and the cutover check) now compares chunk counts
  per source, so a chunking change whose per-source differences cancel in the total is refused.
* The [enterprise runbook](docs/ENTERPRISE_RETRIEVAL.md) now says that the content hash control in
  `benchmarks/check_generation_parity.py` ships only in a repository checkout, and gives the
  command to run it with the DDL credential.
