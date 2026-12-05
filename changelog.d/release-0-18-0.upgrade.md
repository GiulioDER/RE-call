* 0.18.0 carries the validity change of [0.17.1](#0171-2026-12-05): `valid_from` and
  `valid_until` accept a date-time with its offset, read as Validity Frontmatter 2.0 section 5.4
  spells them. Here it ships with semantic graph schema 6, where 0.17.1 used 4, so a graph built
  by 0.17.0 or 0.17.1 asks for a rebuild: PostgreSQL keeps serving it and asks for
  `recall graph rebuild` with a generation id, and Lite rebuilds it on refresh when graph upkeep
  runs.
* BREAKING: a setup that pins `RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v1` is refused
  at startup. Change the pin to `voyage-multimodal-3.5-v2`, the new default, and rebuild a
  multimodal generation built under `-v1`.
* BREAKING: `recall search` exits 4 when it abstains, where it exited 0, and 5 when the trust gate
  refuses, where it exited 1 as every other error does. A script that read exit 0 as an answer, or
  exit 1 as a refusal, must read 4 and 5.
* BREAKING: the callable hooks of `recall_mcp.retrieval.search_memory` and `evidence_memory` are
  removed. Pass `retrieve` to replace the built-in retriever.
* Write-time supersession proposals are on by default for local Lite stores without a source
  policy. `RECALL_SUPERSESSION_PROPOSALS=off` turns off generating them.
