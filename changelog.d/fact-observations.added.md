* Add fact observations. `recall_observe_fact` runs a probe the operator registered in the
  `RECALL_PROBE_REGISTRY` file and records what it measured; while that observation is live a
  served fact it contradicts is retired and listed under `refuted`, a claim it contradicts is
  refused `CONTRADICTS_OBSERVATION`, and the measured value can be applied without a supersession
  link. `recall observations list|remove` shows and undoes them. For commands that run on the
  owner's workstation, `recall observe <id>` runs a probe of `~/.recall/probes.toml` and signs the
  observation, which `recall_observe_fact(signed=...)` records once it verifies under
  `RECALL_LOCAL_PROBE_KEY_FILE`. Only values a probe measured judge facts; a value an agent
  reports does not. See [the provenance controller](docs/PROVENANCE_CONTROLLER.md#observations).
