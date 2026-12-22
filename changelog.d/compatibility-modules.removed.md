* Remove 24 internal modules that only passed old import paths on. None is in the supported API
  ([docs/API.md](docs/API.md)), and no behavior changes. Code that imported one of them should
  import the same name from its defining module:
  * `recall.dashboard.edit` is now `recall.application.memo_edit`.
  * `recall.dashboard.review` is now `recall.application.memo_review` and `recall.memo_folder`.
  * `recall.semantic_graph` is now `recall.index_graph`, and its `_build`, `_model` and `_store`
    submodules moved with it.
  * `recall.supersession_record_types` is now `recall.supersession_model`.
  * `recall.supersession_references` is now `recall.supersession_model`.
  * `recall_mcp.lifecycle` is now `recall.memory_lifecycle`.
  * `recall_mcp.memory_inspection` is now `recall.memory_inspection`.
  * These `recall_mcp` modules are now the modules of the same name in `recall.application`:
    `evidence_cards`, `graph_expansion`, `graph_projection`, `graph_ranking`, `jira_native`,
    `models`, `reasoning_admin`, `reasoning_api`, `reasoning_common`, `reasoning_diagnostics`,
    `reasoning_engine`, `repair_rules`, `response_shaping`, `retrieval`, `semantic_graph_cache`,
    `textual_evidence`, `trusted_retrieval`.
* The compatibility modules that remain no longer pass private names (those starting with `_`) on.
  Their public names still import from the old paths. The private names live in:
  `recall.atomic_artifact` for `recall.atomic_rescue`; `recall.application.generation_promotion` for
  `recall.generation_promotion`; `recall.generation_rescue_store` for `recall.generation_rescue`;
  `recall.object_access` for `recall.manifest`; `recall.calibration_near_miss_certificate` for
  `recall.near_miss_certificate`; `recall.scope_predicates` for `recall.scope`;
  `recall.application.supersession_proposals` for `recall.supersession_proposals`;
  `recall.corpus_inventory` for `recall.wizard.inventory`; `recall.application.provenance` for
  `recall_mcp.provenance`.
