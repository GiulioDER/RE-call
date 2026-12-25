* **`RecallAgentMemory` applies the source policy.** The in-process memory for Claude Agent SDK
  applications ignored `RECALL_SOURCE_POLICY_FILE`: `recall_search` and `recall_evidence` returned
  sources the policy denies, and the opt-in `recall_index` and `recall_forget` indexed and erased
  them. All four now apply the policy (`recall_index` matches its rules against paths relative to
  `RECALL_INDEX_ROOT`) for the principal, clearance and egress permission the environment names
  (`RECALL_PRINCIPAL`, `RECALL_CLEARANCE`, `RECALL_EGRESS_ALLOWED`), and a policy file that cannot be
  read or parsed is refused at construction. Without a source policy nothing changes. **With one,
  index again after upgrading:** the policy hides any chunk that was not indexed under it, so content
  this object indexed before is not found until then. See
  [the Agent SDK guide](docs/USING_WITH_AGENT_SDK.md#configuration).
