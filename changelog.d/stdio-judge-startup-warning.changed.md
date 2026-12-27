* **A stdio MCP server says at startup when its answerability judge can never run.** With
  `RECALL_ANSWERABILITY_JUDGE=1` and `RECALL_SOURCE_POLICY_FILE` both set, the judge is asked only
  for a caller with the `egress_allowed` claim, which no stdio caller carries, so search and evidence
  replies with `query_support` reported it as `not_checked` and nothing said why. The server now logs
  one warning that names both variables. What is judged and what is sent do not change.
  The environment reference now also says that `RECALL_EGRESS_ALLOWED` decides whether the CLI
  commands and `RecallAgentMemory` may use the hosted judge under a source policy.
