* Experimental, and off unless `RECALL_TASK_DECISIONS=1`: the MCP tool `recall_task_decisions` lists
  the past decisions in memory that govern the task an agent is starting, each with its source and
  the passages cited from it. Each call sends the task and the full text of cited sources within the
  memory limits to OpenRouter, in up to three paid calls, and needs `OPENROUTER_API_KEY`. The gain
  was measured on transcripts of coding sessions; the effect on a collection of memos is not
  measured. See [Task decisions](docs/API.md#task-decisions).
