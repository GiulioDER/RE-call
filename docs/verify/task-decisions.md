# Task decisions

Experimental and opt-in: which past decisions govern the task an agent is starting, read by a hosted model from trusted memory.

## Reach it

An agent calls the MCP tool `recall_task_decisions` on a server started with `RECALL_TASK_DECISIONS=1` and `OPENROUTER_API_KEY`; see [Task decisions](../API.md#task-decisions).

## Drive it

Run from the checkout root; the block exits 0 when the feature works. The hosted model is a stand-in, so it spends no credit.

```verify
python -m pytest -q tests/test_task_decisions.py tests/test_task_decisions_tool.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The tool is absent unless its setting is on, and a server with the setting on and no key does not start.
- The default store of the `verify-recall` skill never certifies, so there the tool refuses with `trust_refusal`. That is the correct answer, not a fault.
- `unavailable` with evidence is a correct reply to a failed model call; `none` after a failed call would be a bug.
- The block does not call the real model, so it proves nothing about how good the decisions are.
