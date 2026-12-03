# SQLite query planning

Opt-in SQLite query planning: field rules checked against the query snapshot, and read-only SQL through a snapshot-checked plan.

## Reach it

An agent calls the MCP tool `recall_sql_plan` on a server started with the planning settings; see `docs/API.md`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_evidence_sqlite_planning.py tests/test_caller_model_tools.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The tool is off unless its settings are present; a server without them refuses the call by name.
