# Exact source status

Check whether an exact source is remembered, erased or unknown in the caller's tenant.

## Reach it

Call the MCP tool `recall_source_status` with the exact stored `source`. An HTTP caller needs
`recall:forget`. Use a Lite or PostgreSQL generation store without a source security policy.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_erasure_source_status.py
python -m pytest -q tests/test_mcp_tool_authorization.py -k recall_source_status
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- `unknown` means the store shows neither a served source nor a retained erasure mark.
- The response contains only `status`, including when the source was erased.
- An older PostgreSQL table or a source-restricted deployment cannot establish this status.
