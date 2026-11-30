# MCP server

The MCP server is what an agent calls: it serves RE-call's tools over stdio (or HTTP) against the
configured store, and answers with structured JSON.

**Sub-features:**

- `mcp-handshake`: initialize and list tools.
- `mcp-search`: `recall_search`, strict refusal and development answer.

## Reach it

A client launches `python -m recall_mcp.server` (or `recall-mcp`) with `RECALL_SERVING_DSN`,
`RECALL_EMBEDDER` and `RECALL_INDEX_ROOT` set, and calls tools over stdio.

## Drive it

The nightly walk drives the steps below through `control_recall.py` and checks each end state (`walk.py`). This block runs the feature's own tests and exits 0 when it works:

```verify
python -m pytest -q tests/test_mcp_smoke.py tests/test_tool_surface.py tests/test_input_bounds.py
```

- **Handshake.** Run `mcp --run <run> recall_search --args '{"query": "how long do pricing
  snapshot cache entries live"}'`. `tools` lists 26 names on 2026-11-25, `recall_search` among them.
- **Strict refusal.** In the same call, `is_error` is true and `text[0]` holds a JSON refusal with
  `"error": "trust_refusal"` and a `code` such as `CALIBRATION_UNCERTIFIED` or `CALIBRATION_STALE`.
- **Development answer.** Add `--development`. `is_error` is false, `structured.trust_state` is
  `degraded`, and `structured.hits` lists results with `source`, `score`, `confidence`,
  `superseded_by`.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. For a drive through `control_recall.py`, name the run id and its `evidence/` files.

## Gotchas

- The tool count changes as tools are added; assert the tool you need is present, not the count.
- The server needs the `mcp` extra; without it `control_recall mcp` says which install to run.
- One call starts a fresh server (about 5 to 20 seconds); there is no long-lived instance to share.
