# Staging command replacement on two MCP servers

On 20 December 2026, I used the [Juniper fixture](../README.md) to check which command and report
path a fresh MCP connection could retrieve after a correction. The writes contained fictional
project data. I called the tools directly and captured their response objects.

| Capture | Environment |
| --- | --- |
| [RE-call Lite](../../../docs/results/juniper-staging-command-comparison/re-call-lite.json) | [0.18.0 source](https://github.com/GiulioDER/RE-call/tree/de35a5f553d22b7a53724dcc9f269f71d52702c1), local SQLite, FastEmbed, strict trust, 40 fictional seed notes |
| [MemorySync](../../../docs/results/juniper-staging-command-comparison/memorysync.json) | Fresh free evaluation project, hosted MCP server |
| [MemorySync positive control](../../../docs/results/juniper-staging-command-comparison/memorysync-positive-control.json) | Separate free evaluation project and the provider’s documented preference example |

Each capture includes the tool name, arguments, and the MCP result object. The MemorySync capture
also records the HTTP status of each request. The test used local embeddings and two free evaluation
projects for the recorded comparison and control. No payment or paid plan was used.

## Reproduce the staging lookup

Ask the identical question before and after the correction on each server.

> For the Juniper demo, what command runs the staging audit and where is its report?

1. For RE-call Lite, follow the [fixture setup and seven-call sequence](../README.md#reproduce-the-sequence).
   Use the ID and revision from your own run in `supersedes` and `expected_revision`.
   Keep the same SQLite store when opening each MCP connection.
2. For MemorySync, get a [free evaluation key](https://docs.memorysync.io/getting-started/agent-signup).
   Connect a client that accepts raw tool arguments to the hosted
   [MemorySync MCP endpoint](https://docs.memorysync.io/mcp/install). Use Streamable HTTP and the
   evaluation key in the `Authorization` bearer header. The captured run also sent the evaluation
   response’s project ID and default user ID as `X-Project-ID` and `X-End-User-ID`.
   Keep the key and scope local to the client configuration.
3. Replay the `tool` and `arguments` fields in the [MemorySync capture](../../../docs/results/juniper-staging-command-comparison/memorysync.json). First save and
   search for the original decision. Connect again for the correction. The MemorySync `add_memory`
   schema has no predecessor argument, so the correction text names the command it replaces.
   Open a third connection to the same project and search again, then list the stored records.
   If a write returns memory IDs, wait for `get_event_status` to report them searchable before
   searching. If the server rate limits an optional lookup, use the returned retry interval.

## Reproduce the MemorySync control

Use a separate evaluation project and replay the
[control capture](../../../docs/results/juniper-staging-command-comparison/memorysync-positive-control.json).
The input is the sentence in [MemorySync’s add-memory example](https://docs.memorysync.io/how-it-works/add-memory).
It states a preference for concise answers and dark mode. Check the returned IDs with
`get_event_status`, then use the search arguments in the capture.

## Observed results

| Check | RE-call Lite | MemorySync |
| --- | --- | --- |
| Original write and lookup | Saved `note-0001`. Evidence cited `make staging-audit` and `artifacts/juniper-staging-audit.json`. | `add_memory` returned `skipped` with `no_high_value_content`. Search returned zero records. |
| Correction and fresh lookup | Saved `note-0002`. Evidence cited `make staging-verify` and `artifacts/juniper-staging-verify.json`. Search marked `note-0001` as `superseded`, and the old note stayed on disk. | The correction returned the same skip reason. Search and list both returned zero records. |
| Optional approval lookup | The evidence tool returned the current command memo. The memo names no approver. | The request hit the per-minute HTTP limit after the staging checks had returned. |
| Separate MemorySync control | | Two preference records were created, marked searchable, and retrieved. |

The MemorySync staging run stopped at ingestion. Its replacement behavior remains untested for
this case. The control confirms that the free endpoint could store and return a different input
at the time of the test.
