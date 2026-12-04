* Lite supersession review preserves graph excerpts that contain Unicode line separators.
  It selects only the needed candidate sources and avoids proposal lookups when MCP review
  is unavailable. The prompt hook omits Lite review hints for a configured non-Lite store.

* Dashboard approval and rejection check both memo versions shown on the review page.
  If either memo changed, reopen the claim before deciding.

* Lite supersession review follows the effective source and store settings across refresh,
  retrieval and review. Approval checks both reviewed memo versions, and automatic proposal
  diagnostics keep counts without retaining the excerpts. A legacy queue remains scheduled for
  migration while its volume is unavailable. Automatic refresh picks it up when the queue returns.
  Preparing a decision and closing its queue entry
  leave the Lite writer lane available to refresh and erasure.
