* `recall forget` and `recall withdraw` on a lite store, and the MCP `recall_forget` and
  `recall_withdraw`, refit the calibration after the erasure, as index and refresh do. A forget
  deletes the calibration test questions built from the memo, so the calibration cannot be carried
  forward, and the next strict search refused with `CALIBRATION_STALE` until a person ran
  `recall lite refresh`, even after forgetting one memo of 32. The CLI refits before it returns and
  the server in the background; strict search still refuses when the memory left is too small to
  certify. With the atomic rescue on, the erasure also builds the rescue artifact again.
