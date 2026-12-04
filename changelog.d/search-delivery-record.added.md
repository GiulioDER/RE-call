* Every search answer now logs one `Search delivery` record from the `recall.delivery` logger, at
  MCP `recall_search` and `recall_evidence` and the CLI's `recall search`: which ids retrieval
  found (including those the retriever ranked below k), which went out and how (the original
  image's reference, an image's caption, or text), and why each of the others was left out. It
  holds ids, scores, reasons, content digests and a hash of the query, never text or image bytes,
  so a missing image can be told apart as never retrieved, retrieved but dropped, or delivered.
  `EvidenceBundle` gains `excluded`, naming every hit a bundle left out and the step that did,
  which `recall search --evidence` now prints with the bundle.
